"""Generate one Track A arm from a shared prompt JSONL file.

The input has one object per line with ``prompt_id`` and ``prompt``. Include
``split`` when it is available: rows marked ``vector`` are rejected so source
prompts cannot leak into the pilot or corpus run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Sequence

import torch

from sgas.manifest import text_hash
from sgas.schemas import PromptRecord, read_jsonl
from steering.patch import patch_hf_resid
from steering.track_a import (
    GeneratedActivationCapture,
    assert_capture_alignment,
    assert_expected_hook_calls,
    assert_locality,
    assert_null_intervention,
    assert_unit_norm,
    load_config,
    serialise_generated_states,
)


SHORT_RESPONSE_RULE = (
    "positions at or after the first EOS token are invalid and must be "
    "excluded from any peek-state analysis"
)
WINNER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "trackA_winner_config.json"
DANUBE_WINNER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "danube_winner_config.json"
DANUBE_MODEL_ID = "h2oai/h2o-danube2-1.8b-chat"
FULL_CORPUS_SIZE = 6_850


def read_prompt_rows(
    path: str | Path, *, allow_vector: bool = False,
) -> list[dict[str, object]]:
    """Read prompt text paired with its canonical PromptRecord fields."""
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id, prompt = row.get("prompt_id"), row.get("prompt")
            if not isinstance(prompt_id, str) or not isinstance(prompt, str):
                raise ValueError(f"{path}:{lineno}: prompt_id and prompt must be strings")
            try:
                manifest_row = PromptRecord(**{
                    field.name: row[field.name] for field in fields(PromptRecord)
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid PromptRecord fields: {exc}") from exc
            if text_hash(prompt) != manifest_row.text_sha256:
                raise ValueError(f"{path}:{lineno}: prompt text does not match text_sha256")
            if manifest_row.split == "vector" and not allow_vector:
                raise ValueError(f"{path}:{lineno}: vector prompt {prompt_id} cannot be generated")
            if prompt_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate prompt_id {prompt_id}")
            seen.add(prompt_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prompts found")
    return rows


def assert_full_corpus_rows(
    rows: list[dict[str, object]], *, manifest_path: str | Path,
) -> None:
    """Require the complete canonical manifest, in its committed order."""
    manifest = list(read_jsonl(manifest_path, PromptRecord))
    if len(manifest) != FULL_CORPUS_SIZE or len(rows) != FULL_CORPUS_SIZE:
        raise ValueError(
            f"full-corpus generation requires exactly {FULL_CORPUS_SIZE:,} prompts; "
            f"manifest has {len(manifest):,} and input has {len(rows):,}"
        )
    manifest_ids = [record.prompt_id for record in manifest]
    row_ids = [str(row["prompt_id"]) for row in rows]
    if row_ids != manifest_ids:
        raise ValueError(
            "full-corpus prompts must contain the canonical manifest ids in the same order"
        )


def read_completed_prompt_ids(
    result_path: str | Path, *, activation_dir: str | Path,
    expected_prompt_ids: set[str], expected_fields: dict[str, object],
) -> set[str]:
    """Validate an existing checkpoint and return prompts safe to skip."""
    result_path = Path(result_path)
    activation_dir = Path(activation_dir)
    if not result_path.exists():
        return set()

    completed: set[str] = set()
    with result_path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{result_path}:{lineno}: invalid checkpoint JSON: {exc}"
                ) from exc
            prompt_id = row.get("prompt_id")
            if not isinstance(prompt_id, str) or prompt_id not in expected_prompt_ids:
                raise ValueError(
                    f"{result_path}:{lineno}: unknown checkpoint prompt_id {prompt_id!r}"
                )
            if prompt_id in completed:
                raise ValueError(
                    f"{result_path}:{lineno}: duplicate checkpoint prompt_id {prompt_id}"
                )
            for name, expected in expected_fields.items():
                if row.get(name) != expected:
                    raise ValueError(
                        f"{result_path}:{lineno}: {name}={row.get(name)!r} "
                        f"does not match config value {expected!r}"
                    )
            activation_path = activation_dir / f"{prompt_id}.pt"
            if not activation_path.is_file() or activation_path.stat().st_size == 0:
                raise ValueError(
                    f"{result_path}:{lineno}: checkpoint response exists but "
                    f"activation is missing or empty: {activation_path}"
                )
            completed.add(prompt_id)
    return completed


def _require_generation_values(values: dict[str, object], arm: str) -> tuple[int, int, int]:
    required = [
        "layer", "response_length", "generated_positions", "accelerator",
        "compute_dtype", "activation_cache_dtype", "artifact_key",
    ]
    if arm == "steered":
        required += ["alpha", "vector_path", "reference_residual_norm"]
    missing = [name for name in required if values.get(name) is None]
    if missing:
        raise ValueError(f"cannot run {arm}; missing {', '.join(missing)}")
    artifact_key = values["artifact_key"]
    if not isinstance(artifact_key, dict) or not all(
        isinstance(artifact_key.get(name), str) for name in ("model", "method")
    ):
        raise ValueError("artifact_key must contain string model and method values")
    if artifact_key["model"] != values.get("model_id"):
        raise ValueError("artifact_key.model must match model_id")
    return (
        int(values["layer"]), int(values["response_length"]),
        int(values["generated_positions"]),
    )


def assert_winner_selection(
    values: dict[str, object], *, winner_config_path: str | Path = WINNER_CONFIG_PATH,
) -> None:
    """Reject a steered run whose layer or alpha differs from the saved winner."""
    with Path(winner_config_path).open(encoding="utf-8") as fh:
        winner = json.load(fh)
    assert values["layer"] == winner["winning_layer"], (
        f"config layer {values['layer']} does not match winning_layer "
        f"{winner['winning_layer']}"
    )
    assert values["alpha"] == winner["winning_alpha"], (
        f"config alpha {values['alpha']} does not match winning_alpha "
        f"{winner['winning_alpha']}"
    )


def resolve_vector_path(reference: str, *, revision: str | None = None) -> Path:
    """Resolve a local vector or a ``dataset_repo:filename`` Hub reference."""
    local_path = Path(reference)
    if local_path.is_file():
        return local_path
    if ":" not in reference:
        raise FileNotFoundError(f"steering vector not found: {reference}")
    repo_id, filename = reference.split(":", 1)
    if not repo_id or not filename:
        raise ValueError(f"invalid steering vector Hub reference: {reference}")
    from huggingface_hub import hf_hub_download

    kwargs = {"repo_id": repo_id, "filename": filename, "repo_type": "dataset"}
    if revision:
        kwargs["revision"] = revision
    return Path(hf_hub_download(**kwargs))


def verified_vector_path(values: dict[str, object]) -> Path:
    """Fetch the selected vector, then check the bytes actually loaded."""
    revision = values.get("vector_source_revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("vector_source_revision must be a string")
    path = resolve_vector_path(
        str(values["vector_path"]), revision=revision
    )
    expected_sha = values.get("vector_sha256")
    if expected_sha and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("steering vector differs from the selected vector SHA256")
    return path


def _torch_dtype(name: object) -> torch.dtype:
    dtype = getattr(torch, str(name), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported torch dtype {name!r}")
    return dtype


def _target_device(accelerator: object, dtype: torch.dtype) -> torch.device:
    device = torch.device(str(accelerator))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests CUDA but no CUDA GPU is available")
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("the selected CUDA GPU does not support bfloat16")
    return device


def _format_batch(tokenizer, prompts: list[str]):
    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    return tokenizer(formatted, return_tensors="pt", padding=True, truncation=False)


def _generated_token_count(token_ids: torch.Tensor, eos_token_id: int | None) -> int:
    """Count generated tokens before EOS, rather than treating padded states as data."""
    if eos_token_id is None:
        return int(token_ids.numel())
    eos_positions = (token_ids == eos_token_id).nonzero(as_tuple=False)
    return int(eos_positions[0].item()) if len(eos_positions) else int(token_ids.numel())


def _generate_with_capture(
    model: torch.nn.Module, *, inputs: dict[str, torch.Tensor], layer: int,
    positions: int, response_length: int, eos_token_id: int | None,
    steering: torch.Tensor | None = None, scale: float | None = None,
    capture_from_layer: int | None = None, capture_prompt_position: bool = False,
) -> tuple[torch.Tensor, GeneratedActivationCapture]:
    """Generate once, registering the steering patch before the capture hooks.

    Forward hooks run in registration order. The order below is therefore a
    correctness requirement: at L the saved steered state must include the
    residual addition, not the pre-addition residual.
    """
    capture = GeneratedActivationCapture(
        model, layer=layer, positions=positions, capture_from_layer=capture_from_layer,
        capture_prompt_position=capture_prompt_position,
    )
    steering_hook = None
    if steering is not None:
        if scale is None:
            raise ValueError("a steering scale is required when steering is provided")
        steering_hook = model.model.layers[layer].register_forward_hook(
            partial(patch_hf_resid, steering=steering, scale=scale)
        )
    try:
        with capture:
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=response_length,
                    do_sample=False,
                    pad_token_id=eos_token_id,
                )
    finally:
        if steering_hook is not None:
            steering_hook.remove()
    return output, capture


def _assert_first_steered_pilot_batch(
    model: torch.nn.Module, *, inputs: dict[str, torch.Tensor], layer: int,
    positions: int, response_length: int, eos_token_id: int | None,
    vector: torch.Tensor, scale: float, steered_capture: GeneratedActivationCapture,
) -> None:
    """Exercise A3 against the real model on the first pilot batch only."""
    clean_output, clean_capture = _generate_with_capture(
        model, inputs=inputs, layer=layer, positions=positions,
        response_length=response_length, eos_token_id=eos_token_id,
        capture_from_layer=0, capture_prompt_position=True,
    )
    null_output, _ = _generate_with_capture(
        model, inputs=inputs, layer=layer, positions=positions,
        response_length=response_length, eos_token_id=eos_token_id,
        steering=vector, scale=0.0, capture_from_layer=0,
    )

    assert_null_intervention(clean_output, null_output)
    assert_capture_alignment(clean_capture, steered_capture)
    # Compare the prompt pass, before steering can change the first sampled
    # token. Decode states after that token may rightly differ below L.
    try:
        clean_prompt = [
            clean_capture.prompt_states[index] for index in range(len(model.model.layers))
        ]
        steered_prompt = [
            steered_capture.prompt_states[index] for index in range(len(model.model.layers))
        ]
    except KeyError as exc:
        raise RuntimeError("A3 prompt-pass states were not captured at every layer") from exc
    assert_locality(clean_prompt, steered_prompt, layer=layer)
    assert_expected_hook_calls(
        calls=steered_capture.hook_calls,
        generated_tokens=steered_capture.decode_steps,
    )


def run(
    *, config_path: str | Path, prompts_path: str | Path, output_dir: str | Path,
    arm: str, batch_size: int, model_id: str | None = None,
    assert_first_batch: bool = False, full_corpus: bool = False,
    require_winner_selection: bool = True,
) -> None:
    """Run a deterministic steered or unsteered arm with matched output shape."""
    if arm not in {"steered", "unsteered"}:
        raise ValueError("arm must be 'steered' or 'unsteered'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    config = load_config(config_path)
    values = config.cell_values(arm, model_id=model_id)
    layer, response_length, generated_positions = _require_generation_values(values, arm)
    if arm == "steered" and require_winner_selection:
        winner_path = (DANUBE_WINNER_CONFIG_PATH if values["model_id"] == DANUBE_MODEL_ID
                       else WINNER_CONFIG_PATH)
        assert_winner_selection(values, winner_config_path=winner_path)
    vector_path = verified_vector_path(values) if arm == "steered" else None
    compute_dtype = _torch_dtype(values["compute_dtype"])
    cache_dtype = _torch_dtype(values["activation_cache_dtype"])
    rows = read_prompt_rows(prompts_path, allow_vector=full_corpus)
    if full_corpus:
        manifest_path = values.get("manifest_path")
        if not isinstance(manifest_path, str):
            raise ValueError("full-corpus generation requires manifest_path in the config")
        assert_full_corpus_rows(rows, manifest_path=manifest_path)

    output_dir = Path(output_dir)
    artifact_dir = output_dir / str(values["artifact_key"]["model"]) / str(
        values["artifact_key"]["method"]
    )
    activation_dir = artifact_dir / "activations"
    activation_dir.mkdir(parents=True, exist_ok=True)
    result_path = artifact_dir / "responses.jsonl"
    completed = read_completed_prompt_ids(
        result_path,
        activation_dir=activation_dir,
        expected_prompt_ids={str(row["prompt_id"]) for row in rows},
        expected_fields={
            "arm": arm,
            "layer": layer,
            "alpha": values.get("alpha"),
            "compute_dtype": values["compute_dtype"],
            "response_length": response_length,
            "generated_positions": generated_positions,
            "manifest_version": values.get("manifest_version"),
            "model_revision": values.get("model_revision"),
            "artifact_key": values["artifact_key"],
        },
    )
    pending_rows = [row for row in rows if str(row["prompt_id"]) not in completed]
    if completed:
        print(f"{arm}: resuming after {len(completed):,}/{len(rows):,} prompts", flush=True)
    if not pending_rows:
        print(f"{arm}: all {len(rows):,} prompts are already complete", flush=True)
        return

    device = _target_device(values["accelerator"], compute_dtype)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers before running Track A generation") from exc

    revision = values.get("model_revision")
    model_source = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(values["model_id"], **model_source)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        values["model_id"], dtype=compute_dtype, **model_source
    ).to(device).eval()

    vector = None
    scale = None
    if arm == "steered":
        vector = torch.load(vector_path, map_location=next(model.parameters()).device)
        assert_unit_norm(vector)
        scale = float(values["alpha"]) * float(values["reference_residual_norm"])

    with result_path.open("a", encoding="utf-8") as results:
        for start in range(0, len(pending_rows), batch_size):
            batch = pending_rows[start : start + batch_size]
            inputs = _format_batch(tokenizer, [str(row["prompt"]) for row in batch])
            inputs = {name: value.to(device) for name, value in inputs.items()}
            prompt_width = inputs["input_ids"].shape[1]

            assert_this_batch = assert_first_batch and start == 0 and arm == "steered"
            capture_from_layer = 0 if assert_this_batch else None
            output, capture = _generate_with_capture(
                model, inputs=inputs, layer=layer, positions=generated_positions,
                response_length=response_length, eos_token_id=tokenizer.eos_token_id,
                steering=vector, scale=scale, capture_from_layer=capture_from_layer,
                capture_prompt_position=assert_this_batch,
            )

            if not capture.complete:
                raise RuntimeError(
                    f"only captured {capture.captured_positions}/{generated_positions} generated positions; "
                    "do not save an incomplete run"
                )
            generated = output[:, prompt_width:]
            if assert_this_batch:
                _assert_first_steered_pilot_batch(
                    model, inputs=inputs, layer=layer, positions=generated_positions,
                    response_length=response_length, eos_token_id=tokenizer.eos_token_id,
                    vector=vector, scale=scale, steered_capture=capture,
                )
            saved_states = {
                index: state for index, state in capture.states.items() if index >= layer
            }
            for index, row in enumerate(batch):
                num_generated_tokens = _generated_token_count(
                    generated[index], tokenizer.eos_token_id,
                )
                activation_path = activation_dir / f"{row['prompt_id']}.pt"
                torch.save(
                    {
                        "layers": list(saved_states),
                        "generated_states": serialise_generated_states(
                            saved_states, batch_index=index, dtype=cache_dtype,
                        ),
                        "artifact_key": values["artifact_key"],
                        "valid_generated_positions": min(
                            num_generated_tokens, generated_positions,
                        ),
                        "short_response_rule": values.get(
                            "short_response_rule", SHORT_RESPONSE_RULE,
                        ),
                    },
                    activation_path,
                )
                result = {
                    "prompt_id": row["prompt_id"],
                    "arm": arm,
                    "response": tokenizer.decode(generated[index], skip_special_tokens=True).strip(),
                    "num_generated_tokens": num_generated_tokens,
                    "valid_generated_positions": min(
                        num_generated_tokens, generated_positions,
                    ),
                    "activation_path": str(activation_path),
                    "layer": layer,
                    "alpha": values.get("alpha"),
                    "compute_dtype": values["compute_dtype"],
                    "response_length": response_length,
                    "generated_positions": generated_positions,
                    "manifest_version": values.get("manifest_version"),
                    "model_revision": revision,
                    "artifact_key": values["artifact_key"],
                }
                results.write(json.dumps(result) + "\n")
                results.flush()
                os.fsync(results.fileno())
            print(
                f"{arm}: completed {len(completed) + min(start + len(batch), len(pending_rows)):,}"
                f"/{len(rows):,} prompts",
                flush=True,
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("steered", "unsteered"), required=True)
    parser.add_argument("--model-id", help="model cell to use when the config has more than one")
    parser.add_argument(
        "--batch-size", type=int, default=8,
        help="generation batch size (8 is safe for float32 Gemma on a 16 GB T4)",
    )
    parser.add_argument(
        "--assert-first-batch", action="store_true",
        help="run A3's live-model checks on the first steered batch",
    )
    parser.add_argument(
        "--full-corpus", action="store_true",
        help="require and generate the complete 6,850-row canonical manifest",
    )
    parser.add_argument(
        "--candidate-screen", action="store_true",
        help=(
            "run a fixed pre-selection candidate screen; skips the Gemma "
            "winner-setting assertion but keeps all generation checks"
        ),
    )
    args = parser.parse_args(argv)
    run(
        config_path=args.config,
        prompts_path=args.prompts,
        output_dir=args.output_dir,
        arm=args.arm,
        batch_size=args.batch_size,
        model_id=args.model_id,
        assert_first_batch=args.assert_first_batch,
        full_corpus=args.full_corpus,
        require_winner_selection=not args.candidate_screen,
    )


if __name__ == "__main__":
    main()
