"""Generate one Track A arm from a shared prompt JSONL file.

The input has one object per line with ``prompt_id`` and ``prompt``. Include
``split`` when it is available: rows marked ``vector`` are rejected so source
prompts cannot leak into the pilot or corpus run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Sequence

import torch

from sgas.manifest import text_hash
from sgas.schemas import PromptRecord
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


def read_prompt_rows(path: str | Path) -> list[dict[str, object]]:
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
            if manifest_row.split == "vector":
                raise ValueError(f"{path}:{lineno}: vector prompt {prompt_id} cannot be generated")
            if prompt_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate prompt_id {prompt_id}")
            seen.add(prompt_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prompts found")
    return rows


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
    assert_first_batch: bool = False,
) -> None:
    """Run a deterministic steered or unsteered arm with matched output shape."""
    if arm not in {"steered", "unsteered"}:
        raise ValueError("arm must be 'steered' or 'unsteered'")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    config = load_config(config_path)
    values = config.cell_values(arm, model_id=model_id)
    layer, response_length, generated_positions = _require_generation_values(values, arm)
    if arm == "steered":
        assert_winner_selection(values)
    compute_dtype = _torch_dtype(values["compute_dtype"])
    cache_dtype = _torch_dtype(values["activation_cache_dtype"])
    device = _target_device(values["accelerator"], compute_dtype)
    rows = read_prompt_rows(prompts_path)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers before running Track A generation") from exc

    tokenizer = AutoTokenizer.from_pretrained(values["model_id"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        values["model_id"], dtype=compute_dtype
    ).to(device).eval()

    vector = None
    scale = None
    if arm == "steered":
        vector = torch.load(values["vector_path"], map_location=next(model.parameters()).device)
        assert_unit_norm(vector)
        scale = float(values["alpha"]) * float(values["reference_residual_norm"])

    output_dir = Path(output_dir)
    artifact_dir = output_dir / str(values["artifact_key"]["model"]) / str(
        values["artifact_key"]["method"]
    )
    activation_dir = artifact_dir / "activations"
    activation_dir.mkdir(parents=True, exist_ok=True)
    result_path = artifact_dir / "responses.jsonl"

    with result_path.open("w", encoding="utf-8") as results:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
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
                    "artifact_key": values["artifact_key"],
                }
                results.write(json.dumps(result) + "\n")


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
        help="run A3's live-model checks on the first steered pilot batch",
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
    )


if __name__ == "__main__":
    main()
