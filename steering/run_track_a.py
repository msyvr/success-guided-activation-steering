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
    assert_unit_norm,
    load_config,
    serialise_generated_states,
)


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


def run(
    *, config_path: str | Path, prompts_path: str | Path, output_dir: str | Path,
    arm: str, batch_size: int, model_id: str | None = None,
) -> None:
    """Run a deterministic steered or unsteered arm with matched output shape."""
    if arm not in {"steered", "unsteered"}:
        raise ValueError("arm must be 'steered' or 'unsteered'")

    config = load_config(config_path)
    values = config.cell_values(arm, model_id=model_id)
    layer, response_length, generated_positions = _require_generation_values(values, arm)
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
        values["model_id"], torch_dtype=compute_dtype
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

            with GeneratedActivationCapture(
                model, layer=layer, positions=generated_positions,
            ) as capture:
                steering_hook = None
                if arm == "steered":
                    steering_hook = model.model.layers[layer].register_forward_hook(
                        partial(patch_hf_resid, steering=vector, scale=scale)
                    )
                try:
                    with torch.inference_mode():
                        output = model.generate(
                            **inputs,
                            max_new_tokens=response_length,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                finally:
                    if steering_hook is not None:
                        steering_hook.remove()

            if not capture.complete:
                raise RuntimeError(
                    f"only captured {capture.captured_positions}/{generated_positions} generated positions; "
                    "do not save an incomplete run"
                )
            generated = output[:, prompt_width:]
            for index, row in enumerate(batch):
                activation_path = activation_dir / f"{row['prompt_id']}.pt"
                torch.save(
                    {
                        "layers": list(capture.states),
                        "generated_states": serialise_generated_states(
                            capture.states, batch_index=index, dtype=cache_dtype,
                        ),
                        "artifact_key": values["artifact_key"],
                    },
                    activation_path,
                )
                result = {
                    "prompt_id": row["prompt_id"],
                    "arm": arm,
                    "response": tokenizer.decode(generated[index], skip_special_tokens=True).strip(),
                    "num_generated_tokens": int((generated[index] != tokenizer.eos_token_id).sum()),
                    "activation_path": str(activation_path),
                    "layer": layer,
                    "alpha": values.get("alpha"),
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
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    run(
        config_path=args.config,
        prompts_path=args.prompts,
        output_dir=args.output_dir,
        arm=args.arm,
        batch_size=args.batch_size,
        model_id=args.model_id,
    )


if __name__ == "__main__":
    main()
