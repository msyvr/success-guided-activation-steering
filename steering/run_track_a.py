"""Generate one Track A arm from a shared prompt JSONL file.

The input has one object per line with ``prompt_id`` and ``prompt``. Include
``split`` when it is available: rows marked ``vector`` are rejected so source
prompts cannot leak into the pilot or corpus run.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from typing import Sequence

import torch

from steering.patch import patch_hf_resid
from steering.track_a import (
    GeneratedActivationCapture,
    assert_unit_norm,
    load_config,
    serialise_generated_states,
)


def read_prompt_rows(path: str | Path) -> list[dict[str, object]]:
    """Read prompt text with stable IDs and reject unsafe generation inputs."""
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
            if row.get("split") == "vector":
                raise ValueError(f"{path}:{lineno}: vector prompt {prompt_id} cannot be generated")
            if prompt_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate prompt_id {prompt_id}")
            seen.add(prompt_id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prompts found")
    return rows


def _require_generation_values(values: dict[str, object], arm: str) -> tuple[int, int]:
    required = ["layer", "response_length"]
    if arm == "steered":
        required += ["alpha", "vector_path", "reference_residual_norm"]
    missing = [name for name in required if values.get(name) is None]
    if missing:
        raise ValueError(f"cannot run {arm}; missing {', '.join(missing)}")
    return int(values["layer"]), int(values["response_length"])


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
    arm: str, batch_size: int,
) -> None:
    """Run a deterministic steered or unsteered arm with matched output shape."""
    if arm not in {"steered", "unsteered"}:
        raise ValueError("arm must be 'steered' or 'unsteered'")

    config = load_config(config_path)
    values = config.values
    layer, response_length = _require_generation_values(values, arm)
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
        values["model_id"], torch_dtype=getattr(torch, str(values["dtype"])), device_map="auto"
    )
    model.eval()

    vector = None
    scale = None
    if arm == "steered":
        vector = torch.load(values["vector_path"], map_location=next(model.parameters()).device)
        assert_unit_norm(vector)
        scale = float(values["alpha"]) * float(values["reference_residual_norm"])

    output_dir = Path(output_dir)
    activation_dir = output_dir / "activations" / arm
    activation_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"{arm}.jsonl"

    with result_path.open("w", encoding="utf-8") as results:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            inputs = _format_batch(tokenizer, [str(row["prompt"]) for row in batch])
            inputs = {name: value.to(next(model.parameters()).device) for name, value in inputs.items()}
            prompt_width = inputs["input_ids"].shape[1]

            with GeneratedActivationCapture(model, layer=layer) as capture:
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
                    f"only captured {capture.captured_positions}/6 generated positions; "
                    "do not save an incomplete run"
                )
            generated = output[:, prompt_width:]
            for index, row in enumerate(batch):
                activation_path = activation_dir / f"{row['prompt_id']}.pt"
                torch.save(
                    {
                        "layers": list(capture.states),
                        "generated_states": serialise_generated_states(
                            capture.states, batch_index=index
                        ),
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
                }
                results.write(json.dumps(result) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("steered", "unsteered"), required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    run(
        config_path=args.config,
        prompts_path=args.prompts,
        output_dir=args.output_dir,
        arm=args.arm,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
