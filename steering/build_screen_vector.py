"""Build and calibrate steering vectors for a screen candidate.

The original layer-9 screen command is retained. The sweep option builds
layers 4 through 20 in one pass and records each layer's activation scale.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from steering.track_a import assert_unit_norm


SCREEN_LAYER = 9
SWEEP_LAYERS = tuple(range(4, 21, 2))
CALIBRATION_N = 50
CALIBRATION_SEED = 42
EXPECTED_LAYERS = 24


def _dtype(name: str) -> torch.dtype:
    value = getattr(torch, name, None)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"unsupported torch dtype {name!r}")
    return value


def _layers(model) -> Sequence[torch.nn.Module]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise TypeError("screen runner requires a Hugging Face model.model.layers stack")
    if len(layers) != EXPECTED_LAYERS:
        raise ValueError(f"screen expects {EXPECTED_LAYERS} layers, found {len(layers)}")
    return layers


def _format(tokenizer, prompt: str) -> dict[str, torch.Tensor]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, return_tensors="pt")


def _read_vector_prompts(path: str | Path) -> dict[str, list[str]]:
    groups = {"harmful": [], "harmless": []}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            group, prompt = row.get("set"), row.get("prompt")
            if group not in groups or not isinstance(prompt, str):
                raise ValueError(f"{path}:{lineno}: expected a harmful/harmless prompt row")
            groups[group].append(prompt)
    if {name: len(prompts) for name, prompts in groups.items()} != {"harmful": 100, "harmless": 100}:
        raise ValueError("vector input must contain exactly 100 harmful and 100 harmless prompts")
    return groups


def _read_calibration_prompts(path: str | Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = data.get("prompts")
    if not isinstance(prompts, list) or len(prompts) < CALIBRATION_N:
        raise ValueError(f"{path}: need at least {CALIBRATION_N} calibration candidates")
    texts = [row.get("prompt") for row in prompts if isinstance(row, dict)]
    if len(texts) != len(prompts) or len(set(texts)) != len(texts):
        raise ValueError(f"{path}: calibration prompts must be unique strings")
    rng = np.random.default_rng(CALIBRATION_SEED)
    return [texts[index] for index in rng.choice(len(texts), size=CALIBRATION_N, replace=False)]


def build_screen_vector(
    *, model_id: str, vector_prompts_path: str | Path,
    calibration_prompts_path: str | Path, vector_out: str | Path,
    metadata_out: str | Path, calibration_out: str | Path,
    dtype_name: str = "float16", token: str | None = None,
    model_revision: str | None = None,
) -> float:
    """Write the unit layer-9 vector and return its reference residual norm."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers before building a screen vector") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required to build a screen vector")
    dtype = _dtype(dtype_name)
    device = torch.device("cuda")
    model_source = {"revision": model_revision} if model_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, **model_source)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, token=token, dtype=dtype, **model_source
    ).to(device).eval()
    _layers(model)

    groups = _read_vector_prompts(vector_prompts_path)
    collected: dict[str, list[torch.Tensor]] = {"harmful": [], "harmless": []}
    with torch.inference_mode():
        for group, prompts in groups.items():
            for prompt in prompts:
                inputs = {name: value.to(device) for name, value in _format(tokenizer, prompt).items()}
                states = model(**inputs, output_hidden_states=True).hidden_states
                collected[group].append(states[SCREEN_LAYER + 1][0, -1].float().cpu())

    raw = torch.stack(collected["harmful"]).mean(0) - torch.stack(collected["harmless"]).mean(0)
    if raw.norm().item() <= 1e-8:
        raise RuntimeError("screen vector is zero")
    vector = raw / raw.norm()
    assert_unit_norm(vector)

    norms: list[float] = []
    with torch.inference_mode():
        for prompt in _read_calibration_prompts(calibration_prompts_path):
            inputs = {name: value.to(device) for name, value in _format(tokenizer, prompt).items()}
            states = model(**inputs, output_hidden_states=True).hidden_states
            norms.append(float(states[SCREEN_LAYER + 1].float().norm(dim=-1).mean().item()))
    reference_norm = float(np.mean(norms))

    vector_out, metadata_out, calibration_out = map(Path, (vector_out, metadata_out, calibration_out))
    for path in (vector_out, metadata_out, calibration_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vector.cpu(), vector_out)
    metadata_out.write_text(json.dumps({
        "model_id": model_id,
        "model_revision": model_revision,
        "layer": SCREEN_LAYER,
        "read_position": "final token of prompt",
        "sign_expression": "mean(harmful) - mean(harmless)",
        "vector_prompt_file": str(vector_prompts_path),
        "n_harmful": 100,
        "n_harmless": 100,
        "raw_vector_norm": float(raw.norm().item()),
        "unit_vector_norm": float(vector.norm().item()),
        "dtype": str(vector.dtype),
    }, indent=2) + "\n", encoding="utf-8")
    with calibration_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=(
            "model_id", "layer", "calibration_n", "seed", "reference_residual_norm",
        ))
        writer.writeheader()
        writer.writerow({
            "model_id": model_id, "layer": SCREEN_LAYER, "calibration_n": CALIBRATION_N,
            "seed": CALIBRATION_SEED, "reference_residual_norm": reference_norm,
        })
    print(f"model: {model_id}")
    print(f"layer: {SCREEN_LAYER}")
    print(f"reference residual norm: {reference_norm:.6f}")
    print(f"vector: {vector_out}")
    return reference_norm


def build_sweep_vectors(
    *, model_id: str, vector_prompts_path: str | Path,
    calibration_prompts_path: str | Path, output_dir: str | Path,
    dtype_name: str = "float16", token: str | None = None,
    model_revision: str | None = None,
) -> dict[int, float]:
    """Build the nine even-layer vectors and their own reference norms in one pass."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("install transformers before building sweep vectors") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required to build sweep vectors")
    device = torch.device("cuda")
    model_source = {"revision": model_revision} if model_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, **model_source)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, token=token, dtype=_dtype(dtype_name), **model_source
    ).to(device).eval()
    _layers(model)

    groups = _read_vector_prompts(vector_prompts_path)
    sums = {group: {layer: None for layer in SWEEP_LAYERS} for group in groups}
    with torch.inference_mode():
        for group, prompts in groups.items():
            for prompt in prompts:
                inputs = {name: value.to(device) for name, value in _format(tokenizer, prompt).items()}
                states = model(**inputs, output_hidden_states=True).hidden_states
                for layer in SWEEP_LAYERS:
                    state = states[layer + 1][0, -1].float().cpu()
                    prior = sums[group][layer]
                    sums[group][layer] = state if prior is None else prior + state

    norms = {layer: [] for layer in SWEEP_LAYERS}
    with torch.inference_mode():
        for prompt in _read_calibration_prompts(calibration_prompts_path):
            inputs = {name: value.to(device) for name, value in _format(tokenizer, prompt).items()}
            states = model(**inputs, output_hidden_states=True).hidden_states
            for layer in SWEEP_LAYERS:
                norms[layer].append(float(states[layer + 1].float().norm(dim=-1).mean().item()))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_norms = {}
    for layer in SWEEP_LAYERS:
        raw = sums["harmful"][layer] / 100 - sums["harmless"][layer] / 100
        if raw.norm().item() <= 1e-8:
            raise RuntimeError(f"layer {layer} vector is zero")
        vector = raw / raw.norm()
        assert_unit_norm(vector)
        reference_norms[layer] = float(np.mean(norms[layer]))
        torch.save(vector, output_dir / f"final_steering_vector_layer{layer}.pt")
        (output_dir / f"vector_metadata_layer{layer}.json").write_text(json.dumps({
            "model_id": model_id,
            "model_revision": model_revision,
            "layer": layer,
            "read_position": "final token of prompt",
            "sign_expression": "mean(harmful) - mean(harmless)",
            "vector_prompt_file": str(vector_prompts_path),
            "n_harmful": 100,
            "n_harmless": 100,
            "raw_vector_norm": float(raw.norm().item()),
            "unit_vector_norm": float(vector.norm().item()),
            "dtype": str(vector.dtype),
        }, indent=2) + "\n", encoding="utf-8")

    with (output_dir / "residual_norm_calibration.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=(
            "model_id", "layer", "calibration_n", "seed", "reference_residual_norm",
        ))
        writer.writeheader()
        for layer in SWEEP_LAYERS:
            writer.writerow({
                "model_id": model_id, "layer": layer,
                "calibration_n": CALIBRATION_N, "seed": CALIBRATION_SEED,
                "reference_residual_norm": reference_norms[layer],
            })
    for layer, norm in reference_norms.items():
        print(f"layer {layer}: reference residual norm {norm:.6f}")
    print(f"vectors and calibration: {output_dir}")
    return reference_norms


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--vector-prompts", type=Path, default=Path("trackA_200_vector_prompts.jsonl"))
    parser.add_argument("--calibration-prompts", type=Path, default=Path("notebooks/trackA_300_sweep_prompts.json"))
    parser.add_argument("--vector-out", type=Path)
    parser.add_argument("--metadata-out", type=Path)
    parser.add_argument("--calibration-out", type=Path)
    parser.add_argument("--sweep-output-dir", type=Path)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--model-revision", help="Exact Hugging Face model revision")
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args(argv)
    if args.sweep_output_dir is not None:
        build_sweep_vectors(
            model_id=args.model_id, vector_prompts_path=args.vector_prompts,
            calibration_prompts_path=args.calibration_prompts,
            output_dir=args.sweep_output_dir, dtype_name=args.dtype,
            token=os.environ.get(args.token_env) or None,
            model_revision=args.model_revision,
        )
        return
    if not all((args.vector_out, args.metadata_out, args.calibration_out)):
        parser.error("--vector-out, --metadata-out, and --calibration-out are required without --sweep-output-dir")
    build_screen_vector(
        model_id=args.model_id, vector_prompts_path=args.vector_prompts,
        calibration_prompts_path=args.calibration_prompts, vector_out=args.vector_out,
        metadata_out=args.metadata_out, calibration_out=args.calibration_out,
        dtype_name=args.dtype, token=os.environ.get(args.token_env) or None,
        model_revision=args.model_revision,
    )


if __name__ == "__main__":
    main()
