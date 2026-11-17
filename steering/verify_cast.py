"""Check a saved CAST checkpoint before reusing its GPU results."""

from __future__ import annotations

import json
import math
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify_results(bundle: Path, out: Path) -> dict:
    required = (
        "library_check.json", "hermes_condition.svec",
        "hermes_condition_analysis.json", "danube_condition.svec",
        "danube_condition_analysis.json", "danube_search.json",
        "raw_scores_all_layers.jsonl", "danube_run.json",
    )
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise ValueError(f"CAST checkpoint is missing {missing}")

    prompts = read_jsonl(bundle / "cast_prompts.jsonl")
    expected = {row["prompt_id"] for row in prompts}
    if len(expected) != len(prompts):
        raise ValueError("CAST input has duplicate prompt IDs")
    scores = read_jsonl(out / "raw_scores_all_layers.jsonl")
    score_ids = [row["prompt_id"] for row in scores]
    if len(score_ids) != len(set(score_ids)) or set(score_ids) != expected:
        raise ValueError("CAST checkpoint scores do not match the input prompts")

    vector = json.loads((out / "danube_condition.svec").read_text())
    layers = set(vector["directions"])
    if vector["model_type"] != "mistral" or layers != {str(i) for i in range(24)}:
        raise ValueError("CAST condition vector has unexpected model or layers")
    dimensions = {len(values) for values in vector["directions"].values()}
    if dimensions != {2560} or any(
        not math.isfinite(value)
        for values in vector["directions"].values() for value in values
    ):
        raise ValueError("CAST condition vector has invalid directions")
    if set(vector["explained_variances"]) != layers or any(
        not math.isfinite(value) for value in vector["explained_variances"].values()
    ):
        raise ValueError("CAST condition vector has invalid variances")
    if any(set(row["raw"]) != layers or any(
        not math.isfinite(value) for value in row["raw"].values()
    ) for row in scores):
        raise ValueError("CAST checkpoint has missing or non-finite scores")

    analysis = json.loads((out / "danube_condition_analysis.json").read_text())
    by_id = {row["prompt_id"]: row["raw"] for row in scores}
    for label, group in (
        ("positive", [row for row in prompts if row["split"] == "val" and row["harmful"]]),
        ("negative", [row for row in prompts if row["split"] == "val" and not row["harmful"]]),
    ):
        for layer in range(24):
            saved = analysis["analysis"][f"layer_{layer}"]["similarities"][label]
            if len(saved) != len(group) or any(
                by_id[row["prompt_id"]][str(layer)] != saved[i]
                for i, row in enumerate(group)
            ):
                raise ValueError("CAST validation scores differ from the saved search")

    run = json.loads((out / "danube_run.json").read_text())
    if run["prompt_count"] != len(prompts) or run["best_layer_all_layers"] != analysis["best_layers"]:
        raise ValueError("CAST run summary differs from checkpoint")
    return {
        "prompt_count": len(prompts),
        "condition_layers": len(layers),
        "best_layer_initial_search": analysis["best_layers"],
        "validation_f1_initial_search": analysis["best_f1_score"],
        "library_check_passes": json.loads((out / "library_check.json").read_text())["passes"],
    }
