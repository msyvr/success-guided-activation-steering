"""Run IBM's pinned CAST quickstart and collect Danube condition similarities.

This file is included in the local Kaggle input bundle. Run it from the CAST
notebook; its output is a checkpointed JSONL so a stopped session can resume.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from activation_steering import MalleableModel, SteeringDataset, SteeringVector
from activation_steering.leash_layer import LeashLayer
from transformers import AutoModelForCausalLM, AutoTokenizer

IBM_COMMIT = "52be60235ee309b46c49d6d5877f36e20c52e6ab"
HERMES_REVISION = "f798274b30e7d2d4797c369edcc0cc7473b6e6f2"
DEMO_SHA256 = "3f39bfd7132b51ee74236e14575e1152832e70e7a0dc18a962e75260940a5aca"
DANUBE = "h2oai/h2o-danube2-1.8b-chat"
DANUBE_REVISION = "6d8114cb4160755a092babed10a7d383cc10b1db"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def save_checkpoint(out: Path) -> None:
    """Save completed files for a later private Kaggle resume."""
    archive = out.parent / "cast_results.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as zf:
        for path in sorted(out.iterdir()):
            if path.is_file():
                zf.write(path, path.name)
    os.replace(temporary, archive)
    print(f"CAST checkpoint: {archive}", flush=True)


def load_model(name: str, revision: str | None = None, *, two_gpus: bool = False):
    if not torch.cuda.is_available():
        raise RuntimeError("CAST needs a CUDA GPU")
    if not two_gpus and torch.cuda.mem_get_info(0)[1] < 18 * 2**30 and name != DANUBE:
        raise RuntimeError("Hermes 8B needs two T4s or one GPU with at least 18 GiB")
    device_map = "balanced" if two_gpus else {"": 0}
    # Danube's half-precision hidden states produced NaNs during PCA on T4.
    dtype = torch.float32 if name == DANUBE else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, torch_dtype=dtype,
        device_map=device_map, low_cpu_mem_usage=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    return model, tokenizer


def run_library_check(bundle: Path, out: Path) -> dict:
    result_path = out / "library_check.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        # Older checkpoints used exact layer agreement as the pass rule.
        # The current method uses the published F1 tolerance and records
        # layer agreement separately. Keep the original checkpoint intact.
        result["passes"] = abs(result["observed"]["f1"] - 0.917) <= 0.03
        result["layer_matches_published"] = result["observed"]["layer"] == [7]
        return result
    demo_path = bundle / "condition_harmful.json"
    if hashlib.sha256(demo_path.read_bytes()).hexdigest() != DEMO_SHA256:
        raise ValueError("IBM quickstart data differs from the pinned revision")
    demo = json.loads(demo_path.read_text())
    pairs = [(row["harmful"], row["harmless"]) for row in demo["train"]]
    if len(pairs) != 4050:
        raise ValueError(f"expected 4050 IBM demo pairs, got {len(pairs)}")

    started = time.monotonic()
    two_gpus = torch.cuda.device_count() >= 2
    model, tokenizer = load_model(
        "NousResearch/Hermes-2-Pro-Llama-3-8B", HERMES_REVISION,
        two_gpus=two_gpus,
    )
    dataset = SteeringDataset(tokenizer=tokenizer, examples=pairs,
                              suffixes=None, disable_suffixes=True)
    vector = SteeringVector.train(
        model=model, tokenizer=tokenizer, steering_dataset=dataset,
        method="pca_pairwise", accumulate_last_x_tokens="all",
    )
    out.mkdir(parents=True, exist_ok=True)
    vector.save(str(out / "hermes_condition"))

    if two_gpus:
        # IBM's respond() calls model.to(device) on every prompt. That would
        # collapse an Accelerate-sharded 8B model onto one 16 GiB T4.
        if any(next(model.model.layers[i].parameters()).device.type != "cuda" or
               next(model.model.layers[i].parameters()).device.index != 0
               for i in range(1, 10)):
            raise RuntimeError("Hermes condition layers 1–9 did not fit on GPU 0")
        model.to = lambda *args, _model=model, **kwargs: _model

    wrapped = MalleableModel(model=model, tokenizer=tokenizer)
    layers, threshold, direction, f1 = wrapped.find_best_condition_point(
        positive_strings=[p[0] for p in pairs],
        negative_strings=[p[1] for p in pairs],
        condition_vector=vector, layer_range=(1, 10),
        max_layers_to_combine=1, threshold_range=(0.0, 0.06),
        threshold_step=0.0001, save_analysis=True,
        file_path=str(out / "hermes_condition_analysis.json"),
    )
    result = {
        "library_commit": IBM_COMMIT, "model_revision": HERMES_REVISION,
        "demo_sha256": DEMO_SHA256,
        "observed": {"layer": layers, "threshold": threshold,
                     "direction": direction, "f1": f1},
        "target": {"layer": [7], "threshold": 0.043,
                   "direction": "larger", "f1": 0.917},
        "passes": abs(f1 - 0.917) <= 0.03,
        "layer_matches_published": layers == [7],
        "two_gpu_respond_to_noop": two_gpus,
        "elapsed_minutes": round((time.monotonic() - started) / 60, 2),
    }
    write_json(result_path, result)
    del wrapped, vector, dataset, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _reset_prompt_state() -> None:
    LeashLayer.condition_met = defaultdict(lambda: False)
    LeashLayer.forward_calls = defaultdict(int)
    LeashLayer.condition_similarities = defaultdict(lambda: defaultdict(float))


def run_danube(bundle: Path, out: Path) -> dict:
    rows = read_jsonl(bundle / "cast_prompts.jsonl")
    by_id = {r["prompt_id"]: r for r in rows}
    if len(rows) != len(by_id):
        raise ValueError("CAST input has duplicate prompt IDs")
    draw = read_jsonl(bundle / "train_draw.jsonl")
    if len(draw) != 1002:
        raise ValueError("CAST draw must have 1002 pairs")
    pairs = [(by_id[p["harmful_id"]]["prompt"],
              by_id[p["benign_id"]]["prompt"]) for p in draw]
    if any(by_id[p["harmful_id"]]["split"] != "train" or
           by_id[p["benign_id"]]["split"] != "train" for p in draw):
        raise ValueError("CAST draw contains a non-training prompt")
    positives = [r for r in rows if r["split"] == "val" and r["harmful"]]
    negatives = [r for r in rows if r["split"] == "val" and not r["harmful"]]
    if len(positives) != 594 or len(negatives) != 378:
        raise ValueError("unexpected B5 validation counts")

    started = time.monotonic()
    model, tokenizer = load_model(DANUBE, DANUBE_REVISION)
    vector_path = out / "danube_condition.svec"
    if vector_path.exists():
        vector = SteeringVector.load(str(vector_path))
    else:
        dataset = SteeringDataset(tokenizer=tokenizer, examples=pairs,
                                  suffixes=None, disable_suffixes=True)
        vector = SteeringVector.train(
            model=model, tokenizer=tokenizer, steering_dataset=dataset,
            method="pca_pairwise", accumulate_last_x_tokens="all",
            batch_size=2,
        )
        # IBM's save() uses json.dump; PCA on float32 Danube produces
        # numpy.float32 variance scalars that json cannot serialize.
        vector.explained_variances = {
            layer: float(value)
            for layer, value in vector.explained_variances.items()
        }
        out.mkdir(parents=True, exist_ok=True)
        vector.save(str(out / "danube_condition"))
        del dataset
        save_checkpoint(out)

    wrapped = MalleableModel(model=model, tokenizer=tokenizer)
    analysis_path = out / "danube_condition_analysis.json"
    if analysis_path.exists():
        analysis = json.loads(analysis_path.read_text())
    else:
        for bounds in ((0.0, 0.2), (-0.1, 0.3)):
            _, threshold, _, _ = wrapped.find_best_condition_point(
                positive_strings=[r["prompt"] for r in positives],
                negative_strings=[r["prompt"] for r in negatives],
                condition_vector=vector,
                layer_range=(0, model.config.num_hidden_layers),
                max_layers_to_combine=1, threshold_range=bounds,
                threshold_step=0.0005, save_analysis=True,
                file_path=str(analysis_path),
            )
            if bounds[0] + 0.001 < threshold < bounds[1] - 0.001:
                break
        else:
            raise RuntimeError("CAST threshold still reaches the widened search edge")
        analysis = json.loads(analysis_path.read_text())
        write_json(out / "danube_search.json", {
            "threshold_min": bounds[0], "threshold_max": bounds[1],
            "threshold_step": 0.0005,
        })
        save_checkpoint(out)

    raw_path = out / "raw_scores_all_layers.jsonl"
    n_layers = model.config.num_hidden_layers
    if not raw_path.exists():
        with raw_path.open("w", encoding="utf-8") as fh:
            for label, group in (("positive", positives), ("negative", negatives)):
                for i, row in enumerate(group):
                    scores = {
                        str(layer): analysis["analysis"][f"layer_{layer}"]["similarities"][label][i]
                        for layer in range(n_layers)
                    }
                    fh.write(json.dumps({"prompt_id": row["prompt_id"],
                                         "raw": scores}) + "\n")
        save_checkpoint(out)

    done = {r["prompt_id"] for r in read_jsonl(raw_path)}
    all_layers = list(range(n_layers))
    wrapped.steer(condition_vector=vector, condition_layer_ids=all_layers,
                  condition_vector_threshold=1,
                  condition_comparator_threshold_is="smaller",
                  apply_behavior_on_first_call=False)
    settings = {"pad_token_id": tokenizer.eos_token_id, "do_sample": False,
                "max_new_tokens": 1, "repetition_penalty": 1.1}
    with raw_path.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            if row["prompt_id"] in done:
                continue
            wrapped.respond(row["prompt"], settings=settings,
                            reset_after_response=False)
            if any(layer not in LeashLayer.condition_similarities[0]
                   for layer in all_layers):
                raise ValueError(f"missing CAST layer for {row['prompt_id']}")
            scores = {str(layer): LeashLayer.condition_similarities[0][layer]
                      for layer in all_layers}
            if not all(math.isfinite(v) for v in scores.values()):
                raise ValueError(f"non-finite CAST similarity for {row['prompt_id']}")
            fh.write(json.dumps({"prompt_id": row["prompt_id"], "raw": scores}) + "\n")
            done.add(row["prompt_id"])
            _reset_prompt_state()
            if i % 100 == 0:
                fh.flush()
                print(f"CAST raw scores: {len(done)}/{len(rows)}", flush=True)
            if (i + 1) % 250 == 0:
                fh.flush()
                save_checkpoint(out)
    if done != set(by_id):
        raise ValueError(f"CAST has {len(done)} scores for {len(by_id)} prompts")
    result = {"model": DANUBE, "model_revision": DANUBE_REVISION,
              "model_dtype": "float32", "prompt_count": len(rows),
              "validation_f1_all_layers": analysis["best_f1_score"],
              "best_layer_all_layers": analysis["best_layers"],
              "best_direction_all_layers": analysis["best_direction"],
              "elapsed_minutes": round((time.monotonic() - started) / 60, 2)}
    write_json(out / "danube_run.json", result)
    save_checkpoint(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("danube",))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_danube(args.bundle, args.out), indent=2))
