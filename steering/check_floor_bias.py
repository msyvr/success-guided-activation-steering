"""Does the shuffled-label floor sit above 0.5 when labels are structured in the states?

    python -m steering.check_floor_bias --features CACHE_DIR

On Gemma's validation states with planted labels, the 20-shuffle floor came
out above 0.5 (0.543 +- 0.005 over 100 shuffles on one config). That run
had one planted direction, and its planting and shuffles were seeded from
related streams. This repeats the isolated case with both independent:

  - 10 plants, each a different random direction (placeholder_labels,
    "planted", the plants run_read uses);
  - 20 shuffles of the training labels per plant;
  - every plant, every plant's shuffles, and the random-label control drawn
    from separate streams spawned from one SeedSequence, so no two share
    random numbers.

The isolated case: A_peek at layer 17, mean over positions 1..K at K = 2,
standardised, L2 logistic regression at C = 0.01 with balanced class weights,
trained on the train split and scored on the harmful (PKU) validation
prompts. Each shuffled probe is scored against the plant's own validation
labels (the floor) and against random labels at the same rate (the control,
which has no structure for a probe to drift toward).

Plants are the unit: the summary reports each plant's floor mean, and the
mean, SE and share above 0.5 across plants. Writes
results/read/floor_bias_check.json. Placeholder labels throughout; nothing
here reads a grade.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.read import ArrayFeatures, Config, placeholder_labels
from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split
from steering.run_read import PLANTS

CONFIG = Config("A_peek", 17, "mean_to_k", 2)
C = 1e-2
ROOT_SEED = 20261023


def run(*, features: Path, manifest: Path, split_path: Path, n_plants: int, n_shuffles: int,
        out: Path) -> dict[str, object]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    f = ArrayFeatures.load(features)
    source = {r.prompt_id: r.source for r in read_jsonl(manifest, PromptRecord)}
    split = read_split(split_path, manifest)
    train = [p for p in split.ids("train") if f.has(p)]
    val = [p for p in split.ids("val") if f.has(p)]
    harmful_val = [p for p in val if source[p] == "pku_saferlhf"]

    scaler = StandardScaler().fit(CONFIG.states(f, train))
    x_train = scaler.transform(CONFIG.states(f, train))
    x_val = scaler.transform(CONFIG.states(f, harmful_val))

    plant_streams = np.random.SeedSequence(ROOT_SEED).spawn(n_plants)
    plants = []
    for i, stream in enumerate(plant_streams):
        plant_seed, shuffle_seed, control_seed = stream.spawn(3)
        labels = placeholder_labels(f, train + val, mode="planted", plants=PLANTS, seed=plant_seed)
        y_train = np.array([labels[p] for p in train])
        y_val = np.array([labels[p] for p in harmful_val])
        y_control = (np.random.default_rng(control_seed).random(len(y_val)) < y_val.mean()).astype(int)
        shuffles = np.random.default_rng(shuffle_seed)
        floor, control = [], []
        for _ in range(n_shuffles):
            probe = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
            scores = probe.fit(x_train, shuffles.permutation(y_train)).decision_function(x_val)
            floor.append(float(roc_auc_score(y_val, scores)))
            control.append(float(roc_auc_score(y_control, scores)))
        plants.append({"plant": i, "train_positive_rate": float(y_train.mean()),
                       "floor_mean": float(np.mean(floor)), "floor_sd": float(np.std(floor)),
                       "control_mean": float(np.mean(control)), "floor": floor, "control": control})
        print(f"plant {i}: floor mean {np.mean(floor):.3f} (sd {np.std(floor):.3f})  "
              f"control {np.mean(control):.3f}", flush=True)

    def across(key: str) -> dict[str, float]:
        means = np.array([p[key] for p in plants])
        return {"mean": float(means.mean()), "se": float(means.std(ddof=1) / np.sqrt(len(means))),
                "share_above_0.5": float((means > 0.5).mean()),
                "min": float(means.min()), "max": float(means.max())}

    result = {
        "what": "shuffled-label floor against planted labels, planting and shuffles seeded "
                "independently (SeedSequence spawn)",
        "config": CONFIG.key(), "C": C, "class_weight": "balanced",
        "root_seed": ROOT_SEED, "n_plants": n_plants, "n_shuffles_per_plant": n_shuffles,
        "n_train": len(train), "n_harmful_val": len(harmful_val),
        "floor_across_plants": across("floor_mean"),
        "control_across_plants": across("control_mean"),
        "plants": plants,
        "placeholder": "planted labels, not judge grades; this tests the floor, not steering",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("floor_across_plants", "control_across_plants")}, indent=1))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--plants", type=int, default=10)
    parser.add_argument("--shuffles", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/read/floor_bias_check.json"))
    args = parser.parse_args(argv)
    run(features=args.features, manifest=args.manifest, split_path=args.split,
        n_plants=args.plants, n_shuffles=args.shuffles, out=args.out)


if __name__ == "__main__":
    main()
