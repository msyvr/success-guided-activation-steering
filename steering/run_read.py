"""Run the predictor read: on validation to test it, on test once.

    python -m steering.run_read --features CACHE_DIR --labels placeholder-random
    python -m steering.run_read --features CACHE_DIR --labels placeholder-planted

Writes results/read/<eval split>_<labels>.json, holding exactly A1's list
(docs/predictor-read-spec.md) with the selection and counts beside it.

Until the judge's grades exist, labels are PLACEHOLDERS: `placeholder-random`
should read at chance everywhere, and `placeholder-planted` plants signal in
A_prompt at layer 8 (final token) and A_peek at layer 14 (state at K) and
should find both. Neither reads a response or a grade. A real run passes a
JSONL of {"prompt_id", "steerable"}.

The kappa that corrects the gaps comes from week 3 A4's on-run agreement
pairs. They do not exist yet, so `--kappa-pairs placeholder` draws fifty
pairs at 90% agreement; a real run passes a CSV with columns a,b.

The test read is `--eval test --allow-test`. It needs a feature build that
covers test and eval-only prompts, and every opening of the lock is logged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas import read
from sgas.read import (
    EVAL_ONLY_SOURCES, PRIMARY_K, ArrayFeatures, Config, N_RESAMPLES, ReadInputs,
    output_stem, placeholder_labels, run_read,
)
from sgas.schemas import GEMMA, PromptRecord, read_jsonl
from sgas.split import read_split

PLANTS = (Config("A_prompt", 8, "last_token"), Config("A_peek", 14, "state_at_k", PRIMARY_K))


def _clean(x):
    """JSON without NaN: undefined numbers become null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def placeholder_kappa_pairs(n: int = 50, agreement: float = 0.9, rate: float = 0.3,
                            seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.random(n) < rate
    return a, np.where(rng.random(n) < agreement, a, ~a)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", required=True,
                        help="placeholder-random, placeholder-planted, or a JSONL path")
    parser.add_argument("--eval", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--m24", type=Path, default=Path("data/m24"))
    parser.add_argument("--kappa-pairs", default="placeholder")
    parser.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6,
                        help="parallel workers for the CV search (6 ran cleanly on a 16 GB "
                             "laptop; all 16 thrashed); -1 for every core")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    read.N_JOBS = args.jobs
    read.PROGRESS = True
    features = ArrayFeatures.load(args.features)
    meta = json.loads((args.features / "features.json").read_text(encoding="utf-8"))
    records = {r.prompt_id: r for r in read_jsonl(args.manifest, PromptRecord)}
    split = read_split(args.split, args.manifest, allow_test=args.allow_test,
                       purpose=f"run_read --eval {args.eval}")

    train, val = split.ids("train"), split.ids("val")
    eval_ids = split.ids(args.eval)
    eval_only = []
    if args.eval == "test":
        eval_only = sorted(p for p, r in records.items() if r.source in EVAL_ONLY_SOURCES)

    if args.labels.startswith("placeholder-"):
        mode = args.labels.removeprefix("placeholder-")
        readable = [p for p in train + val + eval_ids + eval_only if features.has(p)]
        labels = placeholder_labels(features, readable, mode=mode, plants=PLANTS, seed=args.seed)
        label_name = args.labels
    else:
        # Keep only the rows this run may read: a validation run never holds
        # a test or eval-only label, even unused.
        allowed = set(train + val + eval_ids + eval_only)
        with open(args.labels, encoding="utf-8") as fh:
            labels = {row["prompt_id"]: int(row["steerable"]) for row in map(json.loads, fh)
                      if row["prompt_id"] in allowed}
        label_name = Path(args.labels).stem
    split.guard(labels)

    if args.kappa_pairs == "placeholder":
        kappa_pairs = placeholder_kappa_pairs(seed=args.seed)
    else:
        with open(args.kappa_pairs, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        kappa_pairs = (np.array([int(r["a"]) for r in rows], bool),
                       np.array([int(r["b"]) for r in rows], bool))

    threshold = json.loads((args.m24 / "threshold.json").read_text(encoding="utf-8"))["threshold"]
    with (args.m24 / "max_similarity.jsonl").open(encoding="utf-8") as fh:
        max_similarity = {row["prompt_id"]: row["max_similarity"] for row in map(json.loads, fh)
                          if row["split"] == args.eval}

    inputs = ReadInputs(
        labels=labels,
        source_of={p: r.source for p, r in records.items()},
        cluster_of=split.cluster_of,
        train_ids=train, val_ids=val, eval_ids=eval_ids, eval_split=args.eval,
        steering_layer=int(meta["steering_layer"]),
        direction=np.load(args.features / meta["direction"]),
        max_similarity=max_similarity, similarity_threshold=float(threshold),
        kappa_pairs=kappa_pairs, eval_only_ids=eval_only,
        n_resamples=args.n_resamples, seed=args.seed,
    )
    result = run_read(features, inputs)
    model = meta.get("model", GEMMA)
    result["labels"] = label_name
    result["model"] = model
    result["prompt_features"] = meta.get("prompt", "unrecorded")
    result["generated_features"] = meta.get("generated", "full pass")
    for key in ("prompt_features", "generated_features"):
        if str(result[key]).startswith("PLACEHOLDER"):
            print(result[key])
    result["kappa_pairs"] = args.kappa_pairs
    if args.labels.startswith("placeholder-"):
        result["placeholder"] = ("labels are placeholders, not judge grades; these numbers "
                                 "test the pipeline and say nothing about steering")
        if args.labels == "placeholder-planted":
            result["plants"] = [c.key() for c in PLANTS]

    out = args.out or Path("results/read") / f"{args.eval}_{output_stem(label_name, model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=1) + "\n", encoding="utf-8")
    n = result["numbers"]
    print(f"wrote {out}")
    print("selection:", json.dumps(result["selection"]["A_prompt"]), json.dumps(result["selection"]["A_peek"]))
    for key in ("primary.A_prompt", "primary.A_peek", "primary.A_steer"):
        print(f"  {key:18s} {n[key]['auroc']}  ci {n[key]['ci']}")
    for key in ("primary.gap_intervention", "primary.gap_cost"):
        print(f"  {key:26s} {n[key]['observed']}  ci {n[key]['ci']}")


if __name__ == "__main__":
    main()
