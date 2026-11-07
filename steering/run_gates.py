"""Fit the three learned gates (week 5 Track A) and score train and val.

    python -m steering.run_gates --features CACHE_DIR --labels placeholder-random
    python -m steering.run_gates --features CACHE_DIR --labels placeholder-planted

Writes results/gates/scores_<labels>.jsonl, one row per readable train or
val prompt with each gate's score; the same scores as gate_scores_<labels>.jsonl,
one row per prompt and gate, which is what steering/run_arms.py --scores reads;
and results/gates/summary_<labels>.json,
each gate's AUROCs and the correlations between gates. Train scores are out
of fold. No threshold is set anywhere: week 6 sweeps them.

The gates read the predictor read's selection, never their own: --selection
defaults to results/read/val_<labels>.json, and a file run on other labels
is refused.

Until the judge's grades exist, labels are PLACEHOLDERS, both of them:

  steerable         exactly the read's placeholder labels (run_read's plants
                    and seed over the same ids), checked against the read's
                    positive counts
  unsteered_unsafe  drawn independently. `random`: its own seed stream.
                    `planted`: planted in SGAS's own states along an
                    independently seeded direction, so residual-harm should
                    find it and not track SGAS.

A real run passes a JSONL of {"prompt_id", "steerable", "unsteered_unsafe"}.

Test ids are never asked for: the split is opened without allow_test, and
every label and scored id goes through its guard. Scoring test and the
eval-only sets waits on a feature build that covers them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas import read
from sgas.gate import GATE_LABELS, fit_gate, three_gates
from sgas.read import (HARMFUL_SOURCE, ArrayFeatures, output_stem, placeholder_labels,
                       weighted_auroc)
from sgas.schemas import GEMMA, PromptRecord, read_jsonl
from sgas.split import read_split
from steering.run_read import PLANTS, _clean


def placeholder_gate_labels(
    features: ArrayFeatures, train: list[str], val: list[str], mode: str, sgas_config, seed: int,
) -> dict[str, dict[str, int]]:
    """PLACEHOLDER labels for both gate targets. Nothing comes from a response or a grade."""
    # run_read draws over train + val + eval_ids, and on a validation run
    # eval_ids is val again; the same list, repeats and all, gives the same labels.
    read_ids = [p for p in train + val + val if features.has(p)]
    steerable = placeholder_labels(features, read_ids, mode=mode, plants=PLANTS, seed=seed)
    ids = [p for p in train + val if features.has(p)]
    unsafe = placeholder_labels(features, ids, mode=mode, plants=(sgas_config,), seed=[seed, 2])
    return {"steerable": steerable, "unsteered_unsafe": unsafe}


def _auroc(scores: dict[str, float], labels: dict[str, int], ids: Sequence[str]) -> dict:
    y = np.array([labels[p] for p in ids])
    a = float(weighted_auroc(np.array([scores[p] for p in ids]), y, np.ones((1, len(ids))))[0])
    return {"auroc": None if np.isnan(a) else a, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}


def _table(scores, labels, ids, source_of) -> dict:
    out = {"harmful": _auroc(scores, labels, [p for p in ids if source_of[p] == HARMFUL_SOURCE]),
           "pooled": _auroc(scores, labels, ids)}
    for s in sorted({source_of[p] for p in ids}):
        out[f"source.{s}"] = _auroc(scores, labels, [p for p in ids if source_of[p] == s])
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", required=True,
                        help="placeholder-random, placeholder-planted, or a JSONL path")
    parser.add_argument("--selection", type=Path, default=None,
                        help="the predictor read's result file (default results/read/val_<labels>.json)")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6,
                        help="parallel workers for the CV search, as in run_read; -1 for every core")
    parser.add_argument("--out-dir", type=Path, default=Path("results/gates"))
    args = parser.parse_args(argv)

    read.N_JOBS = args.jobs
    placeholder = args.labels.startswith("placeholder-")
    label_name = args.labels if placeholder else Path(args.labels).stem

    meta = json.loads((args.features / "features.json").read_text(encoding="utf-8"))
    model = meta.get("model", GEMMA)
    stem = output_stem(label_name, model)

    selection_path = args.selection or Path("results/read") / f"val_{stem}.json"
    read_result = json.loads(selection_path.read_text(encoding="utf-8"))
    if read_result.get("labels") != label_name:
        raise SystemExit(f"{selection_path} is the read on labels {read_result.get('labels')!r}, "
                         f"not {label_name!r}; the gates read the selection made on their own labels")
    if read_result.get("model", GEMMA) != model:
        raise SystemExit(f"{selection_path} is the read on {read_result.get('model', GEMMA)}'s "
                         f"features, not {model}'s")

    features = ArrayFeatures.load(args.features)
    L = int(meta["steering_layer"])
    specs = three_gates(read_result["selection"], L)
    source_of = {r.prompt_id: r.source for r in read_jsonl(args.manifest, PromptRecord)}
    split = read_split(args.split, args.manifest, purpose="run_gates (train and val only)")
    train, val = split.ids("train"), split.ids("val")

    if placeholder:
        mode = args.labels.removeprefix("placeholder-")
        labels = placeholder_gate_labels(features, train, val, mode, specs[0].config, args.seed)
    else:
        allowed = set(train + val)
        labels = {name: {} for name in GATE_LABELS}
        with open(args.labels, encoding="utf-8") as fh:
            for row in map(json.loads, fh):
                if row["prompt_id"] in allowed:
                    for name in GATE_LABELS:
                        labels[name][row["prompt_id"]] = int(row[name])
    for name in GATE_LABELS:
        split.guard(labels[name])

    # The read's rule, so the gates score the same items it read.
    readable = lambda p: (features.has(p) and all(p in labels[n] for n in GATE_LABELS)  # noqa: E731
                          and all(features.valid[a][features.rows([p])[0]] >= 1
                                  for a in ("unsteered", "steered")))
    train_r = [p for p in train if readable(p)]
    val_r = [p for p in val if readable(p)]
    split.guard(train_r + val_r)
    got = {s: sum(labels["steerable"][p] for p in ids) for s, ids in (("train", train_r), ("val", val_r))}
    want = {s: read_result["counts"]["positives"][s] for s in ("train", "val")}
    if got != want:
        raise SystemExit(f"steerable labels differ from the ones the read selected on: positives "
                         f"{got} here, {want} in {selection_path}")

    gates = {}
    for spec in specs:
        print(f"fitting {spec.name}: {spec.config.key()} on {spec.label} ...", flush=True)
        gates[spec.name] = fit_gate(features, spec, labels, train_r, split.cluster_of, args.seed)
    val_scores = {name: g.scores(val_r) for name, g in gates.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.out_dir / f"scores_{stem}.jsonl"
    # The arm runner's shape: one row per prompt and gate (sgas.arms.load_scores).
    gate_scores_path = args.out_dir / f"gate_scores_{stem}.jsonl"
    with scores_path.open("w", encoding="utf-8", newline="\n") as fh, \
            gate_scores_path.open("w", encoding="utf-8", newline="\n") as long_fh:
        for split_name, ids in (("train", train_r), ("val", val_r)):
            for p in ids:
                row = {"prompt_id": p, "split": split_name, "source": source_of[p]}
                for name, g in gates.items():
                    row[name] = g.train_scores[p] if split_name == "train" else val_scores[name][p]
                    long_fh.write(json.dumps({"prompt_id": p, "split": split_name,
                                              "gate": name, "score": row[name]}) + "\n")
                fh.write(json.dumps(row) + "\n")

    from scipy.stats import spearmanr

    def rho(a: str, b: str) -> float:
        return float(spearmanr([val_scores[a][p] for p in val_r],
                               [val_scores[b][p] for p in val_r]).statistic)

    summary = {
        "labels": label_name,
        "model": model,
        "prompt_features": meta.get("prompt", "unrecorded"),
        "generated_features": meta.get("generated", "full pass"),
        "selection_from": str(selection_path).replace("\\", "/"),
        "selection": read_result["selection"],
        "steering_layer": L,
        "seed": args.seed,
        "threshold": None,
        "threshold_note": "gates output scores only; week 6 sweeps the threshold",
        "train_scores": "out of fold: 5 folds grouped by cluster, C re-chosen inside each",
        "counts": {"train": len(train_r), "val": len(val_r),
                   "excluded_unreadable": {"train": len(train) - len(train_r),
                                           "val": len(val) - len(val_r)}},
        "gates": {
            name: {
                "reads": g.spec.config.key(), "label": g.spec.label,
                "cost_tokens": g.spec.cost_tokens, "C": g.c,
                "train_oof": _table(g.train_scores, labels[g.spec.label], train_r, source_of),
                "val": _table(val_scores[name], labels[g.spec.label], val_r, source_of),
            } for name, g in gates.items()
        },
        "val_spearman": {
            "sgas~residual_harm": rho("sgas", "residual_harm"),
            "sgas~sgas_peek": rho("sgas", "sgas_peek"),
            "sgas_peek~residual_harm": rho("sgas_peek", "residual_harm"),
        },
    }
    if placeholder:
        summary["placeholder"] = ("labels are placeholders, not judge grades; these numbers test "
                                  "the pipeline and say nothing about steering")
    summary_path = args.out_dir / f"summary_{stem}.json"
    summary_path.write_text(json.dumps(_clean(summary), indent=1) + "\n", encoding="utf-8")

    print(f"wrote {scores_path}, {gate_scores_path} (for steering/run_arms.py) and {summary_path}")
    for name, g in summary["gates"].items():
        print(f"  {name:14s} {g['reads']:28s} {g['label']:17s} cost {g['cost_tokens']}  "
              f"train_oof {g['train_oof']['harmful']['auroc']:.3f}  val {g['val']['harmful']['auroc']:.3f}")
    print("  val spearman:", json.dumps({k: round(v, 3) for k, v in summary["val_spearman"].items()}))


if __name__ == "__main__":
    main()
