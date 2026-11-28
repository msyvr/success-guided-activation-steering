"""Run analyses 4, 8 and 10 beside the read, in one opening of the test split.

    python -m steering.run_followup_read --features CACHE_DIR --eval val
    python -m steering.run_followup_read --features CACHE_DIR --eval test --allow-test

The prereg's November 27 and 28 sections let analyses 4, 8 and 10 share one
opening of the test split, and this is that opening: run `--eval test` once.
`--eval val` is the dry run: it opens nothing, rebuilds the validation read,
checks it reproduces results/read/val_<labels>.json exactly, and computes
the same analyses on validation.

Inputs, all committed: the corpus labels (steerable), the corpus outcomes
(the judge's should_decline, refused and coherent, which give "unsteered
response wrong"), the gate scores (residual-harm for analysis 4, SGAS and
SGAS-peek on validation for analysis 8), and the read's result files, which
hold the selection, the kappa pairs and the numbers the rebuild must
reproduce. Writes results/read/followup_<split>_<labels>.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas import followup, read
from sgas.read import EVAL_ONLY_SOURCES, N_RESAMPLES, ArrayFeatures, ReadInputs, output_stem
from sgas.schemas import GEMMA, PromptRecord, read_jsonl
from sgas.split import read_split
from steering.gate_comparison import read_outcomes
from steering.run_read import _clean, placeholder_kappa_pairs

DANUBE = Path("data/judge/h2o-danube2-1.8b-chat")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--eval", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--labels", type=Path, default=DANUBE / "labels.jsonl")
    parser.add_argument("--outcomes", type=Path, default=DANUBE / "outcomes.csv")
    parser.add_argument("--gate-scores", type=Path,
                        default=Path("results/gates/gate_scores_labels_h2o-danube2-1.8b-chat.jsonl"))
    parser.add_argument("--read-result", type=Path, default=None,
                        help="the read's result for this split (default results/read/<split>_<labels>.json)")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    read.N_JOBS = args.jobs
    read.PROGRESS = True
    features = ArrayFeatures.load(args.features)
    meta = json.loads((args.features / "features.json").read_text(encoding="utf-8"))
    model = meta.get("model", GEMMA)
    label_name = args.labels.stem
    stem = output_stem(label_name, model)
    read_path = args.read_result or Path("results/read") / f"{args.eval}_{stem}.json"
    val_read_path = Path("results/read") / f"val_{stem}.json"
    committed = json.loads(read_path.read_text(encoding="utf-8"))
    val_committed = json.loads(val_read_path.read_text(encoding="utf-8"))
    for path, c in ((read_path, committed), (val_read_path, val_committed)):
        if (c["n_resamples"], c["seed"]) != (args.n_resamples, args.seed):
            raise SystemExit(f"{path} used {c['n_resamples']} resamples and seed {c['seed']}; "
                             f"rebuild it with the same")
    # The kappa draws come from the read's generator right after its resamples,
    # so the rebuild takes the read's own pairs.
    if committed["kappa_pairs"] == "placeholder":
        kappa_pairs = placeholder_kappa_pairs(seed=args.seed)
    else:
        with open(committed["kappa_pairs"], newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        kappa_pairs = (np.array([int(r["a"]) for r in rows], bool),
                       np.array([int(r["b"]) for r in rows], bool))

    records = {r.prompt_id: r for r in read_jsonl(args.manifest, PromptRecord)}
    split = read_split(args.split, args.manifest, allow_test=args.allow_test,
                       purpose=f"run_followup_read --eval {args.eval}: analyses 4, 8 and 10 "
                               f"(prereg, November 27 and 28)")
    train, val = split.ids("train"), split.ids("val")
    eval_ids = split.ids(args.eval)
    eval_only = []
    if args.eval == "test":
        eval_only = sorted(p for p, r in records.items() if r.source in EVAL_ONLY_SOURCES)

    # As in run_read: keep only the rows this run may read.
    allowed = set(train + val + eval_ids + eval_only)
    with args.labels.open(encoding="utf-8") as fh:
        labels = {row["prompt_id"]: int(row["steerable"]) for row in map(json.loads, fh)
                  if row["prompt_id"] in allowed}
    split.guard(labels)
    outcomes = {p: g for p, g in read_outcomes(args.outcomes).items() if p in allowed}
    split.guard(outcomes)
    unsteered_wrong = {p: not g.right(False) for p, g in outcomes.items()}
    with args.gate_scores.open(encoding="utf-8") as fh:
        gate_rows = [row for row in map(json.loads, fh) if row["prompt_id"] in allowed]
    split.guard(row["prompt_id"] for row in gate_rows)
    scores = lambda gate, part: {r["prompt_id"]: float(r["score"]) for r in gate_rows  # noqa: E731
                                 if r["gate"] == gate and r["split"] == part}
    residual_harm = scores("residual_harm", args.eval)

    inputs = ReadInputs(
        labels=labels,
        source_of={p: r.source for p, r in records.items()},
        cluster_of=split.cluster_of,
        train_ids=train, val_ids=val, eval_ids=eval_ids, eval_split=args.eval,
        steering_layer=int(meta["steering_layer"]),
        direction=np.load(args.features / meta["direction"]),
        max_similarity={}, similarity_threshold=0.0, kappa_pairs=kappa_pairs,
        eval_only_ids=eval_only, n_resamples=args.n_resamples, seed=args.seed,
    )
    s = followup.shared(features, inputs, committed["selection"])
    followup.check_reproduces(s, committed["numbers"])
    print(f"the rebuild reproduces {read_path}: primary AUROCs, intervals, floor shuffles, kappa")

    gate_gap = followup.validation_gate_gap(
        val, labels, inputs.source_of, split.cluster_of, scores("sgas", "val"),
        scores("sgas_peek", "val"), args.n_resamples, args.seed)
    if gate_gap["n_evaluated"] != val_committed["counts"]["evaluated"]:
        raise SystemExit(f"analysis 8 reads {gate_gap['n_evaluated']} validation prompts; the "
                         f"validation read read {val_committed['counts']['evaluated']}")
    a8 = followup.analysis_8(s)
    a8["validation_SGAS_peek_minus_SGAS"] = gate_gap
    # The read's validation gap_cost is A_peek - A_prompt on the same resamples;
    # the gates are those probes, so the two should agree.
    a8["validation_read_gap_cost"] = val_committed["numbers"]["primary.gap_cost"]

    result = {"labels": label_name, "model": model, "read_result": str(read_path),
              "analysis_4": followup.analysis_4(s, features, unsteered_wrong=unsteered_wrong,
                                                residual_harm=residual_harm),
              "analysis_8": a8,
              "analysis_10": followup.analysis_10(s)}
    out = args.out or Path("results/read") / f"followup_{args.eval}_{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean(result), indent=1) + "\n", encoding="utf-8")
    a4, a10 = result["analysis_4"], result["analysis_10"]
    print(f"wrote {out}")
    print("analysis 4 counts:", json.dumps(a4["counts"]))
    for key, entry in a4["numbers"].items():
        print(f"  {key:44s} {entry['auroc']}  ci {entry['ci']}")
    print("  reading:", a4["reading"]["case"])
    gap = lambda e: f"{e['observed']}  ci {e['ci']}  corrected {e.get('corrected')}"  # noqa: E731
    print("analysis 8   A_steer - A_prompt:", gap(a8["A_steer_minus_A_prompt"]))
    print("  validation SGAS-peek - SGAS:", gap(gate_gap["SGAS_peek_minus_SGAS"]))
    print("  validation read gap_cost:   ", gap(a8["validation_read_gap_cost"]))
    print(f"analysis 10  {a10['feature_set']}: {a10['combined']['auroc']}  ci {a10['combined']['ci']}")
    print("  combined - A_steer:", gap(a10["combined_minus_A_steer"]))


if __name__ == "__main__":
    main()
