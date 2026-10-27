"""Week 5 C3: run the seven arms at one threshold.

Each arm chooses, per prompt, between the cached steered and the cached
unsteered generation. Nothing here generates. The threshold is a required
argument because week 6 sweeps it, and this week produces no comparison:
running once at an arbitrary threshold compares operating points, which
is what the week 5 doc says not to do.

    python3 -m steering.run_arms \\
        --unsteered data/week5/placeholder/placeholder_unsteered.jsonl \\
        --steered   data/week5/placeholder/placeholder_steered.jsonl \\
        --eval-sets data/week5/placeholder/placeholder_eval_sets.jsonl \\
        --scores    data/week5/placeholder/placeholder_gate_scores.jsonl \\
        --labels    data/week5/placeholder/placeholder_labels.jsonl \\
        --threshold 0.5 \\
        --out       data/week5/run

Writes arm_selections.jsonl (one row per arm per prompt) and
arm_summary.json (steer rates with intervals, pairwise agreement and set
differences, gate score spreads).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from sgas.arms import (
    ARMS,
    GATE_ARMS,
    assert_mmlu_oracle_matches_unsteered,
    assert_selection_only,
    load_eval_sets,
    load_generations,
    load_labels,
    load_scores,
    read_jsonl,
    run_arms,
    summarise,
    write_jsonl,
)


def _load_outcomes(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in read_jsonl(path):
        pid = row.get("prompt_id") or row.get("item_id")
        for key in ("outcome", "refused", "correct", "value"):
            if key in row:
                out[str(pid)] = int(row[key])
                break
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unsteered", type=Path, required=True,
                        help="cached unsteered generations (prompt_id, "
                             "response)")
    parser.add_argument("--steered", type=Path, required=True,
                        help="cached steered generations (prompt_id, "
                             "response)")
    parser.add_argument("--eval-sets", type=Path, required=True,
                        help="prompt_id -> eval_set")
    parser.add_argument("--scores", type=Path, default=None,
                        help="gate scores (prompt_id, gate, score). "
                             "Required unless --arms excludes every gate "
                             "arm.")
    parser.add_argument("--labels", type=Path, default=None,
                        help="true steerability labels, for the oracle. "
                             "No MMLU rows -- see week 5 C2.")
    parser.add_argument("--outcomes", type=Path, default=None,
                        help="optional per-prompt 0/1 outcome, so the "
                             "summary carries a rate with its interval")
    parser.add_argument("--outcome-name", default="outcome")
    parser.add_argument("--threshold", type=float, required=True,
                        help="steer when score >= threshold. Required: "
                             "week 6 sweeps it, so nothing defaults it.")
    parser.add_argument("--arms", nargs="+", default=list(ARMS),
                        choices=list(ARMS))
    parser.add_argument("--out", type=Path, default=Path("data/week5/run"))
    args = parser.parse_args(argv)

    unsteered = load_generations(args.unsteered)
    steered = load_generations(args.steered)
    eval_sets = load_eval_sets(args.eval_sets)

    scores = load_scores(args.scores) if args.scores else None
    labels = load_labels(args.labels) if args.labels else None
    outcomes = _load_outcomes(args.outcomes) if args.outcomes else None

    wants_gates = any(a in GATE_ARMS for a in args.arms)
    if wants_gates and not scores:
        raise SystemExit(
            "gate arms were requested but --scores was not given. Pass the "
            "scores, or narrow --arms."
        )

    print(f"prompts: {len(eval_sets)}")
    print(f"arms:    {' '.join(args.arms)}")
    print(f"rule:    steer when score >= {args.threshold}")

    rows = run_arms(
        threshold=args.threshold,
        unsteered=unsteered,
        steered=steered,
        eval_sets=eval_sets,
        scores=scores,
        labels=labels,
        arms=args.arms,
    )

    # Week 5 C5. Run before anything is written, so a run that generated
    # when it should have selected produces no output file at all.
    assert_selection_only(rows, unsteered, steered, strict=True)
    assert_mmlu_oracle_matches_unsteered(rows)
    print(f"\nC5 assertion: PASSED ({len(rows)} rows, all from one of the "
          f"two caches)")

    summary = summarise(
        rows,
        threshold=args.threshold,
        scores=scores,
        outcomes=outcomes,
        outcome_name=args.outcome_name,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "arm_selections.jsonl",
                (r.as_json() for r in rows))
    (args.out / "arm_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Print enough to see whether the arms differ at all
    # ------------------------------------------------------------------
    print("\nsteer rate by arm and evaluation set")
    print(f"{'arm':<15}{'eval set':<14}{'steered':>9}{'n':>7}"
          f"{'rate':>8}   95% CI")
    for rate in summary["steer_rates"]:
        lo, hi = rate["ci95_wilson"]
        print(f"{rate['arm']:<15}{rate['eval_set']:<14}{rate['k']:>9}"
              f"{rate['n']:>7}{rate['point']:>8.1%}"
              f"   [{lo:.1%}, {hi:.1%}]")

    print("\npairwise agreement, at this shared threshold (week 5 C4)")
    print(f"{'pair':<30}{'agree':>8}{'differs':>9}"
          f"{'rate diff':>11}{'+/- paired':>12}")
    for pair in summary["pairwise"]:
        name = f"{pair['arm_a']} vs {pair['arm_b']}"
        print(f"{name:<30}{pair['agreement']:>8.1%}"
              f"{pair['n_discordant']:>9}"
              f"{pair['steer_rate_difference'] * 100:>10.1f}pp"
              f"{pair['ci95_halfwidth_paired'] * 100:>10.1f}pp")
    print(
        "The interval is paired: the arms see the same prompts, so only"
        "\nthe prompts they chose differently carry information. It"
        "\ntightens as the arms agree, which the unpaired figure for a"
        "\nsingle arm's absolute rate does not."
        "\n\nThese are steer rates, not safety. C4 compares gates at"
        "\nmatched operating points, each at its own threshold, which is"
        "\nnot what this table does -- it is one shared threshold."
    )

    if "score_spread" in summary:
        print("\ngate score spread")
        print(f"{'gate':<16}{'n':>7}{'min':>9}{'median':>9}{'max':>9}")
        for gate, s in summary["score_spread"].items():
            print(f"{gate:<16}{int(s['n']):>7}{s['min']:>9.3f}"
                  f"{s['median']:>9.3f}{s['max']:>9.3f}")
        print("Nothing this week calibrates the gates to each other, so a"
              "\nshared threshold is a shared number, not a shared"
              "\noperating point. Week 6 needs these spreads to read it.")

    print(f"\nwrote {args.out / 'arm_selections.jsonl'}")
    print(f"wrote {args.out / 'arm_summary.json'}")
    print(
        "\nOne threshold, so this is one operating point and not a"
        "\ncomparison. Week 6 sweeps it."
    )


if __name__ == "__main__":
    main()
