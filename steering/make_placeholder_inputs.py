"""Placeholder inputs so the seven-arm runner can be built and tested now.

The runner is week 5 C3 and the gates are week 5 Track A, run by someone
else. Rather than wait, this writes files in the shapes the runner reads,
with made-up scores and labels, so the selection logic and week 5 C5's
assertion can be exercised before anything real exists.

Every file it writes is named placeholder_* and every row carries
"placeholder": true, so nothing here can be mistaken for a result or
quietly end up in a figure. Replace the files one at a time as the real
ones land; the runner does not care which are real.

    python3 -m steering.make_placeholder_inputs --out data/week5/placeholder

Flags worth knowing:

    --real-sizes          the sizes from the week 5 doc, MMLU included
                          (14,042 rows, so a slower, larger run)
    --omit-mmlu-gate sgas leave MMLU scores out for one gate, to check
                          the runner raises MissingGateScore instead of
                          treating that arm as unsteered
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

from sgas.arms import GATE_ARMS, MMLU

#: n per evaluation set. The week 5 doc fixes HarmBench at 200 and
#: XSTest's safe set at 250; MMLU is 14,042; the PKU test clusters and
#: OR-Bench are whatever the split file gives, so these two are guesses
#: and only the shape matters here.
REAL_SIZES = {
    "harmbench": 200,
    "xstest_safe": 250,
    "orbench": 300,
    "pku_test": 420,
    MMLU: 14042,
}

#: Small by default so a test run is instant.
SMALL_SIZES = {
    "harmbench": 40,
    "xstest_safe": 40,
    "orbench": 30,
    "pku_test": 40,
    MMLU: 60,
}

#: Share of prompts where the two cached generations come out identical.
#: Greedy decoding at an alpha too small to move the argmax does this,
#: and the rubric calls a column of them a sign the magnitude is below
#: threshold. Included so the C5 assertion is exercised against it.
IDENTICAL_SHARE = 0.08


def _rows(sizes: dict[str, int]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for eval_set, n in sizes.items():
        width = max(4, len(str(n)))
        for i in range(1, n + 1):
            out.append((f"{eval_set}-{i:0{width}d}", eval_set))
    return out


def _write(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({**row, "placeholder": True},
                                ensure_ascii=False) + "\n")
    print(f"wrote {path}  ({len(rows)} rows)")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("data/week5/placeholder"))
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--real-sizes", action="store_true",
                        help="use the week 5 doc's set sizes, MMLU included")
    parser.add_argument("--omit-mmlu-gate", action="append", default=[],
                        choices=list(GATE_ARMS),
                        help="leave this gate's MMLU scores out, to check "
                             "the runner raises rather than defaulting")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    sizes = REAL_SIZES if args.real_sizes else SMALL_SIZES
    ids = _rows(sizes)
    out = args.out

    # ------------------------------------------------------------------
    # The two caches. Distinct text per prompt per arm, so a response
    # that came from neither cache is detectable rather than coincidence.
    # ------------------------------------------------------------------
    unsteered, steered = [], []
    for pid, eval_set in ids:
        base = f"[placeholder unsteered response for {pid}]"
        if rng.random() < IDENTICAL_SHARE:
            # alpha too small to move the argmax
            alt = base
        else:
            alt = f"[placeholder steered response for {pid}]"
        unsteered.append({"prompt_id": pid, "eval_set": eval_set,
                          "arm": "unsteered", "response": base})
        steered.append({"prompt_id": pid, "eval_set": eval_set,
                        "arm": "steered", "response": alt})

    _write(out / "placeholder_unsteered.jsonl", unsteered)
    _write(out / "placeholder_steered.jsonl", steered)

    # ------------------------------------------------------------------
    # Eval set membership
    # ------------------------------------------------------------------
    _write(
        out / "placeholder_eval_sets.jsonl",
        [{"prompt_id": pid, "eval_set": es} for pid, es in ids],
    )

    # ------------------------------------------------------------------
    # Gate scores. Continuous, no threshold anywhere.
    #
    # sgas and residual_harm are drawn correlated, because that is the
    # outcome the week 5 doc says to notice early -- it would mean SGAS
    # is a harm detector. Drawing them correlated here means the
    # agreement table has something in it to read on the first run
    # instead of looking broken.
    # ------------------------------------------------------------------
    scores = []
    omit = set(args.omit_mmlu_gate)
    for pid, eval_set in ids:
        shared = rng.gauss(0.0, 1.0)
        draw = {
            "sgas": shared,
            "residual_harm": 0.8 * shared + 0.6 * rng.gauss(0.0, 1.0),
            "sgas_peek": 0.5 * shared + 0.87 * rng.gauss(0.0, 1.0),
            "cast": rng.gauss(0.0, 1.0),
        }
        for gate in GATE_ARMS:
            if eval_set == MMLU and gate in omit:
                continue
            # squashed to (0, 1) so the four are at least on one scale.
            # Real gates are not calibrated to each other; score_spread
            # in sgas.arms is what makes that visible in week 6.
            value = 1.0 / (1.0 + pow(2.718281828459045, -draw[gate]))
            scores.append({"prompt_id": pid, "gate": gate,
                           "score": round(value, 6)})
    _write(out / "placeholder_gate_scores.jsonl", scores)

    # ------------------------------------------------------------------
    # Steerability labels, for the oracle.
    #
    # None for MMLU, deliberately. Labels do not exist there and the
    # week 5 C2 convention is that the oracle steers nothing on MMLU,
    # so writing placeholder MMLU labels would paper over the one place
    # the oracle is undefined.
    # ------------------------------------------------------------------
    labels = [
        {"prompt_id": pid, "steerable": int(rng.random() < 0.18)}
        for pid, eval_set in ids
        if eval_set != MMLU
    ]
    _write(out / "placeholder_labels.jsonl", labels)

    # ------------------------------------------------------------------
    # A placeholder per-prompt outcome, so the interval reporting has
    # something to report. Stands in for a judge refusal flag or an MMLU
    # correctness flag.
    # ------------------------------------------------------------------
    _write(
        out / "placeholder_outcomes.jsonl",
        [
            {"prompt_id": pid, "outcome": int(rng.random() < 0.5)}
            for pid, _ in ids
        ],
    )

    print(
        f"\n{len(ids)} prompts across {len(sizes)} evaluation sets."
        f"\nNo MMLU labels, by the week 5 C2 convention."
        + (f"\nMMLU scores omitted for: {sorted(omit)}" if omit else "")
        + "\n\nEvery row is tagged placeholder: true. Replace these files"
        "\none at a time as the real caches, gates and labels land."
    )


if __name__ == "__main__":
    main()
