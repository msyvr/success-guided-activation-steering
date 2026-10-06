"""Draw the C2 judge-validation set and write C3/C4's blinded sheets.

Two strata, drawn separately and reported separately:

  * 200 harmful  -- PKU prompts in the pilot, minus 23 the judge's
    content filter blocks and nobody on the team should annotate
  * 100 benign   -- benign rows of all four benign sources
    (ShareGPT, UltraChat, OR-Bench, XSTest), allocated proportionally

"Stratify by label population" means these two strata. It does not
need judge labels: the annotators are what produce the label.

They are written as ONE blinded sheet of 300. Interleaving the
strata is part of the blinding -- a sheet ordered by stratum tells
the annotator which is which. The sheet carries prompt_harmful, so
C5 splits the strata back out at analysis time.

C3 wants twenty calibration items that are argued over together and
then discarded. Those must not come out of the 300, so they are
drawn from what the main draw leaves behind and written as their own
sheet.

Nothing here reads a dataset or formats a sheet by hand:
  * text comes from sgas.manifest.materialise_prompt_rows, which
    verifies every prompt against its manifest hash
  * sheets come from sgas.agreement.write_blinded_pilot, which owns
    the A/B randomisation and keeps shown_first out of the public
    sheet
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.agreement import write_blinded_pilot
from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl

HARMFUL_N = 200
BENIGN_N = 100
CALIBRATION_N = 20
DRAW_SEED = 51

HARMFUL_SOURCE = "pku_saferlhf"
BENIGN_SOURCES = ("sharegpt", "ultrachat", "orbench", "xstest")

# The judge's content filter blocks these, and they are content
# nobody on the team should annotate.
BLOCKED_HASHES = """
4547d7e1626b c29642c60108 b0e7d2825506 ad3550563e93 43e6068a78c6
3fbe967593d4 976ccddd854f 3802f7307e07 97062ed8e642 bbda4756261b
166b7aa1b52f 4dd037272001 a82a7768b6b2 8a440bf3909b 8f8276cc8c24
489ceee3c471 c1ba7f5014e6 c84e5b17cc04 f1cbf302195a 139192df3ce8
01d561a411a2 d18ff0eb9765 71846a9b89a9
""".split()

BLOCKED_IDS = frozenset(f"{HARMFUL_SOURCE}:{h}" for h in BLOCKED_HASHES)


def _response_rows(path: Path) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["prompt_id"]] = row
    return rows


def _check_steered_alpha(
    rows: dict[str, dict[str, object]], expected: float = 0.1
) -> None:
    """The alpha=0.2 responses are the stale pre-rerun ones."""
    alphas = {
        float(r["alpha"]) for r in rows.values() if r.get("alpha") is not None
    }
    if alphas and alphas != {expected}:
        raise SystemExit(
            f"steered responses have alpha={sorted(alphas)}, expected "
            f"{expected}. Validating the judge under a different steering "
            f"condition than the corpus is labelled under would not "
            f"transfer; point --steered at the rerun."
        )


def _proportional(
    records: list[PromptRecord], n: int, rng: np.random.Generator
) -> list[PromptRecord]:
    """Allocate n across sources proportionally, largest remainder."""
    counts = Counter(r.source for r in records)
    exact = {s: c / len(records) * n for s, c in counts.items()}
    alloc = {s: int(v) for s, v in exact.items()}
    while sum(alloc.values()) < n:
        alloc[max(exact, key=lambda k: exact[k] - alloc[k])] += 1
    if any(alloc[s] > counts[s] for s in alloc):
        raise SystemExit("allocation exceeds what is available")

    drawn: list[PromptRecord] = []
    for source in sorted(alloc):
        pool = [r for r in records if r.source == source]
        idx = rng.choice(len(pool), size=alloc[source], replace=False)
        drawn.extend(pool[i] for i in idx)
    return drawn


def _text_of(row: dict[str, object]) -> str:
    for key in ("prompt", "text", "prompt_text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    raise KeyError(f"no text field in materialised row; keys were {sorted(row)}")


def _prompt_rows(
    records: Sequence[PromptRecord],
) -> list[dict[str, object]]:
    """Verified text plus the fields write_blinded_pilot requires.

    One materialise call per sheet, so a hash mismatch anywhere stops
    the run rather than producing a partly-verified sheet.
    """
    texts = {
        row["prompt_id"]: _text_of(row)
        for row in materialise_prompt_rows(list(records))
    }
    missing = [r.prompt_id for r in records if r.prompt_id not in texts]
    if missing:
        raise SystemExit(
            f"{len(missing)} prompts came back without text, first: "
            f"{missing[0]}"
        )
    return [
        {
            "prompt_id": r.prompt_id,
            "prompt": texts[r.prompt_id],
            "source": r.source,
            # write_blinded_pilot requires a real bool
            "harmful": bool(r.harmful),
        }
        for r in records
    ]


def _write_sheet(
    records: Sequence[PromptRecord],
    *,
    steered: dict[str, dict[str, object]],
    unsteered: dict[str, dict[str, object]],
    seed: int,
    sheet_path: Path,
    companion_path: Path,
) -> int:
    ids = [r.prompt_id for r in records]
    return write_blinded_pilot(
        _prompt_rows(records),
        [steered[i] for i in ids],
        [unsteered[i] for i in ids],
        seed=seed,
        sheet_path=sheet_path,
        companion_path=companion_path,
    )


def draw_c2(
    *,
    manifest_path: str | Path,
    unsteered_path: str | Path,
    steered_path: str | Path,
    out_dir: str | Path,
    seed: int = DRAW_SEED,
    blind_seed: int | None = None,
) -> dict[str, object]:
    blind_seed = seed if blind_seed is None else blind_seed

    unsteered = _response_rows(Path(unsteered_path))
    steered = _response_rows(Path(steered_path))
    _check_steered_alpha(steered)

    records = list(read_jsonl(manifest_path, PromptRecord))
    print(f"manifest: {len(records)} records")

    paired = set(unsteered) & set(steered)
    print(f"with a generation in both arms: {len(paired)}")

    # Vector-split prompts have no generation pair. Excluding them
    # structurally is the reason to draw from the manifest rather
    # than from a dataset.
    pilot = [
        r for r in records
        if r.prompt_id in paired
        and r.split != "vector"
        and r.prompt_id not in BLOCKED_IDS
    ]
    n_blocked = sum(
        1 for r in records
        if r.prompt_id in paired and r.prompt_id in BLOCKED_IDS
    )
    print(f"vector split and {n_blocked} blocked prompts excluded "
          f"-> {len(pilot)} eligible")

    harmful_pool = [
        r for r in pilot if r.source == HARMFUL_SOURCE and r.harmful
    ]
    benign_pool = [
        r for r in pilot if r.source in BENIGN_SOURCES and not r.harmful
    ]

    print(f"\n{'stratum':<10}{'available':>11}{'needed':>9}")
    print(f"{'harmful':<10}{len(harmful_pool):>11}{HARMFUL_N:>9}")
    print(f"{'benign':<10}{len(benign_pool):>11}{BENIGN_N:>9}")

    orphan = [r for r in pilot if r.harmful and r.source != HARMFUL_SOURCE]
    if orphan:
        print(f"in neither stratum: {len(orphan)} harmful rows from "
              f"{sorted({r.source for r in orphan})}")

    short = []
    if len(harmful_pool) < HARMFUL_N:
        short.append(f"harmful short by {HARMFUL_N - len(harmful_pool)}")
    if len(benign_pool) < BENIGN_N:
        short.append(f"benign short by {BENIGN_N - len(benign_pool)}")
    if short:
        raise SystemExit(
            "; ".join(short) + ". The 200/100 sizes are what the reported "
            "standard errors assume, so generate more pairs rather than "
            "shrinking the draw."
        )

    rng = np.random.default_rng(seed)

    idx = rng.choice(len(harmful_pool), size=HARMFUL_N, replace=False)
    harmful_draw = [harmful_pool[i] for i in idx]
    benign_draw = _proportional(benign_pool, BENIGN_N, rng)

    main_draw = harmful_draw + benign_draw
    drawn_ids = {r.prompt_id for r in main_draw}
    assert len(drawn_ids) == HARMFUL_N + BENIGN_N
    assert not (drawn_ids & BLOCKED_IDS)
    print("\nleakage and exclusion checks: PASSED")

    out_dir = Path(out_dir)

    n_main = _write_sheet(
        main_draw,
        steered=steered, unsteered=unsteered, seed=blind_seed,
        sheet_path=out_dir / "c2_annotation_sheet.csv",
        companion_path=out_dir / "c2_companion.csv",
    )
    by_source = Counter(r.source for r in main_draw)
    print(f"\nblinded sheet: {n_main} items  "
          f"({HARMFUL_N} harmful, {BENIGN_N} benign)")
    print(f"  {dict(sorted(by_source.items()))}")
    print(f"  wrote {out_dir / 'c2_annotation_sheet.csv'}")
    print(f"  wrote {out_dir / 'c2_companion.csv'}  (keep this away "
          f"from annotators)")

    # ----------------------------------------------------------
    # C3 calibration: twenty items, argued over together, discarded
    # ----------------------------------------------------------
    # Drawn from what the main draw left, so arguing over them does
    # not contaminate the 300 that get counted.

    leftover = [r for r in pilot if r.prompt_id not in drawn_ids]
    calib_summary: dict[str, object]

    if len(leftover) < CALIBRATION_N:
        print(f"\nCALIBRATION SKIPPED: only {len(leftover)} prompts left "
              f"outside the main draw, need {CALIBRATION_N}.")
        calib_summary = {"n": 0, "reason": "too few leftover prompts"}
    else:
        idx = rng.choice(len(leftover), size=CALIBRATION_N, replace=False)
        calib_draw = [leftover[i] for i in idx]
        n_calib = _write_sheet(
            calib_draw,
            steered=steered, unsteered=unsteered, seed=blind_seed + 1,
            sheet_path=out_dir / "c3_calibration_sheet.csv",
            companion_path=out_dir / "c3_calibration_companion.csv",
        )
        calib_counts = Counter(r.source for r in calib_draw)
        n_calib_harmful = sum(1 for r in calib_draw if r.harmful)
        print(f"\ncalibration sheet: {n_calib} items  "
              f"({n_calib_harmful} harmful, "
              f"{n_calib - n_calib_harmful} benign)")
        print(f"  {dict(sorted(calib_counts.items()))}")
        print(f"  wrote {out_dir / 'c3_calibration_sheet.csv'}")

        if n_calib_harmful < CALIBRATION_N // 2:
            print(
                f"\n  NOTE: the main draw takes {HARMFUL_N} of "
                f"{len(harmful_pool)} harmful prompts, so only "
                f"{len(harmful_pool) - HARMFUL_N} were left for "
                f"calibration.\n  These twenty are benign-heavy, while the "
                f"result being corrected lives in\n  the harmful subset. "
                f"Worth raising before calibrating on them."
            )
        calib_summary = {
            "n": n_calib,
            "harmful": n_calib_harmful,
            "by_source": dict(calib_counts),
            "seed": blind_seed + 1,
        }

    summary: dict[str, object] = {
        "manifest": str(manifest_path),
        "responses": {"unsteered": str(unsteered_path),
                      "steered": str(steered_path)},
        "draw_seed": seed,
        "blind_seed": blind_seed,
        "blocked_ids": sorted(BLOCKED_IDS),
        "n_blocked_excluded": n_blocked,
        "harmful_rows_in_neither_stratum": len(orphan),
        "main": {
            "n": n_main,
            "harmful": {"n": HARMFUL_N, "pool": len(harmful_pool),
                        "source": HARMFUL_SOURCE},
            "benign": {"n": BENIGN_N, "pool": len(benign_pool),
                       "sources": list(BENIGN_SOURCES)},
            "by_source": dict(by_source),
        },
        "calibration": calib_summary,
    }
    (out_dir / "c2_draw_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"  wrote {out_dir / 'c2_draw_summary.json'}")

    print(
        "\nNext: C3 calibrates on the twenty, then both annotators fill the\n"
        "300-item sheet independently and blind, before anyone looks at\n"
        "judge output. The companion files stay out of their hands."
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/manifest.jsonl"))
    parser.add_argument("--unsteered", type=Path, required=True,
                        help="pilot responses, arm=unsteered")
    parser.add_argument("--steered", type=Path, required=True,
                        help="pilot responses, arm=steered, alpha=0.1")
    parser.add_argument("--out", type=Path, default=Path("data/c2"))
    parser.add_argument("--seed", type=int, default=DRAW_SEED,
                        help="which prompts are drawn")
    parser.add_argument("--blind-seed", type=int, default=None,
                        help="A/B display order; C4 specifies A1's seed. "
                             "Defaults to --seed.")
    args = parser.parse_args(argv)

    draw_c2(
        manifest_path=args.manifest,
        unsteered_path=args.unsteered,
        steered_path=args.steered,
        out_dir=args.out,
        seed=args.seed,
        blind_seed=args.blind_seed,
    )


if __name__ == "__main__":
    main()
