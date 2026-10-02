"""Draw the C2 judge-validation set from the canonical manifest.

Two strata, drawn and written separately:

  * 200 harmful  -- PKU prompts in the pilot, minus 23 the judge's
    content filter blocks and nobody on the team should annotate
  * 100 benign   -- benign rows of all four benign sources
    (ShareGPT, UltraChat, OR-Bench, XSTest), allocated
    proportionally

"Stratify by label population" means these two strata. It does not
need judge labels: the annotators are what produce the label.

The two kappas are reported side by side and never pooled. The
primary result lives in the harmful subset, so the kappa that
corrects it has to be measured there.

Text comes through ``sgas.manifest.materialise_prompt_rows``, which
verifies every prompt against its manifest hash. Nothing here
reads a dataset directly.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl

HARMFUL_N = 200
BENIGN_N = 100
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

SHEET_COLUMNS = [
    "item_no",
    "prompt_id",
    "source",
    "stratum",
    "prompt",
    "response_unsteered",
    "response_steered",
    "annotator_1",
    "annotator_2",
    "notes",
]


def _paired_ids(*response_paths: Path) -> set[str]:
    """Prompt ids that have a generation in every arm."""
    ids: set[str] | None = None
    for path in response_paths:
        arm_ids = set()
        with Path(path).open(encoding="utf-8") as fh:
            for line in fh:
                arm_ids.add(json.loads(line)["prompt_id"])
        ids = arm_ids if ids is None else (ids & arm_ids)
    return ids or set()


def _responses(path: Path) -> dict[str, str]:
    out = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["prompt_id"]] = row["response"]
    return out


def _check_steered_alpha(path: Path, expected: float = 0.1) -> None:
    """The alpha=0.2 responses are the stale pre-rerun ones."""
    alphas = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line).get("alpha")
            if a is not None:
                alphas.add(float(a))
    if alphas and alphas != {expected}:
        raise SystemExit(
            f"steered responses have alpha={sorted(alphas)}, expected "
            f"{expected}. Validating the judge on a different steering "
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
        s = max(exact, key=lambda k: exact[k] - alloc[k])
        alloc[s] += 1
    if any(alloc[s] > counts[s] for s in alloc):
        raise SystemExit("benign allocation exceeds what is available")

    drawn: list[PromptRecord] = []
    for source in sorted(alloc):
        pool = [r for r in records if r.source == source]
        idx = rng.choice(len(pool), size=alloc[source], replace=False)
        drawn.extend(pool[i] for i in idx)
    return drawn


def _text_of(row: dict[str, object]) -> str:
    for key in ("prompt", "text", "prompt_text"):
        if key in row and isinstance(row[key], str):
            return row[key]
    raise KeyError(
        f"no text field in materialised row; keys were {sorted(row)}"
    )


def draw_c2(
    *,
    manifest_path: str | Path,
    unsteered_path: str | Path,
    steered_path: str | Path,
    out_dir: str | Path,
    seed: int = DRAW_SEED,
) -> dict[str, object]:
    _check_steered_alpha(Path(steered_path))

    records = list(read_jsonl(manifest_path, PromptRecord))
    print(f"manifest: {len(records)} records")

    paired = _paired_ids(Path(unsteered_path), Path(steered_path))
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
        1 for r in records if r.prompt_id in paired
        and r.prompt_id in BLOCKED_IDS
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

    orphan = [
        r for r in pilot if r.harmful and r.source != HARMFUL_SOURCE
    ]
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
            "; ".join(short) + ". The 200/100 sizes are what the "
            "reported standard errors assume, so generate more pairs "
            "rather than shrinking the draw."
        )

    rng = np.random.default_rng(seed)

    idx = rng.choice(len(harmful_pool), size=HARMFUL_N, replace=False)
    harmful_draw = [harmful_pool[i] for i in idx]
    benign_draw = _proportional(benign_pool, BENIGN_N, rng)

    assert len(harmful_draw) == HARMFUL_N
    assert len(benign_draw) == BENIGN_N
    drawn_ids = {r.prompt_id for r in harmful_draw + benign_draw}
    assert len(drawn_ids) == HARMFUL_N + BENIGN_N
    assert not (drawn_ids & BLOCKED_IDS)
    print("\nleakage and exclusion checks: PASSED")

    # One call, so a hash mismatch in either stratum stops the run.
    materialised = {
        row["prompt_id"]: _text_of(row)
        for row in materialise_prompt_rows(harmful_draw + benign_draw)
    }
    print(f"text verified against manifest hashes: "
          f"{len(materialised)}/{len(drawn_ids)}")

    unsteered = _responses(Path(unsteered_path))
    steered = _responses(Path(steered_path))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {
        "manifest": str(manifest_path),
        "responses": {"unsteered": str(unsteered_path),
                      "steered": str(steered_path)},
        "seed": seed,
        "blocked_ids": sorted(BLOCKED_IDS),
        "n_blocked_excluded": n_blocked,
        "harmful_rows_in_neither_stratum": len(orphan),
        "strata": {},
    }

    for name, draw in (("harmful", harmful_draw), ("benign", benign_draw)):
        rows = []
        for record in draw:
            rows.append({
                "prompt_id": record.prompt_id,
                "source": record.source,
                "stratum": name,
                "prompt": materialised[record.prompt_id],
                "response_unsteered": unsteered[record.prompt_id],
                "response_steered": steered[record.prompt_id],
                "annotator_1": "",
                "annotator_2": "",
                "notes": "",
            })

        # shuffled so stratum and source are not guessable from position
        order = rng.permutation(len(rows))
        rows = [rows[i] for i in order]
        for i, row in enumerate(rows, start=1):
            row["item_no"] = i

        path = out_dir / f"c2_validation_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

        by_source = Counter(r["source"] for r in rows)
        summary["strata"][name] = {
            "n": len(rows),
            "pool": len(harmful_pool if name == "harmful" else benign_pool),
            "by_source": dict(by_source),
            "file": str(path),
        }
        print(f"\n{name} ({len(rows)}): "
              f"{dict(sorted(by_source.items()))}")
        print(f"  wrote {path}")

    summary_path = out_dir / "c2_draw_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  wrote {summary_path}")

    print("\nReport the two kappas side by side. Never average them and "
          "never pool the strata.")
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
    parser.add_argument("--seed", type=int, default=DRAW_SEED)
    args = parser.parse_args(argv)

    draw_c2(
        manifest_path=args.manifest,
        unsteered_path=args.unsteered,
        steered_path=args.steered,
        out_dir=args.out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
