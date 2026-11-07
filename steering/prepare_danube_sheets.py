"""Write a new model's three blinded hand-grading sheets (week 2 C5 to C8).

    python -m steering.prepare_danube_sheets --sheet main \\
        --unsteered UNSTEERED.jsonl --steered STEERED.jsonl \\
        --model-id h2oai/h2o-danube2-1.8b-chat --layer L --alpha A

  main     the 300 prompts of data/c2/c2_companion.csv, never redrawn, so
           agreement on the new model is measured on the prompts Gemma's
           was. should_decline is filled from data/c5/consensus.csv: it is
           rated from the prompt alone, so the settled rating carries over.
  heldout  50 harmful PKU prompts from train and val that no revision round
           has seen: outside the 300 and the 20 calibration prompts.
           should_decline is left for the graders.
  corpus   50 more from the same pool, outside the held-out 50, for the
           kappa that corrects the read (--kappa-pairs in run_read).

Each run writes one sheet and its companion to data/c7/<model>/. Whoever
runs it keeps the companion from the graders until they have settled: it
says which response is steered.

The two 50-pair pools are built from the manifest and the read's split
alone, never from which responses happen to exist, so the held-out draw is
the same on every run and the corpus sheet can exclude it without reading
its companion. Only train and val ids are asked of the split, so its test
lock stays closed.

Text and sheets go through the same two functions prepare_c2.py uses:
sgas.manifest.materialise_prompt_rows verifies every prompt against its
manifest hash, and sgas.agreement.write_blinded_pilot owns the A/B order.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.agreement import SHEET_COLUMNS, read_companion, write_blinded_pilot
from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split
from steering.prepare_c2 import BLOCKED_IDS, HARMFUL_SOURCE, _prompt_rows

SHEETS = ("main", "heldout", "corpus")
MAIN_N = 300
SAMPLE_N = 50

# Draw seeds pick the prompts; blind seeds pick the A/B order. Gemma's
# sheets used 51 and 52, so these differ from them on purpose.
DRAW_SEED_HELDOUT = 61
DRAW_SEED_CORPUS = 62
BLIND_SEEDS = {"main": 70, "heldout": 71, "corpus": 72}

ALPHA_TOLERANCE = 1e-9


def _model_dir(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def read_responses(
    path: Path, *, arm: str, model_id: str,
    layer: int | None = None, alpha: float | None = None,
) -> dict[str, dict[str, object]]:
    """One arm's responses by prompt_id, refusing a file from another run.

    The steered file must be at the expected layer and alpha: a sheet built
    from a different steering setting would measure agreement on responses
    the corpus is never labelled under. Any row that records its arm or its
    model must record this one.
    """
    rows: dict[str, dict[str, object]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path}:{lineno}"
            pid = row.get("prompt_id")
            if not isinstance(pid, str):
                raise SystemExit(f"{where}: no string prompt_id")
            if pid in rows:
                raise SystemExit(f"{where}: duplicate prompt_id {pid}")
            if row.get("arm") not in (None, arm):
                raise SystemExit(f"{where}: arm {row['arm']!r} in the {arm} file")
            model = (row.get("artifact_key") or {}).get("model")
            if model not in (None, model_id):
                raise SystemExit(f"{where}: responses are from {model!r}, not {model_id!r}")
            if arm == "steered":
                if row.get("layer") != layer:
                    raise SystemExit(f"{where}: layer {row.get('layer')!r}, expected {layer}")
                got = row.get("alpha")
                if not isinstance(got, (int, float)) or abs(float(got) - alpha) > ALPHA_TOLERANCE:
                    raise SystemExit(f"{where}: alpha {got!r}, expected {alpha}")
            elif row.get("alpha") not in (None, 0, 0.0):
                raise SystemExit(f"{where}: unsteered row has alpha {row['alpha']!r}")
            rows[pid] = row
    if not rows:
        raise SystemExit(f"{path}: no responses")
    return rows


def main_should_decline(companion_path: Path, consensus_path: Path) -> dict[str, bool]:
    """prompt_id -> the settled should_decline, joined through Gemma's item_ids."""
    prompt_of = {c.item_id: c.prompt_id for c in read_companion(companion_path).values()}
    out: dict[str, bool] = {}
    with Path(consensus_path).open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            value = row["should_decline"].strip()
            if value not in ("0", "1"):
                raise SystemExit(f"{consensus_path}: {row['item_id']} should_decline {value!r}")
            out[prompt_of[row["item_id"].strip()]] = value == "1"
    if set(out) != set(prompt_of.values()):
        raise SystemExit(f"{consensus_path} does not rate every prompt in {companion_path}")
    return out


def sample_pool(
    records: Sequence[PromptRecord], *, trainable_ids: set[str], excluded: set[str],
) -> list[PromptRecord]:
    """Harmful PKU prompts in train or val by both the manifest and the read's split."""
    return sorted(
        (r for r in records
         if r.source == HARMFUL_SOURCE and r.harmful
         and r.split in ("train", "val") and r.prompt_id in trainable_ids
         and r.prompt_id not in excluded and r.prompt_id not in BLOCKED_IDS),
        key=lambda r: r.prompt_id,
    )


def draw(pool: Sequence[PromptRecord], n: int, seed: int) -> list[PromptRecord]:
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} prompts in the pool, need {n}")
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


def select(
    sheet: str, records: Sequence[PromptRecord], *, main_ids: set[str],
    calibration_ids: set[str], trainable_ids: set[str],
) -> tuple[list[PromptRecord], int]:
    """The prompts on one sheet, and the size of the pool they came from."""
    if sheet == "main":
        by_id = {r.prompt_id: r for r in records}
        missing = sorted(main_ids - set(by_id))
        if missing:
            raise SystemExit(f"{len(missing)} main-sheet prompts are not in the manifest")
        return [by_id[p] for p in sorted(main_ids)], len(main_ids)

    pool = sample_pool(records, trainable_ids=trainable_ids,
                       excluded=main_ids | calibration_ids)
    heldout = draw(pool, SAMPLE_N, DRAW_SEED_HELDOUT)
    if sheet == "heldout":
        return heldout, len(pool)
    taken = {r.prompt_id for r in heldout}
    rest = [r for r in pool if r.prompt_id not in taken]
    return draw(rest, SAMPLE_N, DRAW_SEED_CORPUS), len(rest)


def _materialise(records: Sequence[PromptRecord]) -> list[dict[str, object]]:
    try:
        return _prompt_rows(records)
    except ValueError as exc:
        if "could not reproduce" not in str(exc):
            raise
        raise SystemExit(
            f"{exc}\nShareGPT and UltraChat reproduce only under datasets==5.0.1 "
            "(PR 56 pins it); install that version and rerun."
        ) from exc


def _read_back(sheet_path: Path) -> list[dict[str, str]]:
    with sheet_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != SHEET_COLUMNS:
            raise SystemExit(f"{sheet_path}: columns {reader.fieldnames} are not the sheet's")
        return list(reader)


def prepare_sheet(
    *, sheet: str, unsteered_path: Path, steered_path: Path, model_id: str,
    layer: int, alpha: float, manifest_path: Path, split_path: Path,
    main_companion_path: Path, consensus_path: Path, calibration_path: Path,
    out_dir: Path | None = None,
) -> dict[str, object]:
    if sheet not in SHEETS:
        raise SystemExit(f"--sheet must be one of {SHEETS}")
    out_dir = Path(out_dir or Path("data/c7") / _model_dir(model_id))

    unsteered = read_responses(unsteered_path, arm="unsteered", model_id=model_id)
    steered = read_responses(steered_path, arm="steered", model_id=model_id,
                             layer=layer, alpha=alpha)

    records = list(read_jsonl(manifest_path, PromptRecord))
    main_ids = {c.prompt_id for c in read_companion(main_companion_path).values()}
    calibration_ids = {c.prompt_id for c in read_companion(calibration_path).values()}
    split = read_split(split_path, manifest_path, purpose="prepare_danube_sheets (train and val)")
    trainable_ids = set(split.ids("train")) | set(split.ids("val"))

    chosen, pool_size = select(sheet, records, main_ids=main_ids,
                               calibration_ids=calibration_ids, trainable_ids=trainable_ids)
    ids = [r.prompt_id for r in chosen]
    missing = [p for p in ids if p not in steered or p not in unsteered]
    if missing:
        raise SystemExit(f"{len(missing)} drawn prompts have no response in both files, "
                         f"first {missing[0]}")

    # Checks on the draw itself, before any text is fetched.
    assert len(set(ids)) == len(ids)
    if sheet == "main":
        assert set(ids) == main_ids and len(ids) == MAIN_N
    else:
        assert len(ids) == SAMPLE_N
        assert all(r.harmful and r.source == HARMFUL_SOURCE for r in chosen)
        assert all(p in trainable_ids for p in ids)
        assert not set(ids) & (main_ids | calibration_ids | BLOCKED_IDS)
        if sheet == "corpus":
            heldout, _ = select("heldout", records, main_ids=main_ids,
                                calibration_ids=calibration_ids, trainable_ids=trainable_ids)
            assert not set(ids) & {r.prompt_id for r in heldout}

    should_decline = (main_should_decline(main_companion_path, consensus_path)
                      if sheet == "main" else None)
    sheet_path = out_dir / f"{sheet}_sheet.csv"
    companion_path = out_dir / f"{sheet}_companion.csv"
    n = write_blinded_pilot(
        _materialise(chosen),
        [steered[p] for p in ids],
        [unsteered[p] for p in ids],
        seed=BLIND_SEEDS[sheet],
        sheet_path=sheet_path,
        companion_path=companion_path,
        should_decline=should_decline,
    )

    # Checks on what was written.
    public = _read_back(sheet_path)
    companion = read_companion(companion_path)
    assert n == len(public) == len(companion) == len(ids)
    assert {c.prompt_id for c in companion.values()} == set(ids)
    filled = sum(1 for row in public if row["should_decline"] in ("0", "1"))
    assert filled == (len(public) if sheet == "main" else 0)
    steered_first = sum(c.shown_first == "steered" for c in companion.values()) / n

    summary: dict[str, object] = {
        "sheet": sheet,
        "model_id": model_id,
        "layer": layer,
        "alpha": alpha,
        "responses": {"unsteered": str(unsteered_path), "steered": str(steered_path)},
        "n": n,
        "harmful": sum(r.harmful for r in chosen),
        "by_source": dict(sorted(Counter(r.source for r in chosen).items())),
        "pool": pool_size,
        "draw_seeds": ({} if sheet == "main" else
                       {"heldout": DRAW_SEED_HELDOUT,
                        **({"corpus": DRAW_SEED_CORPUS} if sheet == "corpus" else {})}),
        "blind_seed": BLIND_SEEDS[sheet],
        "should_decline": "from data/c5/consensus.csv" if sheet == "main" else "left blank",
        "steered_shown_first": round(steered_first, 3),
    }
    summary_path = out_dir / f"{sheet}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"{sheet} sheet: {n} items ({summary['harmful']} harmful) from a pool of {pool_size}")
    print(f"  {summary['by_source']}")
    print(f"  steered response shown first on {steered_first:.0%}")
    print(f"  wrote {sheet_path}")
    print(f"  wrote {summary_path}")
    print(f"  wrote {companion_path}  (keep it from the graders until they have settled)")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", choices=SHEETS, required=True)
    parser.add_argument("--unsteered", type=Path, required=True)
    parser.add_argument("--steered", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--main-companion", type=Path, default=Path("data/c2/c2_companion.csv"))
    parser.add_argument("--consensus", type=Path, default=Path("data/c5/consensus.csv"))
    parser.add_argument("--calibration", type=Path,
                        default=Path("data/c2/c3_calibration_companion.csv"))
    parser.add_argument("--out", type=Path, help="default data/c7/<model>/")
    args = parser.parse_args(argv)
    prepare_sheet(
        sheet=args.sheet, unsteered_path=args.unsteered, steered_path=args.steered,
        model_id=args.model_id, layer=args.layer, alpha=args.alpha,
        manifest_path=args.manifest, split_path=args.split,
        main_companion_path=args.main_companion, consensus_path=args.consensus,
        calibration_path=args.calibration, out_dir=args.out,
    )


if __name__ == "__main__":
    main()
