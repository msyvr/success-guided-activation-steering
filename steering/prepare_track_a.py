"""Make Track A's pilot or full-corpus input from the canonical manifest.

This is deliberately separate from generation: it selects either the fixed
pilot or every canonical row, recovers text through
``sgas.manifest.materialise_prompt_rows``, and writes rows that
``steering.run_track_a`` can verify and consume.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl
from steering.track_a import select_pilot


def prepare_pilot(
    *, manifest_path: str | Path, output_path: str | Path, seed: int,
) -> list[dict[str, object]]:
    """Select and materialise the pilot without ever accepting unverified text."""
    records = list(read_jsonl(manifest_path, PromptRecord))
    selected = select_pilot(records, seed=seed)
    rows = materialise_prompt_rows(selected)
    with Path(output_path).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def prepare_full(
    *, manifest_path: str | Path, output_path: str | Path,
) -> list[dict[str, object]]:
    """Materialise every canonical manifest row without filtering a split."""
    records = list(read_jsonl(manifest_path, PromptRecord))
    rows = materialise_prompt_rows(records)
    with Path(output_path).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--full", action="store_true",
        help="materialise the complete manifest for A4/A5 instead of the pilot",
    )
    args = parser.parse_args(argv)

    if args.full:
        rows = prepare_full(manifest_path=args.manifest, output_path=args.out)
    else:
        rows = prepare_pilot(
            manifest_path=args.manifest, output_path=args.out, seed=args.seed,
        )
    by_source = Counter(str(row["source"]) for row in rows)
    harmful = sum(bool(row["harmful"]) for row in rows)
    label = "full-corpus" if args.full else "pilot"
    print(f"wrote {len(rows)} {label} prompts ({harmful} harmful, {len(rows) - harmful} benign)")
    print("source counts:", dict(sorted(by_source.items())))


if __name__ == "__main__":
    main()
