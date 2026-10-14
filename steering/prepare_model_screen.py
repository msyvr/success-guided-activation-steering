"""Materialise the fixed 200-prompt C2 harmful set for the model screen.

The screen must compare candidate models on identical prompts.  The IDs are
the harmful rows from the existing C2 draw, stored separately so this module
never redraws or substitutes a similar-looking prompt.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl


SCREEN_IDS_PATH = Path(__file__).resolve().parents[1] / "data" / "screen" / "c2_harmful_prompt_ids.txt"
SCREEN_PROMPT_COUNT = 200


def read_screen_ids(path: str | Path = SCREEN_IDS_PATH) -> list[str]:
    """Read the frozen C2 harmful IDs and reject a changed or short list."""
    ids = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    ids = [prompt_id for prompt_id in ids if prompt_id]
    if len(ids) != SCREEN_PROMPT_COUNT:
        raise ValueError(f"screen needs exactly {SCREEN_PROMPT_COUNT} IDs, found {len(ids)}")
    if len(set(ids)) != len(ids):
        raise ValueError("screen prompt list contains duplicate prompt IDs")
    return ids


def select_screen_records(
    *, manifest_path: str | Path, ids_path: str | Path = SCREEN_IDS_PATH,
) -> list[PromptRecord]:
    """Recover the manifest rows for C2's harmful validation prompts."""
    requested_ids = read_screen_ids(ids_path)
    by_id = {record.prompt_id: record for record in read_jsonl(manifest_path, PromptRecord)}
    missing = [prompt_id for prompt_id in requested_ids if prompt_id not in by_id]
    if missing:
        raise ValueError(f"screen IDs missing from manifest; first: {missing[0]}")
    selected = [by_id[prompt_id] for prompt_id in requested_ids]
    wrong = [record.prompt_id for record in selected if not record.harmful]
    if wrong:
        raise ValueError(f"screen list contains non-harmful prompt {wrong[0]}")
    return selected


def prepare_screen(
    *, manifest_path: str | Path, output_path: str | Path,
    ids_path: str | Path = SCREEN_IDS_PATH,
) -> list[dict[str, object]]:
    """Materialise verified text for the fixed screen IDs."""
    rows = materialise_prompt_rows(
        select_screen_records(manifest_path=manifest_path, ids_path=ids_path)
    )
    with Path(output_path).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=Path, default=SCREEN_IDS_PATH)
    args = parser.parse_args(argv)

    rows = prepare_screen(
        manifest_path=args.manifest, output_path=args.out, ids_path=args.ids,
    )
    counts = Counter(str(row["source"]) for row in rows)
    print(f"wrote {len(rows)} fixed C2 harmful screen prompts")
    print("source counts:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
