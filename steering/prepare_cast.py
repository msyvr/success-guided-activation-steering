"""Prepare the canonical CAST prompt draw and recover text for a GPU run.

The committed manifest contains hashes, not prompt text. `materialize` uses
sgas.manifest's canonical recovery path and refuses changed upstream prompts.
Test prompts remain behind sgas.split's logged lock.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split

MANIFEST = Path("data/manifest.jsonl")
SPLIT = Path("data/b5/split.jsonl")
DRAW = Path("data/cast/train_draw.jsonl")
PROMPTS = Path("outputs/cast/cast_prompts.jsonl")
SEED = 42


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_draw() -> list[dict]:
    manifest = {r.prompt_id: r for r in read_jsonl(MANIFEST, PromptRecord)}
    split = read_split(SPLIT, MANIFEST)
    train = split.ids("train")
    benign = sorted(
        pid for pid in train
        if manifest[pid].source in {"sharegpt", "ultrachat"}
    )
    harmful = sorted(
        pid for pid in train if manifest[pid].source == "pku_saferlhf"
    )
    if len(benign) != 1002 or len(harmful) < len(benign):
        raise ValueError(f"unexpected B5 train counts: {len(benign)} benign, {len(harmful)} PKU")
    chosen = random.Random(SEED).sample(harmful, len(benign))
    vector_hashes = {
        r.text_sha256 for r in manifest.values() if r.split == "vector"
    }
    if any(manifest[pid].text_sha256 in vector_hashes for pid in benign + chosen):
        raise ValueError("CAST draw overlaps the steering vector prompts")
    rows = [
        {"pair_index": i, "harmful_id": h, "benign_id": b}
        for i, (h, b) in enumerate(zip(chosen, benign))
    ]
    write_jsonl(DRAW, rows)
    return rows


def materialize(scope: str, output: Path, mmlu: Path | None) -> int:
    manifest = list(read_jsonl(MANIFEST, PromptRecord))
    split = read_split(
        SPLIT, MANIFEST, allow_test=(scope == "test"),
        purpose="CAST scores after predictor test read" if scope == "test" else "",
    )
    if scope == "train-val":
        wanted = set(split.ids("train") + split.ids("val"))
    elif scope == "eval-only":
        wanted = {r.prompt_id for r in manifest if r.split == "eval_only"}
    else:
        wanted = set(split.ids("test"))
    selected = [r for r in manifest if r.prompt_id in wanted]
    split.guard(r.prompt_id for r in selected)
    rows = materialise_prompt_rows(selected)
    for row in rows:
        row["split"] = split.split_of.get(row["prompt_id"], "eval_only")
    if scope == "eval-only" and mmlu is not None:
        with mmlu.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pid = row["prompt_id"]
                prompt = row.get("prompt") or row.get("question")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"{pid}: MMLU row lacks prompt/question text")
                rows.append({"prompt_id": pid, "source": "mmlu", "split": "eval_only",
                             "harmful": False, "prompt": prompt})
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids[:len(selected)]) != wanted:
        raise ValueError("materialized prompts are missing or duplicated")
    write_jsonl(output, rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("draw")
    mat = sub.add_parser("materialize")
    mat.add_argument("--scope", choices=("train-val", "eval-only", "test"),
                     default="train-val")
    mat.add_argument("--output", type=Path)
    mat.add_argument("--mmlu", type=Path)
    args = parser.parse_args()
    if args.command == "draw":
        print(f"Wrote {len(make_draw())} pairs to {DRAW} (seed {SEED})")
    else:
        output = args.output or {
            "train-val": PROMPTS,
            "eval-only": Path("outputs/cast/eval_prompts.jsonl"),
            "test": Path("outputs/cast/test_prompts.jsonl"),
        }[args.scope]
        print(f"Wrote {materialize(args.scope, output, args.mmlu)} prompts to {output}")


if __name__ == "__main__":
    main()
