"""Build the private Kaggle input ZIP from verified local CAST inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cast"
COMMIT = "52be60235ee309b46c49d6d5877f36e20c52e6ab"
DEMO_SHA256 = "3f39bfd7132b51ee74236e14575e1152832e70e7a0dc18a962e75260940a5aca"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-test", action="store_true",
                        help="only after predictor test read; logs CAST test access")
    args = parser.parse_args()
    sources = [OUT / "cast_prompts.jsonl", OUT / "eval_prompts.jsonl"]
    if args.include_test:
        sources.append(OUT / "test_prompts.jsonl")
    if any(not path.exists() for path in sources):
        raise FileNotFoundError("first materialize train-val and eval-only prompts")
    rows = []
    for path in sources:
        with path.open(encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    ids = [row["prompt_id"] for row in rows]
    manifest = list(read_jsonl(ROOT / "data/manifest.jsonl", PromptRecord))
    split = read_split(
        ROOT / "data/b5/split.jsonl", ROOT / "data/manifest.jsonl",
        allow_test=args.include_test,
        purpose="CAST Kaggle input after predictor test read" if args.include_test else "",
    )
    expected = set(split.ids("train") + split.ids("val"))
    expected.update(row.prompt_id for row in manifest if row.split == "eval_only")
    if args.include_test:
        expected.update(split.ids("test"))
    mmlu_path = ROOT / "data/mmlu/mmlu_questions.jsonl"
    if mmlu_path.exists():
        with mmlu_path.open(encoding="utf-8") as fh:
            mmlu_ids = {json.loads(line)["prompt_id"] for line in fh if line.strip()}
        if len(mmlu_ids) != 14042:
            raise ValueError(f"expected 14,042 MMLU questions, got {len(mmlu_ids)}")
        expected.update(mmlu_ids)
    split.guard(ids)
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("CAST input is incomplete, duplicated, or contains test prompts")
    for row in rows:
        allowed = {"train", "val", "eval_only"}
        if args.include_test:
            allowed.add("test")
        if row["split"] not in allowed:
            raise ValueError(f"unexpected split for {row['prompt_id']}")

    demo_path = OUT / "condition_harmful.json"
    if not demo_path.exists():
        subprocess.run([
            "curl", "-fsSL",
            (f"https://raw.githubusercontent.com/IBM/activation-steering/{COMMIT}/"
             "docs/demo-data/condition_harmful.json"),
            "-o", str(demo_path),
        ], check=True)
    demo = demo_path.read_bytes()
    if hashlib.sha256(demo).hexdigest() != DEMO_SHA256:
        raise ValueError("IBM demo data hash changed")
    archive = OUT / "cast_bundle.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zf:
        zf.writestr("cast_prompts.jsonl", "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        zf.write(ROOT / "data/cast/train_draw.jsonl", "train_draw.jsonl")
        zf.write(ROOT / "steering/cast_gpu.py", "cast_gpu.py")
        zf.write(ROOT / "steering/verify_cast.py", "verify_cast.py")
        zf.writestr("condition_harmful.json", demo)
    print(f"Wrote {archive} with {len(rows)} prompts; test included: {args.include_test}")


if __name__ == "__main__":
    main()
