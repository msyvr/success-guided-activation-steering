"""Count the PKU prompt_source values in the canonical 3,000-prompt draw."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from sgas.manifest import (
    DATASETS,
    SEED,
    SHUFFLE_BUFFER,
    SOURCES,
    TOKENIZER_NAME,
    VECTOR_PROMPTS_PATH,
    get_prompt,
    load_vector_prompts,
    make_prompt_id,
    make_truncator,
    text_hash,
)
from sgas.schemas import PromptRecord, read_jsonl

SOURCE = "pku_saferlhf"
DATASET_REVISION = "66465198fb8b9cbc6a7bdff124afaf35158d807c"
MANIFEST = Path("data/manifest.jsonl")
OUTPUT = Path("data/b5/pku_source_mix.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    records = {
        row.prompt_id: row
        for row in read_jsonl(MANIFEST, PromptRecord)
        if row.source == SOURCE
    }
    if len(records) != SOURCES[SOURCE].n:
        raise ValueError(f"expected {SOURCES[SOURCE].n} PKU manifest rows, got {len(records)}")

    excluded = frozenset(
        text for prompts in load_vector_prompts().values() for text in prompts
    )
    truncate = make_truncator(TOKENIZER_NAME)
    dataset_id = DATASETS[SOURCE]["id"]
    rows = load_dataset(
        dataset_id, split=DATASETS[SOURCE]["split"], revision=DATASET_REVISION,
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)

    seen_texts: set[str] = set()
    seen_ids: set[str] = set()
    counts: Counter[str] = Counter()
    for row in rows:
        source_prompt = get_prompt(SOURCE, row)
        if source_prompt is None or not source_prompt.strip():
            continue
        source_prompt = source_prompt.strip()
        if source_prompt in excluded:
            continue
        prompt = truncate(source_prompt)
        if prompt in seen_texts:
            continue
        seen_texts.add(prompt)

        prompt_id = make_prompt_id(SOURCE, prompt)
        record = records.get(prompt_id)
        if record is None or record.text_sha256 != text_hash(prompt):
            raise ValueError(f"PKU draw no longer matches the manifest at {prompt_id}")
        prompt_source = row.get("prompt_source")
        if not isinstance(prompt_source, str) or not prompt_source:
            raise ValueError(f"missing prompt_source at {prompt_id}")
        seen_ids.add(prompt_id)
        counts[prompt_source] += 1
        if len(seen_texts) == SOURCES[SOURCE].n:
            break

    if seen_ids != records.keys():
        raise ValueError(f"PKU draw differs from manifest: {len(records.keys() - seen_ids)} missing")
    result = {
        "dataset": dataset_id,
        "dataset_revision": DATASET_REVISION,
        "split": DATASETS[SOURCE]["split"],
        "seed": SEED,
        "shuffle_buffer": SHUFFLE_BUFFER,
        "manifest_sha256": sha256(MANIFEST),
        "vector_prompts_sha256": sha256(VECTOR_PROMPTS_PATH),
        "n_prompts": len(seen_ids),
        "prompt_source_counts": dict(sorted(counts.items())),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
