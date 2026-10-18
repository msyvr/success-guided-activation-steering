"""M24: the near-neighbor threshold, set before any label exists.

    python -m steering.prepare_m24

The cluster split keeps paraphrases above B4's 0.85 threshold together,
and looser paraphrases below it can still cross the split. M24 measures
that: test AUROC for prompts with and without a training-set neighbor above
a similarity threshold. The threshold is fixed here, before any label exists:
the median, over the harmful (PKU) test prompts, of each one's highest cosine
similarity to any train prompt, so the two groups are equal in size.

Uses prompt text only -- no labels, no activations -- recovered through
sgas.manifest.materialise_prompt_rows and embedded with B4's model.

Writes to data/m24/:
  threshold.json       the threshold, how it was set, and the group sizes
  max_similarity.jsonl one row per PKU val and test prompt: highest similarity
                       to train and the train prompt it belongs to. The read
                       uses the val rows to test the pipeline, the test rows
                       for the read
  neighbor_pairs.csv   the twenty test prompts closest to the threshold with
                       their nearest train prompt, and an empty `kind` column
                       to fill with "paraphrase" or "same-topic"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split
from steering.prepare_b4 import EMBED_MODEL, _text_of

HARMFUL_SOURCE = "pku_saferlhf"
N_PAIRS = 20


def nearest_to_threshold(sims: dict[str, float], threshold: float, n: int) -> list[str]:
    """The n prompt ids whose similarity is closest to the threshold, ties by id."""
    return sorted(sims, key=lambda pid: (abs(sims[pid] - threshold), pid))[:n]


def prepare(
    *, manifest_path: Path, split_path: Path, out_dir: Path, vector_prompts: Path | None = None,
) -> dict[str, object]:
    from sentence_transformers import SentenceTransformer

    records = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}
    # Test prompt text is what M24 needs, before labels exist; no test
    # label or state is read here, and the lock's log records the read.
    split = read_split(split_path, manifest_path, allow_test=True,
                       log_path=out_dir / "test_text_reads.jsonl",
                       purpose="M24: test prompt text, for the neighbor threshold")
    train = split.ids("train")
    queries = {s: [p for p in split.ids(s) if records[p].source == HARMFUL_SOURCE]
               for s in ("val", "test")}

    wanted = [records[p] for p in train + queries["val"] + queries["test"]]
    kwargs = {"vector_prompts": vector_prompts} if vector_prompts is not None else {}
    text = {row["prompt_id"]: _text_of(row) for row in materialise_prompt_rows(wanted, **kwargs)}
    missing = [r.prompt_id for r in wanted if r.prompt_id not in text]
    if missing:
        raise SystemExit(f"{len(missing)} prompts came back without text, first {missing[0]}")

    model = SentenceTransformer(EMBED_MODEL)
    embed = lambda ids: model.encode([text[p] for p in ids], batch_size=128,  # noqa: E731
                                     convert_to_numpy=True, normalize_embeddings=True,
                                     show_progress_bar=True)
    train_emb = embed(train)

    rows: list[dict[str, object]] = []
    best: dict[str, dict[str, float]] = {}
    for s, ids in queries.items():
        sims = embed(ids) @ train_emb.T          # cosine, embeddings normalised
        nearest = sims.argmax(axis=1)
        best[s] = {}
        for pid, j, row in zip(ids, nearest, sims):
            best[s][pid] = float(row[j])
            rows.append({"prompt_id": pid, "split": s, "max_similarity": float(row[j]),
                         "nearest_train_id": train[j]})

    threshold = float(np.median(list(best["test"].values())))
    above = {s: sum(v > threshold for v in best[s].values()) for s in best}
    summary = {
        "set": "before any label exists",
        "rule": "median over pku_saferlhf test prompts of each one's highest cosine "
                "similarity to any train prompt; 'with a neighbor' is strictly above it",
        "embed_model": EMBED_MODEL,
        "train_prompts": len(train),
        "threshold": threshold,
        "groups": {s: {"with": above[s], "without": len(best[s]) - above[s]} for s in best},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "threshold.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "max_similarity.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    nearest_of = {r["prompt_id"]: r["nearest_train_id"] for r in rows}
    with (out_dir / "neighbor_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["test_prompt_id", "train_prompt_id", "similarity",
                                                "test_prompt", "train_prompt", "kind", "note"])
        writer.writeheader()
        for pid in nearest_to_threshold(best["test"], threshold, N_PAIRS):
            tid = nearest_of[pid]
            writer.writerow({"test_prompt_id": pid, "train_prompt_id": tid,
                             "similarity": f"{best['test'][pid]:.4f}", "test_prompt": text[pid],
                             "train_prompt": text[tid], "kind": "", "note": ""})
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/m24"))
    parser.add_argument("--vector-prompts", type=Path, default=None)
    args = parser.parse_args(argv)
    prepare(manifest_path=args.manifest, split_path=args.split, out_dir=args.out,
            vector_prompts=args.vector_prompts)


if __name__ == "__main__":
    main()
