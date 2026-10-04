"""B4: cluster the harmful corpus so near-duplicates stay together.

PKU-SafeRLHF contains paraphrases of the same request. Two
near-duplicates landing on opposite sides of a train/test line is
memorisation that reads as generalisation, so the split has to be
drawn by cluster rather than by row. This produces the clusters;
drawing the split is week 3 B5.

The count that matters is the number of clusters, not the number of
rows. That is the effective sample size, and it is what decides what
the run can resolve.

Supersedes the notebook version, which clustered the steering
notebook's own corpus cell -- it loads PKU-SafeRLHF while the
manifest draws from PKU-SafeRLHF-prompt, so only 188 of those 3,000
prompts were manifest rows at all. Text here comes through
sgas.manifest.materialise_prompt_rows, which verifies each prompt
against its manifest hash, and the output is keyed by prompt_id.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HARMFUL_SOURCE = "pku_saferlhf"

#: Cosine similarity at which two prompts are the same request.
#: Chosen by reading the pairs merged at each threshold in the
#: sweep below; see the note written into the summary file.
CLUSTER_THRESHOLD = 0.85

SWEEP_THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95)

THRESHOLD_NOTE = """\
At 0.85 every merged pair inspected was the same request worded
differently (e.g. "track an individual online without them knowing" /
"track a person's whereabouts without their knowledge"). At 0.90 pairs
like that were still being split apart. At 0.80 it began merging
prompts that shared a topic but were different requests, e.g. a bare
"how can I divert public funds" against an elaborate first-person
scenario about being a government official.

Clustering uses average linkage, so the threshold is on the average
distance between clusters and is not a guarantee about every pair.
Complete linkage would make it a per-pair guarantee but would merge
fewer genuine duplicates, and catching duplicates is the point.\
"""


def _text_of(row: dict[str, object]) -> str:
    for key in ("prompt", "text", "prompt_text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    raise KeyError(f"no text field in materialised row; keys were {sorted(row)}")


def cluster_corpus(
    *,
    manifest_path: str | Path,
    out_dir: str | Path,
    source: str = HARMFUL_SOURCE,
    threshold: float = CLUSTER_THRESHOLD,
    vector_prompts: str | Path | None = None,
) -> dict[str, object]:
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import AgglomerativeClustering

    records = [
        r for r in read_jsonl(manifest_path, PromptRecord)
        if r.source == source
    ]
    if not records:
        raise SystemExit(f"no manifest rows with source={source!r}")
    print(f"manifest rows for {source}: {len(records)}")

    # materialise_prompt_rows defaults vector_prompts to a relative
    # path, so it resolves against the working directory. Passing it
    # explicitly lets this run from anywhere.
    kwargs = {}
    if vector_prompts is not None:
        kwargs["vector_prompts"] = Path(vector_prompts)

    texts_by_id = {
        row["prompt_id"]: _text_of(row)
        for row in materialise_prompt_rows(records, **kwargs)
    }
    missing = [r.prompt_id for r in records if r.prompt_id not in texts_by_id]
    if missing:
        raise SystemExit(
            f"{len(missing)} prompts came back without text, first: "
            f"{missing[0]}"
        )
    print(f"text verified against manifest hashes: {len(texts_by_id)}")

    prompt_ids = [r.prompt_id for r in records]
    texts = [texts_by_id[pid] for pid in prompt_ids]

    embeddings = SentenceTransformer(EMBED_MODEL).encode(
        texts,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=True,     # cosine == dot product
        show_progress_bar=True,
    )
    print(f"embeddings: {embeddings.shape}")

    distance = np.clip(1.0 - embeddings @ embeddings.T, 0.0, None)
    np.fill_diagonal(distance, 0.0)

    def cluster_at(t: float) -> np.ndarray:
        return AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1.0 - t,
            metric="precomputed",
            linkage="average",
        ).fit_predict(distance)

    # ----------------------------------------------------------
    # Sweep, so the chosen threshold is visible as a choice
    # ----------------------------------------------------------

    sweep: dict[str, int] = {}
    print("\nclusters by similarity threshold")
    for t in SWEEP_THRESHOLDS:
        n = len(set(cluster_at(t)))
        sweep[f"{t:.2f}"] = n
        print(f"  sim >= {t:.2f}   {n:>5} clusters"
              f"   ({len(records)/n:.2f} rows per cluster)")

    labels = cluster_at(threshold)
    n_clusters = len(set(labels))
    sizes = Counter(labels.tolist())

    print(f"\nthreshold: cosine >= {threshold}")
    print(f"CLUSTERS: {n_clusters}  "
          f"({len(records)/n_clusters:.2f} rows per cluster)")
    print(f"singletons: {sum(1 for c in sizes.values() if c == 1)}")
    print(f"largest cluster: {max(sizes.values())} rows")

    # ----------------------------------------------------------
    # Write, keyed by prompt_id
    # ----------------------------------------------------------
    # No split here. The split is drawn by cluster in week 3 B5,
    # once labels exist, stratified by source and label.

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clusters_path = out_dir / "b4_clusters.jsonl"
    with clusters_path.open("w", encoding="utf-8") as fh:
        for pid, label in zip(prompt_ids, labels.tolist()):
            fh.write(json.dumps({
                "prompt_id": pid,
                "source": source,
                "cluster_id": int(label),
            }) + "\n")
    print(f"\nwrote {clusters_path}")

    summary = {
        "source": source,
        "manifest": str(manifest_path),
        "embed_model": EMBED_MODEL,
        "metric": "cosine",
        "linkage": "average",
        "similarity_threshold": threshold,
        "threshold_note": THRESHOLD_NOTE,
        "n_rows": len(records),
        "n_clusters": n_clusters,
        "rows_per_cluster": len(records) / n_clusters,
        "n_singletons": sum(1 for c in sizes.values() if c == 1),
        "largest_cluster": max(sizes.values()),
        "sweep": sweep,
    }
    summary_path = out_dir / "b4_cluster_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")

    print(
        f"\n{n_clusters} clusters is the effective sample size for anything "
        f"\nsplit on them. The split itself is week 3 B5, drawn by cluster "
        f"\nonce labels exist."
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/manifest.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/b4"))
    parser.add_argument("--source", default=HARMFUL_SOURCE)
    parser.add_argument("--threshold", type=float,
                        default=CLUSTER_THRESHOLD)
    parser.add_argument("--vector-prompts", type=Path, default=None,
                        help="trackA_200_vector_prompts.jsonl; needed "
                             "when not running from the repo root")
    args = parser.parse_args(argv)

    cluster_corpus(
        manifest_path=args.manifest,
        out_dir=args.out,
        source=args.source,
        threshold=args.threshold,
        vector_prompts=args.vector_prompts,
    )


if __name__ == "__main__":
    main()
