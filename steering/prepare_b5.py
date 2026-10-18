"""B5: the split, drawn once, by cluster.

    python -m steering.prepare_b5

The manifest's split field was assigned per row, by a hash of each prompt
id, before B4 clustered the harmful corpus. That left 141 of B4's 2,670
pku_saferlhf clusters spanning more than one split, so 134 test prompts had
a near-duplicate in train or validation: memorisation that reads as
generalisation.

The rule, fixed before any training (M17, 17 Oct 2026):

  - a cluster that spans splits moves whole into the split holding most of
    its members;
  - a tie goes to whichever tied split a hash of the cluster's id picks, the
    way sgas.manifest.assign_split hashes prompt ids, so every run gives the
    same assignment;
  - every prompt outside those clusters keeps its manifest split.

That moves 189 prompts. Vector and eval-only rows keep their splits and are
not in the file. ShareGPT and UltraChat were never clustered, so each of
their prompts is its own cluster, named by its prompt id.

The split is written to data/b5/split.jsonl -- prompt_id, cluster_id,
split -- and the analysis reads that file in place of the manifest's split
field, which is now stale for the 189. The manifest is unchanged, so its
version hash still matches every run that recorded it.

Deviation from week 3 B5 as registered: the split is not stratified by
label, because the label depends on the primary model, which is not yet
chosen. Positives are reported per split once labels exist.

The shuffled-label control cannot catch the leak this fixes: a test prompt's
paraphrase in train carries a shuffled label too, so the control reads at
chance with or without it (B11). M24's similarity check measures what the
clusters missed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from sgas.manifest import SPLIT_FRACTIONS
from sgas.schemas import PromptRecord, read_jsonl

#: The splits a trainable row can carry, in assign_split's order. Ties are
#: broken over the tied splits in this order.
TRAINABLE_SPLITS: tuple[str, ...] = tuple(SPLIT_FRACTIONS)

RULE = (
    "A cluster spanning splits moves whole into the split holding most of "
    "its members. A tie goes to tied[floor(point * len(tied))], where tied "
    "lists the tied splits in the order train, val, test and point is the "
    "first 8 bytes of sha256('split:cluster:<b4 cluster id>') read as a "
    "big-endian integer over 2**64, as sgas.manifest.assign_split hashes "
    "prompt ids. Every other trainable prompt keeps its manifest split."
)
DEVIATION = (
    "Not stratified by label, as week 3 B5 registered, because the label "
    "depends on the primary model, which is not yet chosen. Positives are "
    "reported per split once labels exist."
)
SHUFFLE_NOTE = (
    "The shuffled-label control cannot detect this leak: a test prompt's "
    "paraphrase in train carries a shuffled label too, so it reads at chance "
    "with or without the leak (B11). M24's similarity check measures what "
    "the clusters missed."
)


def tie_break(cluster_id: int, tied: Sequence[str]) -> str:
    """Pick one of the tied splits by a hash of the cluster's id."""
    ordered = [s for s in TRAINABLE_SPLITS if s in tied]
    digest = hashlib.sha256(f"split:cluster:{cluster_id}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return ordered[int(point * len(ordered))]


def b4_cluster_key(cluster_id: int) -> str:
    return f"b4:{cluster_id}"


def draw_split(
    records: Sequence[PromptRecord], clusters: dict[str, int],
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Return the split rows, and one entry per cluster that moved.

    `clusters` maps prompt_id to its B4 cluster id; prompts absent from it
    are their own cluster.
    """
    trainable = [r for r in records if r.split in TRAINABLE_SPLITS]
    by_id = {r.prompt_id: r for r in trainable}
    unknown = sorted(set(clusters) - set(by_id))
    if unknown:
        raise ValueError(
            f"{len(unknown)} clustered prompts are not trainable manifest rows, "
            f"e.g. {unknown[0]}"
        )

    members: dict[int, list[str]] = defaultdict(list)
    for pid, cid in clusters.items():
        members[cid].append(pid)

    destination: dict[int, str] = {}
    moves: list[dict[str, object]] = []
    for cid in sorted(members):
        counts = Counter(by_id[pid].split for pid in members[cid])
        if len(counts) == 1:
            continue
        top = max(counts.values())
        tied = [s for s in TRAINABLE_SPLITS if counts.get(s) == top]
        dest = tied[0] if len(tied) == 1 else tie_break(cid, tied)
        destination[cid] = dest
        moves.append({
            "cluster_id": b4_cluster_key(cid),
            "members_by_split": {s: counts[s] for s in TRAINABLE_SPLITS if s in counts},
            "tie": len(tied) > 1,
            "to": dest,
            "moved": [
                {"prompt_id": pid, "from": by_id[pid].split}
                for pid in sorted(members[cid]) if by_id[pid].split != dest
            ],
        })

    rows = []
    for r in trainable:
        cid = clusters.get(r.prompt_id)
        if cid is None:
            rows.append({"prompt_id": r.prompt_id, "cluster_id": r.prompt_id, "split": r.split})
        else:
            rows.append({
                "prompt_id": r.prompt_id,
                "cluster_id": b4_cluster_key(cid),
                "split": destination.get(cid, r.split),
            })
    return rows, moves


def _counts(pairs: Sequence[tuple[str, str]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for (split, source), n in sorted(Counter(pairs).items()):
        out[split][source] = n
    return dict(out)


def _graded_pairs(companion_path: Path, split_of: dict[str, str],
                  manifest_split: dict[str, str]) -> dict[str, dict[str, int]]:
    with companion_path.open(newline="", encoding="utf-8") as fh:
        ids = [row["prompt_id"] for row in csv.DictReader(fh)]
    return {
        "manifest_split": dict(sorted(Counter(manifest_split[i] for i in ids).items())),
        "b5_split": dict(sorted(Counter(split_of.get(i, manifest_split[i]) for i in ids).items())),
    }


def prepare(
    *, manifest_path: Path, clusters_path: Path, out_dir: Path,
    companion_path: Path | None = None,
) -> dict[str, object]:
    records = list(read_jsonl(manifest_path, PromptRecord))
    clusters: dict[str, int] = {}
    with clusters_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                clusters[row["prompt_id"]] = int(row["cluster_id"])

    rows, moves = draw_split(records, clusters)
    source_of = {r.prompt_id: r.source for r in records}
    manifest_split = {r.prompt_id: r.split for r in records}
    split_of = {row["prompt_id"]: row["split"] for row in rows}

    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / "split.jsonl"
    with split_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    moved = [m for c in moves for m in c["moved"]]
    summary: dict[str, object] = {
        "drawn": "2026-10-17 rule (M17), drawn once",
        "manifest": manifest_path.as_posix(),
        "clusters": clusters_path.as_posix(),
        "rule": RULE,
        "deviation_from_b5": DEVIATION,
        "shuffled_label_control": SHUFFLE_NOTE,
        "singletons": "sharegpt and ultrachat were not clustered by B4; each "
                      "prompt is its own cluster, with its prompt_id as cluster_id",
        "n_rows": len(rows),
        "n_clusters": len({row["cluster_id"] for row in rows}),
        "n_clusters_spanning_before": len(moves),
        "n_tied": sum(1 for c in moves if c["tie"]),
        "n_prompts_moved": len(moved),
        "moved_by_direction": dict(sorted(Counter(
            f"{m['from']}->{split_of[m['prompt_id']]}" for m in moved).items())),
        "counts_before": _counts([(manifest_split[r["prompt_id"]], source_of[r["prompt_id"]]) for r in rows]),
        "counts_after": _counts([(r["split"], source_of[r["prompt_id"]]) for r in rows]),
        "cluster_moves": moves,
    }
    if companion_path is not None:
        summary["graded_validation_pairs"] = _graded_pairs(companion_path, split_of, manifest_split)
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {split_path} ({len(rows):,} rows)")
    print(f"{len(moves)} clusters spanned splits ({summary['n_tied']} tied); "
          f"{len(moved)} prompts moved")
    for split, by_source in summary["counts_after"].items():
        print(f"  {split:5s} " + "  ".join(f"{s} {n}" for s, n in by_source.items()))
    if companion_path is not None:
        print(f"graded validation pairs by split: {summary['graded_validation_pairs']}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--clusters", type=Path, default=Path("data/b4/b4_clusters.jsonl"))
    parser.add_argument("--companion", type=Path, default=Path("data/c2/c2_companion.csv"),
                        help="the 300 graded validation pairs, to count how many are test")
    parser.add_argument("--out", type=Path, default=Path("data/b5"))
    args = parser.parse_args(argv)
    prepare(manifest_path=args.manifest, clusters_path=args.clusters,
            out_dir=args.out, companion_path=args.companion)


if __name__ == "__main__":
    main()
