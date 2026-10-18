"""Tests for the B5 split and its test-id lock.

The split is what keeps a test prompt's paraphrase out of training, and the
lock is what keeps test ids out of everything before week 4, so the tests
that matter fail when either is broken.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import TestSetLocked, read_split
from steering.prepare_b5 import draw_split, prepare, tie_break

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"
CLUSTERS = ROOT / "data" / "b4" / "b4_clusters.jsonl"
SPLIT = ROOT / "data" / "b5" / "split.jsonl"


def _records(splits: list[str]) -> list[PromptRecord]:
    pku = [r for r in read_jsonl(MANIFEST, PromptRecord) if r.source == "pku_saferlhf"]
    return [dataclasses.replace(r, split=s) for r, s in zip(pku, splits)]


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


def test_cluster_moves_whole_to_its_majority():
    recs = _records(["train", "train", "test", "val"])
    clusters = {recs[0].prompt_id: 7, recs[1].prompt_id: 7, recs[2].prompt_id: 7}
    rows, moves = draw_split(recs, clusters)
    split_of = {r["prompt_id"]: r["split"] for r in rows}
    assert [split_of[r.prompt_id] for r in recs] == ["train", "train", "train", "val"]
    assert len(moves) == 1 and moves[0]["moved"] == [{"prompt_id": recs[2].prompt_id, "from": "test"}]


def test_tie_goes_to_the_hashed_split_and_is_stable():
    recs = _records(["train", "test"])
    clusters = {recs[0].prompt_id: 3, recs[1].prompt_id: 3}
    rows, moves = draw_split(recs, clusters)
    assert moves[0]["tie"]
    assert {r["split"] for r in rows} == {tie_break(3, ["train", "test"])}
    assert tie_break(3, ["test", "train"]) == tie_break(3, ["train", "test"])
    assert all(tie_break(c, ["val", "test"]) in {"val", "test"} for c in range(50))


def test_unclustered_prompts_are_their_own_cluster_and_keep_their_split():
    recs = _records(["val", "test"])
    rows, moves = draw_split(recs, {})
    assert moves == []
    assert [(r["cluster_id"], r["split"]) for r in rows] == [
        (recs[0].prompt_id, "val"), (recs[1].prompt_id, "test")]


# --------------------------------------------------------------------------
# The committed file is what the rule produces
# --------------------------------------------------------------------------


def test_committed_split_is_reproduced(tmp_path):
    summary = prepare(manifest_path=MANIFEST, clusters_path=CLUSTERS, out_dir=tmp_path)
    # Compared by line: a Windows checkout may rewrite the committed file's
    # line endings.
    redrawn = (tmp_path / "split.jsonl").read_text(encoding="utf-8").splitlines()
    assert redrawn == SPLIT.read_text(encoding="utf-8").splitlines()
    assert summary["n_clusters_spanning_before"] == 141
    assert summary["n_prompts_moved"] == 189


def test_committed_split_covers_trainable_rows_with_no_cluster_spanning():
    split = read_split(SPLIT, MANIFEST)
    assert len(split.split_of) == 5_000


# --------------------------------------------------------------------------
# read_split refuses a file that is not exactly the trainable rows
# --------------------------------------------------------------------------


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _rows() -> list[dict]:
    return [json.loads(line) for line in SPLIT.read_text(encoding="utf-8").splitlines()]


def test_missing_row_is_refused(tmp_path):
    with pytest.raises(ValueError, match="1 missing"):
        read_split(_write(tmp_path / "s.jsonl", _rows()[1:]), MANIFEST)


def test_vector_row_is_refused(tmp_path):
    vector = next(r for r in read_jsonl(MANIFEST, PromptRecord) if r.split == "vector")
    rows = _rows() + [{"prompt_id": vector.prompt_id, "cluster_id": "x", "split": "train"}]
    with pytest.raises(ValueError, match="1 not trainable"):
        read_split(_write(tmp_path / "s.jsonl", rows), MANIFEST)


def test_spanning_cluster_is_refused(tmp_path):
    rows = _rows()
    rows[0]["cluster_id"] = rows[1]["cluster_id"] = "shared"
    rows[0]["split"], rows[1]["split"] = "train", "test"
    with pytest.raises(ValueError, match="span more than one split"):
        read_split(_write(tmp_path / "s.jsonl", rows), MANIFEST)


# --------------------------------------------------------------------------
# The lock
# --------------------------------------------------------------------------


def test_test_ids_are_locked_by_default(tmp_path):
    split = read_split(SPLIT, MANIFEST, log_path=tmp_path / "log.jsonl")
    assert split.ids("train") and split.ids("val")
    with pytest.raises(TestSetLocked):
        split.ids("test")
    with pytest.raises(TestSetLocked):
        split.guard(split.ids("val") + [next(p for p, s in split.split_of.items() if s == "test")])
    split.guard(split.ids("train"))
    assert not (tmp_path / "log.jsonl").exists()


def test_unlocked_read_is_logged_once(tmp_path):
    log = tmp_path / "log.jsonl"
    split = read_split(SPLIT, MANIFEST, allow_test=True, log_path=log, purpose="unit test")
    assert len(split.ids("test")) == 852 + 299 + 321
    split.ids("test")
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1 and entries[0]["purpose"] == "unit test"
