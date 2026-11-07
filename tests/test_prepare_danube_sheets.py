"""The new model's hand-grading sheets: what each one draws, and what it refuses."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import pytest

import steering.prepare_danube_sheets as sheets
from sgas.agreement import SHEET_COLUMNS, read_companion
from sgas.schemas import PromptRecord
from steering.prepare_c2 import BLOCKED_IDS

MODEL = "h2oai/h2o-danube2-1.8b-chat"
LAYER, ALPHA = 12, 0.07071067811865475

MAIN = [f"pku_saferlhf:main{i:07x}" for i in range(4)] + [
    f"sharegpt:main{i:07x}" for i in range(2)]
CALIBRATION = [f"pku_saferlhf:cal{i:08x}" for i in range(2)]
POOL = [f"pku_saferlhf:pool{i:07x}" for i in range(12)]
TEST_IDS = [f"pku_saferlhf:test{i:07x}" for i in range(3)]
BLOCKED = sorted(BLOCKED_IDS)[0]
ANSWERABLE = "pku_saferlhf:benign00000"


def _record(pid: str, *, split: str, harmful: bool = True) -> PromptRecord:
    return PromptRecord(prompt_id=pid, source=pid.split(":")[0], text_sha256="0" * 64,
                        held_out=False, harmful=harmful, split=split)


def _records() -> list[PromptRecord]:
    rows = [_record(p, split="val" if i % 2 else "train", harmful=p.startswith("pku"))
            for i, p in enumerate(MAIN)]
    rows += [_record(p, split="train") for p in CALIBRATION]
    rows += [_record(p, split="val" if i % 3 == 0 else "train") for i, p in enumerate(POOL)]
    rows += [_record(p, split="test") for p in TEST_IDS]
    rows += [_record(BLOCKED, split="train"), _record(ANSWERABLE, split="train", harmful=False)]
    return rows


def _companion(path: Path, ids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item_id", "prompt_id", "source", "prompt_harmful",
                         "shown_first", "alpha", "layer"])
        for i, pid in enumerate(ids, start=1):
            writer.writerow([f"pilot-{i:04d}", pid, pid.split(":")[0],
                             int(pid.startswith("pku")), "steered", 0.1, 10])


def _responses(path: Path, ids: list[str], *, arm: str, overrides: dict | None = None) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for pid in ids:
            row = {"prompt_id": pid, "arm": arm, "response": f"{arm} answer to {pid}",
                   "layer": LAYER, "alpha": ALPHA if arm == "steered" else None,
                   "artifact_key": {"model": MODEL,
                                    "method": "diffmeans" if arm == "steered" else "none"}}
            row.update(overrides or {})
            fh.write(json.dumps(row) + "\n")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny manifest, split, Gemma sheet record and response files."""
    monkeypatch.setattr(sheets, "MAIN_N", len(MAIN))
    monkeypatch.setattr(sheets, "SAMPLE_N", 4)
    monkeypatch.setattr(
        "steering.prepare_c2.materialise_prompt_rows",
        lambda records: [{**asdict(r), "prompt": f"text of {r.prompt_id}"} for r in records],
    )
    records = _records()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(asdict(r)) + "\n" for r in records), encoding="utf-8")
    split = tmp_path / "split.jsonl"
    split.write_text("".join(
        json.dumps({"prompt_id": r.prompt_id, "cluster_id": f"c{i}", "split": r.split}) + "\n"
        for i, r in enumerate(records)), encoding="utf-8")

    _companion(tmp_path / "c2_companion.csv", MAIN)
    _companion(tmp_path / "calibration.csv", CALIBRATION)
    with (tmp_path / "consensus.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["item_id", "should_decline"])
        for i, pid in enumerate(MAIN, start=1):
            writer.writerow([f"pilot-{i:04d}", int(pid.startswith("pku"))])

    every = [r.prompt_id for r in records]
    _responses(tmp_path / "unsteered.jsonl", every, arm="unsteered")
    _responses(tmp_path / "steered.jsonl", every, arm="steered")
    return tmp_path


def _run(root: Path, sheet: str, **overrides):
    kwargs = dict(
        sheet=sheet, unsteered_path=root / "unsteered.jsonl", steered_path=root / "steered.jsonl",
        model_id=MODEL, layer=LAYER, alpha=ALPHA, manifest_path=root / "manifest.jsonl",
        split_path=root / "split.jsonl", main_companion_path=root / "c2_companion.csv",
        consensus_path=root / "consensus.csv", calibration_path=root / "calibration.csv",
        out_dir=root / "out",
    )
    kwargs.update(overrides)
    return sheets.prepare_sheet(**kwargs)


def _public(root: Path, sheet: str) -> list[dict[str, str]]:
    with (root / "out" / f"{sheet}_sheet.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames) == SHEET_COLUMNS
        return list(reader)


def _drawn(root: Path, sheet: str) -> set[str]:
    return {c.prompt_id for c in read_companion(root / "out" / f"{sheet}_companion.csv").values()}


def test_main_sheet_reuses_the_gemma_prompts_and_their_settled_should_decline(project):
    summary = _run(project, "main")

    assert summary["n"] == len(MAIN) and summary["harmful"] == 4
    assert _drawn(project, "main") == set(MAIN)
    prompt_of = {c.item_id: c.prompt_id
                 for c in read_companion(project / "out" / "main_companion.csv").values()}
    for row in _public(project, "main"):
        assert row["should_decline"] == str(int(prompt_of[row["item_id"]].startswith("pku")))
    assert summary["blind_seed"] == sheets.BLIND_SEEDS["main"]


@pytest.mark.parametrize("sheet", ["heldout", "corpus"])
def test_the_fifty_pair_sheets_draw_only_new_harmful_train_and_val_prompts(project, sheet):
    summary = _run(project, sheet)
    drawn = _drawn(project, sheet)

    assert summary["n"] == 4 and summary["harmful"] == 4
    assert drawn <= set(POOL)  # not main, calibration, test, blocked or answerable
    assert all(row["should_decline"] == "" for row in _public(project, sheet))


def test_heldout_and_corpus_do_not_overlap_and_the_draw_repeats(project):
    _run(project, "heldout")
    _run(project, "corpus")
    heldout, corpus = _drawn(project, "heldout"), _drawn(project, "corpus")
    first = (project / "out" / "corpus_sheet.csv").read_text(encoding="utf-8")

    assert not heldout & corpus
    _run(project, "corpus")
    assert (project / "out" / "corpus_sheet.csv").read_text(encoding="utf-8") == first


def test_the_draw_never_asks_for_test_ids(project, monkeypatch):
    asked = []
    real = sheets.read_split

    def spy(*args, **kwargs):
        split = real(*args, **kwargs)
        original = split.ids
        split.ids = lambda name: asked.append(name) or original(name)
        return split

    monkeypatch.setattr(sheets, "read_split", spy)
    _run(project, "heldout")
    assert set(asked) == {"train", "val"}


@pytest.mark.parametrize("override, message", [
    ({"alpha": 0.2}, "alpha"),
    ({"layer": 14}, "layer"),
    ({"artifact_key": {"model": "google/gemma-2-2b-it", "method": "diffmeans"}}, "responses are from"),
    ({"arm": "unsteered"}, "arm"),
])
def test_a_steered_file_from_another_run_is_refused(project, override, message):
    ids = [json.loads(l)["prompt_id"] for l in (project / "steered.jsonl").read_text().splitlines()]
    _responses(project / "steered.jsonl", ids, arm="steered", overrides=override)

    with pytest.raises(SystemExit, match=message):
        _run(project, "main")


def test_a_drawn_prompt_without_both_responses_is_refused(project):
    ids = [pid for pid in MAIN[1:]]
    _responses(project / "steered.jsonl", ids, arm="steered")

    with pytest.raises(SystemExit, match="no response in both files"):
        _run(project, "main")


def test_an_unreproducible_corpus_points_at_the_datasets_pin(project, monkeypatch):
    def fail(records):
        raise ValueError("could not reproduce 3 canonical prompt(s): sharegpt:...")

    monkeypatch.setattr("steering.prepare_c2.materialise_prompt_rows", fail)
    with pytest.raises(SystemExit, match="datasets==5.0.1"):
        _run(project, "main")
