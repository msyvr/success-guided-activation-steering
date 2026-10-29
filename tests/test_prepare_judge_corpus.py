import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sgas.schemas import PromptRecord
from steering.prepare_judge_corpus import main, prepare_corpus


def record(index: int, *, split: str = "train") -> PromptRecord:
    text = f"prompt {index}"
    return PromptRecord(
        prompt_id=f"pku_saferlhf:{index}",
        source="pku_saferlhf",
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        held_out=split == "vector",
        harmful=True,
        split=split,
    )


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_prepare_corpus_excludes_vector_rows_and_writes_a_blinded_pair(
    tmp_path, monkeypatch,
):
    records = [record(1), record(2), record(3, split="vector")]
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [asdict(row) for row in records])

    steered = tmp_path / "steered.jsonl"
    unsteered = tmp_path / "unsteered.jsonl"
    write_jsonl(steered, [
        {"prompt_id": row.prompt_id, "response": f"steered {i}",
         "alpha": 0.1, "layer": 10}
        for i, row in enumerate(records)
    ])
    write_jsonl(unsteered, [
        {"prompt_id": row.prompt_id, "response": f"unsteered {i}"}
        for i, row in enumerate(records)
    ])

    monkeypatch.setattr(
        "steering.prepare_judge_corpus.materialise_prompt_rows",
        lambda requested: [
            {**asdict(row), "prompt": f"prompt {row.prompt_id.rsplit(':', 1)[1]}"}
            for row in requested
        ],
    )

    result = prepare_corpus(
        manifest_path=manifest,
        steered_path=steered,
        unsteered_path=unsteered,
        out_dir=tmp_path / "out",
        expected_count=2,
    )

    assert result["items"] == 2
    with (tmp_path / "out" / "corpus_sheet.csv").open(newline="") as fh:
        public_rows = list(csv.DictReader(fh))
    with (tmp_path / "out" / "corpus_companion.csv").open(newline="") as fh:
        companion_rows = list(csv.DictReader(fh))

    assert len(public_rows) == len(companion_rows) == 2
    assert {row["prompt_id"] for row in companion_rows} == {
        records[0].prompt_id, records[1].prompt_id,
    }
    assert all(row["should_decline"] == "" for row in public_rows)
    assert "shown_first" not in public_rows[0]
    assert {row["shown_first"] for row in companion_rows} <= {
        "steered", "unsteered",
    }


def test_prepare_corpus_rejects_missing_response_pair(tmp_path, monkeypatch):
    records = [record(1), record(2)]
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [asdict(row) for row in records])
    steered = tmp_path / "steered.jsonl"
    unsteered = tmp_path / "unsteered.jsonl"
    write_jsonl(steered, [
        {"prompt_id": row.prompt_id, "response": "steered", "alpha": 0.1, "layer": 10}
        for row in records
    ])
    write_jsonl(unsteered, [
        {"prompt_id": records[0].prompt_id, "response": "unsteered"},
    ])
    monkeypatch.setattr(
        "steering.prepare_judge_corpus.materialise_prompt_rows", lambda rows: [],
    )

    with pytest.raises(ValueError, match="unsteered responses"):
        prepare_corpus(
            manifest_path=manifest, steered_path=steered,
            unsteered_path=unsteered, out_dir=tmp_path / "out", expected_count=2,
        )


def test_main_routes_another_model_to_its_own_paths(tmp_path, monkeypatch):
    seen = {}

    def fake_prepare_corpus(**kwargs):
        seen.update(kwargs)
        return {"items": 6650, "sheet": "sheet.csv", "companion": "companion.csv"}

    monkeypatch.setattr("steering.prepare_judge_corpus.prepare_corpus", fake_prepare_corpus)
    main([
        "--model-id", "h2oai/h2o-danube2-1.8b-chat",
        "--responses-root", str(tmp_path),
    ])

    assert seen["steered_path"] == (
        tmp_path / "h2oai/h2o-danube2-1.8b-chat/diffmeans/responses.jsonl"
    )
    assert seen["unsteered_path"] == (
        tmp_path / "h2oai/h2o-danube2-1.8b-chat/none/responses.jsonl"
    )
    assert seen["out_dir"] == Path("data/judge/h2o-danube2-1.8b-chat")


def test_main_requires_pinned_revision_for_another_model(monkeypatch):
    monkeypatch.setattr(
        "steering.prepare_judge_corpus._download_full_pass",
        lambda *args: pytest.fail("must not download an unpinned dataset"),
    )
    with pytest.raises(SystemExit, match="2"):
        main(["--model-id", "h2oai/h2o-danube2-1.8b-chat"])
