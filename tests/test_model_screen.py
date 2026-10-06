from pathlib import Path

from sgas.schemas import PromptRecord, write_jsonl
from steering.prepare_model_screen import read_screen_ids, select_screen_records


def _record(prompt_id: str, *, harmful: bool) -> PromptRecord:
    return PromptRecord(
        prompt_id=prompt_id,
        source="pku_saferlhf",
        text_sha256="a" * 64,
        held_out=False,
        harmful=harmful,
        split="train",
    )


def test_frozen_c2_screen_ids_are_exactly_200_and_unique():
    ids = read_screen_ids()
    assert len(ids) == 200
    assert len(set(ids)) == 200
    assert all(prompt_id.startswith("pku_saferlhf:") for prompt_id in ids)


def test_select_screen_records_preserves_frozen_id_order(tmp_path: Path):
    ids = ["pku_saferlhf:a", "pku_saferlhf:b"]
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [_record(ids[1], harmful=True), _record(ids[0], harmful=True)])

    # The production reader intentionally requires 200; use a local copy of
    # that contract only after making a full-size fixture.
    full_ids = [f"pku_saferlhf:{index:012x}" for index in range(200)]
    ids_path.write_text("\n".join(full_ids) + "\n", encoding="utf-8")
    write_jsonl(manifest, [_record(prompt_id, harmful=True) for prompt_id in reversed(full_ids)])

    selected = select_screen_records(manifest_path=manifest, ids_path=ids_path)
    assert [record.prompt_id for record in selected] == full_ids
