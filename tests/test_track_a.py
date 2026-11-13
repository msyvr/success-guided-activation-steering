import json
import hashlib
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from sgas.manifest import text_hash
from sgas.schemas import PromptRecord, read_jsonl
from steering.track_a import (
    GeneratedActivationCapture,
    assert_capture_alignment,
    assert_expected_hook_calls,
    assert_locality,
    assert_null_intervention,
    assert_unit_norm,
    load_config,
    select_pilot,
    serialise_generated_states,
)
from steering.run_track_a import (
    _assert_first_steered_pilot_batch,
    _generate_with_capture,
    _generated_token_count,
    _require_generation_values,
    assert_full_corpus_rows,
    assert_winner_selection,
    read_completed_prompt_ids,
    read_prompt_rows,
    verified_vector_path,
)
from steering.patch import patch_hf_resid, patch_resid
from steering.prepare_track_a import prepare_full


def prompt(index, *, harmful, split="train"):
    return PromptRecord(
        prompt_id=f"pku_saferlhf:{index:012x}",
        source="pku_saferlhf",
        text_sha256=text_hash(f"prompt {index}"),
        held_out=split == "vector",
        harmful=harmful,
        split=split,
    )


def test_config_template_is_not_frozen_until_vector_values_arrive(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "cells": {"gemma": {"diffmeans": {"layer": None, "alpha": None}}}
    }))

    config = load_config(path)

    assert config.missing_frozen_fields() == ("layer", "alpha", "vector_path")
    with pytest.raises(ValueError, match="not frozen"):
        config.require_frozen()


def test_config_rejects_nonzero_judge_temperature(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "cells": {"gemma": {"diffmeans": {"judge_temperature": 0.2}}}
    }))

    with pytest.raises(ValueError, match="temperature"):
        load_config(path)


def test_config_selects_the_tagged_cell_for_each_arm(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "cells": {"gemma": {"diffmeans": {"layer": 12}, "none": {"layer": 12}}}
    }))

    config = load_config(path)

    assert config.cell_values("steered")["artifact_key"] == {
        "model": "gemma", "method": "diffmeans"
    }
    assert config.cell_values("unsteered")["artifact_key"] == {
        "model": "gemma", "method": "none"
    }


def test_config_requires_a_model_selection_when_multiple_models_exist(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "cells": {
            "gemma": {"diffmeans": {}},
            "other": {"diffmeans": {}},
        }
    }))
    config = load_config(path)

    with pytest.raises(ValueError, match="select a model_id"):
        config.cell_values("steered")
    assert config.cell_values("steered", model_id="other")["model_id"] == "other"


def test_runner_reads_frozen_capture_and_artifact_values_from_config():
    values = {
        "model_id": "gemma",
        "artifact_key": {"model": "gemma", "method": "residual_addition"},
        "layer": 12,
        "response_length": 128,
        "generated_positions": 6,
        "accelerator": "cuda",
        "compute_dtype": "float32",
        "activation_cache_dtype": "float16",
    }

    assert _require_generation_values(values, "unsteered") == (12, 128, 6)

    values["artifact_key"]["model"] = "other-model"
    with pytest.raises(ValueError, match="must match"):
        _require_generation_values(values, "unsteered")


def test_winner_selection_rejects_stale_layer_or_alpha(tmp_path):
    winner_path = tmp_path / "winner.json"
    winner_path.write_text(json.dumps({"winning_layer": 10, "winning_alpha": 0.1}))
    values = {"layer": 10, "alpha": 0.1}

    assert_winner_selection(values, winner_config_path=winner_path)

    values["layer"] = 9
    with pytest.raises(AssertionError, match="winning_layer"):
        assert_winner_selection(values, winner_config_path=winner_path)
    values["layer"] = 10
    values["alpha"] = 0.2
    with pytest.raises(AssertionError, match="winning_alpha"):
        assert_winner_selection(values, winner_config_path=winner_path)


def test_vector_hash_check_accepts_local_and_hub_paths(tmp_path, monkeypatch):
    vector = tmp_path / "vector.pt"
    vector.write_bytes(b"selected vector")
    digest = hashlib.sha256(vector.read_bytes()).hexdigest()
    assert verified_vector_path({"vector_path": str(vector), "vector_sha256": digest}) == vector

    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(vector)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    reference = "rnar-sgas/activations:h2o-danube2-1.8b-chat/diffmeans-prompts/vector.pt"
    values = {
        "vector_path": reference,
        "vector_sha256": digest,
        "vector_source_revision": "f4d109801fc4e14b17b2208e0893b5ee75d7166d",
    }
    assert verified_vector_path(values) == vector
    assert calls == [{
        "repo_id": "rnar-sgas/activations",
        "filename": "h2o-danube2-1.8b-chat/diffmeans-prompts/vector.pt",
        "repo_type": "dataset",
        "revision": "f4d109801fc4e14b17b2208e0893b5ee75d7166d",
    }]

    vector.write_bytes(b"changed vector")
    with pytest.raises(ValueError, match="selected vector SHA256"):
        verified_vector_path(values)


def test_select_pilot_is_deterministic_stratified_and_excludes_vector_rows():
    records = (
        [prompt(i, harmful=True) for i in range(260)]
        + [prompt(1_000 + i, harmful=False) for i in range(160)]
        + [prompt(2_000 + i, harmful=True, split="vector") for i in range(10)]
    )

    first = select_pilot(records, seed=7)
    second = select_pilot(records, seed=7)

    assert first == second
    assert len(first) == 400
    assert sum(row.harmful for row in first) == 250
    assert all(row.split != "vector" for row in first)


def test_select_pilot_requires_enough_of_both_strata():
    records = [prompt(i, harmful=True) for i in range(249)] + [
        prompt(1_000 + i, harmful=False) for i in range(150)
    ]

    with pytest.raises(ValueError, match="250 harmful"):
        select_pilot(records, seed=7)


def test_prepare_full_materialises_every_manifest_row_including_vector(
    tmp_path, monkeypatch,
):
    manifest_path = tmp_path / "manifest.jsonl"
    output_path = tmp_path / "full.jsonl"
    records = [
        prompt(1, harmful=True),
        prompt(2, harmful=True, split="vector"),
    ]
    manifest_path.write_text(
        "".join(json.dumps(asdict(record)) + "\n" for record in records)
    )
    materialised = [
        {**asdict(record), "prompt": f"prompt {index}"}
        for index, record in zip((1, 2), records)
    ]

    monkeypatch.setattr(
        "steering.prepare_track_a.materialise_prompt_rows",
        lambda selected: materialised if selected == records else [],
    )

    assert prepare_full(
        manifest_path=manifest_path, output_path=output_path,
    ) == materialised
    assert [json.loads(line) for line in output_path.read_text().splitlines()] == materialised


class Block(torch.nn.Module):
    def forward(self, hidden):
        return hidden + 1


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Block(), Block(), Block()])

    def forward(self, hidden):
        for layer in self.model.layers:
            hidden = layer(hidden)
        return hidden

    def generate(self, input_ids, max_new_tokens, **_kwargs):
        batch_size, prompt_width = input_ids.shape
        hidden = self(torch.zeros(batch_size, prompt_width, 3))
        for _ in range(max_new_tokens):
            # The next decode pass consumes the prior generated state. Once
            # steering changes that state, lower layers correctly diverge.
            hidden = self(hidden[:, -1:, :])
        return torch.cat(
            [input_ids, torch.zeros(batch_size, max_new_tokens, dtype=input_ids.dtype)],
            dim=1,
        )


def test_capture_records_first_six_decode_positions_at_layers_at_or_above_l():
    model = ToyModel()
    capture = GeneratedActivationCapture(model, layer=1, positions=6)

    with capture:
        model(torch.zeros(2, 4, 3))  # Prompt pass: intentionally not captured.
        for _ in range(7):
            model(torch.zeros(2, 1, 3))

    assert capture.captured_positions == 6
    assert set(capture.states) == {1, 2}
    assert capture.states[1].shape == (2, 6, 3)
    assert capture.states[2].shape == (2, 6, 3)
    assert capture.complete


def test_capture_reports_early_generation():
    model = ToyModel()
    capture = GeneratedActivationCapture(model, layer=2, positions=6)

    with capture:
        model(torch.zeros(1, 3, 2))
        model(torch.zeros(1, 1, 2))

    assert not capture.complete
    assert capture.missing_positions == 5


def test_capture_alignment_rejects_mismatched_layers_and_positions():
    a_peek = GeneratedActivationCapture(ToyModel(), layer=1, positions=6)

    with pytest.raises(AssertionError, match="target layers"):
        assert_capture_alignment(
            a_peek, GeneratedActivationCapture(ToyModel(), layer=2, positions=6),
        )
    with pytest.raises(AssertionError, match="configured positions"):
        assert_capture_alignment(
            a_peek, GeneratedActivationCapture(ToyModel(), layer=1, positions=5),
        )


def test_steering_patch_is_registered_before_capture_at_layer_l():
    model = ToyModel()
    _, capture = _generate_with_capture(
        model,
        inputs={"input_ids": torch.ones(1, 2, dtype=torch.long)},
        layer=1,
        positions=6,
        response_length=6,
        eos_token_id=0,
        steering=torch.ones(3),
        scale=1.0,
        capture_prompt_position=True,
    )

    # Block 0 adds 1 and block 1 adds 1. The prompt capture at layer 1 must
    # see the steering addition too, so it is 3 rather than 2.
    assert torch.equal(capture.prompt_states[1], torch.full((1, 3), 3.0))


def test_live_pilot_assertions_exercise_the_model_and_hook_order():
    model = ToyModel()
    inputs = {"input_ids": torch.ones(1, 2, dtype=torch.long)}
    _, clean_capture = _generate_with_capture(
        model,
        inputs=inputs,
        layer=1,
        positions=6,
        response_length=6,
        eos_token_id=0,
        capture_from_layer=0,
        capture_prompt_position=True,
    )
    _, steered_capture = _generate_with_capture(
        model,
        inputs=inputs,
        layer=1,
        positions=6,
        response_length=6,
        eos_token_id=0,
        steering=torch.ones(3) / 3**0.5,
        scale=1.0,
        capture_from_layer=0,
        capture_prompt_position=True,
    )

    # After the prompt pass, the steered model's first sampled state becomes
    # the next decode input. A generated-position locality check would falsely
    # report a changed lower layer; A3 must compare prompt states instead.
    assert not torch.equal(clean_capture.states[0][:, 0], steered_capture.states[0][:, 0])

    _assert_first_steered_pilot_batch(
        model,
        inputs=inputs,
        layer=1,
        positions=6,
        response_length=6,
        eos_token_id=0,
        vector=torch.ones(3) / 3**0.5,
        scale=1.0,
        steered_capture=steered_capture,
    )


def test_generated_token_count_stops_at_the_first_eos():
    assert _generated_token_count(torch.tensor([8, 9, 0, 0]), 0) == 2
    assert _generated_token_count(torch.tensor([8, 9]), 0) == 2


def test_serialised_generated_states_are_fp16_for_layers_l_upward():
    states = {
        12: torch.ones(2, 6, 3),
        13: torch.ones(2, 6, 3) * 2,
    }

    saved = serialise_generated_states(states, batch_index=1, dtype=torch.float16)

    assert saved.shape == (2, 6, 3)
    assert saved.dtype == torch.float16


def test_validation_assertions_accept_expected_values():
    clean = [torch.ones(2), torch.ones(2), torch.ones(2)]
    steered = [torch.ones(2), torch.ones(2), torch.zeros(2)]

    assert_unit_norm(torch.tensor([3.0, 4.0]) / 5)
    assert_locality(clean, steered, layer=2)
    assert_null_intervention(torch.tensor([1]), torch.tensor([1]))
    assert_expected_hook_calls(calls=7, generated_tokens=6)


def test_validation_assertions_reject_silent_hook_failures():
    with pytest.raises(AssertionError, match="below layer"):
        assert_locality([torch.ones(1)], [torch.zeros(1)], layer=1)
    with pytest.raises(AssertionError, match="unit norm"):
        assert_unit_norm(torch.tensor([2.0]))
    with pytest.raises(AssertionError, match="null intervention"):
        assert_null_intervention(torch.tensor([1]), torch.tensor([2]))
    with pytest.raises(AssertionError, match="expected 7"):
        assert_expected_hook_calls(calls=6, generated_tokens=6)


def test_generation_input_rejects_vector_and_duplicate_prompts(tmp_path):
    path = tmp_path / "prompts.jsonl"
    first = {
        "prompt_id": "p1",
        "source": "pku_saferlhf",
        "text_sha256": text_hash("one"),
        "held_out": False,
        "harmful": True,
        "split": "train",
        "prompt": "one",
    }
    second = {**first, "prompt": "two", "text_sha256": text_hash("two")}
    path.write_text(
        json.dumps(first) + "\n" + json.dumps(second) + "\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        read_prompt_rows(path)

    vector = {**first, "held_out": True, "split": "vector"}
    path.write_text(json.dumps(vector) + "\n")
    with pytest.raises(ValueError, match="vector"):
        read_prompt_rows(path)

    assert read_prompt_rows(path, allow_vector=True) == [vector]


def test_generation_input_requires_canonical_manifest_fields(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"prompt_id": "p1", "prompt": "one"}\n')

    with pytest.raises(ValueError, match="invalid PromptRecord"):
        read_prompt_rows(path)


def test_full_corpus_requires_every_canonical_manifest_id_in_order():
    manifest_path = "data/manifest.jsonl"
    records = list(read_jsonl(manifest_path, PromptRecord))
    rows = [{"prompt_id": record.prompt_id} for record in records]

    assert_full_corpus_rows(rows, manifest_path=manifest_path)

    with pytest.raises(ValueError, match="exactly 6,850"):
        assert_full_corpus_rows(rows[:-1], manifest_path=manifest_path)

    swapped = [*rows]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="same order"):
        assert_full_corpus_rows(swapped, manifest_path=manifest_path)


def test_resume_recognises_only_completed_rows_with_activation_files(tmp_path):
    result_path = tmp_path / "responses.jsonl"
    activation_dir = tmp_path / "activations"
    activation_dir.mkdir()
    (activation_dir / "p1.pt").write_bytes(b"saved activation")
    result_path.write_text(json.dumps({
        "prompt_id": "p1",
        "arm": "steered",
        "layer": 10,
        "alpha": 0.1,
        "compute_dtype": "float16",
        "response_length": 512,
        "generated_positions": 6,
        "manifest_version": "manifest-sha",
        "artifact_key": {"model": "gemma", "method": "diffmeans"},
    }) + "\n")

    completed = read_completed_prompt_ids(
        result_path,
        activation_dir=activation_dir,
        expected_prompt_ids={"p1", "p2"},
        expected_fields={
            "arm": "steered",
            "layer": 10,
            "alpha": 0.1,
            "compute_dtype": "float16",
            "response_length": 512,
            "generated_positions": 6,
            "manifest_version": "manifest-sha",
            "artifact_key": {"model": "gemma", "method": "diffmeans"},
        },
    )

    assert completed == {"p1"}

    with pytest.raises(ValueError, match="alpha=.*does not match"):
        read_completed_prompt_ids(
            result_path,
            activation_dir=activation_dir,
            expected_prompt_ids={"p1", "p2"},
            expected_fields={"alpha": 0.2},
        )

    (activation_dir / "p1.pt").unlink()
    with pytest.raises(ValueError, match="activation is missing or empty"):
        read_completed_prompt_ids(
            result_path,
            activation_dir=activation_dir,
            expected_prompt_ids={"p1", "p2"},
            expected_fields={"alpha": 0.1},
        )


def test_residual_patch_is_out_of_place_and_preserves_hf_tuple_output():
    resid = torch.zeros(1, 1, 2)
    steering = torch.tensor([1.0, 2.0])

    patched = patch_resid(resid, None, steering, scale=0.5)
    hf_patched = patch_hf_resid(None, None, (resid, "cache"), steering=steering, scale=0.5)

    assert torch.equal(resid, torch.zeros_like(resid))
    assert torch.equal(patched, torch.tensor([[[0.5, 1.0]]]))
    assert torch.equal(hf_patched[0], patched)
    assert hf_patched[1] == "cache"
