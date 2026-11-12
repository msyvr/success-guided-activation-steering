"""Tests for the read's helper scripts that need no network."""

from __future__ import annotations

from steering.build_read_features import index_by_id
from steering.prepare_m24 import nearest_to_threshold


def test_files_match_prompt_ids_by_text_hash():
    ids = {"pku_saferlhf:0a1b2c3d4e5f", "sharegpt:0a1b2c3d4e5f", "ultrachat:ffffffffffff"}
    paths = ["d/pku_saferlhf:0a1b2c3d4e5f.pt", "d/sharegpt_0a1b2c3d4e5f.pt",
             "d/ultrachat-ffffffffffff.pt", "d/final_steering_vector_layer10.pt"]
    assert index_by_id(paths, ids) == {
        "pku_saferlhf:0a1b2c3d4e5f": "d/pku_saferlhf:0a1b2c3d4e5f.pt",
        "sharegpt:0a1b2c3d4e5f": "d/sharegpt_0a1b2c3d4e5f.pt",
        "ultrachat:ffffffffffff": "d/ultrachat-ffffffffffff.pt",
    }


def test_pairs_nearest_the_threshold_are_picked_by_distance_then_id():
    sims = {"a": 0.5, "b": 0.75, "c": 0.25, "d": 0.875, "e": 0.375}
    # e is 0.125 away; b and c tie at 0.25 and go by id
    assert nearest_to_threshold(sims, 0.5, 4) == ["a", "e", "b", "c"]


# --------------------------------------------------------------------------
# The model is a setting (the dry run on Danube)
# --------------------------------------------------------------------------

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from sgas.read import ArrayFeatures
from sgas.schemas import DANUBE, GEMMA, MODEL_SHAPES, PromptRecord
from steering import build_read_features as brf


def test_random_features_take_the_models_depth_and_keep_gemmas_by_default():
    gemma = ArrayFeatures.random(["p"], d=4)
    danube = ArrayFeatures.random(["p"], model=DANUBE, d=4)

    assert gemma.n_layers == 26 and gemma.gen_layers == list(range(10, 26))
    assert danube.n_layers == 24 and danube.gen_layers == list(range(10, 24))
    assert MODEL_SHAPES[DANUBE].d_model == 2560


def _tiny_split(tmp_path):
    rows = [PromptRecord(prompt_id=f"pku_saferlhf:{i:012x}", source="pku_saferlhf",
                         text_sha256="0" * 64, held_out=False, harmful=True,
                         split=("train", "val", "test")[i % 3]) for i in range(6)]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows), encoding="utf-8")
    split = tmp_path / "split.jsonl"
    split.write_text("".join(json.dumps({"prompt_id": r.prompt_id, "cluster_id": f"c{i}",
                                         "split": r.split}) + "\n"
                             for i, r in enumerate(rows)), encoding="utf-8")
    return manifest, split, [r.prompt_id for r in rows if r.split != "test"]


def _vector_file(tmp_path, d):
    import torch
    path = tmp_path / "v.pt"
    torch.save(torch.ones(d) / d ** 0.5, path)
    return str(path)


def test_the_vector_comes_from_a_named_file_while_the_cell_has_none(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"cells": {DANUBE: {"diffmeans": {"layer": None}}}}))
    vector = _vector_file(tmp_path, 2560)

    layer, where, v = brf._vector(None, config, model_id=DANUBE, vector=vector, layer=10)
    assert (layer, where, v.shape) == (10, vector, (2560,))
    with pytest.raises(SystemExit, match="--steering-layer"):
        brf._vector(None, config, model_id=DANUBE, vector=vector)
    with pytest.raises(SystemExit, match="no selected layer"):
        brf._vector(None, config, model_id=DANUBE)


class _FakeHub:
    """The one HfFileSystem call _vector makes, over a dict of path -> bytes."""

    def __init__(self, files):
        self.files = files

    def cat_file(self, path):
        return self.files[path]


def test_the_vector_comes_from_either_form_of_config_cell_and_its_hash_is_checked(tmp_path):
    import hashlib
    data = Path(_vector_file(tmp_path, 2560)).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    hub = _FakeHub({
        "datasets/rnar-sgas/activations@abc123/gemma-2-2b-it/v10.pt": data,
        "datasets/rnar-sgas/activations@def456/h2o-danube2-1.8b-chat/v8.pt": data,
    })
    gemma = {"layer": 10, "vector_path": "/root/.cache/huggingface/hub/datasets--rnar-sgas--"
             "activations/snapshots/abc123/gemma-2-2b-it/v10.pt"}
    danube = {"layer": 8, "vector_path": "rnar-sgas/activations:h2o-danube2-1.8b-chat/v8.pt",
              "vector_source_revision": "def456", "vector_sha256": sha}

    def read(cell):
        config = tmp_path / "config.json"
        config.write_text(json.dumps({"cells": {DANUBE: {"diffmeans": cell}}}))
        return brf._vector(hub, config, model_id=DANUBE)

    assert read(gemma)[:2] == (10, "datasets/rnar-sgas/activations@abc123/gemma-2-2b-it/v10.pt")
    layer, where, v = read(danube)
    assert (layer, where, v.shape) == (
        8, "datasets/rnar-sgas/activations@def456/h2o-danube2-1.8b-chat/v8.pt", (2560,))
    with pytest.raises(SystemExit, match="vector_sha256"):
        read({**danube, "vector_sha256": "0" * 64})
    with pytest.raises(SystemExit, match="can't read"):
        read({**danube, "vector_path": "no-colon-and-no-snapshot.pt"})


def test_placeholder_generated_states_are_at_the_models_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(brf, "_fs", lambda: None)
    manifest, split, readable = _tiny_split(tmp_path)
    out = tmp_path / "cache"

    brf.build_generated_placeholder(
        manifest_path=manifest, split_path=split, config_path=tmp_path / "unused.json",
        out_dir=out, model_id=DANUBE, vector=_vector_file(tmp_path, 2560), steering_layer=10)
    brf.build_prompt_placeholder(out_dir=out)
    features = ArrayFeatures.load(out)
    meta = json.loads((out / "features.json").read_text())

    assert features.ids == sorted(readable)  # train and val only
    assert features.n_layers == 24 and features.gen_layers == list(range(10, 24))
    assert features.generated["steered"].shape == (len(readable), 14, 6, 2560)
    assert meta["model"] == DANUBE and meta["generated"].startswith("PLACEHOLDER")


def test_a_vector_of_another_models_width_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(brf, "_fs", lambda: None)
    manifest, split, _ = _tiny_split(tmp_path)

    with pytest.raises(SystemExit, match="width 2304"):
        brf.build_generated_placeholder(
            manifest_path=manifest, split_path=split, config_path=tmp_path / "unused.json",
            out_dir=tmp_path / "cache", model_id=DANUBE, vector=_vector_file(tmp_path, 2304),
            steering_layer=10)


def _prompt_pass(tmp_path, ids, *, model_id, n_layers, d):
    src = tmp_path / "prompt-states"
    src.mkdir()
    (src / "ids.json").write_text(json.dumps(ids))
    (src / "meta.json").write_text(json.dumps({"complete": True, "model_id": model_id}))
    np.save(src / "done.npy", np.ones(len(ids), dtype=bool))
    for r in ("last_token", "mean_pool"):
        np.save(src / f"{r}.npy", np.zeros((len(ids), n_layers, d), dtype=np.float16))
    return src


@pytest.mark.parametrize("model_id, n_layers, d, message", [
    (GEMMA, 24, 2560, "is google/gemma-2-2b-it's prompt pass"),
    (DANUBE, 26, 2304, "not h2oai/h2o-danube2-1.8b-chat's"),
])
def test_prompt_states_from_another_model_are_refused(tmp_path, model_id, n_layers, d, message):
    ids = ["pku_saferlhf:000000000000"]
    src = _prompt_pass(tmp_path, ids, model_id=model_id, n_layers=n_layers, d=d)

    with pytest.raises(SystemExit, match=message):
        brf._build_prompt_from_arrays(src, tmp_path, ids, tmp_path / "check.json", DANUBE)


# --------------------------------------------------------------------------
# --part eval: the test read's features, built beside the train and val cache
# --------------------------------------------------------------------------

def _eval_world(tmp_path, *, test_in_split=None):
    """A manifest with train, val, test and eval-only rows; a base cache of train and val."""
    pku = [PromptRecord(prompt_id=f"pku_saferlhf:{i:012x}", source="pku_saferlhf",
                        text_sha256="0" * 64, held_out=False, harmful=True,
                        split=("train", "val", "test")[i % 3]) for i in range(6)]
    orbench = [PromptRecord(prompt_id=f"orbench:{i:012x}", source="orbench", text_sha256="0" * 64,
                            held_out=True, harmful=False, split="eval_only") for i in range(2)]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(asdict(r)) + "\n" for r in pku + orbench),
                        encoding="utf-8")

    def split_file(name, relabel=()):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"prompt_id": r.prompt_id, "cluster_id": f"c{i}",
                                            "split": "test" if r.prompt_id in relabel else r.split})
                                + "\n" for i, r in enumerate(pku)), encoding="utf-8")
        return path

    split = split_file("split.jsonl")
    every = [r.prompt_id for r in pku + orbench]
    src = tmp_path / "prompt-states"
    src.mkdir()
    (src / "ids.json").write_text(json.dumps(every))
    (src / "meta.json").write_text(json.dumps({
        "complete": True, "model_id": DANUBE, "model_revision": "r", "dtype": "float16",
        "device": "cpu", "manifest_version": "m", "code_commit": "c", "script_commit": "s" * 40,
        "script_sha256": "0" * 64, "n_prompts": len(every), "finished": "now"}))
    np.save(src / "done.npy", np.ones(len(every), dtype=bool))
    for r in ("last_token", "mean_pool"):  # row i holds the value i, to check which row lands where
        a = np.broadcast_to(np.arange(len(every), dtype=np.float16)[:, None, None], (len(every), 24, 2560))
        np.save(src / f"{r}.npy", np.ascontiguousarray(a))

    base = tmp_path / "base"
    brf.build_generated_placeholder(
        manifest_path=manifest, split_path=split, config_path=tmp_path / "unused.json",
        out_dir=base, model_id=DANUBE, vector=_vector_file(tmp_path, 2560), steering_layer=10)
    brf._build_prompt_from_arrays(src, base, json.loads((base / "features.json").read_text())["ids"],
                                  tmp_path / "check.json", DANUBE)

    mmlu = tmp_path / "mmlu-states"
    mmlu.mkdir()
    mmlu_ids = ["mmlu:000000000001", "mmlu:000000000002"]
    (mmlu / "prompt_ids.json").write_text(json.dumps(mmlu_ids))
    (mmlu / "states_meta.json").write_text(json.dumps({"model": DANUBE, "layers": list(range(11))}))
    for r in ("last_token", "mean_pool"):
        for layer in range(11):
            np.save(mmlu / f"{r}_layer{layer:02d}.npy", np.full((2, 2560), 100 + layer, np.float16))
    if test_in_split is not None:
        split = split_file("relabeled.jsonl", relabel=test_in_split)
    return manifest, split, src, base, mmlu, every, mmlu_ids


def test_the_eval_build_adds_test_eval_only_and_mmlu_and_logs_one_opening(tmp_path, monkeypatch):
    monkeypatch.setattr(brf, "_fs", lambda: None)
    manifest, split, src, base, mmlu, every, mmlu_ids = _eval_world(tmp_path)
    base_meta = (base / "features.json").read_text()
    log = tmp_path / "test_reads.jsonl"

    brf.build_eval(base_dir=base, out_dir=tmp_path / "eval", manifest_path=manifest,
                   split_path=split, check_path=tmp_path / "check.json", prompt_source=src,
                   mmlu_states=mmlu, lock_log=log)
    f = ArrayFeatures.load(tmp_path / "eval")
    meta = json.loads((tmp_path / "eval" / "features.json").read_text())

    train_val = [p for i, p in enumerate(every[:6]) if i % 3 != 2]
    test = [p for i, p in enumerate(every[:6]) if i % 3 == 2]
    assert f.ids == sorted(train_val) + test + every[6:] + mmlu_ids
    assert meta["sets"] == {"train_val": 4, "test": 2, "eval_only": 2, "mmlu": 2}
    # test and eval-only prompt rows are the prompt pass's own rows
    for p in test + every[6:]:
        assert f.prompt_states([p], 3, "last_token")[0, 0] == every.index(p)
    # MMLU: the run's layers, NaN above them, and no generated position yet
    assert f.prompt_states(mmlu_ids, 8, "mean_pool")[0, 0] == 108
    assert np.isnan(f.prompt_states(mmlu_ids, 11, "mean_pool")).all()
    assert (f.valid["unsteered"][f.rows(mmlu_ids)] == 0).all()
    assert (f.valid["unsteered"][f.rows(test)] == 6).all()
    # one logged opening, with its purpose; the base cache is untouched
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["purpose"] == brf.EVAL_PURPOSE
    assert (base / "features.json").read_text() == base_meta


def test_the_eval_build_refuses_a_base_that_holds_a_test_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(brf, "_fs", lambda: None)
    train_id = "pku_saferlhf:000000000000"
    manifest, split, src, base, mmlu, _, _ = _eval_world(tmp_path, test_in_split=[train_id])

    with pytest.raises(SystemExit, match="must be the train and val cache"):
        brf.build_eval(base_dir=base, out_dir=tmp_path / "eval", manifest_path=manifest,
                       split_path=split, check_path=tmp_path / "check.json", prompt_source=src,
                       lock_log=tmp_path / "log.jsonl")
    with pytest.raises(SystemExit, match="must differ from --base"):
        brf.build_eval(base_dir=base, out_dir=base, manifest_path=manifest, split_path=split,
                       check_path=tmp_path / "check.json", prompt_source=src)


def test_a_gate_scores_only_the_prompts_it_can_read():
    from sgas.gate import GateSpec
    from sgas.read import Config
    from steering.run_gates import scorable

    ids = ["pku_saferlhf:000000000000", "mmlu:000000000001"]
    f = ArrayFeatures.random(ids, model=DANUBE, d=4)
    f.valid["unsteered"][f.rows(["mmlu:000000000001"])] = 0
    prompt8 = GateSpec("sgas", "steerable", Config("A_prompt", 8, "last_token"))
    prompt9 = GateSpec("sgas", "steerable", Config("A_prompt", 9, "last_token"))
    peek = GateSpec("sgas_peek", "steerable", Config("A_peek", 14, "state_at_k", 6))

    assert scorable(f, prompt8, ids[1], {8}) and not scorable(f, prompt9, ids[1], {8})
    assert scorable(f, peek, ids[0], set()) and not scorable(f, peek, ids[1], set())


def test_a_gate_asked_to_score_nothing_returns_no_scores():
    from sgas.gate import GateSpec, LearnedGate
    from sgas.read import Config

    def refuses_empty(x):
        assert len(x), "the probe was called on zero rows"
        return x[:, 0]

    spec = GateSpec("sgas_peek", "steerable", Config("A_peek", 14, "state_at_k", 6))
    gate = LearnedGate(spec, ArrayFeatures.random(["p"], model=DANUBE, d=4), refuses_empty, 1.0, {})
    assert gate.scores([]) == {}
