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
