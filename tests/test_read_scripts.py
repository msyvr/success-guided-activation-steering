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
