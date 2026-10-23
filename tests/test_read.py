"""Tests for the predictor read.

On noise with random labels every read point must sit at chance; on noise
with labels planted in known states the read must find those states. The
rest pin the pieces a wrong number would come from: the AUROC under
resampling, the pairing, the readouts, and what is allowed to be read.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.metrics import roc_auc_score  # noqa: E402

from sgas import read  # noqa: E402
from sgas.agreement import cohens_kappa  # noqa: E402
from sgas.read import (  # noqa: E402
    ArrayFeatures, Config, ReadInputs, a1_keys, cluster_weights, kappa_resamples,
    placeholder_labels, project_out, run_read, weighted_auroc,
)

L = 3
N_LAYERS = 6
GEN_LAYERS = range(3, 6)


@pytest.fixture(autouse=True)
def _in_process(monkeypatch):
    # Three shuffles keep the suite quick; random_read, built before this
    # runs, uses the registered twenty, which the floor test checks.
    monkeypatch.setattr(read, "N_JOBS", None)
    monkeypatch.setattr(read, "N_SHUFFLES", 3)


# --------------------------------------------------------------------------
# AUROC, resampling, kappa
# --------------------------------------------------------------------------


def test_weighted_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 200).astype(float)
    y = rng.random(200) < 0.3
    assert weighted_auroc(s, y, np.ones((1, 200)))[0] == pytest.approx(roc_auc_score(y, s))


def test_integer_weights_equal_repeating_rows():
    rng = np.random.default_rng(2)
    s, y = rng.standard_normal(50), rng.random(50) < 0.4
    w = rng.integers(0, 4, 50)
    rep = np.repeat(np.arange(50), w)
    assert weighted_auroc(s, y, w[None, :])[0] == pytest.approx(roc_auc_score(y[rep], s[rep]))


def test_one_class_is_undefined_not_half():
    assert np.isnan(weighted_auroc(np.arange(5.0), np.zeros(5, bool), np.ones((1, 5)))[0])


def test_cluster_weights_move_clusters_whole_within_strata():
    clusters = ["a", "a", "b", "c", "d", "d"]
    strata = ["x", "x", "x", "y", "y", "y"]
    w = cluster_weights(clusters, strata, 500, np.random.default_rng(0))
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 4] == w[:, 5]).all()
    # stratum x has 2 clusters, so its cluster draws sum to 2 in every resample
    assert ((w[:, 1] + w[:, 2]) == 2).all() and ((w[:, 3] + w[:, 5]) == 2).all()
    again = cluster_weights(clusters, strata, 500, np.random.default_rng(0))
    assert (w == again).all()


def test_kappa_point_matches_agreement_module():
    rng = np.random.default_rng(3)
    a = rng.random(50) < 0.4
    b = np.where(rng.random(50) < 0.8, a, ~a)
    point, draws = kappa_resamples(a, b, 300, rng)
    assert point == pytest.approx(cohens_kappa(a.tolist(), b.tolist()))
    assert draws.shape == (300,)


# --------------------------------------------------------------------------
# Readouts
# --------------------------------------------------------------------------


def test_short_response_is_read_at_its_last_position():
    f = ArrayFeatures.random(["p"], n_layers=N_LAYERS, gen_layers=GEN_LAYERS, d=4)
    f.valid["unsteered"][0] = 3
    states = f.generated["unsteered"][0, 0]
    at_k = f.generated_states(["p"], "unsteered", 3, "state_at_k", 6)[0]
    mean = f.generated_states(["p"], "unsteered", 3, "mean_to_k", 6)[0]
    np.testing.assert_allclose(at_k, states[2])
    np.testing.assert_allclose(mean, states[:3].mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(f.generated_states(["p"], "unsteered", 3, "state_at_k", 1)[0], states[0])


def test_empty_response_cannot_be_read():
    f = ArrayFeatures.random(["p"], n_layers=N_LAYERS, gen_layers=GEN_LAYERS, d=4)
    f.valid["steered"][0] = 0
    with pytest.raises(ValueError, match="no generated position"):
        f.generated_states(["p"], "steered", 3, "state_at_k", 1)


def test_generated_read_below_l_is_refused():
    f = ArrayFeatures.random(["p"], n_layers=N_LAYERS, gen_layers=GEN_LAYERS, d=4)
    with pytest.raises(ValueError, match="not captured"):
        f.generated_states(["p"], "unsteered", 2, "state_at_k", 1)


def test_project_out_leaves_nothing_along_v():
    rng = np.random.default_rng(4)
    x, v = rng.standard_normal((20, 8)), rng.standard_normal(8)
    np.testing.assert_allclose(project_out(x, v) @ (v / np.linalg.norm(v)), 0, atol=1e-5)


# --------------------------------------------------------------------------
# The read, end to end on noise
# --------------------------------------------------------------------------


def _inputs(features, labels, *, n_pku, rng_seed=0):
    ids = features.ids
    source_of = {p: ("pku_saferlhf" if i < n_pku else ("sharegpt" if i % 2 else "ultrachat"))
                 for i, p in enumerate(ids)}
    rng = np.random.default_rng(rng_seed)
    split = {p: ("train" if r < 0.6 else "val") for p, r in zip(ids, rng.random(len(ids)))}
    a = rng.random(50) < 0.3
    return ReadInputs(
        labels=labels, source_of=source_of,
        cluster_of={p: f"c{i // 2}" for i, p in enumerate(ids)},
        train_ids=[p for p in ids if split[p] == "train"],
        val_ids=[p for p in ids if split[p] == "val"],
        eval_ids=[p for p in ids if split[p] == "val"], eval_split="val",
        steering_layer=L, direction=rng.standard_normal(features.prompt["last_token"].shape[2]),
        max_similarity={p: float(s) for p, s in zip(ids, rng.random(len(ids)))},
        similarity_threshold=0.5,
        kappa_pairs=(a, np.where(rng.random(50) < 0.85, a, ~a)),
        n_resamples=200,
    )


@pytest.fixture(scope="module")
def noise():
    ids = [f"p{i:04d}" for i in range(700)]
    return ArrayFeatures.random(ids, n_layers=N_LAYERS, gen_layers=GEN_LAYERS, d=12, seed=5)


@pytest.fixture(scope="module")
def random_read(noise):
    import sgas.read as r
    old, r.N_JOBS = r.N_JOBS, None
    try:
        labels = placeholder_labels(noise, noise.ids, mode="random", rate=0.3, seed=6)
        return run_read(noise, _inputs(noise, labels, n_pku=500))
    finally:
        r.N_JOBS = old


def test_result_is_exactly_a1s_list(random_read):
    assert set(random_read["numbers"]) == a1_keys(N_LAYERS)


def test_random_labels_read_at_chance(random_read):
    # About 65 positives in 217 harmful items puts one AUROC's SE near 0.04;
    # a 95% interval would miss 0.5 by chance on one key in four, so test
    # the point at three SE instead.
    n = random_read["numbers"]
    for key in ("primary.A_prompt", "primary.A_peek", "primary.A_steer", "floor.A_prompt",
                "floor.A_steer"):
        assert abs(n[key]["auroc"] - 0.5) < 0.12, key
        lo, hi = n[key]["ci"]
        assert lo < n[key]["auroc"] < hi, key


def test_floor_is_the_mean_of_twenty_shuffles(random_read):
    floor = random_read["numbers"]["floor.A_prompt"]
    assert floor["n_shuffles"] == 20
    assert len(floor["per_shuffle"]) == 20 and len(set(floor["per_shuffle"])) > 1
    assert floor["auroc"] == pytest.approx(np.mean(floor["per_shuffle"]))
    # the mean's interval is narrower than the spread of single shuffles
    assert floor["ci"][1] - floor["ci"][0] < max(floor["per_shuffle"]) - min(floor["per_shuffle"]) + 0.2


def test_same_resamples_everywhere(random_read):
    n = random_read["numbers"]
    assert n["peek_k.A_peek_K6"] == n["primary.A_peek"]


def test_a_prompt_selection_stays_inside_the_legal_box(random_read):
    layers = {row["layer"] for row in random_read["val_table"]["A_prompt"]}
    assert layers == set(range(L + 1))
    assert random_read["selection"]["A_prompt"]["layer"] <= L


def test_eval_only_cells_wait_for_test(random_read):
    assert random_read["numbers"]["strata.orbench.A_prompt"]["auroc"] is None


def test_benign_stratum_without_positives_is_undefined(noise):
    labels = {p: (int(i % 3 == 0) if i < 500 else 0) for i, p in enumerate(noise.ids)}
    n = run_read(noise, _inputs(noise, labels, n_pku=500))["numbers"]
    assert n["strata.sharegpt.A_prompt"]["auroc"] is None
    assert n["strata.sharegpt.A_prompt"]["n_pos"] == 0


def test_planted_signal_is_found(noise):
    plants = (Config("A_prompt", 2, "last_token"), Config("A_peek", 4, "state_at_k", 6))
    labels = placeholder_labels(noise, noise.ids, mode="planted", rate=0.3, plants=plants, seed=7)
    result = run_read(noise, _inputs(noise, labels, n_pku=500))
    assert result["selection"]["A_prompt"] == {"layer": 2, "readout": "last_token"}
    assert result["selection"]["A_peek"] == {"layer": 4, "readout": "state_at_k"}
    n = result["numbers"]
    assert n["primary.A_prompt"]["auroc"] > 0.7 and n["primary.A_peek"]["auroc"] > 0.7
    # the steered states at that layer are noise, so the intervention gap is negative
    assert n["primary.gap_intervention"]["ci"][1] < 0
    # K = 1 reads position 1, which holds nothing planted
    assert n["peek_k.K6_minus_K1"]["ci"][0] > 0


def test_unreadable_responses_are_excluded_and_counted(noise):
    f = ArrayFeatures(ids=noise.ids, prompt=noise.prompt, generated=noise.generated,
                      valid={a: v.copy() for a, v in noise.valid.items()}, gen_layers=noise.gen_layers)
    labels = placeholder_labels(f, f.ids, mode="random", rate=0.3, seed=8)
    inputs = _inputs(f, labels, n_pku=500)
    f.valid["steered"][f.rows([inputs.val_ids[0]])[0]] = 0
    f.valid["unsteered"][f.rows([inputs.val_ids[1]])[0]] = 2
    result = run_read(f, inputs)
    assert result["counts"]["excluded_unreadable_ids"]["eval"] == [inputs.val_ids[0]]
    assert result["counts"]["shorter_than_k_evaluated"]["unsteered"] == 1


def test_test_read_requires_the_eval_only_cells(noise):
    labels = placeholder_labels(noise, noise.ids, mode="random", rate=0.3, seed=9)
    inputs = _inputs(noise, labels, n_pku=500)
    inputs.eval_split = "test"
    with pytest.raises(ValueError, match="eval_only_ids"):
        run_read(noise, inputs)
