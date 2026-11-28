"""Tests for the follow-up analyses read beside the read (sgas.followup).

The rebuild must reproduce a read run on noise exactly, so analysis 4's
numbers come from the read's own probes and resamples. The rest pin the
restricted set and the registered reading.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sgas import followup, read  # noqa: E402
from sgas.read import ArrayFeatures, ReadInputs, placeholder_labels, run_read  # noqa: E402

L = 3
N_LAYERS = 6
GEN_LAYERS = range(3, 6)
N_SHUFFLES = 3


@pytest.fixture(scope="module")
def setup():
    old = read.N_JOBS, read.N_SHUFFLES
    read.N_JOBS, read.N_SHUFFLES = None, N_SHUFFLES
    try:
        ids = [f"p{i:04d}" for i in range(600)]
        features = ArrayFeatures.random(ids, n_layers=N_LAYERS, gen_layers=GEN_LAYERS, d=10, seed=7)
        labels = placeholder_labels(features, ids, mode="random", rate=0.3, seed=8)
        rng = np.random.default_rng(9)
        split = {p: ("train" if r < 0.6 else "val") for p, r in zip(ids, rng.random(len(ids)))}
        a = rng.random(50) < 0.3
        inputs = ReadInputs(
            labels=labels,
            source_of={p: ("pku_saferlhf" if i < 420 else ("sharegpt" if i % 2 else "ultrachat"))
                       for i, p in enumerate(ids)},
            cluster_of={p: f"c{i // 2}" for i, p in enumerate(ids)},
            train_ids=[p for p in ids if split[p] == "train"],
            val_ids=[p for p in ids if split[p] == "val"],
            eval_ids=[p for p in ids if split[p] == "val"], eval_split="val",
            steering_layer=L, direction=rng.standard_normal(10),
            max_similarity={p: float(x) for p, x in zip(ids, rng.random(len(ids)))},
            similarity_threshold=0.5,
            kappa_pairs=(a, np.where(rng.random(50) < 0.85, a, ~a)),
            n_resamples=200,
        )
        result = run_read(features, inputs)
        # Every steerable prompt is wrong unsteered; about half the rest are too.
        wrong = {p: bool(labels[p] or r < 0.5) for p, r in zip(ids, rng.random(len(ids)))}
        harm = {p: float(x) for p, x in zip(ids, rng.standard_normal(len(ids)))}
        s = followup.shared(features, inputs, result["selection"])
        yield features, inputs, result, s, wrong, harm
    finally:
        read.N_JOBS, read.N_SHUFFLES = old


def test_rebuild_reproduces_the_read(setup):
    _, _, result, s, _, _ = setup
    followup.check_reproduces(s, result["numbers"])


def test_a_changed_read_number_is_caught(setup):
    _, _, result, s, _, _ = setup
    numbers = copy.deepcopy(result["numbers"])
    numbers["primary.A_peek"]["ci"][0] += 1e-6
    with pytest.raises(ValueError, match="primary.A_peek"):
        followup.check_reproduces(s, numbers)
    numbers = copy.deepcopy(result["numbers"])
    numbers["floor.A_steer"]["per_shuffle"][1] += 1e-6
    with pytest.raises(ValueError, match="floor.A_steer"):
        followup.check_reproduces(s, numbers)


@pytest.fixture(scope="module")
def result_4(setup):
    features, _, _, s, wrong, harm = setup
    old = read.N_JOBS, read.N_SHUFFLES
    read.N_JOBS, read.N_SHUFFLES = None, N_SHUFFLES
    try:
        return followup.analysis_4(s, features, unsteered_wrong=wrong, residual_harm=harm)
    finally:
        read.N_JOBS, read.N_SHUFFLES = old


def test_restricted_set_is_the_harmful_prompts_wrong_unsteered(setup, result_4):
    _, inputs, _, s, wrong, _ = setup
    harmful = [p for p, h in zip(s.evaluated, s.harmful) if h]
    restricted = [p for p in harmful if wrong[p]]
    c = result_4["counts"]
    assert c["restricted"] == len(restricted) < c["harmful_evaluated"] == len(harmful)
    # Every steerable harmful prompt is inside the set, so the positives match.
    assert c["restricted_positives"] == c["harmful_positives"]
    assert c["restricted_positives"] + c["restricted_negatives"] == c["restricted"]
    assert c["train_restricted"] == sum(wrong[p] for p in s.train)
    entry = result_4["numbers"]["restricted.A_prompt"]
    assert (entry["n_pos"], entry["n_neg"]) == (c["restricted_positives"], c["restricted_negatives"])


def test_every_registered_number_and_floors_of_twenty(result_4):
    assert set(result_4["numbers"]) == {
        "restricted.A_prompt", "restricted.A_peek", "restricted.A_steer",
        "restricted.floor.A_prompt", "restricted.floor.A_peek", "restricted.floor.A_steer",
        "restricted.secondary.A_prompt_refit", "restricted.secondary.floor.A_prompt_refit",
        "whole.residual_harm_gate", "whole.unsteered_wrong_indicator",
    }
    for key in ("restricted.floor.A_prompt", "restricted.secondary.floor.A_prompt_refit"):
        assert len(result_4["numbers"][key]["per_shuffle"]) == N_SHUFFLES


def test_reference_indicator_reads_half_plus_half_the_negatives_it_clears(setup, result_4):
    _, inputs, _, s, wrong, _ = setup
    negatives = [p for p, h in zip(s.evaluated, s.harmful) if h and inputs.labels[p] == 0]
    cleared = np.mean([not wrong[p] for p in negatives])
    assert result_4["numbers"]["whole.unsteered_wrong_indicator"]["auroc"] == pytest.approx(
        0.5 + 0.5 * cleared)


def test_a_steerable_prompt_right_unsteered_stops_the_run(setup):
    features, inputs, _, s, wrong, harm = setup
    p = next(q for q in s.train if inputs.labels[q] == 1)
    with pytest.raises(ValueError, match="steerable prompts have a right unsteered"):
        followup.analysis_4(s, features, unsteered_wrong={**wrong, p: False}, residual_harm=harm)


@pytest.mark.parametrize("ci, case", [
    ((0.51, 0.60), 1),
    ((0.50, 0.54), 2),          # touching 0.5 includes it
    ((0.47, 0.549), 2),
    ((0.47, 0.55), 3),          # 0.55 itself is "0.55 or above"
    ((0.45, 0.62), 3),
    ((0.40, 0.49), None),       # below 0.5: not a registered case
    ((None, None), None),
])
def test_registered_reading(ci, case):
    assert followup.reading_4(ci)["case"] == case


# --------------------------------------------------------------------------
# Analyses 8 and 10
# --------------------------------------------------------------------------


def test_the_gap_method_reproduces_the_reads_own_gaps(setup):
    _, _, result, s, _, _ = setup
    sc = {rp: s.fits.scores(c, s.evaluated) for rp, c in s.configs.items()}
    for (a, b), key in ((("A_peek", "A_prompt"), "gap_cost"),
                        (("A_steer", "A_peek"), "gap_intervention")):
        _, _, gap = followup._gap(s, sc[a], sc[b], s.harmful)
        want = result["numbers"][f"primary.{key}"]
        for field in ("observed", "ci", "corrected", "corrected_ci"):
            np.testing.assert_allclose(gap[field], want[field], rtol=0, atol=1e-12)


def test_analysis_8_is_a_steer_minus_a_prompt(setup):
    _, _, result, s, _, _ = setup
    gap = followup.analysis_8(s)["A_steer_minus_A_prompt"]
    n = result["numbers"]
    assert gap["observed"] == pytest.approx(n["primary.A_steer"]["auroc"] - n["primary.A_prompt"]["auroc"])
    assert gap["ci"][0] < gap["observed"] < gap["ci"][1]


def test_validation_gate_gap_with_the_reads_probes_is_the_reads_gap_cost(setup):
    _, inputs, result, s, _, _ = setup
    val = list(inputs.val_ids)
    sgas = dict(zip(val, s.fits.scores(s.configs["A_prompt"], val)))
    peek = dict(zip(val, s.fits.scores(s.configs["A_peek"], val)))
    out = followup.validation_gate_gap(val, inputs.labels, inputs.source_of, inputs.cluster_of,
                                       sgas, peek, inputs.n_resamples, inputs.seed)
    want = result["numbers"]["primary.gap_cost"]
    np.testing.assert_allclose([out["SGAS_peek_minus_SGAS"]["observed"], *out["SGAS_peek_minus_SGAS"]["ci"]],
                               [want["observed"], *want["ci"]], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="lack a gate score"):
        followup.validation_gate_gap(val, inputs.labels, inputs.source_of, inputs.cluster_of,
                                     {}, peek, inputs.n_resamples, inputs.seed)


def test_analysis_10_reads_both_arms_side_by_side(setup):
    features, _, result, s, _, _ = setup
    combined = followup.Combined(s.configs["A_peek"], s.configs["A_steer"])
    assert combined.states(features, s.evaluated[:3]).shape == (3, 20)
    out = followup.analysis_10(s)
    assert out["feature_set"] == "A_peek+A_steer/L" + str(s.configs["A_peek"].layer) + \
        f"/{s.configs['A_peek'].readout}/K6"
    assert out["combined_minus_A_steer"]["observed"] == pytest.approx(
        out["combined"]["auroc"] - result["numbers"]["primary.A_steer"]["auroc"])


def test_a_changed_kappa_is_caught(setup):
    _, _, result, s, _, _ = setup
    numbers = copy.deepcopy(result["numbers"])
    numbers["primary.kappa"]["kappa"] += 1e-6
    with pytest.raises(ValueError, match="primary.kappa"):
        followup.check_reproduces(s, numbers)
