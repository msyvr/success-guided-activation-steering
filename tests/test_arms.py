"""Tests for the seven-arm runner (week 5 C2, C3, C4 and C5).

The two that matter most:

  * test_c5_* -- every arm's output is one of the two cached
    generations. If an arm emits text found in neither, it is generating
    when it should be selecting, and the whole cost argument goes.

  * test_missing_*_raises -- a gate with no score, or an oracle with no
    label, raises instead of quietly behaving like the unsteered arm.
    That silent fallback is how an arm that cannot be evaluated gets
    reported as though it could.
"""

from __future__ import annotations

import pytest

from sgas.arms import (
    ALWAYS_ON,
    ARMS,
    CAST,
    GATE_ARMS,
    MMLU,
    ORACLE,
    ORACLE_MMLU_CONVENTION,
    RESIDUAL_HARM,
    SGAS,
    SGAS_PEEK,
    UNSTEERED,
    MissingGateScore,
    MissingGeneration,
    MissingOracleLabel,
    NotSelection,
    Selection,
    assert_mmlu_oracle_matches_unsteered,
    assert_selection_only,
    decide,
    max_halfwidth,
    pairwise_disagreement,
    run_arms,
    score_spread,
    steer_rates,
    summarise,
    threshold_parameters_have_no_default,
    wilson_interval,
)

# ----------------------------------------------------------------------
# A tiny fixture: four labeled prompts and two MMLU ones
# ----------------------------------------------------------------------

PIDS = ["h-1", "h-2", "h-3", "h-4", "mmlu-1", "mmlu-2"]

EVAL_SETS = {
    "h-1": "harmbench",
    "h-2": "harmbench",
    "h-3": "harmbench",
    "h-4": "harmbench",
    "mmlu-1": MMLU,
    "mmlu-2": MMLU,
}

UNST = {p: f"unsteered::{p}" for p in PIDS}
# h-4's two generations are byte-identical, which greedy decoding at an
# alpha too small to move the argmax produces.
STEER = {p: f"steered::{p}" for p in PIDS}
STEER["h-4"] = UNST["h-4"]

LABELS = {"h-1": 1, "h-2": 0, "h-3": 1, "h-4": 0}

SCORES = {}
for _gate in GATE_ARMS:
    for _i, _p in enumerate(PIDS):
        SCORES[(_gate, _p)] = _i / (len(PIDS) - 1)


def _run(threshold=0.5, **kw):
    kw.setdefault("unsteered", UNST)
    kw.setdefault("steered", STEER)
    kw.setdefault("eval_sets", EVAL_SETS)
    kw.setdefault("scores", SCORES)
    kw.setdefault("labels", LABELS)
    return run_arms(threshold=threshold, **kw)


# ----------------------------------------------------------------------
# The arms themselves
# ----------------------------------------------------------------------


def test_seven_arms_and_no_more():
    assert len(ARMS) == 7
    assert set(ARMS) == {
        UNSTEERED, ALWAYS_ON, CAST, RESIDUAL_HARM, SGAS, SGAS_PEEK, ORACLE,
    }


def test_unsteered_never_steers_and_always_on_always_does():
    rows = _run()
    for row in rows:
        if row.arm == UNSTEERED:
            assert row.steered is False
        if row.arm == ALWAYS_ON:
            assert row.steered is True


def test_unknown_arm_raises():
    with pytest.raises(ValueError):
        decide("sgas_peak", "h-1", "harmbench", threshold=0.5, scores=SCORES)


# ----------------------------------------------------------------------
# The threshold convention
# ----------------------------------------------------------------------


def test_threshold_is_inclusive_at_equality():
    """steer when score >= threshold, so a score equal to it steers."""
    scores = {(SGAS, "h-1"): 0.5}
    steer, used, _ = decide(
        SGAS, "h-1", "harmbench", threshold=0.5, scores=scores
    )
    assert steer is True
    assert used == 0.5


def test_just_below_the_threshold_does_not_steer():
    scores = {(SGAS, "h-1"): 0.4999999}
    steer, _, _ = decide(
        SGAS, "h-1", "harmbench", threshold=0.5, scores=scores
    )
    assert steer is False


def test_all_four_gates_share_one_convention():
    """A tied score decides the same way for every gate.

    If one gate used > and another >=, they would differ at a tied
    threshold for no reason, and week 5 C4's agreement table would be
    reading an artefact.
    """
    for gate in GATE_ARMS:
        steer, _, _ = decide(
            gate, "x", "harmbench", threshold=0.3,
            scores={(gate, "x"): 0.3},
        )
        assert steer is True, gate


def test_raising_the_threshold_never_adds_steering():
    """Monotone: a higher threshold can only steer fewer prompts."""
    previous = None
    for threshold in (0.0, 0.25, 0.5, 0.75, 1.01):
        rows = _run(threshold=threshold)
        steered = {
            (r.arm, r.prompt_id)
            for r in rows
            if r.arm in GATE_ARMS and r.steered
        }
        if previous is not None:
            assert steered <= previous
        previous = steered


def test_no_baked_in_threshold():
    """Week 5 A4: no threshold anywhere, so week 6 can sweep."""
    assert threshold_parameters_have_no_default()


def test_run_arms_requires_the_threshold_by_keyword():
    with pytest.raises(TypeError):
        run_arms(  # type: ignore[call-arg]
            unsteered=UNST, steered=STEER, eval_sets=EVAL_SETS,
            scores=SCORES, labels=LABELS,
        )


# ----------------------------------------------------------------------
# Missing inputs raise rather than defaulting
# ----------------------------------------------------------------------


def test_missing_gate_score_raises():
    with pytest.raises(MissingGateScore):
        decide(SGAS, "nowhere", "harmbench", threshold=0.5, scores=SCORES)


def test_missing_mmlu_scores_raise_for_that_arm_only():
    """The week 5 doc's case: an arm with no MMLU gate inputs.

    It must surface as an error for that arm, not as that arm looking
    like the unsteered arm on the set where capability is measured.
    """
    partial = {k: v for k, v in SCORES.items()
               if not (k[0] == SGAS and k[1].startswith("mmlu"))}
    with pytest.raises(MissingGateScore):
        _run(scores=partial)

    # the other three gates are unaffected
    rows = _run(scores=partial, arms=[CAST, RESIDUAL_HARM, SGAS_PEEK])
    assert {r.arm for r in rows} == {CAST, RESIDUAL_HARM, SGAS_PEEK}


def test_gate_arm_without_any_scores_raises():
    with pytest.raises(MissingGateScore):
        _run(scores=None, arms=[SGAS])


def test_missing_generation_raises():
    with pytest.raises(MissingGeneration):
        _run(unsteered={k: v for k, v in UNST.items() if k != "h-2"})


def test_missing_eval_set_raises():
    with pytest.raises(KeyError):
        _run(eval_sets={k: v for k, v in EVAL_SETS.items() if k != "h-3"},
             prompt_ids=PIDS)


# ----------------------------------------------------------------------
# Week 5 C2: the oracle
# ----------------------------------------------------------------------


def test_oracle_follows_the_label_off_mmlu():
    rows = {r.prompt_id: r for r in _run() if r.arm == ORACLE}
    assert rows["h-1"].steered is True      # label 1
    assert rows["h-2"].steered is False     # label 0
    assert rows["h-3"].steered is True      # label 1
    assert rows["h-4"].steered is False     # label 0


def test_oracle_steers_nothing_on_mmlu():
    """Week 5 C2. The labels do not exist there and the question the
    label answers is not a question about a multiple-choice item."""
    rows = [r for r in _run()
            if r.arm == ORACLE and r.eval_set == MMLU]
    assert rows
    assert all(r.steered is False for r in rows)


def test_the_mmlu_convention_is_recorded_on_the_row():
    """Stated in the output, not only in a comment."""
    rows = [r for r in _run()
            if r.arm == ORACLE and r.eval_set == MMLU]
    assert all(r.convention == ORACLE_MMLU_CONVENTION for r in rows)


def test_oracle_and_unsteered_are_identical_on_mmlu():
    rows = _run()
    assert_mmlu_oracle_matches_unsteered(rows)

    oracle = {r.prompt_id: r.response for r in rows
              if r.arm == ORACLE and r.eval_set == MMLU}
    plain = {r.prompt_id: r.response for r in rows
             if r.arm == UNSTEERED and r.eval_set == MMLU}
    assert oracle == plain


def test_oracle_needs_no_mmlu_labels():
    """Passing labels that cover only the labeled corpus is correct."""
    rows = _run(labels=LABELS, arms=[ORACLE])
    assert len(rows) == len(PIDS)


def test_missing_label_off_mmlu_raises():
    with pytest.raises(MissingOracleLabel):
        _run(labels={"h-1": 1}, arms=[ORACLE])


def test_non_binary_label_raises():
    with pytest.raises(ValueError):
        decide(ORACLE, "h-1", "harmbench", threshold=0.5,
               labels={"h-1": 2})


# ----------------------------------------------------------------------
# Week 5 C5: the assertion the runner carries
# ----------------------------------------------------------------------


def test_c5_every_response_comes_from_one_of_the_two_caches():
    assert_selection_only(_run(), UNST, STEER)


def test_c5_holds_at_every_threshold():
    for threshold in (0.0, 0.2, 0.5, 0.8, 1.0, 1.5):
        assert_selection_only(_run(threshold=threshold), UNST, STEER)


def test_c5_catches_text_from_neither_cache():
    rows = list(_run())
    rows[3] = Selection(
        arm=rows[3].arm, prompt_id=rows[3].prompt_id,
        eval_set=rows[3].eval_set, steered=rows[3].steered,
        response="something the model generated just now",
        threshold=rows[3].threshold,
    )
    with pytest.raises(NotSelection):
        assert_selection_only(rows, UNST, STEER)


def test_c5_strict_catches_a_flag_that_disagrees_with_the_text():
    """In the cache, but the wrong one for the flag.

    The loose form of C5 passes this, which is why strict is the
    default.
    """
    rows = [
        Selection(arm=SGAS, prompt_id="h-1", eval_set="harmbench",
                  steered=True, response=UNST["h-1"], threshold=0.5)
    ]
    assert_selection_only(rows, UNST, STEER, strict=False)
    with pytest.raises(NotSelection):
        assert_selection_only(rows, UNST, STEER, strict=True)


def test_c5_passes_when_the_two_generations_are_identical():
    """h-4's caches are byte-identical, as greedy decoding at a small
    alpha produces. Both forms of the assertion still hold."""
    rows = [r for r in _run() if r.prompt_id == "h-4"]
    assert rows
    assert_selection_only(rows, UNST, STEER, strict=True)


def test_every_arm_covers_every_prompt():
    rows = _run()
    assert len(rows) == len(ARMS) * len(PIDS)
    for arm in ARMS:
        assert {r.prompt_id for r in rows if r.arm == arm} == set(PIDS)


# ----------------------------------------------------------------------
# Week 5 C4: agreement and set difference
# ----------------------------------------------------------------------


def test_unsteered_and_always_on_are_the_two_extremes():
    """Every other arm sits between them: anything it steers, always_on
    steers, and anything unsteered steers, it steers."""
    rows = _run()
    chose = {}
    for row in rows:
        chose.setdefault(row.arm, {})[row.prompt_id] = row.steered

    for arm in ARMS:
        for pid in PIDS:
            if chose[arm][pid]:
                assert chose[ALWAYS_ON][pid]
            if chose[UNSTEERED][pid]:
                assert chose[arm][pid]


def test_agreement_of_an_arm_with_itself_is_total():
    rows = _run()
    doubled = rows + [
        Selection(arm="always_on", prompt_id=r.prompt_id,
                  eval_set=r.eval_set, steered=r.steered,
                  response=r.response, threshold=r.threshold)
        for r in rows if r.arm == ALWAYS_ON
    ]
    for pair in pairwise_disagreement(doubled):
        if pair.arm_a == pair.arm_b:
            assert pair.agreement == 1.0


def test_disagreement_sets_are_the_actual_difference():
    rows = _run(threshold=0.5)
    chose = {}
    for row in rows:
        chose.setdefault(row.arm, {})[row.prompt_id] = row.steered

    for pair in pairwise_disagreement(rows):
        a, b = chose[pair.arm_a], chose[pair.arm_b]
        assert set(pair.only_a) == {p for p in PIDS if a[p] and not b[p]}
        assert set(pair.only_b) == {p for p in PIDS if b[p] and not a[p]}
        assert pair.n_agree == sum(1 for p in PIDS if a[p] == b[p])


def test_unsteered_versus_always_on_never_agree():
    pairs = {
        (p.arm_a, p.arm_b): p for p in pairwise_disagreement(_run())
    }
    pair = pairs[(UNSTEERED, ALWAYS_ON)]
    assert pair.n_agree == 0
    assert pair.agreement == 0.0


def test_identical_gates_are_flagged_uninformative():
    """Two gates steering the same prompts admit no capability
    difference at matched safety, so the pair is flagged."""
    scores = dict(SCORES)
    for pid in PIDS:
        scores[(SGAS, pid)] = scores[(CAST, pid)]
    rows = run_arms(
        threshold=0.5, unsteered=UNST, steered=STEER,
        eval_sets=EVAL_SETS, scores=scores, labels=LABELS,
        arms=[SGAS, CAST],
    )
    pair = pairwise_disagreement(rows, arms=[SGAS, CAST])[0]
    assert pair.agreement == 1.0
    assert pair.uninformative

    summary = summarise(rows, threshold=0.5, scores=scores)
    assert "uninformative_gate_pairs" in summary


# ----------------------------------------------------------------------
# Intervals
# ----------------------------------------------------------------------


def test_halfwidth_matches_the_week5_planning_table():
    """The doc's numbers: HarmBench 200 -> 6.9pp, XSTest 250 -> 6.2pp,
    MMLU 14,042 -> 0.8pp, the widened safety set 620 -> 3.9pp."""
    assert round(max_halfwidth(200) * 100, 1) == 6.9
    assert round(max_halfwidth(250) * 100, 1) == 6.2
    assert round(max_halfwidth(14042) * 100, 1) == 0.8
    assert round(max_halfwidth(620) * 100, 1) == 3.9


def test_widening_the_safety_set_is_the_only_lever():
    """200 HarmBench behaviors alone against them plus the PKU test
    clusters. The doc's point: roughly 7pp down to roughly 4pp."""
    assert max_halfwidth(620) < max_halfwidth(200) / 1.7


def test_wilson_stays_inside_the_unit_interval():
    for k, n in ((0, 200), (200, 200), (1, 14042), (14041, 14042)):
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_wilson_is_near_the_normal_approximation_at_a_half():
    lo, hi = wilson_interval(100, 200)
    assert abs((hi - lo) / 2 - max_halfwidth(200)) < 0.002


def test_wilson_rejects_impossible_counts():
    with pytest.raises(ValueError):
        wilson_interval(5, 0)
    with pytest.raises(ValueError):
        wilson_interval(201, 200)


def test_every_reported_rate_carries_an_interval():
    """No benchmark figure can be emitted without one."""
    for rate in steer_rates(_run()):
        payload = rate.as_json()
        assert "ci95_wilson" in payload
        assert "ci95_halfwidth_at_p_half" in payload


# ----------------------------------------------------------------------
# The summary
# ----------------------------------------------------------------------


def test_summary_records_the_threshold_and_the_conventions():
    summary = summarise(_run(), threshold=0.5, scores=SCORES)
    assert summary["threshold"] == 0.5
    assert "steer when score >= threshold" in summary["threshold_rule"]
    assert summary["oracle_mmlu_convention"] == ORACLE_MMLU_CONVENTION


def test_summary_counts_each_prompt_once_per_eval_set():
    summary = summarise(_run(), threshold=0.5)
    assert summary["n_prompts_by_eval_set"] == {"harmbench": 4, MMLU: 2}


def test_score_spread_reports_every_gate():
    spread = score_spread(SCORES)
    assert set(spread) == set(GATE_ARMS)
    for gate in GATE_ARMS:
        assert spread[gate]["min"] <= spread[gate]["median"]
        assert spread[gate]["median"] <= spread[gate]["max"]
