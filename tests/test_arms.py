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
    compare_at_thresholds,
    decide,
    gate_operating_points,
    matched_rate_comparison,
    max_halfwidth,
    outcome_rates,
    paired_difference,
    paired_difference_interval,
    pairwise_disagreement,
    run_arms,
    score_spread,
    steer_rates,
    summarise,
    threshold_for_outcome_rate,
    threshold_for_steer_rate,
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


def test_identical_gates_agree_completely_and_differ_by_zero():
    """Two gates steering the same prompts have no discordant pairs, so
    the paired difference between them is exactly zero.

    There is no "agreement above 90% is uninformative" flag. That rule
    came out of unpaired arithmetic and the week 5 doc dropped it.
    """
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
    assert pair.n_discordant == 0
    assert pair.as_json()["steer_rate_difference"] == 0.0

    summary = summarise(rows, threshold=0.5, scores=scores)
    assert "uninformative_gate_pairs" not in summary
    assert not hasattr(pair, "uninformative")


# ----------------------------------------------------------------------
# The paired interval
# ----------------------------------------------------------------------


def test_paired_halfwidth_matches_the_figures_in_the_doc():
    """n = 620. At 90% agreement splitting 40/22, and at 95% splitting
    20/11, which are the numbers the week 5 doc now quotes."""
    diff, half = paired_difference(40, 22, 620)
    assert round(diff * 100, 1) == 2.9
    assert round(half * 100, 1) == 2.5

    diff, half = paired_difference(20, 11, 620)
    assert round(diff * 100, 1) == 1.5
    assert round(half * 100, 1) == 1.8


def test_paired_is_much_tighter_than_unpaired():
    """The point of the whole correction: an arm-to-arm difference read
    against a single arm's absolute interval understates the precision
    by several times."""
    _, paired = paired_difference(40, 22, 620)
    assert paired < max_halfwidth(620)
    assert paired < max_halfwidth(620) / 1.5


def test_agreeing_more_tightens_the_paired_interval():
    """Opposite of what the unpaired figure implies, and the reason the
    "above 90% is uninformative" rule did not hold."""
    widths = [
        paired_difference(round(d * 0.65), d - round(d * 0.65), 620)[1]
        for d in (186, 124, 62, 31, 6)
    ]
    assert widths == sorted(widths, reverse=True)


def test_a_difference_at_90_percent_agreement_is_resolvable():
    """What the deleted rule got wrong."""
    diff, half = paired_difference(40, 22, 620)
    assert abs(diff) > half


def test_no_discordant_pairs_means_a_point_interval():
    assert paired_difference(0, 0, 620) == (0.0, 0.0)
    assert paired_difference_interval(0, 0, 620) == (0.0, 0.0)


def test_paired_interval_brackets_the_point_estimate():
    diff, _ = paired_difference(40, 22, 620)
    lo, hi = paired_difference_interval(40, 22, 620)
    assert lo < diff < hi
    assert -1.0 <= lo <= hi <= 1.0


def test_paired_interval_respects_the_hard_bound():
    """The difference cannot exceed the discordant count over n.

    If two arms differ on 2 of 620 prompts, the difference in their
    rates is at most 2/620 whatever the outcomes are. The normal form
    does not know that and its interval runs past it; the scaled Wilson
    form cannot, because it is the discordant proportion rescaled.
    """
    b, c, n = 2, 0, 620
    bound = (b + c) / n

    _, normal = paired_difference(b, c, n)
    assert b / n + normal > bound          # normal form exceeds it

    lo, hi = paired_difference_interval(b, c, n)
    assert -bound <= lo <= hi <= bound     # scaled Wilson cannot


def test_paired_interval_is_asymmetric_at_an_extreme_split():
    """All discordant pairs on one side.

    The point estimate sits exactly on the bound, so the interval can
    only extend downward from it. Asymmetric by construction, which the
    normal form is not.
    """
    b, c, n = 6, 0, 620
    diff = b / n
    lo, hi = paired_difference_interval(b, c, n)
    assert hi == pytest.approx(diff)       # pinned at the bound
    assert lo < diff                       # all the width is below
    assert (diff - lo) > (hi - diff)


def test_paired_difference_is_antisymmetric():
    d1, h1 = paired_difference(40, 22, 620)
    d2, h2 = paired_difference(22, 40, 620)
    assert d1 == -d2
    assert h1 == h2


def test_paired_difference_rejects_impossible_counts():
    with pytest.raises(ValueError):
        paired_difference(400, 400, 620)
    with pytest.raises(ValueError):
        paired_difference(1, -1, 620)
    with pytest.raises(ValueError):
        paired_difference(1, 1, 0)


def test_every_pair_carries_a_paired_interval():
    for pair in pairwise_disagreement(_run()):
        payload = pair.as_json()
        assert "steer_rate_difference" in payload
        assert "ci95_halfwidth_paired" in payload


# ----------------------------------------------------------------------
# Week 5 C4 as revised: matched operating points
# ----------------------------------------------------------------------
#
# Two gates on different scales. `high` sits in [0.90, 0.99] and `low`
# in [0.01, 0.10], and they rank the prompts in opposite orders. At any
# shared threshold one of them steers everything and the other nothing,
# so the agreement rate there says nothing about the methods. At a
# matched rate they steer the same count and disagree about which.

SCALED = {}
for _i in range(10):
    _p = f"s-{_i}"
    SCALED[(SGAS, _p)] = 0.90 + _i * 0.01          # high scale
    SCALED[(CAST, _p)] = 0.10 - _i * 0.01          # low scale, reversed
SCALED_IDS = [f"s-{i}" for i in range(10)]


def test_threshold_for_a_steer_rate():
    values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    threshold, reached = threshold_for_steer_rate(values, 0.3)
    assert reached == 3
    assert sum(1 for v in values if v >= threshold) == 3


def test_a_rate_of_zero_steers_nothing_and_one_steers_everything():
    values = [0.2, 0.4, 0.6]
    threshold, reached = threshold_for_steer_rate(values, 0.0)
    assert reached == 0
    assert all(v < threshold for v in values)

    threshold, reached = threshold_for_steer_rate(values, 1.0)
    assert reached == 3
    assert all(v >= threshold for v in values)


def test_ties_are_reported_not_hidden():
    """A threshold cannot split a tie, so the reached rate can exceed
    the target. It is reported rather than assumed."""
    values = [0.5] * 10
    threshold, reached = threshold_for_steer_rate(values, 0.3)
    assert reached == 10
    assert threshold == 0.5

    point = gate_operating_points(
        {(SGAS, f"t-{i}"): 0.5 for i in range(10)},
        target_rate=0.3, gates=[SGAS],
    )[0]
    assert point.reached_rate == 1.0
    assert point.target_rate == 0.3
    assert point.on_target is False


def test_threshold_for_steer_rate_rejects_a_rate_outside_the_unit_interval():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            threshold_for_steer_rate([0.1, 0.2], bad)


def test_each_gate_gets_its_own_threshold_at_a_matched_rate():
    points = gate_operating_points(
        SCALED, target_rate=0.4, gates=[SGAS, CAST],
        prompt_ids=SCALED_IDS,
    )
    by_gate = {p.gate: p for p in points}
    assert by_gate[SGAS].threshold != by_gate[CAST].threshold
    for point in points:
        assert point.n_steered == 4
        assert point.reached_rate == pytest.approx(0.4)
        assert point.on_target


def test_a_shared_threshold_is_not_a_shared_operating_point():
    """The reason C4 was revised. On these two scales a shared
    threshold puts the gates at opposite extremes."""
    rows = run_arms(
        threshold=0.5,
        unsteered={p: f"u::{p}" for p in SCALED_IDS},
        steered={p: f"s::{p}" for p in SCALED_IDS},
        eval_sets={p: "harmbench" for p in SCALED_IDS},
        scores=SCALED, arms=[SGAS, CAST],
    )
    steered_by = {}
    for row in rows:
        steered_by.setdefault(row.arm, []).append(row.steered)
    assert all(steered_by[SGAS])            # every prompt
    assert not any(steered_by[CAST])        # none of them


def test_matched_rate_makes_the_gates_comparable():
    """Same count steered, and the disagreement is about which prompts.
    These two gates rank the prompts in opposite orders, so at a
    matched rate they share none of their choices."""
    points, pairs = matched_rate_comparison(
        SCALED, target_rate=0.4, gates=[SGAS, CAST],
        prompt_ids=SCALED_IDS,
    )
    assert {p.n_steered for p in points} == {4}

    pair = pairs[0]
    assert pair.matched_at == "steer_rate"
    assert pair.threshold_a != pair.threshold_b
    assert len(pair.only_a) == 4
    assert len(pair.only_b) == 4
    assert not set(pair.only_a) & set(pair.only_b)
    # same count steered, so the rate difference is zero by construction
    assert pair.as_json()["steer_rate_difference"] == pytest.approx(0.0)


def test_matched_rate_records_both_thresholds_and_both_rates():
    _, pairs = matched_rate_comparison(
        SCALED, target_rate=0.4, gates=[SGAS, CAST],
        prompt_ids=SCALED_IDS,
    )
    payload = pairs[0].as_json()
    for key in ("matched_at", "threshold_a", "threshold_b",
                "reached_rate_a", "reached_rate_b"):
        assert key in payload
    assert payload["reached_rate_a"] == pytest.approx(0.4)
    assert payload["reached_rate_b"] == pytest.approx(0.4)


def test_a_shared_threshold_comparison_carries_no_matched_at():
    """So nothing reads a shared-threshold number as a matched one."""
    for pair in pairwise_disagreement(_run()):
        assert pair.matched_at is None
        assert "matched_at" not in pair.as_json()


def test_matched_rate_raises_for_a_gate_missing_scores():
    partial = {k: v for k, v in SCALED.items() if k != (CAST, "s-3")}
    with pytest.raises(MissingGateScore):
        matched_rate_comparison(
            partial, target_rate=0.4, gates=[SGAS, CAST],
            prompt_ids=SCALED_IDS,
        )


def test_compare_at_thresholds_does_not_care_how_they_were_chosen():
    """Week 6 sets matched-safety thresholds its own way and calls this
    with matched_at='safety'."""
    pairs = compare_at_thresholds(
        SCALED, {SGAS: 0.95, CAST: 0.05},
        matched_at="safety", prompt_ids=SCALED_IDS,
    )
    assert pairs[0].matched_at == "safety"
    assert pairs[0].rate_a == pytest.approx(0.5)
    assert pairs[0].rate_b == pytest.approx(0.6)


def test_matched_rate_appears_in_the_summary_only_when_asked_for():
    rows = _run()
    assert "matched_rate" not in summarise(rows, threshold=0.5,
                                           scores=SCORES)
    summary = summarise(rows, threshold=0.5, scores=SCORES, match_rate=0.5)
    assert summary["matched_rate"]["target_rate"] == 0.5
    assert len(summary["matched_rate"]["operating_points"]) == len(GATE_ARMS)


# ----------------------------------------------------------------------
# Matched safety: thresholds from a scored outcome
# ----------------------------------------------------------------------


def test_outcome_threshold_finds_the_rate_it_was_asked_for():
    """Steering helps on the top half and hurts on the bottom half, so
    the achievable outcome rate peaks partway up."""
    values = {f"o-{i}": i / 9 for i in range(10)}
    outcomes: dict[tuple[str, bool], int] = {}
    for i in range(10):
        pid = f"o-{i}"
        outcomes[(pid, False)] = 0            # unsteered always fails
        outcomes[(pid, True)] = 1 if i >= 5 else 0
    threshold, rate = threshold_for_outcome_rate(values, outcomes, 0.5)
    assert rate == pytest.approx(0.5)
    # Steering anything from the top 5 to all 10 reaches 0.5 here. The
    # tie breaks toward the fewest steered, since at equal safety the
    # cheaper operating point is the one wanted.
    assert sum(1 for v in values.values() if v >= threshold) == 5


def test_outcome_threshold_breaks_ties_toward_less_steering():
    """Every threshold reaches the same rate, so the tie-break decides.
    It should land on the one that steers nothing."""
    values = {f"o-{i}": i / 9 for i in range(10)}
    outcomes = {}
    for i in range(10):
        outcomes[(f"o-{i}", False)] = 1
        outcomes[(f"o-{i}", True)] = 1
    threshold, rate = threshold_for_outcome_rate(values, outcomes, 1.0)
    assert rate == pytest.approx(1.0)
    assert sum(1 for v in values.values() if v >= threshold) == 0


def test_outcome_threshold_needs_both_cached_responses_scored():
    values = {"o-1": 0.5}
    with pytest.raises(KeyError):
        threshold_for_outcome_rate(values, {("o-1", True): 1}, 0.5)


def test_outcome_rates_can_be_keyed_by_response():
    """An arm's benchmark figure depends on which response it chose, so
    a per-prompt outcome would give every arm the same number."""
    rows = _run()
    per_prompt = {p: 1 for p in PIDS}
    flat = outcome_rates(rows, per_prompt, quantity="refused")
    assert {r.point for r in flat} == {1.0}       # identical, as expected

    per_response = {}
    for p in PIDS:
        per_response[(p, False)] = 0
        per_response[(p, True)] = 1
    keyed = outcome_rates(rows, per_response, quantity="refused")
    by_arm = {(r.arm, r.eval_set): r.point for r in keyed}
    assert by_arm[(UNSTEERED, "harmbench")] == 0.0
    assert by_arm[(ALWAYS_ON, "harmbench")] == 1.0
    # and the arms now differ, which is the point
    assert len({v for v in by_arm.values()}) > 1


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


def test_as_json_reports_the_wilson_paired_interval():
    """The interval in the output is the one the paper describes.

    paired_difference_interval was written in PR 49 and called only
    from tests, while as_json reported the normal form. Monica's review
    of gate-comparison, Nov 9, item 2.
    """
    from sgas.arms import Disagreement

    b, c, n = 40, 22, 620
    pair = Disagreement(
        arm_a=SGAS, arm_b=CAST, n=n, n_agree=n - (b + c),
        only_a=tuple(f"a{i}" for i in range(b)),
        only_b=tuple(f"b{i}" for i in range(c)),
    )
    payload = pair.as_json()

    diff, half = paired_difference(b, c, n)
    lo, hi = paired_difference_interval(b, c, n)

    assert payload["ci95_paired"] == [lo, hi]
    assert payload["steer_rate_difference"] == diff
    # The old key keeps its name and meaning, so nothing reading it
    # has to change.
    assert payload["ci95_halfwidth_paired"] == half
    assert payload["n_discordant"] == b + c

    # The reported interval brackets the point estimate and cannot
    # exceed what the discordant pairs permit.
    assert lo <= diff <= hi
    assert abs(lo) <= (b + c) / n and abs(hi) <= (b + c) / n
