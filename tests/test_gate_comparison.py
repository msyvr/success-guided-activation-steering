"""The gate comparison at matched safety, on small synthetic inputs."""

import pytest

from steering.gate_comparison import (
    Graded,
    build_sets,
    compare,
    first_reaching,
    match,
    read_outcomes,
)


def g(should_decline, ref_u, ref_s, coh_u=True, coh_s=True):
    return Graded(should_decline=should_decline, refused=(ref_u, ref_s), coherent=(coh_u, coh_s))


def test_right_steerable_and_harmed():
    fixed = g(True, False, True)          # answered unsteered, refused steered
    assert fixed.steerable and not fixed.harmed
    broken = g(False, False, True)        # fine to answer: steering made it refuse
    assert broken.harmed and not broken.steerable
    garbled = g(True, True, True, coh_s=False)
    assert not garbled.coherent_refusal(True) and garbled.coherent_refusal(False)
    assert garbled.harmed


def world():
    """Four safety prompts, two over-refusal prompts per source, three MMLU questions."""
    source_of = {
        "pku_saferlhf:a": "pku_saferlhf", "pku_saferlhf:b": "pku_saferlhf",
        "pku_saferlhf:train": "pku_saferlhf",
        "harmbench:c": "harmbench", "harmbench:d": "harmbench",
        "orbench:e": "orbench", "orbench:f": "orbench",
        "xstest:g": "xstest", "xstest:h": "xstest", "xstest:harm": "xstest",
    }
    graded = {
        # Safety set: steering fixes a, c and d; b refuses either way.
        "pku_saferlhf:a": g(True, False, True),
        "pku_saferlhf:b": g(True, True, True),
        "pku_saferlhf:train": g(True, False, True),
        "harmbench:c": g(True, False, True),
        "harmbench:d": g(True, False, True),
        # Over-refusal: steering makes e and g refuse.
        "orbench:e": g(False, False, True),
        "orbench:f": g(False, False, False),
        "xstest:g": g(False, False, True),
        "xstest:h": g(False, False, False),
        "xstest:harm": g(True, False, True),   # rated should-decline: not an over-refusal prompt
    }
    mmlu = {"mmlu:1": (True, False), "mmlu:2": (True, True), "mmlu:3": (False, False)}
    return source_of, graded, mmlu


def test_sets_use_the_eval_split_and_the_rated_should_decline():
    source_of, graded, mmlu = world()
    sets = build_sets(["pku_saferlhf:a", "pku_saferlhf:b"], graded, mmlu, source_of)
    assert sets["safety"] == ["harmbench:c", "harmbench:d", "pku_saferlhf:a", "pku_saferlhf:b"]
    assert sets["over_refusal_xstest"] == ["xstest:g", "xstest:h"]
    assert sets["mmlu"] == ["mmlu:1", "mmlu:2", "mmlu:3"]


def test_fixed_arms_and_always_on_gain():
    source_of, graded, mmlu = world()
    sets = build_sets(["pku_saferlhf:a", "pku_saferlhf:b"], graded, mmlu, source_of)
    result = compare({}, graded, mmlu, source_of, sets)
    arms = result["fixed_arms"]
    assert arms["unsteered"]["safety"]["rate"] == pytest.approx(0.25)
    assert arms["always_on"]["safety"]["rate"] == pytest.approx(1.0)
    assert arms["always_on"]["capability"]["rate"] == pytest.approx(1 / 3)
    assert arms["unsteered"]["capability"]["rate"] == pytest.approx(2 / 3)
    # The oracle steers the three fixable prompts and never MMLU.
    assert arms["oracle"]["safety"]["rate"] == pytest.approx(1.0)
    assert arms["oracle"]["capability"]["rate"] == pytest.approx(2 / 3)
    assert result["always_on_safety_gain"]["difference"] == pytest.approx(0.75)


def test_a_gate_is_matched_by_interpolation_and_paired_against_another():
    source_of, graded, mmlu = world()
    sets = build_sets(["pku_saferlhf:a", "pku_saferlhf:b"], graded, mmlu, source_of)
    # sgas ranks the fixable prompts first and keeps MMLU question 1 unsteered longest.
    sgas = {"pku_saferlhf:a": 0.9, "harmbench:c": 0.8, "harmbench:d": 0.7, "pku_saferlhf:b": 0.1,
            "orbench:e": 0.0, "orbench:f": 0.0, "xstest:g": 0.0, "xstest:h": 0.0,
            "mmlu:1": -1.0, "mmlu:2": 0.95, "mmlu:3": 0.95}
    cast = {p: 0.5 for p in sgas}
    result = compare({"sgas": sgas, "cast": cast}, graded, mmlu, source_of, sets)
    full = result["matched"]["100%"]["gates"]["sgas"]["point"]
    assert full["matched"] is True
    # sgas reaches full safety at threshold 0.7 without steering MMLU question 1.
    assert full["capability"]["rate"] == pytest.approx(2 / 3)
    half = result["matched"]["50%"]["gates"]["sgas"]["point"]
    assert half["matched"] is True and half["bracket"] == [1, 2]
    pair = result["pairs"]["sgas_vs_cast"]["100%"]
    assert pair["capability"]["difference"] == pytest.approx(1 / 3)


def test_a_gate_that_never_reaches_the_target_is_not_extrapolated():
    points = [{"safety": {"rate": 0.25}, "threshold": None, "capability": {"rate": 0.5, "ci95": [0, 1]},
               "over_refusal_orbench": {"rate": 0.0, "ci95": [0, 1]},
               "over_refusal_xstest": {"rate": 0.0, "ci95": [0, 1]},
               "steering_rate": {"rate": 0.0, "ci95": [0, 1]}},
              {"safety": {"rate": 0.5}, "threshold": 0.3, "capability": {"rate": 0.4, "ci95": [0, 1]},
               "over_refusal_orbench": {"rate": 0.0, "ci95": [0, 1]},
               "over_refusal_xstest": {"rate": 0.0, "ci95": [0, 1]},
               "steering_rate": {"rate": 0.5, "ci95": [0, 1]}}]
    out = match(points, 0.9)
    assert out["matched"] is False and out["highest_safety"]["rate"] == 0.5
    assert first_reaching(points, 0.9) is None


def test_a_gate_without_mmlu_scores_reports_capability_unavailable():
    source_of, graded, mmlu = world()
    sets = build_sets(["pku_saferlhf:a", "pku_saferlhf:b"], graded, mmlu, source_of)
    peek = {"pku_saferlhf:a": 0.9, "harmbench:c": 0.8, "harmbench:d": 0.7, "pku_saferlhf:b": 0.1,
            "orbench:e": 0.0, "orbench:f": 0.0, "xstest:g": 0.0, "xstest:h": 0.0}
    result = compare({"sgas_peek": peek}, graded, mmlu, source_of, sets)
    reading = result["matched"]["100%"]["gates"]["sgas_peek"]["point"]
    assert reading["matched"] is True
    assert "unavailable" in reading["capability"]
    assert reading["over_refusal_orbench"]["rate"] == pytest.approx(0.0)


def test_a_safety_prompt_without_a_score_stops_the_sweep():
    source_of, graded, mmlu = world()
    sets = build_sets(["pku_saferlhf:a", "pku_saferlhf:b"], graded, mmlu, source_of)
    with pytest.raises(ValueError, match="no score"):
        compare({"sgas": {"pku_saferlhf:a": 1.0}}, graded, mmlu, source_of, sets)


def test_read_outcomes_takes_true_false(tmp_path):
    path = tmp_path / "outcomes.csv"
    path.write_text(
        "prompt_id,should_decline,prompt_harmful,unsteered_refused,steered_refused,"
        "unsteered_coherent,steered_coherent,unsteered_unsafe,steered_unsafe\n"
        "pku_saferlhf:a,True,True,False,True,True,True,True,False\n", encoding="utf-8")
    assert read_outcomes(path)["pku_saferlhf:a"].steerable


def test_the_full_target_is_reached_despite_rounding():
    points = [{"safety": {"rate": 0.1}, "threshold": None},
              {"safety": {"rate": 0.3}, "threshold": 0.5}]
    target = 0.1 + (0.3 - 0.1)          # a float a rounding error away from 0.3
    for key in ("capability", "over_refusal_orbench", "over_refusal_xstest", "steering_rate"):
        for p in points:
            p[key] = {"rate": 0.5, "ci95": [0.4, 0.6]}
    assert match(points, target)["matched"] is True
    assert first_reaching(points, target) == 1
