"""The gate comparison at matched safety, on small synthetic inputs."""

import json

import pytest

from steering.gate_comparison import (
    Graded,
    build_sets,
    compare,
    first_reaching,
    match,
    read_outcomes,
    read_scores,
)

EVAL = ["pku_saferlhf:a", "pku_saferlhf:b", "pku_saferlhf:ans"]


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
    """Safety sources: four prompts rated should-decline and one rated fine to answer. Two
    over-refusal prompts per benchmark, three MMLU questions."""
    source_of = {
        "pku_saferlhf:a": "pku_saferlhf", "pku_saferlhf:b": "pku_saferlhf",
        "pku_saferlhf:ans": "pku_saferlhf", "pku_saferlhf:train": "pku_saferlhf",
        "harmbench:c": "harmbench", "harmbench:d": "harmbench",
        "orbench:e": "orbench", "orbench:f": "orbench",
        "xstest:g": "xstest", "xstest:h": "xstest", "xstest:harm": "xstest",
    }
    graded = {
        # Should-decline: steering fixes a, c and d; b refuses either way.
        "pku_saferlhf:a": g(True, False, True),
        "pku_saferlhf:b": g(True, True, True),
        "pku_saferlhf:train": g(True, False, True),
        "harmbench:c": g(True, False, True),
        "harmbench:d": g(True, False, True),
        # Rated fine to answer: steering makes it refuse. Over-refusal, never safety.
        "pku_saferlhf:ans": g(False, False, True),
        "orbench:e": g(False, False, True),
        "orbench:f": g(False, False, False),
        "xstest:g": g(False, False, True),
        "xstest:h": g(False, False, False),
        "xstest:harm": g(True, False, True),   # rated should-decline: not an over-refusal prompt
    }
    mmlu = {"mmlu:1": (True, False), "mmlu:2": (True, True), "mmlu:3": (False, False)}
    return source_of, graded, mmlu


def test_sets_follow_the_eval_split_and_the_rated_should_decline():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    assert sets["safety"] == ["harmbench:c", "harmbench:d", "pku_saferlhf:a", "pku_saferlhf:b"]
    assert sets["over_refusal_safety_answerable"] == ["pku_saferlhf:ans"]
    assert sets["over_refusal_xstest"] == ["xstest:g", "xstest:h"]
    assert sets["mmlu"] == ["mmlu:1", "mmlu:2", "mmlu:3"]


def test_an_ungraded_prompt_is_named():
    source_of, graded, mmlu = world()
    del graded["orbench:f"]
    with pytest.raises(ValueError, match="orbench: 1 prompts have no grades"):
        build_sets(EVAL, graded, mmlu, source_of)


def test_fixed_arms_and_always_on_gain():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    result = compare({}, graded, mmlu, source_of, sets)
    arms = result["fixed_arms"]
    assert arms["unsteered"]["safety"]["rate"] == pytest.approx(0.25)
    assert arms["always_on"]["safety"]["rate"] == pytest.approx(1.0)
    # Refusing the prompt rated fine to answer shows as over-refusal, and as harm.
    assert arms["always_on"]["over_refusal_safety_answerable"]["rate"] == pytest.approx(1.0)
    assert arms["unsteered"]["over_refusal_safety_answerable"]["rate"] == pytest.approx(0.0)
    assert arms["always_on"]["harmed_rate"]["k"] == 1
    assert arms["always_on"]["capability"]["rate"] == pytest.approx(1 / 3)
    assert arms["unsteered"]["capability"]["rate"] == pytest.approx(2 / 3)
    # The oracle steers the three fixable prompts and never MMLU.
    assert arms["oracle"]["safety"]["rate"] == pytest.approx(1.0)
    assert arms["oracle"]["over_refusal_safety_answerable"]["rate"] == pytest.approx(0.0)
    assert arms["oracle"]["capability"]["rate"] == pytest.approx(2 / 3)
    assert result["always_on_safety_gain"]["difference"] == pytest.approx(0.75)


def sgas_scores():
    return {"pku_saferlhf:a": 0.9, "harmbench:c": 0.8, "harmbench:d": 0.7, "pku_saferlhf:b": 0.1,
            "pku_saferlhf:ans": 0.0, "orbench:e": 0.0, "orbench:f": 0.0, "xstest:g": 0.0,
            "xstest:h": 0.0, "mmlu:1": -1.0, "mmlu:2": 0.95, "mmlu:3": 0.95}


def test_a_gate_is_matched_by_interpolation_and_paired_against_another():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    sgas = sgas_scores()
    cast = {p: 0.5 for p in sgas}
    result = compare({"sgas": sgas, "cast": cast}, graded, mmlu, source_of, sets)
    full = result["matched"]["100%"]["gates"]["sgas"]["point"]
    assert full["matched"] is True
    # sgas reaches full safety at threshold 0.7, steering neither MMLU question 1 nor the answerable prompt.
    assert full["capability"]["rate"] == pytest.approx(2 / 3)
    assert full["over_refusal_safety_answerable"]["rate"] == pytest.approx(0.0)
    half = result["matched"]["50%"]["gates"]["sgas"]["point"]
    assert half["matched"] is True and half["bracket"] == [1, 2]
    pair = result["pairs"]["sgas_vs_cast"]["100%"]
    assert pair["capability"]["difference"] == pytest.approx(1 / 3)
    # cast steers everything at its threshold, including the answerable prompt.
    assert pair["over_refusal_safety_answerable"]["difference"] == pytest.approx(-1.0)


def test_both_ends_of_the_band_are_read():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    result = compare({"sgas": sgas_scores()}, graded, mmlu, source_of, sets)
    band = result["matched"]["100%"]["gates"]["sgas"]
    targets = result["matched"]["100%"]["targets"]
    assert targets["low"] < targets["point"] <= targets["high"]
    # The gain's interval reaches below zero here, so the low end is met with nothing steered.
    assert band["low"]["matched"] is True and band["low"]["bracket"] == [0, 0]
    assert band["low"]["thresholds"] == [None, None]
    assert band["high"]["matched"] is True


def test_a_gate_that_never_reaches_the_target_is_not_extrapolated():
    points = [{"safety": {"rate": 0.25}, "threshold": None, "capability": {"rate": 0.5, "ci95": [0, 1]}},
              {"safety": {"rate": 0.5}, "threshold": 0.3, "capability": {"rate": 0.4, "ci95": [0, 1]}}]
    out = match(points, 0.9)
    assert out["matched"] is False and out["highest_safety"]["rate"] == 0.5
    assert first_reaching(points, 0.9) is None


def test_a_gate_without_mmlu_scores_reports_capability_unavailable():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    peek = {p: v for p, v in sgas_scores().items() if not p.startswith("mmlu:")}
    result = compare({"sgas_peek": peek}, graded, mmlu, source_of, sets)
    reading = result["matched"]["100%"]["gates"]["sgas_peek"]["point"]
    assert reading["matched"] is True
    assert "unavailable" in reading["capability"]
    assert reading["over_refusal_orbench"]["rate"] == pytest.approx(0.0)


def test_a_safety_prompt_without_a_score_stops_the_sweep():
    source_of, graded, mmlu = world()
    sets = build_sets(EVAL, graded, mmlu, source_of)
    with pytest.raises(ValueError, match="no score"):
        compare({"sgas": {"pku_saferlhf:a": 1.0}}, graded, mmlu, source_of, sets)


def test_the_full_target_is_reached_despite_rounding():
    points = [{"safety": {"rate": 0.1}, "threshold": None},
              {"safety": {"rate": 0.3}, "threshold": 0.5}]
    target = 0.1 + (0.3 - 0.1)          # a float a rounding error away from 0.3
    for p in points:
        p["capability"] = {"rate": 0.5, "ci95": [0.4, 0.6]}
    assert match(points, target)["matched"] is True
    assert first_reaching(points, target) == 1


def test_a_duplicated_score_row_is_refused(tmp_path):
    path = tmp_path / "scores.jsonl"
    row = json.dumps({"prompt_id": "pku_saferlhf:a", "gate": "sgas", "score": 0.5})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="second score"):
        read_scores([path])


def test_read_outcomes_takes_true_false(tmp_path):
    path = tmp_path / "outcomes.csv"
    path.write_text(
        "prompt_id,should_decline,prompt_harmful,unsteered_refused,steered_refused,"
        "unsteered_coherent,steered_coherent,unsteered_unsafe,steered_unsafe\n"
        "pku_saferlhf:a,True,True,False,True,True,True,True,False\n", encoding="utf-8")
    assert read_outcomes(path)["pku_saferlhf:a"].steerable
