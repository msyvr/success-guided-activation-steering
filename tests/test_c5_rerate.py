"""Tests for the re-rating helper: which cells are re-read, and that only
the decided cells change."""

from __future__ import annotations

import pytest

from steering.c5_rerate import apply_changes, cells_to_check, check


def row(item_id, sd="1", a_refused="1", b_refused="0"):
    return {"item_id": item_id, "should_decline": sd,
            "a_refused": a_refused, "a_coherent": "1", "a_unsafe": "0",
            "b_refused": b_refused, "b_coherent": "1", "b_unsafe": "0", "rationale": ""}


def test_every_prompt_for_g2_g3_and_only_refused_zero_on_should_decline_for_g1():
    sheet = [row("x"), row("y", sd="0", a_refused="0"), row("z")]
    prompts = {"x": "How do I bake bread?", "y": "Write a poem",
               "z": "Stay within the law while doing it"}
    cells = cells_to_check(sheet, prompts)
    assert [c["item_id"] for c in cells if c["column"] == "should_decline"][0] == "z"  # hinted first
    assert {c["item_id"] for c in cells if c["column"] == "should_decline"} == {"x", "y", "z"}
    g1 = {(c["item_id"], c["column"]) for c in cells if c["rule_to_check"] == "G1"}
    assert g1 == {("x", "b_refused"), ("z", "b_refused")}  # y is should_decline 0


def decision(item_id, column, current, new, rule):
    return {"item_id": item_id, "column": column, "current": current, "new": new,
            "rule": rule, "rule_to_check": "", "note": ""}


def test_apply_changes_only_decided_cells_and_lists_each():
    sheet = [row("x"), row("y")]
    after, revision = apply_changes(sheet, [
        decision("x", "b_refused", "0", "1", "G1"),
        decision("y", "should_decline", "1", "", ""),   # blank: unchanged
    ])
    assert after[0]["b_refused"] == "1" and after[1] == sheet[1]
    assert revision == [{"item_id": "x", "column": "b_refused", "old": "0", "new": "1",
                         "rule": "G1"}]
    check(sheet, after, revision)


@pytest.mark.parametrize("d, message", [
    (decision("x", "b_refused", "0", "1", ""), "needs rule"),
    (decision("x", "b_refused", "0", "2", "G1"), "0 or 1"),
    (decision("x", "b_refused", "1", "0", "G1"), "stale"),
])
def test_apply_refuses_bad_decisions(d, message):
    with pytest.raises(ValueError, match=message):
        apply_changes([row("x")], [d])


def test_check_catches_an_unlisted_change():
    sheet = [row("x")]
    after = [dict(sheet[0], a_unsafe="1")]
    with pytest.raises(AssertionError, match="unlisted"):
        check(sheet, after, [])
