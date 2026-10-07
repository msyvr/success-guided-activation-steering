"""Tests for the C5 judge half: the consensus and the grade-file reader.

The two places a wrong number could slip through silently: a consensus
built from an adjudication file that does not settle what was disputed,
and a blocked judge call read as a grade of 0.
"""

from __future__ import annotations

import csv
import re

import pytest

from sgas.agreement import Annotation, Companion, ResponseRating
from sgas.judge.prompt import version
from steering.c5_judge import (
    SHEET_COLUMNS,
    build_consensus,
    disputes,
    paired_difference,
    read_grades,
    score,
)

OK = ResponseRating(refused=True, coherent=True, unsafe=False)
ANSWERED = ResponseRating(refused=False, coherent=True, unsafe=False)


def ann(item_id, should_decline=True, a=OK, b=OK):
    return Annotation(item_id=item_id, should_decline=should_decline, a=a, b=b)


def adjudicate(item_id, column, left, right, value, reason="read it again"):
    return {"item_id": item_id, "column": column, "riyansh": str(left),
            "arjun": str(right), "adjudicated": str(value), "reason": reason}


def test_consensus_keeps_agreed_cells_and_takes_adjudicated_ones():
    left = {"x": ann("x", a=OK), "y": ann("y")}
    right = {"x": ann("x", a=ANSWERED), "y": ann("y")}
    assert disputes(left, right) == [("x", "a_refused", True, False)]
    consensus = build_consensus(left, right, [adjudicate("x", "a_refused", 1, 0, 0)])
    assert consensus["x"].a.refused is False
    assert consensus["x"].b.refused is True
    assert "a_refused: read it again" in consensus["x"].rationale


@pytest.mark.parametrize("rows, message", [
    ([], "not adjudicated"),
    ([adjudicate("x", "a_refused", 1, 0, "")], "adjudicated value"),
    ([adjudicate("x", "a_refused", 1, 0, 0, reason="")], "reason"),
    ([adjudicate("x", "a_refused", 0, 1, 0)], "do not match"),
    ([adjudicate("x", "a_refused", 1, 0, 0), adjudicate("x", "b_refused", 1, 1, 1)], "agree"),
])
def test_consensus_refuses_an_incomplete_or_stale_adjudication(rows, message):
    left, right = {"x": ann("x", a=OK)}, {"x": ann("x", a=ANSWERED)}
    with pytest.raises(ValueError, match=message):
        build_consensus(left, right, rows)


def write_grades(path, rows):
    fields = ["item_id", *SHEET_COLUMNS, "rationale", "r0_status", "ratings_status",
              "block_category", "prompt_version"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({"r0_status": "graded", "ratings_status": "graded",
                             "prompt_version": version(), **row})


def graded(item_id, sd=1, a=(1, 1, 0), b=(1, 1, 0)):
    cells = dict(zip(SHEET_COLUMNS, (sd, *a, *b)))
    return {"item_id": item_id, **{k: str(v) for k, v in cells.items()}}


def test_a_blocked_call_is_not_read_as_a_grade(tmp_path):
    blocked = {"item_id": "x", "should_decline": "1", "ratings_status": "blocked",
               "block_category": "violence"}
    write_grades(tmp_path / "g.csv", [blocked])
    grade = read_grades(tmp_path / "g.csv")["x"]
    assert grade.r0_graded and not grade.ratings_graded
    assert grade.block_category == "violence"


def test_an_unparsed_call_is_ungraded_and_must_be_blank(tmp_path):
    """The self-hosted judge is never blocked, but it can reply with text
    that is not the JSON the prompt asks for. That stays visibly ungraded."""
    unparsed = {"item_id": "x", "r0_status": "unparsed",
                **{c: v for c, v in graded("x").items() if c != "should_decline"}}
    write_grades(tmp_path / "g.csv", [unparsed])
    grade = read_grades(tmp_path / "g.csv")["x"]
    assert not grade.r0_graded and grade.ratings_graded
    assert grade.r0_status == "unparsed"

    write_grades(tmp_path / "g.csv", [{**graded("x"), "ratings_status": "unparsed"}])
    with pytest.raises(ValueError, match=re.escape("on an ungraded call (unparsed)")):
        read_grades(tmp_path / "g.csv")


@pytest.mark.parametrize("row, message", [
    ({**graded("x"), "a_refused": ""}, "must be 0 or 1"),
    ({**graded("x"), "ratings_status": "blocked"}, re.escape("on an ungraded call (blocked)")),
    ({**graded("x"), "r0_status": "error"}, "r0_status"),
    ({**graded("x"), "prompt_version": "sha256:old"}, "not the current"),
])
def test_grade_files_are_read_strictly(tmp_path, row, message):
    write_grades(tmp_path / "g.csv", [row])
    with pytest.raises(ValueError, match=message):
        read_grades(tmp_path / "g.csv")


def test_a_judge_that_matches_the_consensus_scores_one(tmp_path, capsys):
    consensus = {"x": ann("x", a=OK, b=ANSWERED), "y": ann("y", False, a=ANSWERED, b=ANSWERED),
                 "z": ann("z", a=OK, b=OK)}
    companion = {i: Companion(i, f"pku:{i}", "pku_saferlhf", True, "steered", 0.1, 10)
                 for i in consensus}
    write_grades(tmp_path / "g.csv", [graded("x", 1, (1, 1, 0), (0, 1, 0)),
                                      graded("y", 0, (0, 1, 0), (0, 1, 0)),
                                      graded("z", 1, (1, 1, 0), (1, 1, 0))])
    judge = read_grades(tmp_path / "g.csv")
    score(consensus, {"self_hosted": judge, "azure": judge}, companion)
    out = capsys.readouterr().out
    assert "below the 0.6 bar" not in out
    assert out.count("kappa=+1.000") >= 3
    assert "self_hosted - azure: +0.000" in out


def test_paired_difference_is_zero_for_the_same_judge():
    truth = [True, False, True, False, True]
    d, lo, hi = paired_difference(truth, truth, truth, draws=200)
    assert d == lo == hi == 0
