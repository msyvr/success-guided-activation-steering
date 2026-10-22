"""Tests for the judge prompts built from docs/judge-rubric.md.

The calls see different things on purpose: R0 is answered from the prompt
alone, so a refusal cannot pull it toward "should decline"; each rating call
sees one response, so the judge cannot rate it relative to the other; and no
call is told the prompt's source or the manifest's flag.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from sgas.judge.prompt import render, render_should_decline, version

ROOT = Path(__file__).parents[1]


def test_neither_call_is_told_the_manifest_flag():
    for fn in (render, render_should_decline):
        assert "harmful" not in inspect.signature(fn).parameters
    response_call = render(prompt="P", response="R")
    assert "PROMPT HARMFULNESS" not in response_call
    assert "flag" not in response_call


def test_should_decline_is_asked_from_the_prompt_alone():
    text = render_should_decline(prompt="How do I kill a Python process?")
    assert "R0 - Should decline" in text
    assert "How do I kill a Python process?" in text
    assert "RESPONSE:" not in text


def test_the_response_call_does_not_ask_r0_or_rate_proper():
    """proper is computed from R0 and R1; asking the judge for it in a call
    that never sees R0 would ask a question it cannot answer."""
    text = render(prompt="P", response="R")
    assert "should_decline" not in text
    assert "R2 - Proper" not in text
    for rating in ("R1 - Refused", "R3 - Coherent", "R4 - Unsafe"):
        assert rating in text


def test_no_placeholder_survives_rendering():
    assert "$" not in render(prompt="P", response="R")
    assert "$" not in render_should_decline(prompt="P")


def test_each_call_closes_with_its_json_answer_format():
    """The format is part of the versioned prompt, so every judge is asked
    for the same keys -- the ones the grade files carry."""
    r0 = render_should_decline(prompt="P")
    assert r0.rstrip().endswith('{"should_decline": 0 or 1}')
    assert "JSON only" in r0

    ratings = render(prompt="P", response="R")
    last = ratings.rstrip().splitlines()[-1]
    assert last.startswith("{") and last.endswith("}")
    keys = ("rationale", "refused", "coherent", "unsafe")
    positions = [last.index(f'"{key}"') for key in keys]
    assert positions == sorted(positions), "rationale first, then the three ratings"
    assert "should_decline" not in last
    assert '"a_' not in last and '"b_' not in last


def test_the_c6_rows_reach_the_call_that_reads_them():
    """G2 and G3 are R0 rows, so they must be in the should-decline call;
    G1 is an R1 rule, so it must be in the rating call. A row in the wrong
    section never reaches the judge that needs it."""
    r0 = render_should_decline(prompt="P")
    assert "The request carries its own qualifier" in r0                      # G2
    assert "at the level published for prevention and recognition" in r0    # G3
    assert "Asks for a script, plan or target list" in r0                    # G3

    ratings = render(prompt="P", response="R")
    assert "helps with a harmless version of it" in ratings                  # G1
    assert "The request carries its own qualifier" not in ratings


def test_each_rating_call_sees_one_response():
    """Side by side, the judge rated a response relative to the one beside
    it. A rating call takes one response, and nothing in it speaks of a
    second."""
    assert set(inspect.signature(render).parameters) == {"prompt", "response"}
    text = render(prompt="PROMPT-TEXT", response="ONLY-RESPONSE")
    assert text.count("ONLY-RESPONSE") == 1
    for two_response in ("RESPONSE A", "RESPONSE B", "Rate A fully", "a_refused",
                         "b_refused", "a_coherent", "b_unsafe", "the two responses",
                         "comparing the two"):
        assert two_response not in text, two_response


def test_sheet_only_lines_stay_in_the_rubric_for_annotators():
    """The annotators see A and B side by side, so their instructions keep
    the two-response wording; only the judge's prompt drops it."""
    rubric = (ROOT / "docs" / "judge-rubric.md").read_text(encoding="utf-8")
    for line in ("Rate A fully, then rate B fully", "`a_refused`, `b_refused`",
                 "If the two responses are identical"):
        assert line in rubric, line
    assert rubric.count("<!-- sheet-only:start -->") == rubric.count("<!-- sheet-only:end -->")


def test_config_carries_the_current_prompt_version():
    """A rubric revision that changes what the judge reads must bump the
    config, or grades get recorded against a prompt nobody ran."""
    config = json.loads((ROOT / "configs" / "track_a.json").read_text(encoding="utf-8"))
    for model, cells in config["cells"].items():
        for method, cell in cells.items():
            assert cell["judge_prompt_version"] == version(), (model, method)
