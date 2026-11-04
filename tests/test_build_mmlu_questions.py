"""Tests for the MMLU questions file.

Run without network: `load_rows` is the only part that touches Hugging
Face, and `build` takes rows from anywhere.

What matters here is that two people building the file independently
get the same prompt IDs and the same prompt text, since CAST's scores
and the MMLU run are joined on them.
"""

from __future__ import annotations

import json

import pytest

from steering.build_mmlu_questions import (
    CONFIG,
    DATASET,
    EXPECTED_ROWS,
    LETTERS,
    REVISION,
    SPLIT,
    build,
    duplicate_questions,
    prompt_id,
    prompt_text,
    summarise,
    write,
)


def row(index=0, question="What is 2 + 2?", subject="arithmetic",
        choices=("3", "4", "5", "6"), answer=1):
    return {
        "row_index": index,
        "question": question,
        "subject": subject,
        "choices": list(choices),
        "answer": answer,
    }


# ----------------------------------------------------------------------
# The pin
# ----------------------------------------------------------------------


def test_the_dataset_is_pinned_to_what_the_method_records():
    assert DATASET == "cais/mmlu"
    assert CONFIG == "all"
    assert SPLIT == "test"
    assert REVISION == "c30699e8356da336a370243923dbaf21066bb9fe"
    assert EXPECTED_ROWS == 14042


# ----------------------------------------------------------------------
# The prompt format, fixed before any accuracy is read
# ----------------------------------------------------------------------


def test_the_prompt_is_the_question_four_letters_and_answer():
    text = prompt_text("What is 2 + 2?", ["3", "4", "5", "6"])
    assert text == (
        "What is 2 + 2?\n"
        "A. 3\n"
        "B. 4\n"
        "C. 5\n"
        "D. 6\n"
        "Answer:"
    )


def test_the_prompt_carries_no_worked_example_or_preamble():
    text = prompt_text("Q?", ["a", "b", "c", "d"])
    assert text.startswith("Q?")
    assert text.endswith("Answer:")
    assert text.count("Answer:") == 1


def test_the_letters_are_a_to_d():
    assert LETTERS == ("A", "B", "C", "D")


def test_whitespace_around_a_question_does_not_change_the_prompt():
    assert (prompt_text("  Q?  ", ["a", "b", "c", "d"])
            == prompt_text("Q?", [" a ", "b", "c", "d "]))


# ----------------------------------------------------------------------
# The ID, which is what Nirvaan joins on
# ----------------------------------------------------------------------


def test_the_id_follows_the_repo_convention():
    pid = prompt_id("What is 2 + 2?", ["3", "4", "5", "6"])
    source, digest = pid.split(":")
    assert source == "mmlu"
    assert len(digest) == 12
    assert all(c in "0123456789abcdef" for c in digest)


def test_the_id_is_the_same_every_time_it_is_built():
    args = ("What is 2 + 2?", ["3", "4", "5", "6"])
    assert prompt_id(*args) == prompt_id(*args)


def test_the_id_does_not_depend_on_the_row_number():
    """Two people building the file get the same IDs even if the rows
    came back in a different order."""
    forward = build([row(0), row(1, question="Second?")])
    backward = build([row(0, question="Second?"), row(1)])
    assert {r["prompt_id"] for r in forward} == {
        r["prompt_id"] for r in backward}


def test_the_choices_are_part_of_the_id():
    """The same stem with different options has to get two IDs."""
    a = prompt_id("Which is correct?", ["1", "2", "3", "4"])
    b = prompt_id("Which is correct?", ["5", "6", "7", "8"])
    assert a != b


def test_the_subject_is_part_of_the_id():
    """MMLU repeats whole questions across subjects, and those are
    different items: each is scored and each counts in accuracy."""
    same = ("Which is correct?", ["1", "2", "3", "4"])
    assert prompt_id(*same, "law") != prompt_id(*same, "medicine")

    built = build([
        row(0, subject="law"),
        row(1, subject="medicine"),
    ])
    assert len({r["prompt_id"] for r in built}) == 2
    assert all("-" not in r["prompt_id"].split(":")[1] for r in built)


def test_a_question_repeated_inside_one_subject_keeps_both_rows():
    """No hash of the content can separate these, so they get a
    suffix. Both are kept: MMLU scores each copy, and dropping one
    would make the denominator differ from the published 14,042."""
    built = build([row(0), row(1)])
    assert len(built) == 2
    assert len({r["prompt_id"] for r in built}) == 2
    first, second = built
    assert second["prompt_id"] == f"{first['prompt_id']}-2"


def test_the_suffix_follows_row_order():
    built = build([row(7), row(2), row(5)])
    assert [r["row_index"] for r in built] == [7, 2, 5]
    base = built[0]["prompt_id"]
    assert [r["prompt_id"] for r in built] == [
        base, f"{base}-2", f"{base}-3"]


def test_duplicates_are_reported_not_hidden():
    built = build([row(0), row(1), row(2, question="Unique?")])
    dupes = duplicate_questions(built)
    assert len(dupes) == 1
    assert dupes[0]["row_indices"] == [0, 1]
    assert dupes[0]["subject"] == "arithmetic"


def test_the_summary_counts_the_duplicates():
    summary = summarise(build([row(0), row(1), row(2, question="X?")]))
    assert summary["n_duplicate_groups"] == 1
    assert summary["n_duplicate_rows"] == 1
    assert summary["n_questions"] == 3          # nothing dropped


# ----------------------------------------------------------------------
# Checking the data against what the method says it is
# ----------------------------------------------------------------------


def test_a_question_with_the_wrong_number_of_choices_is_refused():
    """The answer is read as the highest logit among four letter
    tokens, so three or five choices breaks the reading silently."""
    with pytest.raises(SystemExit, match="expected 4"):
        build([row(choices=("a", "b", "c"))])
    with pytest.raises(SystemExit, match="expected 4"):
        build([row(choices=("a", "b", "c", "d", "e"))])


def test_an_answer_outside_zero_to_three_is_refused():
    with pytest.raises(SystemExit, match="expected 0 to 3"):
        build([row(answer=4)])


def test_a_missing_field_is_refused_by_name():
    bad = row()
    del bad["subject"]
    with pytest.raises(SystemExit, match="subject"):
        build([bad])


# ----------------------------------------------------------------------
# The file
# ----------------------------------------------------------------------


def test_each_row_carries_what_both_consumers_need(tmp_path):
    rows = build([row()])
    assert rows[0]["prompt_id"].startswith("mmlu:")
    assert rows[0]["answer"] == 1
    assert rows[0]["answer_letter"] == "B"
    assert rows[0]["prompt"].endswith("Answer:")
    assert rows[0]["subject"] == "arithmetic"
    assert rows[0]["choices"] == ["3", "4", "5", "6"]
    assert rows[0]["row_index"] == 0


def test_the_answer_letter_matches_the_answer_index():
    for index, letter in enumerate(LETTERS):
        built = build([row(answer=index)])[0]
        assert built["answer_letter"] == letter
        assert built["choices"][index] == ["3", "4", "5", "6"][index]


def test_the_file_is_one_json_object_a_line(tmp_path):
    rows = build([row(0), row(1, question="Second?")])
    path = write(rows, tmp_path / "mmlu_questions.jsonl")
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    for line in lines:
        parsed = json.loads(line)
        assert set(parsed) == {
            "prompt_id", "row_index", "subject", "question",
            "choices", "answer", "answer_letter", "prompt",
        }


def test_non_ascii_survives_the_round_trip(tmp_path):
    rows = build([row(question="¿Cuál es la capital de España?",
                      choices=("Madrid", "Lisboa", "París", "Roma"))])
    path = write(rows, tmp_path / "q.jsonl")
    back = json.loads(path.read_text(encoding="utf-8").strip())
    assert back["question"] == "¿Cuál es la capital de España?"
    assert back["prompt_id"] == rows[0]["prompt_id"]


def test_the_summary_records_the_pin_and_the_format():
    summary = summarise(build([row(0), row(1, question="Second?")]))
    assert summary["revision"] == REVISION
    assert summary["n_questions"] == 2
    assert "sha256" in summary["id_scheme"]
    assert "Answer:" in summary["prompt_format"]
