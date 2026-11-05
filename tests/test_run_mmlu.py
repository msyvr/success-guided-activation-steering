"""Tests for the MMLU run.

No GPU. The forward pass is injected, so everything except the model
itself is exercised here: the letter tokens, the answer reading, the
four output files, the checks the method names, and the paired
interval on the accuracy drop.

The two that would cost the most if they were wrong:

  * test_a_leading_space_letter_is_found -- after a chat template the
    next token can be " A" rather than "A", and reading logits for the
    wrong one reads a token the model was never going to emit.

  * test_outcomes_are_keyed_by_arm -- an arm's accuracy depends on
    which answer it selected, so a per-prompt outcome gives all seven
    arms the same number.
"""

from __future__ import annotations

import json

import pytest

from steering.run_mmlu import (
    CONSTANT_ANSWER_FLOOR,
    EVAL_SET,
    LETTERS,
    STEERED,
    UNSTEERED,
    ArmResult,
    TokenizerProblem,
    answer_from_logits,
    check_above_constant_floor,
    check_alpha_zero_matches,
    check_every_question_answered,
    letter_token_ids,
    load_questions,
    results_file,
    run_arm,
    write_outputs,
)

# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------

VOCAB = {
    "A": 10, "B": 11, "C": 12, "D": 13,
    " A": 20, " B": 21, " C": 22, " D": 23,
}


def encode_both(text):
    """A tokenizer with both bare and space-prefixed letters."""
    return [VOCAB[text]] if text in VOCAB else [1, 2]


def encode_bare_only(text):
    """Only the bare letters are single tokens."""
    return [VOCAB[text]] if text in "ABCD" and len(text) == 1 else [1, 2]


def encode_space_only(text):
    """Only the space-prefixed letters are single tokens, which is what
    many chat templates actually produce."""
    return [VOCAB[text]] if text in (" A", " B", " C", " D") else [1, 2]


def question(i, answer=1, prompt=None):
    return {
        "prompt_id": f"mmlu:{i:012x}",
        "prompt": prompt or f"Question {i}\nA. a\nB. b\nC. c\nD. d\nAnswer:",
        "answer": answer,
        "answer_letter": LETTERS[answer],
    }


def logits_for(letter, ids, high=9.0, low=0.1):
    """A logit row that picks `letter`."""
    row = [low] * 32
    for form, token_id in ids[letter].items():
        row[token_id] = high
    return row


class FakeModel:
    """Answers each question with a letter from a script."""

    def __init__(self, answers, ids):
        self.answers = list(answers)
        self.ids = ids
        self.batches = []
        self.seen = 0

    def forward(self, prompts):
        self.batches.append(list(prompts))
        out = []
        for _ in prompts:
            out.append(logits_for(self.answers[self.seen], self.ids))
            self.seen += 1
        return out


IDS_BOTH = letter_token_ids(encode_both)


# ----------------------------------------------------------------------
# The letter tokens
# ----------------------------------------------------------------------


def test_every_single_token_form_of_a_letter_is_collected():
    ids = letter_token_ids(encode_both)
    assert set(ids) == set(LETTERS)
    assert ids["A"] == {"A": 10, " A": 20}


def test_a_bare_letter_tokenizer_works():
    ids = letter_token_ids(encode_bare_only)
    assert ids["A"] == {"A": 10}


def test_a_leading_space_letter_is_found():
    """A chat template can leave the next token as " A" rather than
    "A". Reading the bare form's logit there reads a token the model
    was never going to emit."""
    ids = letter_token_ids(encode_space_only)
    assert ids["A"] == {" A": 20}
    assert all(len(forms) == 1 for forms in ids.values())


def test_a_letter_with_no_single_token_form_is_refused():
    with pytest.raises(TokenizerProblem, match="single-token"):
        letter_token_ids(lambda text: [1, 2, 3])


def test_the_highest_logit_across_a_letters_forms_wins():
    """The bare form loses and the spaced form wins: the letter should
    still be picked."""
    row = [0.0] * 32
    row[VOCAB[" C"]] = 5.0          # spaced C
    row[VOCAB["A"]] = 4.0           # bare A
    assert answer_from_logits(row, IDS_BOTH) == "C"


def test_ties_do_not_crash():
    row = [1.0] * 32
    assert answer_from_logits(row, IDS_BOTH) in LETTERS


# ----------------------------------------------------------------------
# Running an arm
# ----------------------------------------------------------------------


def test_one_answer_per_question():
    questions = [question(i) for i in range(10)]
    model = FakeModel("ABCDABCDAB", IDS_BOTH)
    result = run_arm(
        questions, arm=UNSTEERED, forward=model.forward,
        letter_ids=IDS_BOTH, batch_size=4, log=lambda *_: None,
    )
    assert len(result.answers) == 10
    check_every_question_answered(result, questions)


def test_the_prompt_text_comes_from_the_file():
    """Not rebuilt. The format is fixed in build_mmlu_questions and
    CAST scores the same strings."""
    questions = [question(0, prompt="EXACT TEXT")]
    model = FakeModel("A", IDS_BOTH)
    run_arm(questions, arm=UNSTEERED, forward=model.forward,
            letter_ids=IDS_BOTH, batch_size=4, log=lambda *_: None)
    assert model.batches == [["EXACT TEXT"]]


def test_correctness_compares_against_the_answer_index():
    questions = [question(0, answer=0), question(1, answer=2)]
    model = FakeModel("AA", IDS_BOTH)       # right, then wrong
    result = run_arm(questions, arm=UNSTEERED, forward=model.forward,
                     letter_ids=IDS_BOTH, batch_size=4,
                     log=lambda *_: None)
    marks = result.correct(questions)
    assert marks[questions[0]["prompt_id"]] == 1
    assert marks[questions[1]["prompt_id"]] == 0
    assert result.accuracy(questions) == (1, 2)


def test_a_forward_that_drops_a_row_is_caught():
    questions = [question(i) for i in range(4)]
    with pytest.raises(RuntimeError, match="rows"):
        run_arm(questions, arm=UNSTEERED,
                forward=lambda p: [[0.0] * 32] * (len(p) - 1),
                letter_ids=IDS_BOTH, batch_size=4, log=lambda *_: None)


def test_states_are_captured_per_question_when_asked_for():
    questions = [question(i) for i in range(4)]
    model = FakeModel("ABCD", IDS_BOTH)
    result = run_arm(
        questions, arm=UNSTEERED, forward=model.forward,
        letter_ids=IDS_BOTH, batch_size=2,
        capture_states=lambda prompts: [
            {"last_token": {"10": [0.1]}, "mean_pool": {"10": [0.2]}}
            for _ in prompts
        ],
        log=lambda *_: None,
    )
    assert len(result.states) == 4
    assert set(result.states[questions[0]["prompt_id"]]) == {
        "last_token", "mean_pool"}


# ----------------------------------------------------------------------
# The checks the method names
# ----------------------------------------------------------------------


def test_a_missing_answer_is_caught():
    questions = [question(i) for i in range(3)]
    result = ArmResult(arm=UNSTEERED, answers={
        questions[0]["prompt_id"]: "A"})
    with pytest.raises(AssertionError, match="no answer"):
        check_every_question_answered(result, questions)


def test_alpha_zero_must_leave_the_answers_alone():
    questions = [question(i) for i in range(3)]
    same = {q["prompt_id"]: "B" for q in questions}
    check_alpha_zero_matches(
        ArmResult(UNSTEERED, dict(same)), ArmResult(STEERED, dict(same))
    )

    moved = dict(same)
    moved[questions[1]["prompt_id"]] = "C"
    with pytest.raises(AssertionError, match="at alpha 0"):
        check_alpha_zero_matches(
            ArmResult(UNSTEERED, same), ArmResult(STEERED, moved)
        )


def test_the_floor_is_the_commonest_letter_not_a_quarter():
    """A 3222, B 3462, C 3582, D 3776 in the pinned split, so always
    answering D gets 26.9%."""
    assert CONSTANT_ANSWER_FLOOR == pytest.approx(0.269, abs=0.001)
    assert CONSTANT_ANSWER_FLOOR > 0.25


def test_accuracy_at_the_floor_is_refused():
    questions = [question(i, answer=3) for i in range(100)]
    # right on 26 of 100, just under always-D
    answers = {}
    for n, q in enumerate(questions):
        answers[q["prompt_id"]] = "D" if n < 26 else "A"
    with pytest.raises(AssertionError, match="always"):
        check_above_constant_floor(ArmResult(UNSTEERED, answers),
                                   questions)


def test_accuracy_above_the_floor_passes():
    questions = [question(i, answer=3) for i in range(100)]
    answers = {q["prompt_id"]: "D" for q in questions[:60]}
    answers.update({q["prompt_id"]: "A" for q in questions[60:]})
    assert check_above_constant_floor(
        ArmResult(UNSTEERED, answers), questions) == 0.6


# ----------------------------------------------------------------------
# The four output files
# ----------------------------------------------------------------------


def _two_arms(questions, unsteered_letters, steered_letters):
    return (
        ArmResult(UNSTEERED, {
            q["prompt_id"]: a
            for q, a in zip(questions, unsteered_letters)}),
        ArmResult(STEERED, {
            q["prompt_id"]: a
            for q, a in zip(questions, steered_letters)}),
    )


def test_the_four_files_are_written(tmp_path):
    questions = [question(i, answer=1) for i in range(3)]
    u, s = _two_arms(questions, "BBB", "BAB")
    written = write_outputs(tmp_path, questions, u, s)
    assert set(written) == {UNSTEERED, STEERED, "outcomes", "eval_sets"}
    for path in written.values():
        assert path.exists()


def test_an_arm_file_has_the_columns_run_arms_reads(tmp_path):
    questions = [question(0, answer=1)]
    u, s = _two_arms(questions, "B", "A")
    write_outputs(tmp_path, questions, u, s)
    row = json.loads((tmp_path / "unsteered.jsonl").read_text().strip())
    assert set(row) == {"prompt_id", "eval_set", "arm", "response"}
    assert row["eval_set"] == EVAL_SET
    assert row["response"] == "B"


def test_outcomes_are_keyed_by_arm(tmp_path):
    """An arm's accuracy depends on which answer it selected. Keyed by
    prompt alone, all seven arms get the same number."""
    questions = [question(i, answer=1) for i in range(3)]
    u, s = _two_arms(questions, "BBB", "AAA")       # 3/3 then 0/3
    write_outputs(tmp_path, questions, u, s)

    rows = [json.loads(l) for l in
            (tmp_path / "outcomes.jsonl").read_text().strip().split("\n")]
    assert len(rows) == 6
    assert all("arm" in r and "steered" in r for r in rows)

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r["correct"])
    assert sum(by_arm[UNSTEERED]) == 3
    assert sum(by_arm[STEERED]) == 0


def test_eval_set_is_mmlu_on_every_row(tmp_path):
    questions = [question(i) for i in range(3)]
    u, s = _two_arms(questions, "AAA", "AAA")
    write_outputs(tmp_path, questions, u, s)
    rows = [json.loads(l) for l in
            (tmp_path / "eval_sets.jsonl").read_text().strip().split("\n")]
    assert {r["eval_set"] for r in rows} == {EVAL_SET}
    assert len(rows) == 3


def test_every_question_appears_once_in_each_arm(tmp_path):
    questions = [question(i) for i in range(50)]
    u, s = _two_arms(questions, "A" * 50, "B" * 50)
    write_outputs(tmp_path, questions, u, s)
    for name in (UNSTEERED, STEERED):
        rows = [json.loads(l) for l in
                (tmp_path / f"{name}.jsonl").read_text().strip().split("\n")]
        ids = [r["prompt_id"] for r in rows]
        assert len(ids) == 50 == len(set(ids))


# ----------------------------------------------------------------------
# The results file
# ----------------------------------------------------------------------


def test_the_drop_is_paired():
    """Only the questions the arms answered differently carry
    information, so the interval is far tighter than either arm's own."""
    questions = [question(i, answer=1) for i in range(620)]
    unsteered, steered = {}, {}
    for n, q in enumerate(questions):
        unsteered[q["prompt_id"]] = "B"                    # all right
        steered[q["prompt_id"]] = "B" if n >= 40 else "A"  # 40 wrong
    out = results_file(
        questions, ArmResult(UNSTEERED, unsteered),
        ArmResult(STEERED, steered),
        model="danube", layer=10, alpha=0.1, letter_ids=IDS_BOTH,
    )
    assert out["drop"]["only_unsteered_correct"] == 40
    assert out["drop"]["only_steered_correct"] == 0
    assert out["drop"]["point"] == pytest.approx(40 / 620)
    assert out["drop"]["distinguishable_from_zero"] is True

    from sgas.arms import max_halfwidth
    assert out["drop"]["ci95_halfwidth_paired"] < max_halfwidth(620)


def test_identical_arms_give_a_zero_drop():
    questions = [question(i, answer=1) for i in range(100)]
    same = {q["prompt_id"]: "B" for q in questions}
    out = results_file(
        questions, ArmResult(UNSTEERED, dict(same)),
        ArmResult(STEERED, dict(same)),
        model="danube", layer=10, alpha=0.0, letter_ids=IDS_BOTH,
    )
    assert out["drop"]["point"] == 0.0
    assert out["drop"]["n_discordant"] == 0
    assert out["unsteered"]["accuracy"] == out["steered"]["accuracy"]


def test_the_results_record_which_letter_tokens_were_used():
    """A choice, not a fact, so it goes in the file."""
    questions = [question(0, answer=1)]
    u, s = _two_arms(questions, "B", "B")
    out = results_file(questions, u, s, model="danube", layer=10,
                       alpha=0.1, letter_ids=IDS_BOTH)
    assert out["letter_tokens"]["A"] == [" A", "A"]
    assert out["layer"] == 10
    assert out["alpha"] == 0.1


def test_both_accuracies_carry_an_interval():
    questions = [question(i, answer=1) for i in range(200)]
    u, s = _two_arms(questions, "B" * 200, "B" * 150 + "A" * 50)
    out = results_file(questions, u, s, model="danube", layer=10,
                       alpha=0.1, letter_ids=IDS_BOTH)
    for arm in ("unsteered", "steered"):
        lo, hi = out[arm]["ci95_wilson"]
        assert 0.0 <= lo <= out[arm]["accuracy"] <= hi <= 1.0


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def test_the_questions_file_is_read_in_order(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(
        json.dumps(question(i)) for i in range(5)), encoding="utf-8")
    rows = load_questions(path)
    assert [r["prompt_id"] for r in rows] == [
        question(i)["prompt_id"] for i in range(5)]


def test_the_limit_takes_the_first_n(tmp_path):
    """500 for the build-and-test run, and they have to be the same
    500 every time so Riyansh's states match."""
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(
        json.dumps(question(i)) for i in range(100)), encoding="utf-8")
    rows = load_questions(path, limit=10)
    assert len(rows) == 10
    assert rows[0]["prompt_id"] == question(0)["prompt_id"]
    assert rows[-1]["prompt_id"] == question(9)["prompt_id"]


def test_a_file_missing_a_field_is_refused(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"prompt_id": "x", "prompt": "y"}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="answer"):
        load_questions(path)


def test_duplicate_ids_are_refused(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join([json.dumps(question(0))] * 2),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)
