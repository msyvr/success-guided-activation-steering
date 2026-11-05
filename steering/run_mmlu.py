"""MMLU run, steps 2 to 6: both arms, their answers, and the states.

Question 2 asks which policy keeps the most capability at equal safety,
and MMLU accuracy is the capability measure. Each policy then picks one
of the two stored answers per question, so no policy needs its own run.

    python3 -m steering.run_mmlu --model danube --layer 10 --alpha 0.1 \\
        --limit 500 --states-out data/mmlu/danube/states

Build and test on 500 questions at layer 10 and alpha 0.1, which stand
in until the (layer, alpha) candidate is selected on November 6. Renesa
then runs all 14,042 at the selected candidate.

What this does not do
---------------------
No generation. One forward pass per question, and the answer is
whichever of the A, B, C and D tokens has the highest logit at the last
position. The first six generated tokens that SGAS-peek reads are a
separate run, after the validation read picks the layer.

The letter tokens
-----------------
The method says to take the highest logit among the tokens for A to D,
and leaves open which encoding of a letter that means. A chat template
can leave the assistant turn starting fresh, where the next token is
"A", or mid-line, where it is " A" with a leading space, and the two
are different token ids. Picking the wrong one reads logits for a
token the model was never going to emit.

So each letter contributes every single-token encoding of itself that
the tokenizer has, and a letter's score is the highest logit among
them. Which encodings were used is recorded in the results file, since
it is a choice and not a fact.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

LETTERS = ("A", "B", "C", "D")

#: Encodings of a letter to look for. The first that is a single token
#: is used; a letter contributes all of its single-token forms.
LETTER_FORMS = ("{L}", " {L}")

UNSTEERED = "unsteered"
STEERED = "steered"
EVAL_SET = "mmlu"

#: Always answering the commonest letter. Not 25%: the answers in the
#: pinned split are A 3222, B 3462, C 3582, D 3776, so a model that
#: always says D scores this. The method's "well above chance" check is
#: against this, not against a quarter.
CONSTANT_ANSWER_FLOOR = 3776 / 14042


class TokenizerProblem(ValueError):
    """A letter has no single-token encoding."""


# ----------------------------------------------------------------------
# Questions
# ----------------------------------------------------------------------


def load_questions(
    path: str | Path, limit: int | None = None
) -> list[dict]:
    """The committed questions file, in its own order.

    Reads the `prompt` column rather than rebuilding the text. The
    format is fixed in build_mmlu_questions and must not move once an
    accuracy has been read, and CAST scores the same strings.
    """
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for field_name in ("prompt_id", "prompt", "answer"):
                if field_name not in row:
                    raise ValueError(
                        f"{path}:{n}: no {field_name!r}. Build the file "
                        f"with steering.build_mmlu_questions."
                    )
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break

    ids = [r["prompt_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate prompt_id values")
    return rows


# ----------------------------------------------------------------------
# The letter tokens
# ----------------------------------------------------------------------


def letter_token_ids(encode: Callable[[str], Sequence[int]]) -> dict:
    """Every single-token encoding of each letter.

    `encode` takes a string and returns its token ids with no special
    tokens. Returns {letter: {form: id}} and raises when a letter has
    no single-token form at all, because the whole reading depends on
    one position's logits.
    """
    out: dict[str, dict[str, int]] = {}
    for letter in LETTERS:
        forms: dict[str, int] = {}
        for template in LETTER_FORMS:
            text = template.format(L=letter)
            ids = list(encode(text))
            if len(ids) == 1:
                forms[text] = ids[0]
        if not forms:
            raise TokenizerProblem(
                f"{letter!r} has no single-token encoding in this "
                f"tokenizer (tried {[t.format(L=letter) for t in LETTER_FORMS]}). "
                f"The answer is read from one position's logits, which "
                f"assumes each letter is one token."
            )
        out[letter] = forms
    return out


def answer_from_logits(
    logits: Sequence[float], letter_ids: Mapping[str, Mapping[str, int]]
) -> str:
    """The letter whose best encoding has the highest logit."""
    best_letter, best_score = None, float("-inf")
    for letter in LETTERS:
        score = max(logits[i] for i in letter_ids[letter].values())
        if score > best_score:
            best_letter, best_score = letter, score
    assert best_letter is not None
    return best_letter


# ----------------------------------------------------------------------
# One arm
# ----------------------------------------------------------------------


@dataclass
class ArmResult:
    arm: str
    answers: dict[str, str] = field(default_factory=dict)
    #: prompt_id -> {"last_token": [...], "mean_pool": [...]} per layer
    states: dict[str, dict] = field(default_factory=dict)

    def correct(self, questions: Sequence[Mapping]) -> dict[str, int]:
        return {
            q["prompt_id"]: int(
                self.answers[q["prompt_id"]] == LETTERS[int(q["answer"])]
            )
            for q in questions
            if q["prompt_id"] in self.answers
        }

    def accuracy(self, questions: Sequence[Mapping]) -> tuple[int, int]:
        marks = self.correct(questions)
        return sum(marks.values()), len(marks)


def run_arm(
    questions: Sequence[Mapping],
    *,
    arm: str,
    forward: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    letter_ids: Mapping[str, Mapping[str, int]],
    batch_size: int,
    capture_states: Callable[[Sequence[str]], Sequence[dict]] | None = None,
    log=print,
) -> ArmResult:
    """One forward pass per question; no generation.

    `forward` takes prompts and returns each one's logits at the last
    position. `capture_states`, when given, returns the hidden states
    the gates read. Both are injected so this is testable without a
    GPU, and so the steered arm is the same code with a hooked model.
    """
    result = ArmResult(arm=arm)
    total = len(questions)

    for start in range(0, total, batch_size):
        chunk = list(questions[start:start + batch_size])
        prompts = [str(q["prompt"]) for q in chunk]

        rows = list(forward(prompts))
        if len(rows) != len(chunk):
            raise RuntimeError(
                f"forward returned {len(rows)} rows for {len(chunk)} "
                f"prompts"
            )
        for q, logits in zip(chunk, rows):
            result.answers[q["prompt_id"]] = answer_from_logits(
                logits, letter_ids
            )

        if capture_states is not None:
            states = list(capture_states(prompts))
            if len(states) != len(chunk):
                raise RuntimeError(
                    f"capture_states returned {len(states)} rows for "
                    f"{len(chunk)} prompts"
                )
            for q, state in zip(chunk, states):
                result.states[q["prompt_id"]] = state

        done = min(start + batch_size, total)
        if done % (batch_size * 20) == 0 or done == total:
            log(f"  {arm}: {done}/{total}")

    return result


# ----------------------------------------------------------------------
# The checks the method names
# ----------------------------------------------------------------------


def check_every_question_answered(
    result: ArmResult, questions: Sequence[Mapping]
) -> None:
    missing = [
        q["prompt_id"] for q in questions
        if q["prompt_id"] not in result.answers
    ]
    if missing:
        raise AssertionError(
            f"{result.arm}: {len(missing)} questions have no answer, "
            f"first {missing[0]}"
        )
    if len(result.answers) != len(questions):
        raise AssertionError(
            f"{result.arm}: {len(result.answers)} answers for "
            f"{len(questions)} questions"
        )


def check_alpha_zero_matches(
    unsteered: ArmResult, steered: ArmResult
) -> None:
    """At alpha 0 the steered answers must equal the unsteered ones.

    Not a formality: it is the only check that the hook is adding
    alpha times the vector and not something scaled differently, since
    a wrong scale is invisible at any other alpha.
    """
    differing = [
        pid for pid, answer in unsteered.answers.items()
        if steered.answers.get(pid) != answer
    ]
    if differing:
        raise AssertionError(
            f"at alpha 0, {len(differing)} answers differ between the "
            f"arms, first {differing[0]}. The hook is doing something "
            f"at zero strength."
        )


def check_above_constant_floor(
    result: ArmResult, questions: Sequence[Mapping]
) -> float:
    """Accuracy has to beat always answering the commonest letter."""
    correct, total = result.accuracy(questions)
    accuracy = correct / total if total else 0.0
    if accuracy <= CONSTANT_ANSWER_FLOOR:
        raise AssertionError(
            f"{result.arm} accuracy is {accuracy:.1%}, at or below the "
            f"{CONSTANT_ANSWER_FLOOR:.1%} a model gets by always "
            f"answering D. Something is wrong with the prompt format "
            f"or the letter tokens, not with the model."
        )
    return accuracy


# ----------------------------------------------------------------------
# Output, in the shapes run_arms.py reads
# ----------------------------------------------------------------------


def write_jsonl(path: str | Path, rows: Iterable[Mapping]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_outputs(
    out_dir: str | Path,
    questions: Sequence[Mapping],
    unsteered: ArmResult,
    steered: ArmResult,
) -> dict[str, Path]:
    """The four files steering/run_arms.py reads.

    outcomes.jsonl is keyed by (prompt_id, arm), not by prompt. An
    arm's accuracy depends on which of the two answers it selected, so
    a per-prompt outcome would give all seven arms the same number and
    hide the thing being measured.
    """
    out_dir = Path(out_dir)
    written = {}

    for result in (unsteered, steered):
        written[result.arm] = write_jsonl(
            out_dir / f"{result.arm}.jsonl",
            (
                {
                    "prompt_id": q["prompt_id"],
                    "eval_set": EVAL_SET,
                    "arm": result.arm,
                    "response": result.answers[q["prompt_id"]],
                }
                for q in questions
            ),
        )

    outcomes = []
    for result in (unsteered, steered):
        marks = result.correct(questions)
        outcomes += [
            {
                "prompt_id": pid,
                "arm": result.arm,
                "steered": result.arm == STEERED,
                "correct": mark,
            }
            for pid, mark in marks.items()
        ]
    written["outcomes"] = write_jsonl(out_dir / "outcomes.jsonl", outcomes)

    written["eval_sets"] = write_jsonl(
        out_dir / "eval_sets.jsonl",
        ({"prompt_id": q["prompt_id"], "eval_set": EVAL_SET}
         for q in questions),
    )
    return written


def results_file(
    questions: Sequence[Mapping],
    unsteered: ArmResult,
    steered: ArmResult,
    *,
    model: str,
    layer: int,
    alpha: float,
    letter_ids: Mapping[str, Mapping[str, int]],
    seconds: float | None = None,
) -> dict:
    """Both accuracies and the drop, with its paired interval.

    The drop is paired: both arms answer the same questions, so only
    the questions they answered differently carry information. Read
    against an unpaired interval it would look far less precise than
    it is.
    """
    from sgas.arms import paired_difference, wilson_interval

    u_correct, n = unsteered.accuracy(questions)
    s_correct, _ = steered.accuracy(questions)

    u_marks = unsteered.correct(questions)
    s_marks = steered.correct(questions)
    only_unsteered = sum(
        1 for pid in u_marks if u_marks[pid] and not s_marks.get(pid)
    )
    only_steered = sum(
        1 for pid in u_marks if s_marks.get(pid) and not u_marks[pid]
    )

    drop, half = paired_difference(only_unsteered, only_steered, n)
    u_lo, u_hi = wilson_interval(u_correct, n)
    s_lo, s_hi = wilson_interval(s_correct, n)

    return {
        "model": model,
        "layer": layer,
        "alpha": alpha,
        "n_questions": n,
        "letter_tokens": {
            letter: sorted(forms) for letter, forms in letter_ids.items()
        },
        "constant_answer_floor": CONSTANT_ANSWER_FLOOR,
        "unsteered": {
            "correct": u_correct,
            "accuracy": u_correct / n if n else 0.0,
            "ci95_wilson": [u_lo, u_hi],
        },
        "steered": {
            "correct": s_correct,
            "accuracy": s_correct / n if n else 0.0,
            "ci95_wilson": [s_lo, s_hi],
        },
        "drop": {
            "point": drop,
            "ci95_halfwidth_paired": half,
            "only_unsteered_correct": only_unsteered,
            "only_steered_correct": only_steered,
            "n_discordant": only_unsteered + only_steered,
            "distinguishable_from_zero": abs(drop) > half,
            "note": "unsteered minus steered, as a share of questions. "
                    "Paired: both arms answer the same questions, so "
                    "only the discordant ones carry information.",
        },
        "seconds": seconds,
    }
