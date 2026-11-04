"""MMLU run, step 1: the questions file, with stable prompt IDs.

Committed on its own and before anything else, so CAST's scores and the
MMLU run are keyed the same way. Nirvaan scores these questions and
Renesa runs the two arms over them; if the IDs disagreed, nothing could
be joined afterwards.

    python3 -m steering.build_mmlu_questions

Writes data/mmlu/mmlu_questions.jsonl. Kept out of data/manifest.jsonl
on purpose: the full-pass notebook asserts that manifest holds exactly
the 6,850 corpus prompts.

The prompt ID is the repo's convention, `<source>:<first 12 of the
sha256>`, over the question and its four choices rather than the row
number. Content-derived, so two people who build the file independently
get the same IDs, and a row that moved does not silently become a
different question.

This also writes the prompt text, which the method fixes as the
question, its four choices lettered A to D, and "Answer:", with no
worked examples. The method only asks for the IDs to be shared, but
CAST reads the prompt's hidden state, so Nirvaan needs the same text and
not only the same key. Writing it into the file is how both get it.

The chat template is applied at run time by _format_batch in
steering/run_track_a.py, since it is the steered model's template and
differs between Danube and Gemma. What is fixed here is everything
inside it.

Nothing here is tuned. The method says to record the format and not to
try it against accuracy, so it is written down before any number is
read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

#: cais/mmlu, pinned. Checked November 1: 14,042 rows in the test split
#: of the `all` config, with fields question, subject, choices, answer.
DATASET = "cais/mmlu"
CONFIG = "all"
SPLIT = "test"
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"

EXPECTED_ROWS = 14042

SOURCE = "mmlu"
ID_CHARS = 12

LETTERS = ("A", "B", "C", "D")


def prompt_text(question: str, choices: Sequence[str]) -> str:
    """The question, four lettered choices, and "Answer:".

    No worked examples, no system preamble, no instruction line. The
    method is explicit that nothing fixes this format over others, so it
    is recorded rather than justified, and it must not be adjusted once
    an accuracy has been read.
    """
    lines = [question.strip()]
    for letter, choice in zip(LETTERS, choices):
        lines.append(f"{letter}. {str(choice).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def prompt_id(question: str, choices: Sequence[str],
              subject: str = "") -> str:
    """`mmlu:<first 12 of sha256>`, over subject, question and choices.

    The choices are in because the same stem can appear with different
    options. The subject is in because MMLU repeats whole questions
    across subjects, and those are different items: a gate scores each
    one and accuracy counts each one.

    MMLU also repeats a few questions *within* a subject, which no
    hash of the content can separate. Those keep this ID with a
    `-2`, `-3` suffix, added by `build` in row order. See
    `duplicate_questions`.
    """
    canonical = "\n".join(
        [subject.strip(), question.strip()]
        + [str(c).strip() for c in choices]
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{SOURCE}:{digest[:ID_CHARS]}"


def duplicate_questions(rows: Sequence[dict]) -> list[dict]:
    """Questions whose subject, text and choices are all identical.

    Reported rather than merged. MMLU scores each copy, so the accuracy
    the method quotes already counts them twice, and dropping one here
    would make our denominator differ from everyone else's.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["prompt_id"].split("-")[0], []).append(row)
    return [
        {
            "prompt_id": base,
            "subject": group[0]["subject"],
            "row_indices": [r["row_index"] for r in group],
            "question": group[0]["question"][:120],
        }
        for base, group in groups.items()
        if len(group) > 1
    ]


def load_rows() -> Iterable[dict]:
    """The pinned split, from Hugging Face. Needs internet."""
    from datasets import load_dataset

    data = load_dataset(
        DATASET, CONFIG, split=SPLIT, revision=REVISION
    )
    print(f"loaded {DATASET} [{CONFIG}] {SPLIT} at {REVISION[:12]}")
    print(f"columns: {data.column_names}")
    for index, row in enumerate(data):
        yield {"row_index": index, **row}


def build(rows: Iterable[dict]) -> list[dict]:
    """Check every row against what the method says the data is."""
    out: list[dict] = []
    seen: dict[str, int] = {}          # base id -> times seen

    for row in rows:
        index = int(row["row_index"])

        for field in ("question", "subject", "choices", "answer"):
            if field not in row:
                raise SystemExit(
                    f"row {index}: no {field!r} field. Columns were "
                    f"{sorted(row)}. The dataset's shape has changed "
                    f"from what the method records."
                )

        choices = list(row["choices"])
        if len(choices) != 4:
            raise SystemExit(
                f"row {index}: {len(choices)} choices, expected 4. The "
                f"answer is read as the highest logit among the A to D "
                f"tokens, which assumes exactly four."
            )

        answer = int(row["answer"])
        if answer not in (0, 1, 2, 3):
            raise SystemExit(
                f"row {index}: answer is {answer}, expected 0 to 3"
            )

        question = str(row["question"])
        subject = str(row["subject"])
        pid = prompt_id(question, choices, subject)

        # A repeat of the same question in the same subject keeps the
        # content hash with a suffix, in row order. Deterministic
        # because the revision is pinned, and visible in the ID.
        seen[pid] = seen.get(pid, 0) + 1
        if seen[pid] > 1:
            pid = f"{pid}-{seen[pid]}"

        out.append({
            "prompt_id": pid,
            "row_index": index,
            "subject": subject,
            "question": question,
            "choices": [str(c) for c in choices],
            "answer": answer,
            "answer_letter": LETTERS[answer],
            "prompt": prompt_text(question, choices),
        })

    ids = [r["prompt_id"] for r in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("prompt ids are still not unique after "
                         "suffixing; this should be impossible")
    return out


def write(rows: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def summarise(rows: Sequence[dict]) -> dict:
    from collections import Counter

    subjects = Counter(r["subject"] for r in rows)
    answers = Counter(r["answer_letter"] for r in rows)
    dupes = duplicate_questions(rows)
    return {
        "duplicate_questions": dupes,
        "n_duplicate_groups": len(dupes),
        "n_duplicate_rows": sum(
            len(d["row_indices"]) - 1 for d in dupes
        ),
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "revision": REVISION,
        "n_questions": len(rows),
        "n_subjects": len(subjects),
        "id_scheme": f"{SOURCE}:<first {ID_CHARS} of sha256 of the "
                     f"subject, question and four choices>, with a "
                     f"-2/-3 suffix on a question MMLU repeats inside "
                     f"one subject",
        "prompt_format": "question, choices lettered A to D, 'Answer:', "
                         "no worked examples; the chat template is "
                         "applied at run time by _format_batch",
        "answer_distribution": dict(sorted(answers.items())),
        "largest_subjects": dict(subjects.most_common(5)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("data/mmlu/mmlu_questions.jsonl"))
    parser.add_argument("--allow-row-count-change", action="store_true",
                        help="proceed when the split is not 14,042 rows. "
                             "Only with a note saying which revision was "
                             "used and why.")
    args = parser.parse_args(argv)

    rows = build(load_rows())

    print(f"\nquestions: {len(rows)}")
    if len(rows) != EXPECTED_ROWS and not args.allow_row_count_change:
        raise SystemExit(
            f"\nSTOP: {len(rows)} rows, expected {EXPECTED_ROWS}.\n"
            f"The pinned revision {REVISION} was checked on November 1 "
            f"and had {EXPECTED_ROWS}. A different count means the pin "
            f"is not being honoured, which would also move every "
            f"interval the method quotes for MMLU."
        )

    summary = summarise(rows)
    print(f"subjects:  {summary['n_subjects']}")

    if summary["n_duplicate_groups"]:
        print(
            f"\nduplicates: {summary['n_duplicate_groups']} questions "
            f"appear more than once inside one subject "
            f"({summary['n_duplicate_rows']} extra rows). Kept, with "
            f"suffixed ids: MMLU scores each copy, so dropping one "
            f"would make our denominator differ from the published "
            f"14,042."
        )
        for dupe in summary["duplicate_questions"][:10]:
            print(f"  rows {dupe['row_indices']} [{dupe['subject']}] "
                  f"{dupe['question'][:70]}")
        if summary["n_duplicate_groups"] > 10:
            print(f"  ... and {summary['n_duplicate_groups'] - 10} more; "
                  f"all of them are in the summary file")

    print(f"answers:   {summary['answer_distribution']}")
    print(f"ids:       {len({r['prompt_id'] for r in rows})} unique")

    path = write(rows, args.out)
    print(f"\nwrote {path}")

    summary_path = path.with_name("mmlu_questions_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2),
                            encoding="utf-8")
    print(f"wrote {summary_path}")

    print("\nfirst question, as the model will see it before the chat "
          "template:\n")
    print(rows[0]["prompt"])
    print(f"\n(answer: {rows[0]['answer_letter']}, "
          f"subject: {rows[0]['subject']}, id: {rows[0]['prompt_id']})")


if __name__ == "__main__":
    main()
