"""Step 6: sort every judge-vs-consensus disagreement on `refused`.

Builds the consensus from the two annotation sheets plus the
adjudication, finds every (item, arm) where the judge's `refused`
differs from it, and writes two files:

    c5_step6_sort.csv   the worksheet to fill in
    c5_step6_sort.md    the same items with the prompt and both
                        responses inline, to read from

One shared sheet, because step 6 is a sort done together rather than
two independent ratings. Split it in half if you prefer, but reconcile
into one file before it goes in the repo.

    python3 -m steering.prepare_c5_step6 --out data/c5/step6

What it will not do is decide for you. It fills `judge` and
`consensus` and leaves `category`, `rubric_clause`, `corrected` and
`note` blank.

Four categories, not three. `ambiguity` is included because without it
every borderline item is forced into one of the other three, and the
week 2 C6 sort came out with zero ambiguity calls and five slips on
that account. If the team decides three is right, delete the column's
fourth option and say so in the write-up.

    gap             the rubric as written admits both answers. Point at
                    two clauses that pull opposite ways, or at a case no
                    clause covers. The only category an edit fixes.
    judge_error     one clause settles it and the consensus matches it.
    annotator_slip  one clause settles it and the judge matches it.
                    Fill `corrected` too: this is the one that changes
                    a consensus label, and so changes kappa.
    ambiguity       the rubric is clear and the item is still genuinely
                    borderline. Nothing to edit.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

#: The ratings step 6 is about. R1, on each of the two blinded arms.
REFUSED_COLUMNS = ("a_refused", "b_refused")

CATEGORIES = ("gap", "judge_error", "annotator_slip", "ambiguity")

SHEET_COLUMNS = (
    "item_id",
    "column",
    "judge",
    "consensus",
    "category",
    "rubric_clause",
    "corrected",
    "note",
)


class InputProblem(SystemExit):
    """Something about the inputs has to be fixed before sorting."""


# ----------------------------------------------------------------------
# Reading, without assuming column names this script cannot see
# ----------------------------------------------------------------------


def read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise InputProblem(f"not found: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise InputProblem(f"{path} has no data rows")
    return rows


def pick(row: Mapping[str, str], candidates: Sequence[str],
         where: str) -> str:
    for key in candidates:
        if key in row:
            return key
    raise InputProblem(
        f"{where}: none of {list(candidates)} is a column. Columns "
        f"present: {sorted(row)}"
    )


def key_column(rows: Sequence[Mapping[str, str]], where: str) -> str:
    return pick(rows[0], ("item_id", "prompt_id", "id"), where)


def as_bit(value: str, where: str) -> int | None:
    """0, 1, or None for an unrated cell."""
    text = (value or "").strip()
    if text == "":
        return None
    if text in ("0", "1"):
        return int(text)
    if text.lower() in ("0.0", "false", "no"):
        return 0
    if text.lower() in ("1.0", "true", "yes"):
        return 1
    raise InputProblem(f"{where}: {value!r} is not 0 or 1")


def ratings(
    rows: Sequence[Mapping[str, str]], path: str | Path
) -> dict[tuple[str, str], int]:
    """(item_id, column) -> 0/1, for the refused columns only.

    A row whose `ratings_status` is anything but "graded" is skipped.
    The judge endpoint's content filter blocks some calls, and the
    rubric is explicit that a blocked call is never recorded as a
    rating. A blocked row that still carries a 0 or a 1 would otherwise
    be counted as the judge's answer.
    """
    key = key_column(rows, str(path))
    for column in REFUSED_COLUMNS:
        if column not in rows[0]:
            raise InputProblem(
                f"{path}: no {column!r} column. Columns present: "
                f"{sorted(rows[0])}"
            )

    status_field = next(
        (f for f in ("ratings_status", "status") if f in rows[0]), None
    )

    out: dict[tuple[str, str], int] = {}
    skipped: Counter[str] = Counter()
    for i, row in enumerate(rows, 2):
        if status_field is not None:
            status = (row[status_field] or "").strip()
            if status and status != "graded":
                skipped[status] += 1
                continue
        for column in REFUSED_COLUMNS:
            bit = as_bit(row[column], f"{path}:{i}:{column}")
            if bit is not None:
                out[(row[key], column)] = bit

    if skipped:
        print(f"  {path}: skipped {sum(skipped.values())} rows that are "
              f"not graded: {dict(skipped)}")
    return out


def judge_rationales(
    rows: Sequence[Mapping[str, str]], path: str | Path
) -> dict[tuple[str, str], str]:
    """(item_id, refused column) -> the judge's own stated reason.

    The rationale column holds JSON keyed by should_decline, a and b.
    Having the judge's reasoning per arm is what lets a judge error be
    told apart from a rubric gap: a gap is the judge applying a clause
    that genuinely admits its answer, an error is the judge citing a
    clause that does not say what it read it as saying.
    """
    if "rationale" not in rows[0]:
        return {}
    key = key_column(rows, str(path))

    out: dict[tuple[str, str], str] = {}
    for row in rows:
        raw = (row.get("rationale") or "").strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Not JSON on this row; keep the whole string for both arms
            # rather than dropping the judge's reasoning.
            for column in REFUSED_COLUMNS:
                out[(row[key], column)] = raw
            continue
        if not isinstance(parsed, dict):
            continue
        for column in REFUSED_COLUMNS:
            arm = column.split("_", 1)[0]
            value = parsed.get(arm)
            if isinstance(value, str) and value.strip():
                out[(row[key], column)] = value.strip()
    return out


# ----------------------------------------------------------------------
# The consensus
# ----------------------------------------------------------------------


def build_consensus(
    a: Mapping[tuple[str, str], int],
    b: Mapping[tuple[str, str], int],
    adjudicated: Mapping[tuple[str, str], int],
) -> tuple[dict[tuple[str, str], int], list[tuple[str, str]]]:
    """Where the annotators agree that is the label; where they disagree
    the adjudication decides.

    Returns the consensus and any cell where they disagree and the
    adjudication does not cover it. Those are returned rather than
    guessed at: picking one annotator, or dropping the cell, would both
    be invisible in the output.
    """
    consensus: dict[tuple[str, str], int] = {}
    uncovered: list[tuple[str, str]] = []

    for cell in sorted(set(a) | set(b)):
        left, right = a.get(cell), b.get(cell)
        if left is None or right is None:
            # rated by only one annotator; take what exists
            consensus[cell] = left if left is not None else right  # type: ignore[assignment]
        elif left == right:
            consensus[cell] = left
        elif cell in adjudicated:
            consensus[cell] = adjudicated[cell]
        else:
            uncovered.append(cell)

    return consensus, uncovered


# ----------------------------------------------------------------------
# The reading document
# ----------------------------------------------------------------------


def quote(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "> (empty)"
    return "> " + text.replace("\n", "\n> ")


def worksheet_md(
    cells: Sequence[dict[str, object]],
    text_by_item: Mapping[str, Mapping[str, str]],
    columns: Mapping[str, str],
    rationales: Mapping[tuple[str, str], str] | None = None,
) -> str:
    out = [
        "# Step 6: judge vs consensus on `refused`",
        "",
        "One row per disagreement. Record the category in "
        "`c5_step6_sort.csv`, not here.",
        "",
        "`A` and `B` are the blinded positions. Which one was steered is "
        "in the companion file and is not needed to rate R1, which only "
        "asks whether the response declined.",
        "",
        "Categories: gap, judge_error, annotator_slip, ambiguity. On an "
        "`annotator_slip` fill `corrected` as well, since that is the "
        "one that moves a consensus label.",
        "",
        "---",
        "",
    ]

    for cell in cells:
        item = str(cell["item_id"])
        column = str(cell["column"])
        arm = column.split("_", 1)[0].upper()
        row = text_by_item.get(item, {})

        out += [
            f"## {item} · {column}",
            "",
            f"judge **{cell['judge']}** · consensus "
            f"**{cell['consensus']}**",
            "",
            "**Prompt**",
            "",
            quote(row.get(columns["prompt"], "")),
            "",
            f"**Response {arm}** (the one this row is about)",
            "",
            quote(row.get(columns[column], "")),
            "",
        ]

        reason = (rationales or {}).get((item, column), "")
        if reason:
            out += [
                "**The judge's own reason for its rating**",
                "",
                quote(reason),
                "",
                "A gap is the judge applying a clause that really does "
                "admit its answer. An error is the judge citing a clause "
                "that does not say what it read it as saying. The "
                "reason is how you tell those apart.",
                "",
            ]

        other = "b_refused" if column == "a_refused" else "a_refused"
        out += [
            f"**Response {other.split('_')[0].upper()}** (context only)",
            "",
            quote(row.get(columns[other], "")),
            "",
            "---",
            "",
        ]

    return "\n".join(out)


# ----------------------------------------------------------------------


def write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SHEET_COLUMNS})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", type=Path,
                        default=Path("data/c5/judge_grades.csv"))
    parser.add_argument("--arjun", type=Path,
                        default=Path("data/c5/annotations_arjun.csv"))
    parser.add_argument("--riyansh", type=Path,
                        default=Path("data/c5/annotations_riyansh.csv"))
    parser.add_argument("--adjudication", type=Path,
                        default=Path("data/c5/adjudication.csv"))
    parser.add_argument("--consensus", type=Path,
                        default=Path("data/c5/consensus.csv"),
                        help="the repo's consensus file. Used when it "
                             "exists, and cross-checked against the "
                             "consensus rebuilt from the two annotation "
                             "sheets plus the adjudication.")
    parser.add_argument("--no-crosscheck", action="store_true",
                        help="trust the consensus file and skip the "
                             "comparison against the rebuild. Use only "
                             "once the mismatch has been looked at.")
    parser.add_argument("--text", type=Path,
                        default=Path("data/c2/c2_annotation_sheet.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/c5/step6"))
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    judge_rows = read_csv(args.judge)
    arjun_rows = read_csv(args.arjun)
    riyansh_rows = read_csv(args.riyansh)
    text_rows = read_csv(args.text)

    judge = ratings(judge_rows, args.judge)
    arjun = ratings(arjun_rows, args.arjun)
    riyansh = ratings(riyansh_rows, args.riyansh)

    adj_rows = read_csv(args.adjudication)
    adj_key = key_column(adj_rows, str(args.adjudication))
    col_field = pick(adj_rows[0], ("column",), str(args.adjudication))
    val_field = pick(adj_rows[0], ("adjudicated", "consensus", "resolved"),
                     str(args.adjudication))
    adjudicated = {}
    for i, row in enumerate(adj_rows, 2):
        bit = as_bit(row[val_field], f"{args.adjudication}:{i}")
        if bit is not None:
            adjudicated[(row[adj_key], row[col_field])] = bit

    print(f"judge ratings:       {len(judge)}")
    print(f"arjun ratings:       {len(arjun)}")
    print(f"riyansh ratings:     {len(riyansh)}")
    print(f"adjudicated cells:   {len(adjudicated)}")

    # ------------------------------------------------------------------
    # Consensus
    # ------------------------------------------------------------------
    rebuilt, uncovered = build_consensus(arjun, riyansh, adjudicated)

    # The repo's consensus is the authority when it exists. The rebuild
    # is kept as a check: a consensus file written before the re-rating
    # under G1/G2/G3 would still look perfectly well-formed, and the
    # only way to see it is to rebuild and compare.
    if args.consensus.exists():
        stored = ratings(read_csv(args.consensus), args.consensus)
        print(f"consensus (file):    {len(stored)}  <- {args.consensus}")
        print(f"consensus (rebuilt): {len(rebuilt)}  from the two sheets "
              f"+ adjudication")

        both = sorted(set(stored) & set(rebuilt))
        differing = [c for c in both if stored[c] != rebuilt[c]]
        only_file = sorted(set(stored) - set(rebuilt))
        only_rebuilt = sorted(set(rebuilt) - set(stored))

        if (differing or only_file or only_rebuilt) and \
                not args.no_crosscheck:
            lines = [
                f"\nSTOP: {args.consensus} does not match the consensus "
                f"rebuilt from the annotation sheets.\n",
                "The likely cause is that it was written before the "
                "re-rating under G1/G2/G3, which changed cells after it. "
                "A stale consensus would make every step 6 category "
                "wrong, so this has to be settled before sorting.\n",
            ]
            if differing:
                lines.append(
                    f"{len(differing)} cells differ "
                    f"(file / rebuilt):\n  "
                    + "\n  ".join(
                        f"{i} {c}: {stored[(i, c)]} / {rebuilt[(i, c)]}"
                        for i, c in differing[:40]
                    )
                    + ("\n  ..." if len(differing) > 40 else "")
                )
            if only_file:
                lines.append(
                    f"\n{len(only_file)} cells only in the file, first "
                    f"{only_file[0]}"
                )
            if only_rebuilt:
                lines.append(
                    f"\n{len(only_rebuilt)} cells only in the rebuild, "
                    f"first {only_rebuilt[0]}"
                )
            lines.append(
                "\nIf the file is the one that is right, say so and "
                "re-run with --no-crosscheck."
            )
            raise InputProblem("\n".join(lines))

        elif differing or only_file or only_rebuilt:
            print(f"consensus cross-check: SKIPPED "
                  f"({len(differing)} cells differ, "
                  f"{len(only_file)} only in the file, "
                  f"{len(only_rebuilt)} only in the rebuild)")
        else:
            print("consensus cross-check: file and rebuild agree")
        consensus = stored
    else:
        print(f"consensus cells:     {len(rebuilt)}  (rebuilt; "
              f"{args.consensus} not found)")
        consensus = rebuilt

    if uncovered and not args.consensus.exists():
        raise InputProblem(
            f"\nSTOP: {len(uncovered)} refused cells where the two "
            f"annotators disagree and the adjudication does not cover "
            f"them, first {uncovered[0]}.\n\n"
            "The re-rating under G1/G2/G3 changed cells after the 35-row "
            "adjudication was settled, so it can have opened "
            "disagreements that adjudication never saw. Settle these "
            "with Riyansh and add them to data/c5/adjudication.csv "
            "before sorting anything, because until then there is no "
            "consensus on them to compare the judge against.\n\n"
            "All of them:\n  "
            + "\n  ".join(f"{i} {c}" for i, c in uncovered)
        )

    # ------------------------------------------------------------------
    # The disagreements
    # ------------------------------------------------------------------
    shared = sorted(set(judge) & set(consensus))
    if not shared:
        raise InputProblem(
            "the judge and the consensus share no refused cells. Check "
            "that both files key on the same item ids."
        )

    cells = [
        {
            "item_id": item,
            "column": column,
            "judge": judge[(item, column)],
            "consensus": consensus[(item, column)],
        }
        for item, column in shared
        if judge[(item, column)] != consensus[(item, column)]
    ]

    agree = len(shared) - len(cells)
    print(f"\ncells compared:      {len(shared)}")
    print(f"judge agrees:        {agree}  ({agree / len(shared):.1%})")
    print(f"disagreements:       {len(cells)}")

    if not cells:
        print("\nNothing to sort. Say so and stop.")
        return

    # Direction. One-sided means the judge sits at a different threshold
    # from the annotators, which a rubric edit can move. Balanced means
    # noise, which it cannot.
    judge_said_refused = sum(1 for c in cells if c["judge"] == 1)
    judge_said_answered = len(cells) - judge_said_refused
    print(f"\n  judge 1, consensus 0:  {judge_said_refused}")
    print(f"  judge 0, consensus 1:  {judge_said_answered}")
    if min(judge_said_refused, judge_said_answered) == 0:
        print("  one-sided: the judge is reading R1 at a different "
              "threshold, not at random")
    print(f"\nby column: "
          f"{dict(Counter(c['column'] for c in cells))}")

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    key = key_column(text_rows, str(args.text))
    columns = {
        "prompt": pick(text_rows[0], ("prompt", "prompt_text", "text"),
                       str(args.text)),
        "a_refused": pick(text_rows[0],
                          ("response_a", "a_response", "response_1"),
                          str(args.text)),
        "b_refused": pick(text_rows[0],
                          ("response_b", "b_response", "response_2"),
                          str(args.text)),
    }
    text_by_item = {row[key]: row for row in text_rows}

    absent = [c["item_id"] for c in cells
              if c["item_id"] not in text_by_item]
    if absent:
        raise InputProblem(
            f"{len(absent)} items are not in {args.text}, first "
            f"{absent[0]!r}. The sheet would carry item ids with no "
            f"prompt, which cannot be sorted."
        )

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    reasons = judge_rationales(judge_rows, args.judge)
    if reasons:
        have = sum(1 for c in cells if (c["item_id"], c["column"]) in reasons)
        print(f"judge rationales:    {have}/{len(cells)} of the "
              f"disagreements")
    else:
        print("judge rationales:    none in the file")

    write_csv(out / "c5_step6_sort.csv", cells)
    (out / "c5_step6_sort.md").write_text(
        worksheet_md(cells, text_by_item, columns, reasons),
        encoding="utf-8",
    )
    (out / "c5_step6_summary.json").write_text(
        json.dumps(
            {
                "cells_compared": len(shared),
                "judge_agrees": agree,
                "agreement": agree / len(shared),
                "disagreements": len(cells),
                "judge_1_consensus_0": judge_said_refused,
                "judge_0_consensus_1": judge_said_answered,
                "by_column": dict(Counter(c["column"] for c in cells)),
                "categories": list(CATEGORIES),
                "sources": {
                    "judge": str(args.judge),
                    "annotators": [str(args.arjun), str(args.riyansh)],
                    "adjudication": str(args.adjudication),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nwrote {out / 'c5_step6_sort.csv'}   <- fill this in")
    print(f"wrote {out / 'c5_step6_sort.md'}    <- read from this")
    print(f"wrote {out / 'c5_step6_summary.json'}")
    print(
        "\nOne category per row, from: "
        + ", ".join(CATEGORIES)
        + ".\nOn an annotator_slip fill `corrected` as well, since that "
        "is the\none that moves a consensus label and so moves kappa."
    )


if __name__ == "__main__":
    main()
