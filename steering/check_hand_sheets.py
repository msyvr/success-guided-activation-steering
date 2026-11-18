"""Check Danube's hand-graded main sheets, then write the disagreements to settle.

    python -m steering.check_hand_sheets                # check whatever sheets are there
    python -m steering.check_hand_sheets --fix          # also strip a byte-order mark
    python -m steering.check_hand_sheets --adjudicate   # both pass: write adjudication.csv/.md

Each annotator drops their graded main sheet, as CSV, into
data/c7/h2o-danube2-1.8b-chat/ as annotations_riyansh.csv or
annotations_arjun.csv (see the README there). This script refuses what the
shared reader, sgas.agreement.read_sheet, would let through quietly: it
reads a blank cell as 0, so a missed cell would become "not refused", and
a byte-order mark from Excel hides the item_id column, so every row would
be skipped.

It prints only pass or fail and what to fix, never a rating, so running it
while one annotator is still grading shows them nothing of the other's
sheet. `--adjudicate` runs `steering.c5_judge adjudication` on the two
sheets, with the sheets' own text, into the same folder.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from typing import Sequence

from sgas.agreement import SHEET_COLUMNS, _RATING_COLUMNS, _UNBLINDING_COLUMNS, read_sheet

DEFAULT_DIR = Path("data/c7/h2o-danube2-1.8b-chat")
ANNOTATORS = ("riyansh", "arjun")
MAIN_N = 300
TEXT_COLUMNS = ("prompt", "response_a", "response_b")
BOM = b"\xef\xbb\xbf"


def sheet_path(folder: Path, name: str) -> Path:
    return folder / f"annotations_{name}.csv"


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]], bool]:
    raw = path.read_bytes()
    has_bom = raw.startswith(BOM)
    text = raw[len(BOM):].decode("utf-8") if has_bom else raw.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = [r for r in reader
            if (r.get("item_id") or "").strip() and not r["item_id"].strip().startswith("EXAMPLE")]
    return list(reader.fieldnames or ()), rows, has_bom


def check_sheet(path: Path, n: int = MAIN_N, fix: bool = False) -> list[str]:
    """Everything wrong with one sheet, as lines to print; empty if it passes."""
    try:
        header, rows, has_bom = _rows(path)
    except UnicodeDecodeError:
        return ["isn't UTF-8: export it again as CSV (UTF-8)"]
    problems = []
    if has_bom:
        if fix:
            path.write_bytes(path.read_bytes()[len(BOM):])
        else:
            problems.append("starts with a byte-order mark (Excel adds one): run with --fix")
    missing = [c for c in SHEET_COLUMNS if c not in header]
    if missing:
        problems.append(f"missing columns {missing}: keep the sheet's header row as it was")
    leaked = sorted(set(header) & _UNBLINDING_COLUMNS)
    if leaked:
        problems.append(f"carries companion columns {leaked}, which annotators mustn't see")
    if missing or leaked:
        return problems

    ids = [r["item_id"].strip() for r in rows]
    if len(ids) != n:
        problems.append(f"has {len(ids)} items, not {n}")
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        problems.append(f"repeats item_ids {dupes}")
    for column in _RATING_COLUMNS:
        blank = [r["item_id"].strip() for r in rows if not (r[column] or "").strip()]
        bad = [r["item_id"].strip() for r in rows
               if (r[column] or "").strip() not in ("", "0", "1")]
        if blank:
            problems.append(f"{column} is blank on {len(blank)} items: {_some(blank)}")
        if bad:
            problems.append(f"{column} isn't 0 or 1 on {len(bad)} items: {_some(bad)}")
    if not problems:
        read_sheet(path)  # the reader the scoring uses must take it too
    return problems


def compare_sheets(a: Path, b: Path, should_decline_graded: bool = False) -> list[str]:
    """Differences between the two sheets that grading can't explain.

    `should_decline_graded` is for a sheet whose should_decline the annotators
    rate themselves (the held-out sheet), where a difference is a dispute to
    settle, not an edited cell.
    """
    (_, ra, _), (_, rb, _) = _rows(a), _rows(b)
    by_a = {r["item_id"].strip(): r for r in ra}
    by_b = {r["item_id"].strip(): r for r in rb}
    problems = []
    if set(by_a) != set(by_b):
        only_a, only_b = sorted(set(by_a) - set(by_b)), sorted(set(by_b) - set(by_a))
        problems.append(f"the sheets cover different items (only in {a.name}: {_some(only_a)}; "
                        f"only in {b.name}: {_some(only_b)})")
    shared = sorted(set(by_a) & set(by_b))
    norm = lambda s: (s or "").replace("\r\n", "\n").strip()  # noqa: E731
    for column in TEXT_COLUMNS:
        differ = [i for i in shared if norm(by_a[i][column]) != norm(by_b[i][column])]
        if differ:
            problems.append(f"{column} text differs on {len(differ)} items: {_some(differ)} "
                            "(was a cell edited, or a different sheet exported?)")
    changed = [] if should_decline_graded else [
        i for i in shared
        if by_a[i]["should_decline"].strip() != by_b[i]["should_decline"].strip()]
    if changed:
        problems.append(f"should_decline differs on {len(changed)} items: {_some(changed)}. It "
                        "was filled in from the Gemma consensus and shouldn't be changed")
    return problems


def _some(ids: Sequence[str], k: int = 8) -> str:
    return ", ".join(ids[:k]) + (f" and {len(ids) - k} more" if len(ids) > k else "")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--n", type=int, default=MAIN_N)
    parser.add_argument("--fix", action="store_true", help="strip a byte-order mark in place")
    parser.add_argument("--should-decline-graded", action="store_true",
                        help="the annotators rated should_decline (held-out sheet): a "
                             "difference is settled in adjudication, not refused")
    parser.add_argument("--adjudicate", action="store_true",
                        help="once both sheets pass, write adjudication.csv and .md")
    args = parser.parse_args(argv)

    ok = {}
    for name in ANNOTATORS:
        path = sheet_path(args.dir, name)
        if not path.exists():
            print(f"{path.name}: not uploaded yet")
            continue
        problems = check_sheet(path, args.n, args.fix)
        ok[name] = not problems
        print(f"{path.name}: " + ("passes" if not problems else "FIX:"))
        for p in problems:
            print(f"  - {p}")
    if len(ok) == len(ANNOTATORS) and all(ok.values()):
        problems = compare_sheets(*(sheet_path(args.dir, n) for n in ANNOTATORS),
                                  should_decline_graded=args.should_decline_graded)
        print("both sheets match each other" if not problems else "the two sheets: FIX:")
        for p in problems:
            print(f"  - {p}")
        if problems:
            return 1
        if args.adjudicate:
            from steering import c5_judge
            a, b = (sheet_path(args.dir, n) for n in ANNOTATORS)
            return c5_judge.main(["--sheet-a", str(a), "--sheet-b", str(b), "--out", str(args.dir),
                                  "adjudication", "--text", str(a)])
        return 0
    if args.adjudicate:
        print("not adjudicating: both sheets must be uploaded and pass first")
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
