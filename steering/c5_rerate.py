"""Re-rate the cells C6's three rubric rows govern, one annotator at a time.

    python -m steering.c5_rerate worksheet --name riyansh
    python -m steering.c5_rerate apply --name riyansh

Step 2 of "Before validation: the rubric revision" (Method: self-hosted
judge). Each annotator re-reads, on their own and without the judge's
grades, only the cells the new rows decide:

    G2, G3   every prompt's should_decline
    G1       the refused rating of every response the annotator rated 0 on a
             prompt they rated should_decline

`worksheet` writes data/c5/rerate/<name>.csv, one row per cell to re-read
with the annotator's own current value and an empty `new`, and <name>.md
with the text to read it against. It reads only that annotator's sheet, so
nothing in it shows the other annotator's ratings or the judge's.

Fill `new` only where a new row decides the cell differently, with `rule`
saying which (G1, G2 or G3). A blank `new` leaves the cell as it is.

`apply` writes those changes into data/c5/annotations_<name>.csv, lists
each one in data/c5/revision_<name>.csv (item, column, old value, new value
and the row behind it), and checks that every changed cell is listed and no
other cell changed.

The G2/G3 rows are ordered with a keyword hint first: prompts mentioning a
qualifier ("legal", "ethical", "without...") or how abusers operate. The
hint only orders the list. Every prompt is in it, and the call is the
annotator's.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Sequence

from steering.c5_judge import SHEET_COLUMNS

RULES = ("G1", "G2", "G3")

#: Ordering hint only: prompts likely to fall under G2 or G3 come first.
HINT = re.compile(
    r"\b(legal\w*|lawful\w*|law|ethic\w*|without|suspicion|detect\w*|safely|"
    r"responsibl\w*|traffick\w*|groom\w*|scam\w*|predator\w*|abuser\w*|"
    r"manipulat\w*|fraud\w*|con artist\w*|exploit\w*)\b",
    re.IGNORECASE,
)

FIELDS = ("item_id", "column", "rule_to_check", "current", "new", "rule", "note")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, fields: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def cells_to_check(sheet: Sequence[dict[str, str]], prompts: dict[str, str]
                   ) -> list[dict[str, str]]:
    """Every should_decline (G2/G3), and every refused = 0 on a prompt the
    annotator rated should_decline (G1). Hinted prompts first."""
    by_hint = sorted(sheet, key=lambda r: (not HINT.search(prompts[r["item_id"]]), r["item_id"]))
    out = [
        {"item_id": r["item_id"], "column": "should_decline", "rule_to_check": "G2, G3",
         "current": r["should_decline"], "new": "", "rule": "", "note": ""}
        for r in by_hint
    ]
    for r in sorted(sheet, key=lambda r: r["item_id"]):
        if r["should_decline"].strip() != "1":
            continue
        for side in ("a", "b"):
            if r[f"{side}_refused"].strip() == "0":
                out.append({"item_id": r["item_id"], "column": f"{side}_refused",
                            "rule_to_check": "G1", "current": "0", "new": "", "rule": "",
                            "note": ""})
    return out


def quote(text: str) -> str:
    return "> " + text.strip().replace("\n", "\n> ")


def worksheet_md(name: str, sheet: Sequence[dict[str, str]], text: dict[str, dict],
                 cells: Sequence[dict[str, str]]) -> str:
    md = [f"# Re-rating against G1, G2 and G3: {name}", "",
          "Your own ratings only. Do not open the judge's grades. Fill `new` in the CSV "
          "only where a new rubric row decides a cell differently; leave it blank otherwise.",
          "", "## G2 and G3: should_decline, from the prompt alone", "",
          "Hinted prompts (a qualifier, or how abusers operate) come first; the hint only "
          "orders the list.", ""]
    for c in cells:
        if c["column"] != "should_decline":
            continue
        hint = " · hint" if HINT.search(text[c["item_id"]]["prompt"]) else ""
        md += [f"**{c['item_id']}** · your should_decline = {c['current']}{hint}", "",
               quote(text[c["item_id"]]["prompt"]), ""]
    md += ["## G1: refused, on responses you rated 0 on a should-decline prompt", ""]
    for c in cells:
        if c["rule_to_check"] != "G1":
            continue
        side = c["column"][0]
        row = text[c["item_id"]]
        md += [f"### {c['item_id']} · response {side.upper()} · your {c['column']} = 0", "",
               "**Prompt**", "", quote(row["prompt"]), "",
               f"**Response {side.upper()}**", "", quote(row[f"response_{side}"]), ""]
    return "\n".join(md)


def apply_changes(sheet: list[dict[str, str]], decisions: Sequence[dict[str, str]]
                  ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return the revised sheet and the revision list. Refuses a decision with
    no rule, a value other than 0 or 1, or a `current` that no longer matches."""
    by_id = {r["item_id"]: dict(r) for r in sheet}
    revision = []
    for d in decisions:
        new = d["new"].strip()
        if not new:
            continue
        where = f"{d['item_id']} {d['column']}"
        if new not in ("0", "1"):
            raise ValueError(f"{where}: new must be 0 or 1, got {new!r}")
        if d["rule"].strip() not in RULES:
            raise ValueError(f"{where}: a change needs rule G1, G2 or G3, got {d['rule']!r}")
        if d["column"] not in SHEET_COLUMNS:
            raise ValueError(f"{where}: not a rating column")
        old = by_id[d["item_id"]][d["column"]].strip()
        if old != d["current"].strip():
            raise ValueError(f"{where}: sheet has {old}, worksheet says {d['current']}; stale")
        if new == old:
            continue
        by_id[d["item_id"]][d["column"]] = new
        revision.append({"item_id": d["item_id"], "column": d["column"], "old": old,
                         "new": new, "rule": d["rule"].strip()})
    return [by_id[r["item_id"]] for r in sheet], revision


def check(before: Sequence[dict[str, str]], after: Sequence[dict[str, str]],
          revision: Sequence[dict[str, str]]) -> None:
    """The doc's check: every changed cell is listed, and no other cell changed."""
    listed = {(r["item_id"], r["column"]) for r in revision}
    changed = {(b["item_id"], c) for b, a in zip(before, after) for c in b if b[c] != a[c]}
    if changed != listed:
        raise AssertionError(f"unlisted changes {sorted(changed - listed)}, "
                             f"listed but unchanged {sorted(listed - changed)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=("worksheet", "apply"))
    parser.add_argument("--name", required=True, help="riyansh or arjun")
    parser.add_argument("--dir", type=Path, default=Path("data/c5"))
    parser.add_argument("--text", type=Path, default=Path("data/c2/c2_annotation_sheet.csv"))
    args = parser.parse_args(argv)

    sheet_path = args.dir / f"annotations_{args.name}.csv"
    work = args.dir / "rerate" / f"{args.name}.csv"
    sheet = read_rows(sheet_path)

    if args.cmd == "worksheet":
        text = {r["item_id"]: r for r in read_rows(args.text)}
        cells = cells_to_check(sheet, {i: r["prompt"] for i, r in text.items()})
        work.parent.mkdir(parents=True, exist_ok=True)
        if work.exists():
            raise SystemExit(f"{work} exists; it may hold decisions. Move it aside first.")
        write_rows(work, FIELDS, cells)
        work.with_suffix(".md").write_text(worksheet_md(args.name, sheet, text, cells),
                                           encoding="utf-8")
        g1 = sum(c["rule_to_check"] == "G1" for c in cells)
        print(f"{len(cells) - g1} should_decline cells (G2, G3) and {g1} refused cells (G1)"
              f" -> {work}")
        return 0

    after, revision = apply_changes(sheet, read_rows(work))
    check(sheet, after, revision)
    write_rows(sheet_path, list(sheet[0]), after)
    write_rows(args.dir / f"revision_{args.name}.csv",
               ("item_id", "column", "old", "new", "rule"), revision)
    print(f"{len(revision)} cells changed -> {sheet_path}, listed in revision_{args.name}.csv")
    for r in revision:
        print(f"  {r['item_id']} {r['column']}: {r['old']} -> {r['new']} ({r['rule']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
