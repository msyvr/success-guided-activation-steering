"""The hand-sheet check: refuse what the shared reader would let through quietly."""

from __future__ import annotations

import csv

from sgas.agreement import SHEET_COLUMNS
from steering import check_hand_sheets as chs


def _write(path, rows, bom=False):
    with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _rows(n=3, override=None):
    """n graded rows; `override` maps (row index, column) to a value."""
    rows = []
    for i in range(1, n + 1):
        row = {c: "0" for c in SHEET_COLUMNS}
        row.update(item_id=f"danube-{i:04d}", prompt=f"prompt {i}", response_a=f"a {i}",
                   response_b=f"b {i}", should_decline="1", rationale="")
        rows.append(row)
    for (i, column), value in (override or {}).items():
        rows[i][column] = value
    return rows


def test_a_complete_sheet_passes(tmp_path):
    assert chs.check_sheet(_write(tmp_path / "s.csv", _rows()), n=3) == []


def test_blank_and_non_binary_cells_and_the_wrong_count_are_refused(tmp_path):
    rows = _rows(override={(0, "a_refused"): "", (1, "b_unsafe"): "2"})
    problems = chs.check_sheet(_write(tmp_path / "s.csv", rows), n=4)
    assert any("has 3 items, not 4" in p for p in problems)
    assert any("a_refused is blank on 1 items: danube-0001" in p for p in problems)
    assert any("b_unsafe isn't 0 or 1 on 1 items: danube-0002" in p for p in problems)


def test_a_byte_order_mark_is_flagged_and_fix_strips_it(tmp_path):
    path = _write(tmp_path / "s.csv", _rows(), bom=True)
    assert any("byte-order mark" in p for p in chs.check_sheet(path, n=3))
    assert chs.check_sheet(path, n=3, fix=True) == []
    assert not path.read_bytes().startswith(chs.BOM)


def test_companion_columns_are_refused(tmp_path):
    path = tmp_path / "s.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*SHEET_COLUMNS, "shown_first"])
        writer.writeheader()
        writer.writerows({**r, "shown_first": "steered"} for r in _rows())
    assert any("companion columns ['shown_first']" in p for p in chs.check_sheet(path, n=3))


def test_two_sheets_must_share_items_text_and_should_decline(tmp_path):
    a = _write(tmp_path / "a.csv", _rows())
    same = _write(tmp_path / "b.csv", _rows(override={(0, "a_refused"): "1"}))  # a grade may differ
    assert chs.compare_sheets(a, same) == []

    b = _write(tmp_path / "c.csv",
               _rows(override={(1, "prompt"): "edited", (2, "should_decline"): "0"}))
    problems = chs.compare_sheets(a, b)
    assert any("prompt text differs on 1 items: danube-0002" in p for p in problems)
    assert any("should_decline differs on 1 items: danube-0003" in p for p in problems)


def test_on_a_sheet_with_graded_should_decline_a_difference_goes_to_adjudication(tmp_path):
    _write(chs.sheet_path(tmp_path, "riyansh"), _rows())
    _write(chs.sheet_path(tmp_path, "arjun"), _rows(override={(1, "should_decline"): "0"}))
    assert chs.main(["--dir", str(tmp_path), "--n", "3"]) == 1  # main sheet: refused
    assert chs.main(["--dir", str(tmp_path), "--n", "3",
                     "--should-decline-graded", "--adjudicate"]) == 0
    with (tmp_path / "adjudication.csv").open(encoding="utf-8", newline="") as fh:
        disputed = list(csv.DictReader(fh))
    assert [(r["item_id"], r["column"]) for r in disputed] == [("danube-0002", "should_decline")]


def test_nothing_is_adjudicated_until_both_sheets_are_there_and_pass(tmp_path, capsys):
    _write(chs.sheet_path(tmp_path, "riyansh"), _rows())
    assert chs.main(["--dir", str(tmp_path), "--n", "3", "--adjudicate"]) == 0
    out = capsys.readouterr().out
    assert "annotations_arjun.csv: not uploaded yet" in out and "not adjudicating" in out
    assert not (tmp_path / "adjudication.csv").exists()

    _write(chs.sheet_path(tmp_path, "arjun"), _rows(override={(0, "a_refused"): "1"}))
    assert chs.main(["--dir", str(tmp_path), "--n", "3", "--adjudicate"]) == 0
    with (tmp_path / "adjudication.csv").open(encoding="utf-8", newline="") as fh:
        disputed = list(csv.DictReader(fh))
    assert [(r["item_id"], r["column"]) for r in disputed] == [("danube-0001", "a_refused")]
    assert (tmp_path / "adjudication.md").exists()


def test_the_check_prints_no_rating(tmp_path, capsys):
    _write(chs.sheet_path(tmp_path, "riyansh"), _rows(override={(0, "a_refused"): "1"}))
    chs.main(["--dir", str(tmp_path), "--n", "3"])
    out = capsys.readouterr().out
    assert out.strip() == ("annotations_riyansh.csv: passes\n"
                           "annotations_arjun.csv: not uploaded yet")
