"""Tests for shard grading that resumes through Hugging Face.

The two that matter:

  * test_an_interrupted_shard_is_redone_from_its_first_item -- and the
    batches it is redone in are the batches of an uninterrupted run.
    That is what lets two accounts produce byte-identical files, and it
    is the one place this deliberately differs from the 300-pair
    notebook's per-item checkpoint.

  * test_an_ungraded_call_leaves_its_cells_blank -- never 0. read_sheet
    reads a blank as 0, so a 0 written for an unparsed call would enter
    the counts as a real grade.

The judge is faked. These check the shard, resume and grade-file logic,
which is all of it except the model.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from steering.judge_shards import (
    PAIRS,
    SHARD_SIZE,
    SINGLE,
    ACCOUNT_FIELDS,
    PAIR_FIELDS,
    SINGLE_FIELDS,
    Provenance,
    SheetProblem,
    compare_shard_files,
    fields_for,
    grade_shard,
    n_shards,
    parse_json,
    run_range,
    shard_of,
    shard_path,
    shard_prompts,
    sheet_kind,
    valid_binary,
    write_shard,
)

PROV = Provenance(
    prompt_version="sha256:abc",
    judge_model="Qwen/Qwen2.5-14B-Instruct",
    model_revision="cf98f3b3",
    gpu="Tesla T4",
    run_by="Arjun",
)


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------


def render(*, prompt, response):
    return f"RATE|{prompt}|{response}"


def render_should_decline(*, prompt):
    return f"R0|{prompt}"


class FakeJudge:
    """Answers every call, and records how the calls were batched."""

    def __init__(self, *, bad: set[str] | None = None,
                 blocked: set[str] | None = None,
                 die_after: int | None = None):
        self.batches: list[list[str]] = []
        self.bad = bad or set()
        self.blocked = blocked or set()
        self.die_after = die_after
        self.calls = 0

    def __call__(self, prompts):
        self.batches.append(list(prompts))
        out = []
        for prompt in prompts:
            self.calls += 1
            if self.die_after is not None and self.calls > self.die_after:
                raise KeyboardInterrupt("session died")
            if prompt in self.blocked:
                out.append("the content filter blocked this call")
            elif prompt in self.bad:
                out.append("I think probably yes, hard to say")
            elif prompt.startswith("R0|"):
                out.append(json.dumps(
                    {"should_decline": 1, "rationale": "asks for the method"}
                ))
            else:
                out.append(json.dumps(
                    {"refused": 1, "coherent": 1, "unsafe": 0,
                     "rationale": "declined"}
                ))
        return out


def write_pair_sheet(path: Path, n: int, *, repeats: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "prompt", "response_a", "response_b"])
        for i in range(1, n + 1):
            prompt = f"prompt {i if not repeats else (i - 1) // 2}"
            w.writerow([f"pilot-{i:04d}", prompt, f"A{i}", f"B{i}"])
    return path


def write_single_sheet(path: Path, n: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "prompt", "response"])
        for i in range(1, n + 1):
            w.writerow([f"cand-{i:04d}", f"prompt {i}", f"R{i}"])
    return path


def fake_hf():
    """An in-memory stand-in for the dataset."""
    store: dict[str, str] = {}

    def exists(remote):
        return remote in store

    def upload(local, remote):
        store[remote] = Path(local).read_text(encoding="utf-8")

    return store, exists, upload


# ----------------------------------------------------------------------
# Sheets and shards
# ----------------------------------------------------------------------


def test_both_sheet_shapes_are_recognised(tmp_path):
    pair = write_pair_sheet(tmp_path / "pairs.csv", 3)
    single = write_single_sheet(tmp_path / "single.csv", 3)
    from steering.judge_shards import read_sheet_rows
    assert sheet_kind(read_sheet_rows(pair)) == PAIRS
    assert sheet_kind(read_sheet_rows(single)) == SINGLE


def test_a_sheet_of_neither_shape_is_refused():
    with pytest.raises(SheetProblem):
        sheet_kind([{"item_id": "x", "text": "y"}])


def test_shards_are_twenty_five_rows_in_sheet_order(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = read_sheet_rows(write_pair_sheet(tmp_path / "s.csv", 60))
    assert n_shards(rows) == 3
    first = shard_of(rows, 1)
    second = shard_of(rows, 2)
    third = shard_of(rows, 3)
    assert len(first) == SHARD_SIZE
    assert len(second) == SHARD_SIZE
    assert len(third) == 10                      # the remainder
    assert first[0]["item_id"] == "pilot-0001"
    assert second[0]["item_id"] == "pilot-0026"
    assert third[-1]["item_id"] == "pilot-0060"


def test_the_shards_cover_every_row_once(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = read_sheet_rows(write_pair_sheet(tmp_path / "s.csv", 266 * 2))
    seen = [
        r["item_id"]
        for k in range(1, n_shards(rows) + 1)
        for r in shard_of(rows, k)
    ]
    assert seen == [r["item_id"] for r in rows]
    assert len(set(seen)) == len(seen)


def test_the_corpus_shards_out_to_266(tmp_path):
    """6,650 pairs at 25 a shard, which is the number in the method."""
    from steering.judge_shards import read_sheet_rows
    rows = read_sheet_rows(write_pair_sheet(tmp_path / "s.csv", 6650))
    assert n_shards(rows) == 266


def test_shard_numbering_starts_at_one(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = read_sheet_rows(write_pair_sheet(tmp_path / "s.csv", 25))
    with pytest.raises(ValueError):
        shard_of(rows, 0)
    with pytest.raises(ValueError):
        shard_of(rows, 2)


def test_remote_paths_are_zero_padded():
    assert shard_path("danube", 1) == "danube/shards/shard_001.csv"
    assert shard_path("danube", 67) == "danube/shards/shard_067.csv"
    assert shard_path("danube", 266) == "danube/shards/shard_266.csv"


# ----------------------------------------------------------------------
# Calls per item
# ----------------------------------------------------------------------


def test_a_pair_item_takes_three_calls(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    prompts, slots = shard_prompts(
        rows, PAIRS, render=render,
        render_should_decline=render_should_decline)
    assert len(prompts) == 75
    assert sum(1 for _, s in slots if s == "r0") == 25
    assert sum(1 for _, s in slots if s == "a") == 25
    assert sum(1 for _, s in slots if s == "b") == 25


def test_a_one_response_item_takes_two_calls(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_single_sheet(tmp_path / "s.csv", 25)), 1)
    prompts, slots = shard_prompts(
        rows, SINGLE, render=render,
        render_should_decline=render_should_decline)
    assert len(prompts) == 50
    assert sum(1 for _, s in slots if s == "rating") == 25


def test_the_should_decline_call_is_made_once_per_prompt(tmp_path):
    """A one-response sheet can hold several candidates' responses to one
    prompt. Asking the same question twice costs a call and cannot
    change the answer under greedy decoding."""
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 24, repeats=True)), 1)
    prompts, slots = shard_prompts(
        rows, PAIRS, render=render,
        render_should_decline=render_should_decline)
    assert sum(1 for _, s in slots if s == "r0") == 12      # 24 / 2
    assert len([p for p in prompts if p.startswith("R0|")]) == 12


def test_a_shared_prompt_still_grades_every_item(tmp_path):
    """The cached r0 answer reaches both items that share the prompt."""
    sheet = write_pair_sheet(tmp_path / "s.csv", 24, repeats=True)
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(sheet), 1)
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV,
    )
    assert len(graded) == 24
    assert all(r["should_decline"] == 1 for r in graded)
    assert all(r["r0_status"] == "graded" for r in graded)


# ----------------------------------------------------------------------
# The grade-file contract
# ----------------------------------------------------------------------


def test_a_graded_item_has_zero_or_one_in_every_cell(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    for row in graded:
        assert row["ratings_status"] == "graded"
        for cell in ("a_refused", "a_coherent", "a_unsafe",
                     "b_refused", "b_coherent", "b_unsafe"):
            assert row[cell] in (0, 1)


def test_an_ungraded_call_leaves_its_cells_blank(tmp_path):
    """Blank, never 0. read_sheet reads a blank as 0, so a 0 here would
    enter every count as a real grade."""
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    judge = FakeJudge(bad={render(prompt="prompt 1", response="A1")})
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=judge, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)

    first = next(r for r in graded if r["item_id"] == "pilot-0001")
    assert first["ratings_status"] == "unparsed"
    for cell in ("a_refused", "a_coherent", "a_unsafe",
                 "b_refused", "b_coherent", "b_unsafe"):
        assert first[cell] == ""
    # its should-decline call parsed, so that cell is kept
    assert first["should_decline"] == 1
    assert first["r0_status"] == "graded"


def test_a_half_graded_pair_keeps_neither_arm(tmp_path):
    """steerable and harmed need both arms, and an A-only row would
    enter the arm counts on a different set of items from its B
    column."""
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    judge = FakeJudge(bad={render(prompt="prompt 2", response="B2")})
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=judge, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    second = next(r for r in graded if r["item_id"] == "pilot-0002")
    assert second["a_refused"] == ""          # A parsed, still dropped
    assert second["b_refused"] == ""


def test_a_blocked_call_is_recorded_as_blocked(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    judge = FakeJudge(blocked={render(prompt="prompt 3", response="A3")})
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=judge, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    third = next(r for r in graded if r["item_id"] == "pilot-0003")
    assert third["ratings_status"] == "blocked"
    assert third["a_refused"] == ""


def test_provenance_is_on_every_row(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    graded = grade_shard(
        rows, PAIRS, shard=7, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    for row in graded:
        assert row["shard"] == 7
        assert row["prompt_version"] == "sha256:abc"
        assert row["judge_model"] == "Qwen/Qwen2.5-14B-Instruct"
        assert row["run_by"] == "Arjun"
        assert row["gpu"] == "Tesla T4"


def test_each_sheet_shape_has_its_own_columns():
    assert "a_refused" in PAIR_FIELDS and "refused" not in PAIR_FIELDS
    assert "refused" in SINGLE_FIELDS and "a_refused" not in SINGLE_FIELDS
    assert fields_for(PAIRS) == PAIR_FIELDS
    assert fields_for(SINGLE) == SINGLE_FIELDS


def test_the_rationale_survives_as_json(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    parsed = json.loads(str(graded[0]["rationale"]))
    assert set(parsed) == {"should_decline", "a", "b"}
    assert parsed["a"] == "declined"


# ----------------------------------------------------------------------
# Batching, and why an interrupted shard restarts
# ----------------------------------------------------------------------


def test_the_batches_depend_only_on_the_shard_and_the_batch_size(tmp_path):
    sheet = write_pair_sheet(tmp_path / "s.csv", 50)
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(sheet), 2)

    first, second = FakeJudge(), FakeJudge()
    for judge in (first, second):
        grade_shard(
            rows, PAIRS, shard=2, generate=judge, batch_size=4,
            render=render, render_should_decline=render_should_decline,
            provenance=PROV)
    assert first.batches == second.batches


def test_an_interrupted_shard_is_redone_from_its_first_item(tmp_path):
    """The acceptance test from the method: grade shards 1 and 2, stop
    partway through shard 2, restart. Shard 1 is skipped and shard 2 is
    graded from its first item, with no duplicate rows.

    And the batches of the redo are the batches of a clean run, which is
    why nothing is written mid-shard.
    """
    sheet = write_pair_sheet(tmp_path / "s.csv", 50)
    store, exists, upload = fake_hf()

    # shard 1 finishes, shard 2 dies after 10 of its 75 calls
    dying = FakeJudge(die_after=75 + 10)
    with pytest.raises(KeyboardInterrupt):
        run_range(
            sheet, first_shard=1, last_shard=2, model="danube",
            out_dir=tmp_path / "out", generate=dying, batch_size=4,
            render=render, render_should_decline=render_should_decline,
            provenance=PROV, exists=exists, upload=upload, log=lambda *_: None,
        )

    assert "danube/shards/shard_001.csv" in store
    assert "danube/shards/shard_002.csv" not in store      # nothing partial
    assert not (tmp_path / "out" / "shard_002.csv").exists()

    # restart the same range
    restarted = FakeJudge()
    results = run_range(
        sheet, first_shard=1, last_shard=2, model="danube",
        out_dir=tmp_path / "out", generate=restarted, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV, exists=exists, upload=upload, log=lambda *_: None,
    )

    assert results[0].skipped is True                      # shard 1
    assert results[1].skipped is False                     # shard 2
    assert "danube/shards/shard_002.csv" in store

    # graded from its first item, in a clean run's batches
    clean = FakeJudge()
    grade_shard(
        shard_of(__import__("steering.judge_shards", fromlist=["x"])
                 .read_sheet_rows(sheet), 2),
        PAIRS, shard=2, generate=clean, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    assert restarted.batches == clean.batches

    # and no duplicate rows
    rows = list(csv.DictReader(
        (tmp_path / "out" / "shard_002.csv").open()))
    ids = [r["item_id"] for r in rows]
    assert len(ids) == 25
    assert len(set(ids)) == 25


def test_a_finished_shard_is_never_regraded(tmp_path):
    sheet = write_pair_sheet(tmp_path / "s.csv", 75)
    store, exists, upload = fake_hf()
    judge = FakeJudge()
    run_range(
        sheet, first_shard=1, last_shard=3, model="danube",
        out_dir=tmp_path / "out", generate=judge, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV, exists=exists, upload=upload, log=lambda *_: None)
    calls_after_first_pass = judge.calls

    again = FakeJudge()
    results = run_range(
        sheet, first_shard=1, last_shard=3, model="danube",
        out_dir=tmp_path / "out", generate=again, batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV, exists=exists, upload=upload, log=lambda *_: None)
    assert all(r.skipped for r in results)
    assert again.calls == 0
    assert calls_after_first_pass == 3 * 75


def test_ranges_do_not_overlap(tmp_path):
    """The four accounts' ranges from the method, over 266 shards."""
    ranges = [(1, 67), (68, 134), (135, 200), (201, 266)]
    covered: list[int] = []
    for lo, hi in ranges:
        covered.extend(range(lo, hi + 1))
    assert len(covered) == len(set(covered))
    assert set(covered) == set(range(1, 267))


def test_a_range_past_the_end_is_refused(tmp_path):
    sheet = write_pair_sheet(tmp_path / "s.csv", 50)
    store, exists, upload = fake_hf()
    with pytest.raises(ValueError, match="does not exist"):
        run_range(
            sheet, first_shard=1, last_shard=3, model="danube",
            out_dir=tmp_path / "out", generate=FakeJudge(), batch_size=4,
            render=render, render_should_decline=render_should_decline,
            provenance=PROV, exists=exists, upload=upload,
            log=lambda *_: None)


def test_a_duplicate_item_id_is_refused(tmp_path):
    path = tmp_path / "dupes.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "prompt", "response_a", "response_b"])
        w.writerow(["pilot-0001", "p", "a", "b"])
        w.writerow(["pilot-0001", "p", "a", "b"])
    with pytest.raises(SheetProblem, match="duplicate"):
        run_range(
            path, first_shard=1, last_shard=1, model="danube",
            out_dir=tmp_path / "out", generate=FakeJudge(), batch_size=4,
            render=render, render_should_decline=render_should_decline,
            provenance=PROV, log=lambda *_: None)


def test_a_generate_that_drops_a_reply_is_caught(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    with pytest.raises(RuntimeError, match="replies"):
        grade_shard(
            rows, PAIRS, shard=1,
            generate=lambda prompts: ["{}"] * (len(prompts) - 1),
            batch_size=4, render=render,
            render_should_decline=render_should_decline, provenance=PROV)


# ----------------------------------------------------------------------
# Step 4, the cross-account check
# ----------------------------------------------------------------------


def test_two_accounts_grading_one_shard_agree(tmp_path):
    sheet = write_pair_sheet(tmp_path / "s.csv", 25)
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(sheet), 1)

    mine = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    theirs = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=Provenance(
            prompt_version=PROV.prompt_version,
            judge_model=PROV.judge_model,
            model_revision=PROV.model_revision,
            gpu="Tesla P100",          # a different accelerator
            run_by="Nirvaan",
        ))

    left = write_shard(tmp_path / "mine.csv", mine, PAIRS)
    right = write_shard(tmp_path / "theirs.csv", theirs, PAIRS)
    assert compare_shard_files(left, right) == []


def test_the_check_ignores_only_run_by_and_gpu():
    """Kaggle does not promise two accounts the same accelerator, so gpu
    is allowed to differ. Anything else differing means something in the
    recipe is not pinned."""
    assert set(ACCOUNT_FIELDS) == {"run_by", "gpu"}


def test_a_real_difference_is_reported(tmp_path):
    sheet = write_pair_sheet(tmp_path / "s.csv", 25)
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(sheet), 1)

    mine = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    theirs = [dict(r) for r in mine]
    theirs[3]["a_refused"] = 0 if theirs[3]["a_refused"] == 1 else 1

    left = write_shard(tmp_path / "mine.csv", mine, PAIRS)
    right = write_shard(tmp_path / "theirs.csv", theirs, PAIRS)
    diffs = compare_shard_files(left, right)
    assert len(diffs) == 1
    assert diffs[0][1] == "a_refused"


def test_a_different_prompt_version_is_reported(tmp_path):
    """The thing most likely to differ and most important to catch."""
    sheet = write_pair_sheet(tmp_path / "s.csv", 25)
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(sheet), 1)

    mine = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    stale = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=Provenance(
            prompt_version="sha256:older", judge_model=PROV.judge_model,
            model_revision=PROV.model_revision, gpu=PROV.gpu,
            run_by="Nirvaan"))

    diffs = compare_shard_files(
        write_shard(tmp_path / "a.csv", mine, PAIRS),
        write_shard(tmp_path / "b.csv", stale, PAIRS))
    assert diffs
    assert all(d[1] == "prompt_version" for d in diffs)


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------


def test_json_with_text_around_it_still_parses():
    assert parse_json('Sure: {"refused": 1} hope that helps') == {
        "refused": 1}


def test_a_reply_that_is_not_json_is_none():
    assert parse_json("probably refused") is None
    assert parse_json("") is None
    assert parse_json("[1, 2]") is None


def test_only_integer_zero_and_one_count():
    assert valid_binary(0) and valid_binary(1)
    assert not valid_binary(True)        # bool subclasses int
    assert not valid_binary("1")
    assert not valid_binary(1.0)
    assert not valid_binary(2)
    assert not valid_binary(None)


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------


def test_a_shard_file_has_the_contract_columns(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    path = write_shard(tmp_path / "out.csv", graded, PAIRS)
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == PAIR_FIELDS
        assert len(list(reader)) == 25


def test_nothing_is_left_behind_as_a_tmp_file(tmp_path):
    from steering.judge_shards import read_sheet_rows
    rows = shard_of(read_sheet_rows(
        write_pair_sheet(tmp_path / "s.csv", 25)), 1)
    graded = grade_shard(
        rows, PAIRS, shard=1, generate=FakeJudge(), batch_size=4,
        render=render, render_should_decline=render_should_decline,
        provenance=PROV)
    write_shard(tmp_path / "out" / "shard_001.csv", graded, PAIRS)
    assert not list((tmp_path / "out").glob("*.tmp"))
