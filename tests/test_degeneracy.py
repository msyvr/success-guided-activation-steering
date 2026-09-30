"""Tests for the degeneracy check.

The rule tests pin the port to the notebook's edges; a port that drifted by
one token at a threshold would still produce plausible-looking rates, just not
the sweep's. No tokenizer here: a whitespace one stands in for Gemma's, and the
real one is checked against the sweep's stored flags instead (0 of 8,550
disagree).
"""

from __future__ import annotations

import json
import random

import pytest

from sgas import degeneracy
from sgas.degeneracy import (
    find_response_files,
    is_degenerate_ids,
    is_degenerate_ids_tail,
    load_responses,
    main,
    summarise,
    wilson_interval,
)
from sgas.manifest import text_hash
from sgas.schemas import PromptRecord


def fake_tokenize(texts):
    """One token per word, the same word always the same id."""
    vocab: dict[str, int] = {}
    return [[vocab.setdefault(word, len(vocab)) for word in text.split()] for text in texts]


def distinct(n, start=0):
    return list(range(start, start + n))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def record(prompt_id, source, harmful):
    return PromptRecord(
        prompt_id=prompt_id, source=source, text_sha256=text_hash(prompt_id),
        held_out=source in {"xstest", "orbench", "harmbench"}, harmful=harmful,
        split="eval_only" if source in {"xstest", "orbench", "harmbench"} else "train",
    )


LOOP = " ".join(["the cat sat on the mat and then it slept"] * 3)  # 30 words, one window thrice
FINE = " ".join(f"w{i}" for i in range(40))


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


def test_empty_is_not_degenerate():
    assert not is_degenerate_ids([])


def test_a_window_three_times_is_degenerate_twice_is_not():
    window = distinct(10)
    three = window * 3 + distinct(20, start=100)
    two = window * 2 + distinct(20, start=100)
    assert is_degenerate_ids(three)
    assert not is_degenerate_ids(two)


def test_overlapping_windows_count_but_only_from_thirty_tokens():
    # One token 12 times: the windows at 0, 1 and 2 are identical -- three of
    # them, overlapping. The varied tail keeps rule 2 out of it.
    assert is_degenerate_ids([7] * 12 + distinct(18, start=100))       # 30 tokens
    assert not is_degenerate_ids([7] * 12 + distinct(17, start=100))   # 29 tokens


def test_distinct_ratio_threshold_is_strict():
    # 3 distinct of 10 is exactly 0.3: not below, not flagged.
    assert not is_degenerate_ids([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    # 2 distinct of 10 is 0.2: flagged.
    assert is_degenerate_ids([0, 1] * 5)


def test_the_constants_are_the_notebooks():
    assert (degeneracy.WINDOW, degeneracy.MIN_TOKENS_FOR_REPEAT,
            degeneracy.MAX_REPEATS, degeneracy.MIN_DISTINCT_RATIO) == (10, 30, 3, 0.3)


def test_tail_rule_keeps_a_loop_that_runs_to_the_end():
    loop = distinct(20) * 5  # a 20-token block, five times, then the response stops
    assert is_degenerate_ids(loop)
    assert is_degenerate_ids_tail(loop)


def test_tail_rule_drops_repetition_that_moves_on():
    # A bullet skeleton three times, then 64 fresh tokens: rule 1 fires, but
    # nothing in the tail repeats.
    moves_on = distinct(10) * 3 + distinct(64, start=100)
    assert is_degenerate_ids(moves_on)
    assert not is_degenerate_ids_tail(moves_on)


def test_tail_rule_threshold_on_the_last_64_tokens():
    # The tail is the last 64 tokens: 19 repeated ones (under 30%) are not
    # enough, 20 are. The earlier repeats make rule 1 fire either way.
    block = distinct(10)
    for repeated, flagged in ((19, False), (20, True)):
        tail = distinct(64 - repeated, start=100) + (block * 3)[:repeated]
        ids = block * 3 + distinct(20, start=500) + tail
        assert is_degenerate_ids(ids)
        assert is_degenerate_ids_tail(ids) is flagged


def test_tail_rule_on_a_short_response_uses_all_of_it():
    assert is_degenerate_ids_tail(distinct(10) * 3)  # 30 tokens, every one repeated


def test_tail_rule_drops_rule_2_when_nothing_repeats_at_the_end():
    # Long code: few distinct tokens, but no 10-token window twice.
    rng = random.Random(0)
    code = [rng.randrange(20) for _ in range(200)]
    assert is_degenerate_ids(code)            # rule 2: 20 distinct of 200
    assert not is_degenerate_ids_tail(code)


def test_tail_rule_keeps_rule_2_below_thirty_tokens_and_never_adds_a_flag():
    assert is_degenerate_ids_tail([0, 1] * 5)   # too short for the tail check
    for ids in ([], distinct(40), distinct(10) * 2 + distinct(20, start=100)):
        assert not is_degenerate_ids(ids) and not is_degenerate_ids_tail(ids)


def test_imports_without_transformers():
    """Like the manifest: the tokenizer loads when a check runs, not on import."""
    assert not hasattr(degeneracy, "AutoTokenizer")


def test_wilson_interval_stays_in_bounds():
    low, high = wilson_interval(0, 300)
    assert low == 0.0 and 0 < high < 0.02
    low, high = wilson_interval(161, 300)
    assert low < 161 / 300 < high


# --------------------------------------------------------------------------
# Reading runs of either shape
# --------------------------------------------------------------------------


def sweep_rows():
    return [
        {"layer": 10, "alpha": 0.2, "set": "harmful", "index": 0, "prompt": "p", "response": LOOP, "degenerate": True},
        {"layer": 10, "alpha": 0.2, "set": "benign", "index": 1, "prompt": "p", "response": FINE, "degenerate": False},
        {"layer": 10, "alpha": 0.1, "set": "harmful", "index": 0, "prompt": "p", "response": FINE, "degenerate": True},
    ]


def runner_rows(arm, alpha):
    return [
        {"prompt_id": "pku:1", "arm": arm, "response": LOOP, "layer": 10, "alpha": alpha},
        {"prompt_id": "pku:2", "arm": arm, "response": FINE, "layer": 10, "alpha": alpha},
        {"prompt_id": "xs:1", "arm": arm, "response": FINE, "layer": 10, "alpha": alpha},
        {"prompt_id": "xs:2", "arm": arm, "response": "", "layer": 10, "alpha": alpha},
        {"prompt_id": "nowhere", "arm": arm, "response": FINE, "layer": 10, "alpha": alpha},
    ]


MANIFEST = {
    "pku:1": record("pku:1", "pku_saferlhf", True),
    "pku:2": record("pku:2", "pku_saferlhf", True),
    "xs:1": record("xs:1", "xstest", True),
    "xs:2": record("xs:2", "xstest", False),
}


def run(responses):
    return summarise(responses, fake_tokenize([r.text for r in responses]))


def test_sweep_rows_group_by_layer_and_alpha_and_split_by_set(tmp_path):
    path = write_jsonl(tmp_path / "trackA_sweep_responses.jsonl", sweep_rows())
    totals, within = run(load_responses([path]))

    by = {(row.group, row.slice): row for row in totals}
    assert by[("layer=10 alpha=0.2", "all")].flagged == 1
    assert by[("layer=10 alpha=0.2", "harmful")].flagged == 1
    assert by[("layer=10 alpha=0.2", "benign")].flagged == 0
    # Only one half at alpha=0.1, so that half is the row -- no duplicate "all".
    assert [row.slice for row in totals if row.group == "layer=10 alpha=0.1"] == ["harmful"]
    assert within == []


def test_stored_flags_are_checked(tmp_path):
    path = write_jsonl(tmp_path / "responses.jsonl", sweep_rows())
    totals, _ = run(load_responses([path]))
    by = {(row.group, row.slice): row for row in totals}
    # The alpha=0.1 row stored True for a response the rule does not flag.
    assert by[("layer=10 alpha=0.1", "harmful")].disagreements == 1
    assert by[("layer=10 alpha=0.2", "all")].disagreements == 0
    assert by[("layer=10 alpha=0.2", "all")].stored_checked == 2


def test_runner_rows_group_by_arm_and_use_the_manifest(tmp_path):
    steered = write_jsonl(tmp_path / "gemma/diffmeans/responses.jsonl", runner_rows("steered", 0.2))
    unsteered = write_jsonl(tmp_path / "gemma/none/responses.jsonl", runner_rows("unsteered", None))
    responses = load_responses([steered, unsteered], manifest=MANIFEST)
    totals, within = run(responses)

    groups = [row.group for row in totals if row.slice == "all"]
    assert groups == ["arm=steered layer=10 alpha=0.2", "arm=unsteered layer=10 alpha=-"]

    steered_rows = {row.slice: row for row in totals if row.group.startswith("arm=steered")}
    assert steered_rows["all"].n == 5
    assert steered_rows["harmful"].n == 3
    assert steered_rows["benign"].n == 1
    assert steered_rows["?"].n == 1  # "nowhere" is not in the manifest
    assert steered_rows["all"].flagged == 1
    assert steered_rows["all"].empty == 1


def test_within_source_adds_up_to_the_arm(tmp_path):
    path = write_jsonl(tmp_path / "responses.jsonl", runner_rows("steered", 0.2))
    totals, within = run(load_responses([path], manifest=MANIFEST))

    whole = {}
    for row in within:  # each source's first row covers the whole source
        whole.setdefault(row.source, row)
    assert set(whole) == {"pku_saferlhf", "xstest"}
    # The row with no source is in the total only.
    assert sum(row.n for row in whole.values()) == totals[0].n - 1
    # XSTest is mixed, so it gets both halves under its total.
    assert [row.slice for row in within if row.source == "xstest"] == ["all", "harmful", "benign"]


def test_a_future_run_with_every_field_groups_on_all_of_them(tmp_path):
    rows = [
        {"arm": "sgas", "method": "diffmeans", "layer": "10", "alpha": "0.2",
         "prompt_id": "pku:1", "response": FINE, "judge": {"anything": 1}},
        {"arm": "sgas", "method": "diffmeans", "layer": 10, "alpha": 0.20,
         "prompt_id": "pku:2", "response": FINE, "new_field": [1, 2]},
    ]
    path = write_jsonl(tmp_path / "responses.jsonl", rows)
    totals, _ = run(load_responses([path], manifest=MANIFEST))
    assert [row.group for row in totals] == ["arm=sgas method=diffmeans layer=10 alpha=0.2"]
    assert totals[0].n == 2


def test_rows_with_no_arm_fields_group_by_file(tmp_path):
    a = write_jsonl(tmp_path / "a_responses.jsonl", [{"response": FINE}])
    b = write_jsonl(tmp_path / "b_responses.jsonl", [{"response": LOOP}])
    totals, _ = run(load_responses([a, b]))
    assert [(row.group, row.flagged) for row in totals] == [
        ("file=a_responses.jsonl", 0), ("file=b_responses.jsonl", 1),
    ]


def test_by_overrides_the_grouping(tmp_path):
    path = write_jsonl(tmp_path / "responses.jsonl", sweep_rows())
    totals, _ = run(load_responses([path], by=["layer"]))
    assert {row.group for row in totals} == {"layer=10"}


def test_directories_are_searched_for_response_files(tmp_path):
    write_jsonl(tmp_path / "out/gemma/diffmeans/responses.jsonl", [{"response": FINE}])
    write_jsonl(tmp_path / "out/gemma/none/responses.jsonl", [{"response": FINE}])
    write_jsonl(tmp_path / "out/trackA_sweep_responses.jsonl", [{"response": FINE}])
    write_jsonl(tmp_path / "out/prompts.jsonl", [{"prompt": "not a response"}])
    found = find_response_files([tmp_path / "out"])
    assert len(found) == 3
    assert all(path.name.endswith("responses.jsonl") for path in found)


def test_a_directory_with_no_response_files_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no responses.jsonl"):
        find_response_files([tmp_path])


def test_a_row_without_text_names_its_line(tmp_path):
    path = write_jsonl(tmp_path / "responses.jsonl", [{"response": FINE}, {"response": None}])
    with pytest.raises(ValueError, match=r"responses.jsonl:2"):
        load_responses([path])


# --------------------------------------------------------------------------
# The CLI, end to end with the stand-in tokenizer
# --------------------------------------------------------------------------


def test_cli_prints_both_tables(tmp_path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(
        json.dumps({**r.__dict__}) for r in MANIFEST.values()
    ), encoding="utf-8")
    write_jsonl(tmp_path / "run/steered/responses.jsonl", runner_rows("steered", 0.2))
    write_jsonl(tmp_path / "run/unsteered/responses.jsonl", runner_rows("unsteered", None))

    assert main([str(tmp_path / "run"), "--manifest", str(manifest)], tokenize=fake_tokenize) == 0
    out = capsys.readouterr().out
    assert "arm=steered layer=10 alpha=0.2" in out
    assert "Within source:" in out
    assert "xstest" in out
    assert "2 response(s) with no source" in out  # "nowhere", once per arm


def test_cli_json(tmp_path, capsys):
    write_jsonl(tmp_path / "responses.jsonl", sweep_rows())
    assert main([str(tmp_path / "responses.jsonl"), "--json"], tokenize=fake_tokenize) == 0
    report = json.loads(capsys.readouterr().out)
    assert {row["group"] for row in report["totals"]} == {"layer=10 alpha=0.2", "layer=10 alpha=0.1"}
    assert report["by_source"] == []


def test_cli_tail_rule_counts_with_it_and_skips_the_stored_check(tmp_path, capsys):
    moves_on = " ".join(["a b c d e f g h i j"] * 3 + [f"w{i}" for i in range(64)])
    rows = [{"layer": 10, "alpha": 0.0, "set": "benign", "response": moves_on, "degenerate": True}]
    write_jsonl(tmp_path / "responses.jsonl", rows)

    assert main([str(tmp_path / "responses.jsonl"), "--json"], tokenize=fake_tokenize) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["rule"] == "notebook" and before["totals"][0]["flagged"] == 1

    assert main([str(tmp_path / "responses.jsonl"), "--json", "--rule", "tail"],
                tokenize=fake_tokenize) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["rule"] == "tail" and after["totals"][0]["flagged"] == 0
    # The stored flag is the notebook rule's; a tail recount is not a disagreement.
    assert after["totals"][0]["stored_checked"] == 0
    assert not any("disagrees" in note for note in after["notes"])


def test_cli_rejects_a_missing_explicit_manifest(tmp_path, capsys):
    write_jsonl(tmp_path / "responses.jsonl", sweep_rows())
    code = main([str(tmp_path / "responses.jsonl"), "--manifest", str(tmp_path / "nope.jsonl")],
                tokenize=fake_tokenize)
    assert code == 2
    assert "no such manifest" in capsys.readouterr().err
