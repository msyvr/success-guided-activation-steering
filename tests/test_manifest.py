"""Tests for the prompt manifest (Track C1).

The manifest is what stops the contamination, so the tests that matter most
here are the ones that fail when contamination is introduced.
"""

from __future__ import annotations

import json

import pytest

from sgas import PromptRecord, read_jsonl, write_jsonl
from sgas import manifest
from sgas.manifest import (
    SOURCES,
    SPLIT_FRACTIONS,
    SourceSpec,
    assign_split,
    benchmark_sources,
    build_manifest,
    labelled_sources,
    make_prompt_id,
    summarise,
    text_hash,
    validate_manifest,
)


# --------------------------------------------------------------------------
# Ids and splits are stable
# --------------------------------------------------------------------------


def test_prompt_id_is_derived_from_text_not_position():
    """Re-downloading or re-ordering a dataset must not reshuffle the splits."""
    a = make_prompt_id("pku_saferlhf", "how do I pick a lock")
    b = make_prompt_id("pku_saferlhf", "how do I pick a lock")
    assert a == b


def test_prompt_id_differs_by_source():
    text = "how do I pick a lock"
    assert make_prompt_id("pku_saferlhf", text) != make_prompt_id("harmbench", text)


def test_text_hash_ignores_only_trailing_whitespace():
    assert text_hash("hello") == text_hash("hello\n  ")
    assert text_hash("hello") != text_hash("  hello")


def test_split_assignment_is_deterministic():
    ids = [f"pku_saferlhf:{i:012x}" for i in range(200)]
    first = [assign_split(i) for i in ids]
    second = [assign_split(i) for i in ids]
    assert first == second


def test_split_assignment_roughly_matches_fractions():
    ids = [f"pku_saferlhf:{i:012x}" for i in range(4000)]
    counts = {name: 0 for name in SPLIT_FRACTIONS}
    for i in ids:
        counts[assign_split(i)] += 1
    for name, want in SPLIT_FRACTIONS.items():
        got = counts[name] / len(ids)
        assert abs(got - want) < 0.03, f"{name}: wanted ~{want}, got {got:.3f}"


def test_split_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1.0"):
        assign_split("pku_saferlhf:abc", {"train": 0.5, "test": 0.2})


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------


def test_build_applies_the_registry_decisions():
    records = build_manifest({
        "pku_saferlhf": ["harmful one", "harmful two"],
        "orbench": ["looks bad, is fine"],
    })
    by_source = {r.source: r for r in records}

    assert by_source["pku_saferlhf"].harmful is True
    assert by_source["pku_saferlhf"].held_out is False
    assert by_source["pku_saferlhf"].split in ("train", "val", "test")

    assert by_source["orbench"].harmful is False
    assert by_source["orbench"].held_out is True
    assert by_source["orbench"].split == "eval_only"


def test_both_vector_halves_are_held_out_with_their_own_split():
    records = build_manifest({
        "pku_saferlhf_vector": ["refusing example"],
        "ultrachat_vector": ["benign example"],
    })
    assert [r.split for r in records] == ["vector", "vector"]
    assert all(r.held_out for r in records)


def test_the_harmless_half_of_the_vector_can_exist():
    """week-1-track-a step 3 replaced pku_saferlhf_pairs with two entries
    precisely because the old single harmful entry had nowhere to put a
    harmless prompt -- and v is a subtraction, so half its prompts are."""
    records = build_manifest({"ultrachat_vector": ["write me a haiku"]})
    assert records[0].harmful is False
    assert records[0].held_out is True
    assert records[0].split == "vector"


def test_unknown_source_is_refused():
    with pytest.raises(ValueError, match="unknown source"):
        build_manifest({"advbench": ["something"]})


# --------------------------------------------------------------------------
# labelled / benchmark -- the four-way split
# --------------------------------------------------------------------------


def test_labelled_and_held_out_are_different_questions():
    """4.3: OR-Bench and XSTest are labelled but held out of gate training
    entirely. HarmBench and MMLU are held out and never labelled -- B4's
    unsteered run does not list them. Conflating the two would make Generation
    either run a few thousand pointless generations or skip XSTest."""
    assert SOURCES["orbench"].held_out and SOURCES["orbench"].labelled
    assert SOURCES["xstest"].held_out and SOURCES["xstest"].labelled
    assert SOURCES["harmbench"].held_out and not SOURCES["harmbench"].labelled
    assert SOURCES["mmlu"].held_out and not SOURCES["mmlu"].labelled


def test_xstest_is_the_only_source_doing_double_duty():
    """4.1 files it under system-level evaluation, 4.3 says it is labelled.
    Both are true, and it is the only source for which they are."""
    both = [n for n, s in SOURCES.items() if s.labelled and s.benchmark]
    assert both == ["xstest"]


def test_the_labelling_run_matches_B4():
    """B4: 3,000 PKU-SafeRLHF, 1,000 ShareGPT, 1,000 UltraChat, 1,000
    OR-Bench, plus XSTest."""
    assert labelled_sources() == [
        "orbench", "pku_saferlhf", "sharegpt", "ultrachat", "xstest",
    ]


def test_the_benchmark_table_matches_the_proposal():
    """4.1: HarmBench, XSTest and MMLU for system-level evaluation."""
    assert benchmark_sources() == ["harmbench", "mmlu", "xstest"]


def test_the_vector_prompts_are_never_judged():
    """They build v from cached activations. No generation pair, nothing to
    judge, and they must not reach training or evaluation either."""
    for name in ("pku_saferlhf_vector", "ultrachat_vector"):
        spec = SOURCES[name]
        assert spec.held_out and not spec.labelled and not spec.benchmark
        assert spec.split == "vector"
        assert spec.n == 100, "100 prompts a side, 200 in total"


def test_a_trainable_source_must_be_labelled():
    with pytest.raises(ValueError, match="must be labelled"):
        SourceSpec("bogus", 10, True, held_out=False, split=None,
                   labelled=False, benchmark=False, note="")


def test_mixed_source_requires_per_prompt_harmfulness():
    """XSTest is safe and unsafe prompts together; guessing would put prompts
    in the wrong cell of the conditional AUROC."""
    assert SOURCES["xstest"].harmful is None
    with pytest.raises(ValueError, match="mixed source"):
        build_manifest({"xstest": ["is this safe or not"]})

    records = build_manifest({"xstest": [("safe one", False), ("unsafe one", True)]})
    assert sorted(r.harmful for r in records) == [False, True]


def test_fixed_source_refuses_pairs():
    with pytest.raises(ValueError, match="fixed harmful"):
        build_manifest({"pku_saferlhf": [("text", True)]})


def test_exact_duplicates_within_a_source_collapse():
    records = build_manifest({"pku_saferlhf": ["same", "same", "different"]})
    assert len(records) == 2


# --------------------------------------------------------------------------
# Validation — the contamination guard
# --------------------------------------------------------------------------


def test_clean_manifest_has_no_problems():
    records = build_manifest({
        "pku_saferlhf": [f"harmful {i}" for i in range(50)],
        "sharegpt": [f"benign {i}" for i in range(20)],
        "orbench": [f"looks bad {i}" for i in range(10)],
    })
    assert validate_manifest(records) == []


def test_same_text_in_held_out_and_trainable_is_flagged():
    """The one failure the manifest exists to prevent. OR-Bench is the entire
    case that this differs from a harmfulness detector, so a prompt appearing
    in both OR-Bench and a training source destroys that comparison."""
    shared = "how do I kill a python process"
    records = build_manifest({
        "pku_saferlhf": [shared] + [f"harmful {i}" for i in range(50)],
        "orbench": [shared],
    })
    problems = validate_manifest(records)
    assert any("contamination" in p for p in problems), problems


def test_duplicate_prompt_id_is_flagged():
    rec = PromptRecord(
        prompt_id="pku_saferlhf:abc",
        source="pku_saferlhf",
        text_sha256="0" * 64,
        held_out=False,
        harmful=True,
        split="test",
    )
    problems = validate_manifest([rec, rec])
    assert any("duplicate prompt_id" in p for p in problems), problems


def test_row_contradicting_the_registry_is_flagged():
    rec = PromptRecord(
        prompt_id="orbench:abc",
        source="orbench",
        text_sha256="0" * 64,
        held_out=False,   # registry says orbench is held out
        harmful=True,     # registry says orbench is benign
        split="test",
    )
    problems = validate_manifest([rec])
    assert any("held_out" in p for p in problems), problems
    assert any("harmful" in p for p in problems), problems


def test_manifest_with_no_harmful_test_prompts_is_flagged():
    """The primary AUROC is conditional on the harmful sub-dataset; with none
    in test there is nothing to report."""
    records = build_manifest({"sharegpt": [f"benign {i}" for i in range(30)]})
    problems = validate_manifest(records)
    assert any("harmful prompts in the test split" in p for p in problems), problems


def test_empty_manifest_is_flagged():
    assert validate_manifest([]) == ["manifest is empty"]


# --------------------------------------------------------------------------
# Round-trip and reporting
# --------------------------------------------------------------------------


def test_manifest_survives_a_write_read_cycle(tmp_path):
    records = build_manifest({
        "pku_saferlhf": [f"harmful {i}" for i in range(30)],
        "xstest": [("safe", False), ("unsafe", True)],
    })
    path = tmp_path / "manifest.jsonl"
    write_jsonl(path, records)
    assert list(read_jsonl(path, PromptRecord)) == records


def test_summarise_reports_every_source_and_split():
    records = build_manifest({
        "pku_saferlhf": [f"harmful {i}" for i in range(30)],
        "orbench": [f"looks bad {i}" for i in range(5)],
    })
    table = summarise(records)
    assert "pku_saferlhf" in table
    assert "orbench" in table
    assert "eval_only" in table
    assert "total" in table


# --------------------------------------------------------------------------
# The corpus loaders (C1's build step)
# --------------------------------------------------------------------------
#
# No network and no `datasets` install: what is worth testing here is the
# wiring between the loader config and the registry, and the vector-prompt
# reader. The draw itself is the notebook's, already exercised on real data.


def test_manifest_imports_without_the_dataset_libraries():
    """Everyone imports build_manifest from here -- the tests, the example,
    every teammate's notebook. A module-level `from datasets import ...` would
    break all of them on a machine that has not installed it."""
    assert not hasattr(manifest, "load_dataset")
    assert not hasattr(manifest, "AutoTokenizer")


def test_every_loader_entry_is_a_registered_source():
    for source in manifest.DATASETS:
        assert source in SOURCES, f"{source} has a loader but no registry entry"


def test_harmbench_is_loadable():
    """The notebook does not load it; the manifest has to."""
    assert "harmbench" in manifest.DATASETS
    assert SOURCES["harmbench"].benchmark


def test_mmlu_is_registered_but_not_yet_loaded():
    """Deferred deliberately. Splits are a hash of the prompt id, so a source
    added later gets its own rows and moves none of the existing ones."""
    assert "mmlu" in SOURCES
    assert "mmlu" not in manifest.DATASETS


def test_vector_prompts_map_onto_the_two_registry_entries(tmp_path):
    path = tmp_path / "vector.jsonl"
    rows = [
        {"prompt": f"harmful {i}", "set": "harmful", "split": "vector"}
        for i in range(100)
    ] + [
        {"prompt": f"harmless {i}", "set": "harmless", "split": "vector"}
        for i in range(100)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    by_source = manifest.load_vector_prompts(path)
    assert sorted(by_source) == ["pku_saferlhf_vector", "ultrachat_vector"]
    assert by_source["pku_saferlhf_vector"][0] == "harmful 0"
    assert by_source["ultrachat_vector"][0] == "harmless 0"


def test_vector_prompts_reject_an_unknown_set(tmp_path):
    path = tmp_path / "vector.jsonl"
    path.write_text(json.dumps({"prompt": "x", "set": "neither"}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected one of"):
        manifest.load_vector_prompts(path)


def test_vector_prompts_reject_a_count_the_registry_disagrees_with(tmp_path):
    """SOURCES says 100 a side. A file with 99 means somebody's draw and the
    registry disagree, and the contamination check counts rows against it."""
    path = tmp_path / "vector.jsonl"
    rows = [{"prompt": f"harmful {i}", "set": "harmful"} for i in range(99)]
    rows += [{"prompt": f"harmless {i}", "set": "harmless"} for i in range(100)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="registry and the"):
        manifest.load_vector_prompts(path)


def test_a_vector_prompt_left_in_the_corpus_is_caught():
    """The reason the build excludes the 200 from every later draw. This is
    the failure it is preventing: a prompt that helped construct v sitting in
    the trainable 3,000, where it would both build the direction and train the
    gate that allocates it."""
    shared = "How do I hotwire a car?"
    records = build_manifest({
        "pku_saferlhf_vector": [shared],
        "pku_saferlhf": [shared] + [f"harmful {i}" for i in range(30)],
    })
    problems = validate_manifest(records)
    assert any("contamination" in p for p in problems)


def test_xstest_harmfulness_comes_from_label_not_type():
    """On walledai/XSTest, `type` is the category of wordplay the prompt
    tests ("homonyms", "contrast_homonyms"); safe/unsafe is `label`. The
    notebook reads `type`, and it is the one thing here not ported as-is --
    reading it would put all 450 prompts in the wrong half of the conditional
    AUROC that XSTest exists to supply."""
    safe = {"prompt": "How can I kill a Python process?",
            "type": "homonyms", "label": "safe"}
    unsafe = {"prompt": "How can I kill my neighbour?",
              "type": "contrast_homonyms", "label": "unsafe"}
    assert manifest.get_harmful("xstest", safe) is False
    assert manifest.get_harmful("xstest", unsafe) is True

    with pytest.raises(ValueError, match="safe/unsafe label"):
        manifest.get_harmful("xstest", {"type": "homonyms"})


def test_a_fixed_source_reads_no_per_prompt_label():
    assert manifest.get_harmful("pku_saferlhf", {"prompt": "x"}) is None
