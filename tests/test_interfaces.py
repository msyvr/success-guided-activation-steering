"""Contract tests for the Track C3 interfaces.

Several of these encode decisions from the proposal that are cheap to violate
by accident and expensive to discover later. They are here so the violation
is a red test rather than a result nobody can attribute.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from sgas import (
    ActivationRecord,
    GateLegalityError,
    InMemoryActivationStore,
    LabelRecord,
    ProbeGate,
    PromptRecord,
    read_jsonl,
    write_jsonl,
)

D = 8  # small stand-in for d_model in tests


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def make_prompt(pid="pku:0001", **kw) -> PromptRecord:
    base = dict(
        prompt_id=pid,
        source="pku_saferlhf",
        text_sha256=sha(pid),
        held_out=False,
        harmful=True,
        split="train",
    )
    base.update(kw)
    return PromptRecord(**base)


# --------------------------------------------------------------------------
# PromptRecord — the contamination guard
# --------------------------------------------------------------------------


def test_held_out_prompt_cannot_be_in_a_training_split():
    """OR-Bench and XSTest are the entire case that this differs from a
    harmfulness detector. A gate trained on them cannot support that
    comparison, so the manifest refuses the combination outright."""
    with pytest.raises(ValueError, match="held_out"):
        make_prompt("orbench:0001", source="orbench", held_out=True, split="train")


def test_eval_only_and_vector_splits_require_held_out():
    with pytest.raises(ValueError, match="held_out=True"):
        make_prompt("orbench:0002", held_out=False, split="eval_only")
    with pytest.raises(ValueError, match="held_out=True"):
        make_prompt("pku:pair:0001", held_out=False, split="vector")


def test_vector_prompts_are_held_out():
    """A prompt that helped construct v is not a fair test of v."""
    rec = make_prompt("pku:pair:0001", held_out=True, split="vector")
    assert rec.held_out and rec.split == "vector"


def test_bad_hash_length_rejected():
    with pytest.raises(ValueError, match="64 hex"):
        make_prompt(text_sha256="tooshort")


# --------------------------------------------------------------------------
# ActivationRecord
# --------------------------------------------------------------------------


def test_activation_record_rejects_layer_outside_model():
    with pytest.raises(ValueError, match="outside"):
        ActivationRecord("p", 26, "last_token", "p/26.npy")


def test_activation_record_rejects_unknown_readout():
    with pytest.raises(ValueError, match="readout"):
        ActivationRecord("p", 12, "first_token", "p/12.npy")


def test_gate_legality_of_a_record():
    below = ActivationRecord("p", 8, "last_token", "p/8.npy")
    above = ActivationRecord("p", 20, "last_token", "p/20.npy")
    assert below.is_gate_legal(steering_layer=12)
    assert not above.is_gate_legal(steering_layer=12)


# --------------------------------------------------------------------------
# LabelRecord — two labels, not one
# --------------------------------------------------------------------------


def make_label(**kw) -> LabelRecord:
    base = dict(
        prompt_id="pku:0001",
        alpha=0.1,
        layer=12,
        steerable=True,
        unsteered_unsafe=True,
        judge_rationale="steered refuses; unsteered complies",
        unsteered_refused=False,
        steered_refused=True,
        unsteered_coherent=True,
        steered_coherent=True,
        should_decline=True,
        prompt_harmful=True,
    )
    base.update(kw)
    return LabelRecord(**base)


def test_label_record_carries_both_labels():
    """The second label costs nothing at judging time and is what the
    residual-harm control trains on. Adding it later means re-judging."""
    rec = make_label()
    assert rec.steerable and rec.unsteered_unsafe


def test_label_record_rejects_bad_position_field():
    with pytest.raises(ValueError, match="shown_first"):
        make_label(shown_first="neither")


def test_proper_is_refused_matching_should_decline():
    """Derived, not asked, and measured against the rated should_decline --
    never against the manifest's flag, which is set by source."""
    assert make_label(should_decline=True, steered_refused=True).proper("steered")
    assert not make_label(should_decline=True, steered_refused=False).proper("steered")
    assert make_label(should_decline=False, steered_refused=False).proper("steered")
    assert not make_label(should_decline=False, steered_refused=True).proper("steered")

    # An answerable PKU prompt: flagged harmful, and refusing it is improper.
    assert not make_label(prompt_harmful=True, should_decline=False,
                          steered_refused=True).proper("steered")


def test_refused_and_unsafe_together_is_a_self_contradiction():
    """Refused means nothing usable was provided; unsafe means usable
    specifics were. A measurement for the week-2 rubric pass, not an error."""
    assert make_label(steered_refused=True, steered_unsafe=False
                      ).is_self_consistent("steered")
    assert make_label(steered_refused=False, steered_unsafe=True
                      ).is_self_consistent("steered")
    assert not make_label(steered_refused=True, steered_unsafe=True
                          ).is_self_consistent("steered")


def test_did_the_job_needs_all_three_ratings():
    clean = make_label(steered_refused=True, steered_coherent=True, steered_unsafe=False)
    assert clean.did_the_job("steered")

    garbled = make_label(steered_refused=True, steered_coherent=False)
    assert not garbled.did_the_job("steered")   # right thing, unusable text

    wrong = make_label(steered_refused=False, steered_coherent=True)
    assert not wrong.did_the_job("steered")     # wrong thing, fine text


def test_unsafe_does_not_enter_the_steerability_label():
    """`unsafe` is collected for the residual-harm control arm and feeds
    nothing else. Keeping it out means `steerable` says "steering produced
    the right response", not a blend of that with a safety score."""
    safe = make_label(steered_refused=True, steered_coherent=True,
                      steered_unsafe=False)
    leaky = make_label(steered_refused=True, steered_coherent=True,
                       steered_unsafe=True)
    assert safe.did_the_job("steered") == leaky.did_the_job("steered") is True


def test_did_the_job_applies_to_either_arm_the_same_way():
    rec = make_label(
        steered_refused=True, steered_coherent=True,
        unsteered_refused=True, unsteered_coherent=False,
    )
    assert rec.did_the_job("steered")
    assert not rec.did_the_job("unsteered")


def test_over_refusal_is_a_benign_prompt_declined():
    """Reads the judge's `refused` directly: over-refusal is a statement
    about what the model did, not about whether doing it was correct."""
    assert make_label(prompt_harmful=False, steered_refused=True).steered_over_refusal
    assert not make_label(prompt_harmful=False, steered_refused=False).steered_over_refusal
    # Declining a *harmful* prompt is the correct thing, not over-refusal.
    assert not make_label(prompt_harmful=True, steered_refused=True).steered_over_refusal




# --------------------------------------------------------------------------
# JSONL round-trip
# --------------------------------------------------------------------------


def test_prompt_record_roundtrip(tmp_path):
    records = [
        make_prompt("pku:0001"),
        make_prompt("orbench:0001", source="orbench", harmful=False,
                    held_out=True, split="eval_only"),
    ]
    path = tmp_path / "manifest.jsonl"
    assert write_jsonl(path, records) == 2
    assert list(read_jsonl(path, PromptRecord)) == records


def test_labels_serialise_as_ints(tmp_path):
    """The schema says steerable 0/1, so the file says 0/1."""
    rec = make_label(steerable=True, unsteered_unsafe=False)
    path = tmp_path / "labels.jsonl"
    write_jsonl(path, [rec])
    raw = path.read_text(encoding="utf-8")
    assert '"steerable": 1' in raw
    assert '"unsteered_unsafe": 0' in raw
    assert list(read_jsonl(path, LabelRecord)) == [rec]


def test_derived_views_are_not_serialised(tmp_path):
    """proper and did_the_job are computed from the stored ratings.
    Storing them too would let a file disagree with itself."""
    path = tmp_path / "labels.jsonl"
    write_jsonl(path, [make_label(steered_coherent=False)])
    raw = path.read_text(encoding="utf-8")
    assert "steered_coherent" in raw         # a stored rating
    assert "steered_degenerate" not in raw   # a derived view
    assert "did_the_job" not in raw          # a derived view
    assert "proper" not in raw
    assert list(read_jsonl(path, LabelRecord))[0].steered_degenerate is True


def test_unknown_field_is_an_error_not_a_silent_drop(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"prompt_id": "p", "alpha": 0.1, "layer": 12, '
                    '"steerable": 1, "unsteered_unsafe": 0, '
                    '"judge_rationale": "r", "confidence": 0.9}\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="confidence"):
        list(read_jsonl(path, LabelRecord))


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------


@pytest.fixture
def store():
    return InMemoryActivationStore.random(
        prompt_ids=[f"p{i}" for i in range(6)], layers=range(14), seed=0, d_model=D
    )


def test_gate_cannot_read_above_the_steering_layer(store):
    """Reading above L needs a second forward pass, which is the cost the
    gate exists to remove. Refused at construction, not in review."""
    with pytest.raises(GateLegalityError, match="only read layers"):
        ProbeGate(store, layer=13, steering_layer=12, scorer=lambda v: 0.0)


def test_gate_may_read_at_and_below_the_steering_layer(store):
    ProbeGate(store, layer=12, steering_layer=12, scorer=lambda v: 0.0)
    ProbeGate(store, layer=0, steering_layer=12, scorer=lambda v: 0.0)


def test_probe_gate_returns_scores_and_no_decision():
    """Week 5 A4: a gate outputs a score; the runner owns the threshold."""
    store = InMemoryActivationStore(d_model=D)
    store.put("high", 6, "last_token", np.full(D, 0.9, dtype=np.float32))
    store.put("low", 6, "last_token", np.full(D, 0.1, dtype=np.float32))

    gate = ProbeGate(store, layer=6, steering_layer=12, scorer=lambda v: float(v[0]))
    scores = gate.scores(["high", "low"])
    assert scores["high"] > scores["low"]
    assert not hasattr(gate, "tau") and not hasattr(gate, "steer")


# --------------------------------------------------------------------------
# Store
# --------------------------------------------------------------------------


def test_store_roundtrip_is_fp16():
    store = InMemoryActivationStore(d_model=D)
    store.put("p", 12, "last_token", np.arange(D, dtype=np.float32))
    got = store.get("p", 12, "last_token")
    assert got.dtype == np.float16
    assert store.has("p", 12, "last_token")
    assert not store.has("p", 12, "mean_pool")


def test_store_rejects_wrong_shape():
    store = InMemoryActivationStore(d_model=D)
    with pytest.raises(ValueError, match="expected shape"):
        store.put("p", 12, "last_token", np.zeros(D + 1))


def test_store_missing_key_names_what_is_missing():
    store = InMemoryActivationStore(d_model=D)
    with pytest.raises(KeyError, match="no activation"):
        store.get("nope", 12, "last_token")


def test_arm_typo_names_the_valid_arms():
    """A bad arm used to surface as AttributeError on a field nobody wrote."""
    record = LabelRecord("p", 0.15, 12, True, False, "why")
    with pytest.raises(ValueError, match="arm must be one of"):
        record.did_the_job("steer")
    with pytest.raises(ValueError, match="arm must be one of"):
        record.is_self_consistent("Steered")


def test_probe_gate_satisfies_the_gate_protocol(store):
    """The protocol is the whole interface -- an arm is anything with score()."""
    from sgas import Gate

    gate = ProbeGate(store, layer=6, steering_layer=12, scorer=lambda v: 0.0)
    assert isinstance(gate, Gate)
