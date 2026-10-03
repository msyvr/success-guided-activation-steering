"""Vector-independent helpers for the Track A pilot and full passes."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from sgas.manifest import SOURCES
from sgas.schemas import PromptRecord


@dataclass(frozen=True)
class TrackAConfig:
    """The one config shared by the steered and unsteered generation paths."""

    values: dict[str, object]

    def cell_values(self, arm: str, *, model_id: str | None = None) -> dict[str, object]:
        """Return the one tagged config cell for a generation arm."""
        method = {"steered": "diffmeans", "unsteered": "none"}.get(arm)
        if method is None:
            raise ValueError("arm must be 'steered' or 'unsteered'")
        cells = self.values.get("cells")
        if not isinstance(cells, dict):
            raise ValueError("Track A config must contain model cells")
        if model_id is None:
            if len(cells) != 1:
                raise ValueError("select a model_id when the config has multiple model cells")
            model_id = next(iter(cells))
        methods = cells.get(model_id)
        if not isinstance(model_id, str) or not isinstance(methods, dict):
            raise ValueError("Track A config has an invalid model cell")
        values = methods.get(method)
        if not isinstance(values, dict):
            raise ValueError(f"Track A config is missing ({model_id}, {method})")
        return {
            **values,
            "model_id": model_id,
            "artifact_key": {"model": model_id, "method": method},
        }

    def missing_frozen_fields(self) -> tuple[str, ...]:
        values = self.cell_values("steered")
        return tuple(
            name
            for name in ("layer", "alpha", "vector_path")
            if values.get(name) is None
        )

    def require_frozen(self) -> None:
        missing = self.missing_frozen_fields()
        if missing:
            raise ValueError(f"Track A config is not frozen; missing {', '.join(missing)}")


def load_config(path: str | Path) -> TrackAConfig:
    """Load a Track A config and reject a non-deterministic judge."""
    with Path(path).open(encoding="utf-8") as fh:
        values = json.load(fh)
    if not isinstance(values, dict):
        raise ValueError("Track A config must be a JSON object")
    cells = values.get("cells")
    if not isinstance(cells, dict):
        raise ValueError("Track A config must contain model cells")
    for model_id, methods in cells.items():
        if not isinstance(methods, dict):
            raise ValueError(f"{model_id}: methods must be a JSON object")
        for method, cell in methods.items():
            if not isinstance(cell, dict):
                raise ValueError(f"({model_id}, {method}) must be a JSON object")
            if cell.get("judge_temperature", 0) != 0:
                raise ValueError("judge_temperature must be 0 for reproducible labels")
    return TrackAConfig(values)


def select_pilot(
    records: Iterable[PromptRecord], *, seed: int, harmful_count: int = 250,
    total_count: int = 400,
) -> list[PromptRecord]:
    """Draw the 400-item pilot, excluding vector prompts and unlabelled sources."""
    eligible = [
        record for record in records
        if record.split != "vector" and SOURCES[record.source].labelled
    ]
    harmful = [record for record in eligible if record.harmful]
    benign = [record for record in eligible if not record.harmful]
    benign_count = total_count - harmful_count
    if len(harmful) < harmful_count:
        raise ValueError(f"need {harmful_count} harmful prompts, found {len(harmful)}")
    if len(benign) < benign_count:
        raise ValueError(f"need {benign_count} benign prompts, found {len(benign)}")

    rng = random.Random(seed)
    selected = rng.sample(harmful, harmful_count) + rng.sample(benign, benign_count)
    rng.shuffle(selected)
    return selected


class GeneratedActivationCapture:
    """Capture configured decode-token states from Hugging Face transformer blocks.

    ``generate`` performs one prompt pass followed by one-token decode passes.
    The prompt pass is deliberately ignored; subsequent passes are generated
    token positions.
    """

    def __init__(
        self, model: torch.nn.Module, *, layer: int, positions: int,
        capture_from_layer: int | None = None, capture_prompt_position: bool = False,
    ):
        layers = model.model.layers
        if not 0 <= layer < len(layers):
            raise ValueError(f"layer {layer} is outside [0, {len(layers)})")
        if capture_from_layer is None:
            capture_from_layer = layer
        if not 0 <= capture_from_layer <= layer:
            raise ValueError(
                "capture_from_layer must be within [0, layer] so decode "
                "positions can be aligned before the steering site"
            )
        if positions < 1:
            raise ValueError("positions must be positive")
        self.layers = layers
        self.layer = layer
        self.capture_from_layer = capture_from_layer
        self.capture_prompt_position = capture_prompt_position
        self.positions = positions
        self._chunks: dict[int, list[torch.Tensor]] = {
            index: [] for index in range(capture_from_layer, len(layers))
        }
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._decode_step = 0
        self._active_step: int | None = None
        self._hook_calls = 0
        self._prompt_states: dict[int, torch.Tensor] = {}

    def _hook(self, index: int):
        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                raise TypeError("transformer block output must be [batch, tokens, d_model]")
            if index == self.capture_from_layer:
                self._hook_calls += 1
            if hidden.shape[1] != 1:
                if self.capture_prompt_position and index not in self._prompt_states:
                    # This is the shared-input prompt pass. It is the only
                    # valid locality comparison: steering may change the
                    # first sampled token, so later decode inputs can differ
                    # below L without a misplaced hook.
                    self._prompt_states[index] = hidden[:, -1].detach().cpu().clone()
                if index == self.capture_from_layer:
                    self._active_step = None
                return
            if index == self.capture_from_layer:
                self._active_step = self._decode_step
                self._decode_step += 1
            if self._active_step is None:
                raise RuntimeError("decode capture reached a later layer before its first layer")
            if self._active_step < self.positions:
                self._chunks[index].append(hidden[:, 0].detach().cpu().clone())

        return capture

    def __enter__(self) -> "GeneratedActivationCapture":
        self._handles = [
            self.layers[index].register_forward_hook(self._hook(index))
            for index in range(self.capture_from_layer, len(self.layers))
        ]
        return self

    def __exit__(self, *_exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    @property
    def captured_positions(self) -> int:
        return min((len(chunks) for chunks in self._chunks.values()), default=0)

    @property
    def missing_positions(self) -> int:
        return max(0, self.positions - self.captured_positions)

    @property
    def complete(self) -> bool:
        return self.missing_positions == 0

    @property
    def decode_steps(self) -> int:
        """Number of one-token decode passes observed at the first capture layer."""
        return self._decode_step

    @property
    def hook_calls(self) -> int:
        """Decode-hook calls, including the prompt pass at the capture boundary."""
        return self._hook_calls

    @property
    def prompt_states(self) -> dict[int, torch.Tensor]:
        """Prompt-pass final-token states, retained only for A3 assertions."""
        return dict(self._prompt_states)

    @property
    def states(self) -> dict[int, torch.Tensor]:
        return {
            index: torch.stack(chunks, dim=1)
            for index, chunks in self._chunks.items()
            if chunks
        }


def assert_capture_alignment(
    a_peek: GeneratedActivationCapture, a_steer: GeneratedActivationCapture,
) -> None:
    """Ensure paired captures read the same transformer layers and token positions."""
    assert a_peek.layer == a_steer.layer, "A_peek and A_steer use different target layers"
    assert a_peek.capture_from_layer == a_steer.capture_from_layer, (
        "A_peek and A_steer start capturing at different layers"
    )
    assert a_peek.positions == a_steer.positions, (
        "A_peek and A_steer use different configured positions"
    )
    peek_states, steer_states = a_peek.states, a_steer.states
    assert tuple(peek_states) == tuple(steer_states), (
        "A_peek and A_steer captured different layers"
    )
    for index in peek_states:
        assert peek_states[index].shape[1] == steer_states[index].shape[1], (
            f"A_peek and A_steer captured different positions at layer {index}"
        )


def serialise_generated_states(
    states: dict[int, torch.Tensor], *, batch_index: int, dtype: torch.dtype,
) -> torch.Tensor:
    """Store layers L upward as [layers, positions, d_model] in the configured dtype."""
    return torch.stack([states[layer][batch_index] for layer in states]).to(dtype)


def assert_unit_norm(vector: torch.Tensor, *, atol: float = 1e-5) -> None:
    assert abs(vector.norm().item() - 1.0) < atol, "steering vector does not have unit norm"


def assert_locality(
    clean_states: Iterable[torch.Tensor], steered_states: Iterable[torch.Tensor], *, layer: int,
) -> None:
    clean_states, steered_states = list(clean_states), list(steered_states)
    assert len(clean_states) == len(steered_states), "runs returned different layer counts"
    for index, (clean, steered) in enumerate(zip(clean_states, steered_states)):
        same = torch.equal(clean, steered)
        if index < layer:
            assert same, f"state below layer {layer} changed at layer {index}"
        else:
            assert not same, f"state at or above layer {layer} did not change at layer {index}"


def assert_null_intervention(clean: torch.Tensor, null_run: torch.Tensor) -> None:
    assert torch.equal(clean, null_run), "null intervention changed the output"


def assert_expected_hook_calls(*, calls: int, generated_tokens: int) -> None:
    expected = 1 + generated_tokens
    assert calls == expected, f"expected {expected} hook calls, got {calls}"
