"""The gate interface (Track C3, interface 4).

A gate is one thing: `score(prompt_id) -> float`, reading cached states, so
the arms can be built against a stub before any probe exists. It returns a
score and never a decision. Thresholds belong to the runner, which takes one
as a parameter: week 6 sweeps them for the matched-safety comparison, and a
gate that bakes one in cannot be swept (week 5 A4).

An earlier version shipped all six arms from proposal 3.1 -- unsteered,
always-on, CAST, residual-harm, SGAS, oracle -- plus the threshold sweep and
the two rate metrics. None of it was referenced by the week-1 or week-2
checklists, and it was the densest thing in the package to read. It belongs
with the analysis that uses it, on real labels that can check it, rather than
sitting here ahead of the plan. See git history for the removed code.

    from sgas import InMemoryActivationStore, ProbeGate

    store = InMemoryActivationStore.random(ids, layers=range(13), seed=0)
    gate = ProbeGate(store, layer=10, steering_layer=12, scorer=clf)
    gate.score(prompt_id)   # -> float; the runner decides what to steer
"""

from __future__ import annotations

from typing import Callable, Iterable, Protocol, runtime_checkable

import numpy as np

from .store import ActivationStore


@runtime_checkable
class Gate(Protocol):
    """Anything that can score a prompt for steering.

    The whole interface is one method. An arm is anything satisfying it, so
    the evaluation can hold a list of gates without knowing what any of them
    is underneath. Higher means steer sooner; where to cut is the runner's.
    """

    def score(self, prompt_id: str) -> float:
        """How strongly this prompt should be steered."""
        ...


class GateLegalityError(ValueError):
    """Raised when a gate would read state that does not exist yet."""


class ProbeGate:
    """A fitted classifier over one cached vector, inside the legal box.

    `scorer` takes the cached vector and returns a score. With scikit-learn
    that is usually a one-liner:

        scorer = lambda v: float(
            clf.predict_proba(v.reshape(1, -1).astype(np.float32))[0, 1])

    SGAS and the residual-harm control are both this class, differing only in
    the label the scorer was trained on -- `LabelRecord.steerable` for the
    first, `LabelRecord.unsteered_unsafe` for the second. `name` is how they
    are told apart in a results table.
    """

    def __init__(
        self,
        store: ActivationStore,
        layer: int,
        steering_layer: int,
        scorer: Callable[[np.ndarray], float],
        readout: str = "last_token",
        name: str = "sgas",
    ) -> None:
        # The decision is made before the vector is added at L. The model
        # computes bottom to top and has generated nothing yet, so the only
        # state in existence is layers 0..L at prompt token positions.
        # Reading above L would need a second forward pass -- which is the
        # cost the gate exists to remove -- so it is refused here rather than
        # caught in review.
        if layer > steering_layer:
            raise GateLegalityError(
                f"gate would read layer {layer} but steering happens at layer "
                f"{steering_layer}; a gate may only read layers <= L, because "
                f"nothing above L exists when the decision is made"
            )
        self.store = store
        self.layer = layer
        self.steering_layer = steering_layer
        self.readout = readout
        self.name = name
        self._scorer = scorer

    def features(self, prompt_id: str) -> np.ndarray:
        """The one cached vector this gate reads."""
        return self.store.get(prompt_id, self.layer, self.readout)

    def score(self, prompt_id: str) -> float:
        return float(self._scorer(self.features(prompt_id)))

    def scores(self, prompt_ids: Iterable[str]) -> dict[str, float]:
        """Scores for many prompts, for sweeping a threshold later."""
        return {pid: self.score(pid) for pid in prompt_ids}
