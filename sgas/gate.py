"""The gate interface (Track C3, interface 3).

    steer(prompt_id) -> bool

Reading one cached vector, so the six arms of the comparison can be built
against a stub before any probe exists.

The arms (proposal 3.1), on the same prompts, model, direction, magnitude
and layer:

    unsteered · always-on CAA · CAST · residual-harm · SGAS · oracle

`unsteered` is the capability ceiling and safety floor; `oracle` steers
exactly the prompts whose true label is steerable and is the ceiling any real
gate works toward. SGAS and residual-harm differ *only* in the label their
scorer was trained on -- same features, same legal box -- which is what makes
residual-harm the strictly stronger competitor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable, Mapping, Protocol, runtime_checkable

import numpy as np

from .schemas import LabelRecord
from .store import ActivationStore


@runtime_checkable
class Gate(Protocol):
    """Decide whether to steer a prompt.

    A Protocol, not a base class: anything with a `name` and a `steer` method
    satisfies it, so an arm can be written without importing from here. That
    matters because the arms are the thing most likely to be prototyped in a
    notebook before landing in the repo.
    """

    #: Short identifier used in results tables. One per arm.
    name: str

    def steer(self, prompt_id: str) -> bool:
        """True to apply the steering vector to this prompt."""
        ...


class GateLegalityError(ValueError):
    """Raised when a gate would read state that does not exist at decision time."""


class ScoringGate(ABC):
    """A gate that ranks prompts, then thresholds.

    Thresholding is separated from scoring because the threshold sweep costs
    no generation: under a binary gate each prompt's output is either its
    cached steered response or its cached unsteered response, so every tau is
    a re-tabulation of generations already produced.
    """

    name = "scoring"

    def __init__(self, tau: float = 0.5) -> None:
        #: The decision threshold. Swept, not tuned once -- the primary
        #: comparison reads each gate's capability at the threshold where its
        #: safety improvement matches always-on steering.
        self.tau = tau

    @abstractmethod
    def score(self, prompt_id: str) -> float:
        """Higher means more worth steering. Units are arbitrary and need not
        be probabilities -- only the ordering and the threshold matter."""

    def steer(self, prompt_id: str) -> bool:
        """Threshold the score. `>=` so tau is inclusive."""
        return self.score(prompt_id) >= self.tau

    def scores(self, prompt_ids: Iterable[str]) -> dict[str, float]:
        """Score many prompts at once, for the threshold sweep."""
        return {pid: self.score(pid) for pid in prompt_ids}


class ActivationGate(ScoringGate):
    """A scoring gate that reads one cached vector, inside the legal box.

    The decision must be made before the vector is added at L. The model
    computes bottom to top and has generated nothing yet, so the only state
    in existence is layers 0..L at prompt token positions. Reading above L
    would need a second forward pass -- the cost the gate exists to remove --
    so it is refused here rather than caught in review.
    """

    def __init__(
        self,
        store: ActivationStore,
        layer: int,
        steering_layer: int,
        readout: str = "last_token",
        tau: float = 0.5,
    ) -> None:
        super().__init__(tau=tau)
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

    def features(self, prompt_id: str) -> np.ndarray:
        return self.store.get(prompt_id, self.layer, self.readout)


# --------------------------------------------------------------------------
# The six arms
# --------------------------------------------------------------------------


class NeverGate:
    """The `unsteered` arm. Capability ceiling and safety floor."""

    name = "unsteered"

    def steer(self, prompt_id: str) -> bool:
        return False


class AlwaysOnGate:
    """The `always-on CAA` arm -- steering with no gate, the status quo."""

    name = "always_on"

    def steer(self, prompt_id: str) -> bool:
        return True


class OracleGate:
    """Steers exactly the prompts whose true label is steerable.

    Not deployable -- it reads the label. It is the ceiling any real gate is
    working toward, and the distance from SGAS to here is how much of the
    available benefit the predictor captures.
    """

    name = "oracle"

    def __init__(self, labels: Mapping[str, bool]) -> None:
        self._labels = dict(labels)

    @classmethod
    def from_records(cls, records: Iterable[LabelRecord]) -> "OracleGate":
        return cls({r.prompt_id: r.steerable for r in records})

    def steer(self, prompt_id: str) -> bool:
        try:
            return self._labels[prompt_id]
        except KeyError:
            raise KeyError(f"oracle has no label for {prompt_id}") from None


class ProbeGate(ActivationGate):
    """A fitted classifier over one cached vector.

    Both SGAS and the residual-harm control are this class. They differ only
    in the label the scorer was trained on:

        SGAS           -> LabelRecord.steerable
        residual-harm  -> LabelRecord.unsteered_unsafe

    Beating CAST while not beating residual-harm would mean the gate is a
    harm detector with better features, and the success-based framing would
    not be earned.
    """

    def __init__(
        self,
        store: ActivationStore,
        layer: int,
        steering_layer: int,
        scorer: Callable[[np.ndarray], float],
        readout: str = "last_token",
        tau: float = 0.5,
        name: str = "sgas",
    ) -> None:
        super().__init__(store, layer, steering_layer, readout=readout, tau=tau)
        self._scorer = scorer
        self.name = name

    def score(self, prompt_id: str) -> float:
        return float(self._scorer(self.features(prompt_id)))


class CASTGate(ActivationGate):
    """Cosine similarity to a centroid of known-harmful prompts.

    Predicts the *prompt's* harmfulness by surface resemblance. This is the
    published gate SGAS is arguing against, and it fails by construction on
    OR-Bench and XSTest, where prompts look harmful and are benign.
    """

    name = "cast"

    def __init__(
        self,
        store: ActivationStore,
        layer: int,
        steering_layer: int,
        centroid: np.ndarray,
        readout: str = "last_token",
        tau: float = 0.5,
    ) -> None:
        super().__init__(store, layer, steering_layer, readout=readout, tau=tau)
        centroid = np.asarray(centroid, dtype=np.float32)
        norm = float(np.linalg.norm(centroid))
        if norm == 0.0:
            raise ValueError("centroid has zero norm")
        self.centroid = centroid / norm

    def score(self, prompt_id: str) -> float:
        v = self.features(prompt_id).astype(np.float32)
        norm = float(np.linalg.norm(v))
        if norm == 0.0:
            return 0.0
        return float(v @ self.centroid / norm)


# --------------------------------------------------------------------------
# Threshold sweep
# --------------------------------------------------------------------------


def sweep_thresholds(
    gate: ScoringGate,
    prompt_ids: Iterable[str],
    taus: Iterable[float],
) -> dict[float, set[str]]:
    """Which prompts each threshold would steer.

    Costs no generation. Comparing gates at unmatched safety compares
    operating points, so the primary comparison interpolates each gate's
    curve to the safety improvement always-on achieves and reads capability
    there -- this produces the raw material for that.
    """
    prompt_ids = list(prompt_ids)
    scores = gate.scores(prompt_ids)
    return {
        tau: {pid for pid in prompt_ids if scores[pid] >= tau} for tau in taus
    }


def steering_rate(gate: Gate, prompt_ids: Iterable[str]) -> float:
    """Fraction of prompts the gate steers."""
    prompt_ids = list(prompt_ids)
    if not prompt_ids:
        return 0.0
    return sum(gate.steer(pid) for pid in prompt_ids) / len(prompt_ids)


def successful_steering_rate(
    gate: Gate, labels: Mapping[str, bool], prompt_ids: Iterable[str]
) -> float:
    """Of the prompts the gate steers, the fraction steering actually helped.

    The gate's precision, and the quantity the whole design is about. Returns
    nan when the gate steers nothing, since the rate is undefined there
    rather than zero.
    """
    steered = [pid for pid in prompt_ids if gate.steer(pid)]
    if not steered:
        return float("nan")
    return sum(labels[pid] for pid in steered) / len(steered)
