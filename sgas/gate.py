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

The three learned gates of week 5 Track A are `LearnedGate`s, fitted on the
predictor read's cached states with the read's own linear probe, so they are
the same classifiers the read fits:

    sgas            A_prompt's selected layer and readout, label `steerable`
    sgas_peek       A_peek's selected layer and readout at K = 6, unsteered,
                    label `steerable`; costs K generated tokens per prompt
    residual_harm   SGAS's features, label `unsteered_unsafe`

    specs = three_gates(read_result["selection"], steering_layer=10)
    gates = [fit_gate(features, s, labels, train_ids, cluster_of) for s in specs]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from .read import PRIMARY_K, ArrayFeatures, Config, fit_linear
from .store import ActivationStore

#: The two labels a gate can train on, as LabelRecord names them.
GATE_LABELS: tuple[str, ...] = ("steerable", "unsteered_unsafe")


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


# --------------------------------------------------------------------------
# The three learned gates (week 5 Track A)
# --------------------------------------------------------------------------


def check_legal(config: Config, steering_layer: int) -> None:
    """Refuse a feature set a gate could not have when it decides.

    A prompt-position gate decides before the vector is added at L, so it may
    read layers 0..L only. A peek gate first generates K unsteered tokens, so
    every layer of those tokens exists -- but only unsteered: steered states
    exist only once steering has happened, which is what the gate decides.
    """
    if config.read_point == "A_prompt" and config.layer > steering_layer:
        raise GateLegalityError(
            f"gate would read prompt layer {config.layer} but steering happens at layer "
            f"{steering_layer}; a gate may only read layers <= L, because nothing above L "
            f"exists when the decision is made"
        )
    if config.read_point == "A_steer":
        raise GateLegalityError(
            "gate would read steered states, which exist only after steering; a peek gate "
            "reads the unsteered tokens"
        )


@dataclass(frozen=True)
class GateSpec:
    """One learned gate: what it reads, and the label it is trained on."""

    name: str
    label: str           # one of GATE_LABELS
    config: Config

    @property
    def cost_tokens(self) -> int:
        """Generated tokens spent before the decision: 0 at the prompt, K for a peek."""
        return 0 if self.config.read_point == "A_prompt" else int(self.config.k)


def three_gates(selection: Mapping[str, Mapping], steering_layer: int) -> tuple[GateSpec, ...]:
    """SGAS, SGAS-peek and residual-harm, from the read's selection.

    The selection is the predictor read's (`run_read(...)["selection"]`) and
    is never redone here: SGAS reads A_prompt's layer and readout, SGAS-peek
    A_peek's at K = 6, and residual-harm SGAS's own features, so it differs
    from SGAS in the label alone.
    """
    sp, sk = selection["A_prompt"], selection["A_peek"]
    prompt = Config("A_prompt", int(sp["layer"]), sp["readout"])
    peek = Config("A_peek", int(sk["layer"]), sk["readout"], PRIMARY_K)
    specs = (
        GateSpec("sgas", "steerable", prompt),
        GateSpec("sgas_peek", "steerable", peek),
        GateSpec("residual_harm", "unsteered_unsafe", prompt),
    )
    for spec in specs:
        check_legal(spec.config, steering_layer)
    return specs


class LearnedGate:
    """A fitted gate: the read's linear probe over one feature set.

    Scores are the probe's decision function. `train_scores` are out of
    fold -- each train prompt scored by a probe that never saw its cluster --
    so a train AUROC from them is honest; everything else is scored by the
    one probe fitted on all of train.
    """

    def __init__(self, spec: GateSpec, features: ArrayFeatures,
                 scorer: Callable[[np.ndarray], np.ndarray], c: float,
                 train_scores: Mapping[str, float]) -> None:
        self.spec = spec
        self.name = spec.name
        self.features = features
        self.c = c
        self.train_scores = dict(train_scores)
        self._scorer = scorer

    def scores(self, prompt_ids: Iterable[str]) -> dict[str, float]:
        ids = list(prompt_ids)
        if not ids:  # e.g. SGAS-peek on MMLU before the peek run; the probe refuses 0 rows
            return {}
        s = self._scorer(self.spec.config.states(self.features, ids))
        return {pid: float(v) for pid, v in zip(ids, s)}

    def score(self, prompt_id: str) -> float:
        return self.scores([prompt_id])[prompt_id]


def _chosen_c(scorer: Callable) -> float:
    """The C the grouped CV picked, read off the fitted pipeline."""
    return float(scorer.__self__.get_params()["logisticregression__C"])


def fit_gate(
    features: ArrayFeatures, spec: GateSpec, labels: Mapping[str, Mapping[str, int]],
    train_ids: Sequence[str], cluster_of: Mapping[str, str], seed: int = 0,
) -> LearnedGate:
    """Fit one gate on train, with out-of-fold scores for train itself.

    `labels` maps each label name to {prompt_id: 0/1}; the gate takes
    `spec.label`. The outer folds group by cluster, like the CV inside
    fit_linear, which re-chooses C inside each fold.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    from . import read

    if spec.label not in GATE_LABELS:
        raise ValueError(f"label {spec.label!r} not in {GATE_LABELS}")
    train = list(train_ids)
    y = np.array([labels[spec.label][p] for p in train], dtype=np.int64)
    groups = np.array([cluster_of[p] for p in train])
    x = spec.config.states(features, train)

    scorer = fit_linear(x, y, groups, seed)
    oof = np.full(len(train), np.nan)
    folds = StratifiedGroupKFold(n_splits=read.N_FOLDS, shuffle=True, random_state=seed)
    for fit_rows, held in folds.split(x, y, groups):
        fold_scorer = fit_linear(x[fit_rows], y[fit_rows], groups[fit_rows], seed)
        oof[held] = fold_scorer(x[held])
    return LearnedGate(spec, features, scorer, _chosen_c(scorer),
                       {p: float(v) for p, v in zip(train, oof)})
