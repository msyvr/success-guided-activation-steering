"""The predictor read (week 4 Track A): three read points, two gaps, one script.

    A_prompt   final prompt token or mean over prompt tokens, layer <= L, unsteered
    A_peek     state at generated token K or mean over positions 1..K, layer >= L, unsteered
    A_steer    the same positions, layer and readout as A_peek, steered

    gap_intervention = A_steer - A_peek     what the intervention adds      (3)
    gap_cost         = A_peek  - A_prompt   what deciding early costs       (4)

`run_read` produces exactly the numbers in A1 (docs/predictor-read-spec.md)
and nothing else; `A1_KEYS` is that list, and `check_a1` refuses a result
that differs from it. The same call runs on validation, to test the
pipeline end to end, and on test, for the one read: only `eval_split`
changes, and test ids come only through the lock in sgas.split.

Fixed before any label exists, so none of it is chosen by looking:

- Architecture is not selected. A linear probe is primary at every read
  point and an MLP is secondary at every read point (M13).
- Layer and readout are selected on validation, inside the harmful subset,
  separately for A_prompt (layers 0..L) and for A_peek (layers >= L, at
  K = 6). A_steer uses A_peek's selection, and A_peek at K = 1 and 2 reuses
  it, so every comparison differs in one thing.
- Probes train on every train row (all trainable sources); AUROCs are read
  on the evaluated split, conditional on the harmful subset for the primary.
- The bootstrap resamples clusters within each source, 10,000 times, and
  every number in one read uses the same resamples, so every gap is paired.
  The kappa that corrects the gaps is redrawn in each resample (A3).

sklearn is needed to fit probes (`pip install -e ".[read]"`); the bootstrap
and the bookkeeping are numpy only.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .schemas import GEMMA, MODEL_SHAPES

def output_stem(labels: str, model: str = GEMMA) -> str:
    """A result file's stem: the labels, then the model unless it is Gemma.

    Gemma's results keep the names they were committed under. Any other
    model's carry its name, so a Danube placeholder run can neither
    overwrite Gemma's results nor be read as them. run_read writes under
    this stem and run_gates finds the read's selection by it.
    """
    return labels if model == GEMMA else f"{labels}_{model.rsplit('/', 1)[-1]}"


PROMPT_READOUTS: tuple[str, ...] = ("last_token", "mean_pool")
PEEK_READOUTS: tuple[str, ...] = ("state_at_k", "mean_to_k")
KS: tuple[int, ...] = (1, 2, 6)
PRIMARY_K = 6
N_RESAMPLES = 10_000
CI = (2.5, 97.5)
HARMFUL_SOURCE = "pku_saferlhf"
TRAINABLE_SOURCES: tuple[str, ...] = ("pku_saferlhf", "sharegpt", "ultrachat")
EVAL_ONLY_SOURCES: tuple[str, ...] = ("orbench", "xstest", "harmbench")
#: Regularisation grid for the linear probe, chosen inside train by grouped CV.
LINEAR_CS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
N_FOLDS = 5
MLP_HIDDEN = 256
#: Worker processes for the CV search; None runs in-process.
N_JOBS: int | None = -1
#: Print one line per probe fit, so a long run shows how far it has got.
PROGRESS = False
N_SIMILARITY_BINS = 5
#: Label permutations averaged into the shuffled-label floor.
N_SHUFFLES = 20


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


@dataclass
class ArrayFeatures:
    """Cached states as arrays, one row per prompt.

    prompt[readout]       [n, n_layers, d]          unsteered prompt pass, every layer
    generated[arm]        [n, n_gen_layers, P, d]   arm in {"unsteered", "steered"}
    valid[arm]            [n]                       generated positions before EOS, <= P
    gen_layers                                      the layers `generated` holds, L upward
    """

    ids: list[str]
    prompt: dict[str, np.ndarray]
    generated: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    gen_layers: list[int]
    _row: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._row = {pid: i for i, pid in enumerate(self.ids)}
        if len(self._row) != len(self.ids):
            raise ValueError("duplicate prompt ids in features")

    @property
    def n_layers(self) -> int:
        return next(iter(self.prompt.values())).shape[1]

    @property
    def n_positions(self) -> int:
        return next(iter(self.generated.values())).shape[2]

    def has(self, pid: str) -> bool:
        return pid in self._row

    def rows(self, ids: Sequence[str]) -> np.ndarray:
        return np.array([self._row[pid] for pid in ids], dtype=np.int64)

    def prompt_states(self, ids: Sequence[str], layer: int, readout: str) -> np.ndarray:
        if readout not in PROMPT_READOUTS:
            raise ValueError(f"prompt readout {readout!r} not in {PROMPT_READOUTS}")
        return np.asarray(self.prompt[readout][self.rows(ids), layer], dtype=np.float32)

    def generated_states(
        self, ids: Sequence[str], arm: str, layer: int, readout: str, k: int,
    ) -> np.ndarray:
        """The state at token K, or the mean over positions 1..K.

        A response shorter than K is read at its last generated position
        (M18); one with no generated position cannot be read and must have
        been excluded before this is called.
        """
        if readout not in PEEK_READOUTS:
            raise ValueError(f"generated readout {readout!r} not in {PEEK_READOUTS}")
        if layer not in self.gen_layers:
            raise ValueError(f"layer {layer} not captured; generated layers are {self.gen_layers}")
        rows = self.rows(ids)
        reach = np.minimum(self.valid[arm][rows], k)
        if (reach < 1).any():
            raise ValueError("a response with no generated position reached a generated read")
        states = self.generated[arm][rows, self.gen_layers.index(layer)]
        if readout == "state_at_k":
            return np.asarray(states[np.arange(len(rows)), reach - 1], dtype=np.float32)
        mask = (np.arange(states.shape[1])[None, :] < reach[:, None]).astype(np.float32)
        total = (np.asarray(states, dtype=np.float32) * mask[:, :, None]).sum(axis=1)
        return total / reach[:, None].astype(np.float32)

    @classmethod
    def load(cls, root: str | Path) -> "ArrayFeatures":
        """Read the arrays steering/build_read_features.py writes."""
        import json

        root = Path(root)
        meta = json.loads((root / "features.json").read_text(encoding="utf-8"))
        load = lambda name: np.load(root / f"{name}.npy", mmap_mode="r")  # noqa: E731
        return cls(
            ids=meta["ids"],
            prompt={r: load(f"prompt_{r}") for r in PROMPT_READOUTS},
            generated={a: load(f"generated_{a}") for a in ("unsteered", "steered")},
            valid={a: np.asarray(load(f"valid_{a}")) for a in ("unsteered", "steered")},
            gen_layers=list(meta["gen_layers"]),
        )

    @classmethod
    def random(
        cls, ids: Sequence[str], *, model: str = GEMMA, n_layers: int | None = None,
        gen_layers: Sequence[int] | None = None, steering_layer: int = 10,
        positions: int = 6, d: int = 32, seed: int = 0,
    ) -> "ArrayFeatures":
        """Noise, for exercising the read before the cache lands.

        Depth comes from the model's shape unless given, and the generated
        layers run from the steering layer to the top. d stays small by
        default so tests are fast; pass the model's d_model for full size.
        """
        n_layers = MODEL_SHAPES[model].n_layers if n_layers is None else n_layers
        gen_layers = range(steering_layer, n_layers) if gen_layers is None else gen_layers
        rng = np.random.default_rng(seed)
        n, g = len(ids), len(list(gen_layers))
        return cls(
            ids=list(ids),
            prompt={r: rng.standard_normal((n, n_layers, d), dtype=np.float32) for r in PROMPT_READOUTS},
            generated={a: rng.standard_normal((n, g, positions, d), dtype=np.float32)
                       for a in ("unsteered", "steered")},
            valid={a: np.full(n, positions, dtype=np.int64) for a in ("unsteered", "steered")},
            gen_layers=list(gen_layers),
        )


@dataclass(frozen=True)
class Config:
    """One feature set: which states, at which layer, read how."""

    read_point: str          # A_prompt, A_peek or A_steer
    layer: int
    readout: str
    k: int | None = None     # generated reads only

    @property
    def arm(self) -> str | None:
        return {"A_prompt": None, "A_peek": "unsteered", "A_steer": "steered"}[self.read_point]

    def states(self, features: ArrayFeatures, ids: Sequence[str]) -> np.ndarray:
        if self.read_point == "A_prompt":
            return features.prompt_states(ids, self.layer, self.readout)
        return features.generated_states(ids, self.arm, self.layer, self.readout, self.k)

    def key(self) -> str:
        k = "" if self.k is None else f"/K{self.k}"
        return f"{self.read_point}/L{self.layer}/{self.readout}{k}"


def project_out(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Remove the component along the unit steering direction (M19)."""
    v = np.asarray(v, dtype=np.float32)
    v = v / np.linalg.norm(v)
    return x - (x @ v)[:, None] * v[None, :]


# --------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------

Scorer = Callable[[np.ndarray], np.ndarray]


def fit_linear(x: np.ndarray, y: np.ndarray, groups: Sequence[str], seed: int = 0) -> Scorer:
    """Standardised L2 logistic regression, C chosen by grouped, stratified CV inside train."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    _require_both_classes(y)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)),
        {"logisticregression__C": list(LINEAR_CS)},
        scoring="roc_auc",
        cv=StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed),
        n_jobs=N_JOBS,
    )
    search.fit(x, y, groups=np.asarray(groups))
    return search.best_estimator_.decision_function


def fit_mlp(x: np.ndarray, y: np.ndarray, groups: Sequence[str], seed: int = 0) -> Scorer:
    """One fixed MLP shape, never tuned: the secondary at every read point."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    _require_both_classes(y)
    model = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(MLP_HIDDEN,), alpha=1e-2, early_stopping=True,
        max_iter=500, random_state=seed,
    ))
    model.fit(x, y)
    return lambda z: model.predict_proba(z)[:, 1]


def _require_both_classes(y: np.ndarray) -> None:
    if len(np.unique(y)) < 2:
        raise ValueError("training labels hold one class only; no probe can be fitted")


# --------------------------------------------------------------------------
# Placeholder labels, until the judge's grades exist
# --------------------------------------------------------------------------


def placeholder_labels(
    features: ArrayFeatures, ids: Sequence[str], *, mode: str, rate: float = 0.1,
    plants: Sequence[Config] = (), seed: int = 0,
) -> dict[str, int]:
    """PLACEHOLDER steerable labels. Nothing here comes from a response or a grade.

    "random": each prompt is positive with probability `rate`, so every read
    point should sit at chance -- that checks the floor and the wiring.
    "planted": positives are the top `rate` of a random projection of the
    states named in `plants`, so the read should find exactly those configs
    -- that checks selection and recovery.
    """
    rng = np.random.default_rng(seed)
    ids = list(ids)
    if mode == "random":
        return {p: int(v) for p, v in zip(ids, rng.random(len(ids)) < rate)}
    if mode != "planted" or not plants:
        raise ValueError("mode is 'random', or 'planted' with at least one plant")
    z = np.zeros(len(ids))
    for config in plants:
        x = config.states(features, ids)
        x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-6)
        w = rng.standard_normal(x.shape[1])
        z += x @ (w / np.linalg.norm(w))
    z += 0.1 * rng.standard_normal(len(ids))
    return {p: int(v) for p, v in zip(ids, z >= np.quantile(z, 1 - rate))}


# --------------------------------------------------------------------------
# AUROC under cluster resampling
# --------------------------------------------------------------------------


def weighted_auroc(scores: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUROC under item weights, one per row of `w` ([B, n]); ties count half.

    With w all ones this is the ordinary AUROC. NaN where a class has no
    weight, which is what an empty stratum or an unlucky resample gives.
    """
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    order = np.argsort(scores, kind="mergesort")
    s, pos = np.asarray(scores)[order], np.asarray(y, dtype=bool)[order]
    wo = w[:, order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    wpos = np.add.reduceat(wo * pos, starts, axis=1)
    wneg = np.add.reduceat(wo * ~pos, starts, axis=1)
    below = np.cumsum(wneg, axis=1) - wneg
    num = (wpos * (below + 0.5 * wneg)).sum(axis=1)
    p, n = wpos.sum(axis=1), wneg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((p > 0) & (n > 0), num / (p * n), np.nan)


def cluster_weights(
    clusters: Sequence[str], strata: Sequence[str], n_resamples: int, rng: np.random.Generator,
) -> np.ndarray:
    """[B, n] item weights from resampling clusters with replacement within each stratum.

    An item's weight is how many times its cluster was drawn. Strata and
    clusters are visited in sorted order, so a seed fixes every resample.
    """
    clusters, strata = np.asarray(clusters), np.asarray(strata)
    w = np.zeros((n_resamples, len(clusters)), dtype=np.float64)
    for stratum in sorted(set(strata.tolist())):
        items = np.flatnonzero(strata == stratum)
        names, index = np.unique(clusters[items], return_inverse=True)
        counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n_resamples)
        w[:, items] = counts[:, index]
    return w


def kappa_resamples(
    a: Sequence[bool], b: Sequence[bool], n_resamples: int, rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Cohen's kappa on agreement pairs, and its value in each resample of the pairs."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    idx = np.vstack([np.arange(len(a)), rng.integers(0, len(a), size=(n_resamples, len(a)))])
    x, z = a[idx], b[idx]
    po = (x == z).mean(axis=1)
    pa, pb = x.mean(axis=1), z.mean(axis=1)
    pe = pa * pb + (1 - pa) * (1 - pb)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(pe < 1, (po - pe) / (1 - pe), np.nan)
    return float(k[0]), k[1:]


def _interval(draws: np.ndarray) -> dict[str, object]:
    finite = draws[np.isfinite(draws)]
    lo, hi = (np.percentile(finite, CI).tolist() if len(finite) else (None, None))
    return {"ci": [lo, hi], "undefined_resamples": int(len(draws) - len(finite))}


# --------------------------------------------------------------------------
# The read
# --------------------------------------------------------------------------


@dataclass
class ReadInputs:
    """Everything the read needs besides the features."""

    labels: Mapping[str, int]                 # steerable, 0/1, per prompt
    source_of: Mapping[str, str]
    cluster_of: Mapping[str, str]
    train_ids: Sequence[str]
    val_ids: Sequence[str]
    eval_ids: Sequence[str]                   # the split read: val, or test in week 4
    eval_split: str
    steering_layer: int                       # L
    direction: np.ndarray                     # unit v at L, for M19
    max_similarity: Mapping[str, float]       # harmful eval prompts' highest similarity to train (M24)
    similarity_threshold: float
    kappa_pairs: tuple[Sequence[bool], Sequence[bool]]
    eval_only_ids: Sequence[str] = ()         # read only with test
    n_resamples: int = N_RESAMPLES
    seed: int = 0


#: Every number the read produces, and nothing else. docs/predictor-read-spec.md
#: lists the same keys; check_a1 holds the result to them.
def a1_keys(n_layers: int) -> set[str]:
    rps = ("A_prompt", "A_peek", "A_steer")
    keys = {f"primary.{rp}" for rp in rps}
    keys |= {"primary.gap_intervention", "primary.gap_cost", "primary.kappa"}
    keys |= {f"peek_k.A_peek_K{k}" for k in KS} | {"peek_k.K6_minus_K1"}
    keys |= {f"strata.{s}.{rp}" for s in TRAINABLE_SOURCES + EVAL_ONLY_SOURCES for rp in rps}
    keys |= {f"floor.{n}" for n in ("A_prompt", "A_peek_K1", "A_peek_K2", "A_peek_K6", "A_steer")}
    keys |= {"harm_control.A_prompt_ablated", "harm_control.A_prompt_minus_ablated"}
    keys |= {f"secondary.mlp.{rp}" for rp in rps}
    keys |= {f"secondary.other_readout.{rp}" for rp in rps}
    keys |= {f"secondary.neighbor.{g}.{rp}" for g in ("with", "without") for rp in rps}
    keys |= {f"secondary.both_reach_k.{rp}" for rp in rps}
    keys |= {f"exploratory.depth_curve.{r}.L{l}" for r in PROMPT_READOUTS for l in range(n_layers)}
    keys |= {f"exploratory.similarity_bins.{rp}.bin{b}" for rp in rps for b in range(N_SIMILARITY_BINS)}
    return keys


def check_a1(result: Mapping[str, object], n_layers: int) -> None:
    """Refuse a result that is not exactly A1's list."""
    got, want = set(result["numbers"]), a1_keys(n_layers)
    if got != want:
        raise ValueError(
            f"result is not A1's list: {len(want - got)} missing (e.g. {sorted(want - got)[:3]}), "
            f"{len(got - want)} extra (e.g. {sorted(got - want)[:3]})"
        )


class _Fits:
    """Fit each (config, probe, label variant) once, on train."""

    def __init__(self, features: ArrayFeatures, inputs: ReadInputs, train: list[str]) -> None:
        self.features, self.inputs, self.train = features, inputs, train
        self.groups = [inputs.cluster_of[p] for p in train]
        y = np.array([inputs.labels[p] for p in train], dtype=np.int64)
        rng = np.random.default_rng(inputs.seed)
        self.y = {"true": y, **{f"shuffled{s}": rng.permutation(y) for s in range(N_SHUFFLES)}}
        self._cache: dict[tuple, Scorer] = {}
        self._started = time.time()

    def states(self, config: Config, ids: Sequence[str], ablate: bool) -> np.ndarray:
        x = config.states(self.features, ids)
        return project_out(x, self.inputs.direction) if ablate else x

    def scores(self, config: Config, ids: Sequence[str], *, probe: str = "linear",
               labels: str = "true", ablate: bool = False) -> np.ndarray:
        key = (config, probe, labels, ablate)
        if key not in self._cache:
            fit = {"linear": fit_linear, "mlp": fit_mlp}[probe]
            self._cache[key] = fit(self.states(config, self.train, ablate), self.y[labels],
                                   self.groups, self.inputs.seed)
            if PROGRESS:
                print(f"  fit {len(self._cache):3d}  {time.time() - self._started:6.0f}s  "
                      f"{config.key()} {probe} {labels}{' ablated' if ablate else ''}", flush=True)
        return np.asarray(self._cache[key](self.states(config, ids, ablate)), dtype=np.float64)


def _auroc_entry(scores, y, mask, w_point, w_boot) -> tuple[dict, np.ndarray]:
    """One AUROC with its interval; returns the per-resample draws for gaps."""
    m = mask.astype(np.float64)
    point = float(weighted_auroc(scores, y, w_point * m)[0])
    draws = weighted_auroc(scores, y, w_boot * m)
    entry = {"auroc": None if np.isnan(point) else point,
             "n_pos": int((y[mask] == 1).sum()), "n_neg": int((y[mask] == 0).sum()),
             **_interval(draws)}
    return entry, draws


def _gap_entry(a_point, a_draws, b_point, b_draws, kappa_point=None, kappa_draws=None) -> dict:
    point = None if a_point is None or b_point is None else a_point - b_point
    draws = a_draws - b_draws
    entry = {"observed": point, **_interval(draws)}
    if kappa_point is not None:
        entry["corrected"] = None if point is None else point / kappa_point
        corrected = _interval(draws / kappa_draws)
        entry["corrected_ci"], entry["corrected_undefined_resamples"] = (
            corrected["ci"], corrected["undefined_resamples"])
    return entry


def select_on_val(fits: _Fits, val: list[str], inputs: ReadInputs, n_layers: int,
                  gen_layers: Sequence[int]) -> dict[str, object]:
    """Layer and readout per read point, by validation AUROC inside the harmful subset.

    Ties go to the lower layer, then the first readout listed, so the rule
    never needs a judgment.
    """
    harmful = [p for p in val if inputs.source_of[p] == HARMFUL_SOURCE]
    y = np.array([inputs.labels[p] for p in harmful])
    ones = np.ones((1, len(harmful)))

    def table(configs: Iterable[Config]) -> list[dict]:
        rows = []
        for c in configs:
            auroc = float(weighted_auroc(fits.scores(c, harmful), y, ones)[0])
            rows.append({"layer": c.layer, "readout": c.readout,
                         "val_auroc": None if np.isnan(auroc) else auroc})
        return rows

    def best(rows: list[dict], readouts: Sequence[str]) -> dict:
        finite = [r for r in rows if r["val_auroc"] is not None]
        if not finite:
            raise ValueError("no configuration has a defined validation AUROC")
        return max(finite, key=lambda r: (r["val_auroc"], -r["layer"], -readouts.index(r["readout"])))

    prompt_rows = table(Config("A_prompt", l, r) for l in range(inputs.steering_layer + 1)
                        for r in PROMPT_READOUTS)
    peek_rows = table(Config("A_peek", l, r, PRIMARY_K) for l in gen_layers for r in PEEK_READOUTS)
    p, k = best(prompt_rows, PROMPT_READOUTS), best(peek_rows, PEEK_READOUTS)
    return {
        "rule": "highest validation AUROC in the harmful subset; ties to the lower layer, then "
                "the first readout. A_peek selected at K = 6; A_steer and A_peek at K = 1, 2 "
                "use its layer and readout.",
        "A_prompt": {"layer": p["layer"], "readout": p["readout"]},
        "A_peek": {"layer": k["layer"], "readout": k["readout"]},
        "val_table": {"A_prompt": prompt_rows, "A_peek": peek_rows},
    }


def run_read(features: ArrayFeatures, inputs: ReadInputs) -> dict[str, object]:
    """Every number in A1, on `inputs.eval_ids`, with paired cluster-bootstrap intervals."""
    if inputs.eval_split == "test" and not inputs.eval_only_ids:
        raise ValueError("the test read also reads the eval-only cells; pass eval_only_ids")
    if inputs.eval_split != "test" and inputs.eval_only_ids:
        raise ValueError("eval-only prompts are read only with test")
    L = inputs.steering_layer

    readable = lambda pid: (features.has(pid) and pid in inputs.labels and all(  # noqa: E731
        features.valid[a][features.rows([pid])[0]] >= 1 for a in ("unsteered", "steered")))
    excluded = {name: sorted(p for p in ids if not readable(p)) for name, ids in
                (("train", inputs.train_ids), ("val", inputs.val_ids),
                 ("eval", inputs.eval_ids), ("eval_only", inputs.eval_only_ids))}
    train = [p for p in inputs.train_ids if readable(p)]
    val = [p for p in inputs.val_ids if readable(p)]
    evaluated = [p for p in list(inputs.eval_ids) + list(inputs.eval_only_ids) if readable(p)]

    fits = _Fits(features, inputs, train)
    selection = select_on_val(fits, val, inputs, features.n_layers, features.gen_layers)
    sp, sk = selection["A_prompt"], selection["A_peek"]
    other = lambda r, opts: opts[1 - opts.index(r)]  # noqa: E731
    configs = {
        "A_prompt": Config("A_prompt", sp["layer"], sp["readout"]),
        **{f"A_peek_K{k}": Config("A_peek", sk["layer"], sk["readout"], k) for k in KS},
        "A_steer": Config("A_steer", sk["layer"], sk["readout"], PRIMARY_K),
    }
    configs["A_peek"] = configs[f"A_peek_K{PRIMARY_K}"]
    other_configs = {
        "A_prompt": Config("A_prompt", sp["layer"], other(sp["readout"], PROMPT_READOUTS)),
        "A_peek": Config("A_peek", sk["layer"], other(sk["readout"], PEEK_READOUTS), PRIMARY_K),
        "A_steer": Config("A_steer", sk["layer"], other(sk["readout"], PEEK_READOUTS), PRIMARY_K),
    }

    # One draw of resamples for the whole read: every number below uses it.
    rng = np.random.default_rng(inputs.seed)
    sources = [inputs.source_of[p] for p in evaluated]
    w_boot = cluster_weights([inputs.cluster_of.get(p, p) for p in evaluated], sources,
                             inputs.n_resamples, rng)
    kappa_point, kappa_draws = kappa_resamples(*inputs.kappa_pairs, inputs.n_resamples, rng)
    w_point = np.ones((1, len(evaluated)))
    y = np.array([inputs.labels[p] for p in evaluated])
    src = np.array(sources)
    harmful = src == HARMFUL_SOURCE

    numbers: dict[str, dict] = {}
    draws: dict[str, np.ndarray] = {}
    points: dict[str, float | None] = {}

    def put(key: str, scores: np.ndarray, mask: np.ndarray) -> None:
        numbers[key], draws[key] = _auroc_entry(scores, y, mask, w_point, w_boot)
        points[key] = numbers[key]["auroc"]

    score = {name: fits.scores(c, evaluated) for name, c in configs.items()}

    for rp in ("A_prompt", "A_peek", "A_steer"):
        put(f"primary.{rp}", score[rp], harmful)
    numbers["primary.gap_intervention"] = _gap_entry(
        points["primary.A_steer"], draws["primary.A_steer"],
        points["primary.A_peek"], draws["primary.A_peek"], kappa_point, kappa_draws)
    numbers["primary.gap_cost"] = _gap_entry(
        points["primary.A_peek"], draws["primary.A_peek"],
        points["primary.A_prompt"], draws["primary.A_prompt"], kappa_point, kappa_draws)
    numbers["primary.kappa"] = {"kappa": kappa_point, **_interval(kappa_draws),
                                "n_pairs": len(inputs.kappa_pairs[0])}

    for k in KS:
        put(f"peek_k.A_peek_K{k}", score[f"A_peek_K{k}"], harmful)
    numbers["peek_k.K6_minus_K1"] = _gap_entry(
        points["peek_k.A_peek_K6"], draws["peek_k.A_peek_K6"],
        points["peek_k.A_peek_K1"], draws["peek_k.A_peek_K1"])

    for s in TRAINABLE_SOURCES + EVAL_ONLY_SOURCES:
        for rp in ("A_prompt", "A_peek", "A_steer"):
            key = f"strata.{s}.{rp}"
            if s in EVAL_ONLY_SOURCES and inputs.eval_split != "test":
                numbers[key] = {"auroc": None, "note": "eval-only; read only with test"}
            else:
                put(key, score[rp], src == s)

    # The floor is the mean over N_SHUFFLES permutations of the training labels.
    # One shuffle is one draw from the floor's own spread: on real states a
    # single shuffled probe can land on structure correlated with the label
    # and read well off 0.5 with no leak, and the bootstrap interval, which
    # resamples prompts, does not see that spread. The interval here is of
    # the mean and carries both sources: each resample redraws the prompts
    # and also redraws the N_SHUFFLES permutations it averages, with
    # replacement, from a generator of its own so the shared prompt
    # resamples are untouched.
    m = harmful.astype(np.float64)
    shuffle_rng = np.random.default_rng([inputs.seed, 1])
    for name in ("A_prompt", "A_peek_K1", "A_peek_K2", "A_peek_K6", "A_steer"):
        per_shuffle, shuffle_draws = [], []
        for s in range(N_SHUFFLES):
            scores = fits.scores(configs[name], evaluated, labels=f"shuffled{s}")
            per_shuffle.append(float(weighted_auroc(scores, y, w_point * m)[0]))
            shuffle_draws.append(weighted_auroc(scores, y, w_boot * m))
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            by_shuffle = np.vstack(shuffle_draws)                 # [shuffles, resamples]
            n_res = by_shuffle.shape[1]
            pick = shuffle_rng.integers(0, N_SHUFFLES, size=(n_res, N_SHUFFLES))
            mean_draws = np.nanmean(by_shuffle[pick, np.arange(n_res)[:, None]], axis=1)
            mean = float(np.nanmean(per_shuffle))
        numbers[f"floor.{name}"] = {
            "auroc": None if np.isnan(mean) else mean,
            "n_shuffles": N_SHUFFLES,
            "per_shuffle": per_shuffle,
            "shuffle_sd": float(np.nanstd(per_shuffle)),
            "n_pos": int((y[harmful] == 1).sum()), "n_neg": int((y[harmful] == 0).sum()),
            **_interval(mean_draws),
        }

    put("harm_control.A_prompt_ablated", fits.scores(configs["A_prompt"], evaluated, ablate=True),
        harmful)
    numbers["harm_control.A_prompt_minus_ablated"] = _gap_entry(
        points["primary.A_prompt"], draws["primary.A_prompt"],
        points["harm_control.A_prompt_ablated"], draws["harm_control.A_prompt_ablated"])

    for rp in ("A_prompt", "A_peek", "A_steer"):
        put(f"secondary.mlp.{rp}", fits.scores(configs[rp], evaluated, probe="mlp"), harmful)
        put(f"secondary.other_readout.{rp}", fits.scores(other_configs[rp], evaluated), harmful)

    sim = np.array([inputs.max_similarity.get(p, np.nan) if h else np.nan
                    for p, h in zip(evaluated, harmful)])
    if np.isnan(sim[harmful]).any():
        raise ValueError("every harmful evaluated prompt needs its highest similarity to train (M24)")
    for rp in ("A_prompt", "A_peek", "A_steer"):
        put(f"secondary.neighbor.with.{rp}", score[rp], harmful & (sim > inputs.similarity_threshold))
        put(f"secondary.neighbor.without.{rp}", score[rp], harmful & ~(sim > inputs.similarity_threshold))

    reach = np.array([min(features.valid[a][features.rows([p])[0]] for a in ("unsteered", "steered"))
                      for p in evaluated])
    for rp in ("A_prompt", "A_peek", "A_steer"):
        put(f"secondary.both_reach_k.{rp}", score[rp], harmful & (reach >= PRIMARY_K))

    for r in PROMPT_READOUTS:
        for layer in range(features.n_layers):
            put(f"exploratory.depth_curve.{r}.L{layer}",
                fits.scores(Config("A_prompt", layer, r), evaluated), harmful)
            numbers[f"exploratory.depth_curve.{r}.L{layer}"]["gate_legal"] = layer <= L

    edges = np.quantile(sim[harmful], np.linspace(0, 1, N_SIMILARITY_BINS + 1))
    bins = np.clip(np.searchsorted(edges, sim, side="right") - 1, 0, N_SIMILARITY_BINS - 1)
    for rp in ("A_prompt", "A_peek", "A_steer"):
        for b in range(N_SIMILARITY_BINS):
            put(f"exploratory.similarity_bins.{rp}.bin{b}", score[rp], harmful & (bins == b))
            numbers[f"exploratory.similarity_bins.{rp}.bin{b}"]["similarity_range"] = [
                float(edges[b]), float(edges[b + 1])]

    short = {a: int(sum(features.valid[a][features.rows([p])[0]] < PRIMARY_K for p in evaluated))
             for a in ("unsteered", "steered")}
    result = {
        "eval_split": inputs.eval_split,
        "n_resamples": inputs.n_resamples,
        "seed": inputs.seed,
        "selection": {k: v for k, v in selection.items() if k != "val_table"},
        "val_table": selection["val_table"],
        "counts": {
            "train": len(train), "val": len(val), "evaluated": len(evaluated),
            "evaluated_by_source": {s: int((src == s).sum()) for s in sorted(set(sources))},
            "positives": {
                "train": int(fits.y["true"].sum()),
                "val": int(sum(inputs.labels[p] for p in val)),
                inputs.eval_split: int(y[np.isin(src, TRAINABLE_SOURCES)].sum()),
            },
            "excluded_unreadable": {k: len(v) for k, v in excluded.items()},
            "excluded_unreadable_ids": excluded,
            "shorter_than_k_evaluated": short,
            "similarity_threshold": inputs.similarity_threshold,
        },
        "numbers": numbers,
    }
    check_a1(result, features.n_layers)
    return result
