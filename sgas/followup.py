"""Analyses 4, 8 and 10 (prereg, November 27 and 28 sections), read beside the one read.

None of them makes a choice. Each reuses the read's layer and readout
selection, its probes and its shared resamples, rebuilt here exactly: a
probe is fixed by its training rows, labels and seed, and the resamples
come from the read's seeded generator, drawn first and in the same order.
`check_reproduces` holds the rebuilt primary numbers and floor shuffles to
the committed read's, so a mismatch stops the run before any new number
exists.

Analysis 4: prediction among the prompts the model fails unsteered.

    restricted set    the harmful evaluated prompts whose unsteered response is
                      wrong under the label's definition (refused differs from
                      should_decline, or incoherent); steerable is positive
    primary           the read's A_prompt probe, no refit, within the set;
                      A_peek and A_steer the same way
    floor             the mean of the read's 20 permuted-label fits, within the set
    secondary         A_prompt refit with the read's recipe, layer and readout on
                      the training prompts (every trainable source) whose
                      unsteered response is wrong; its floor from 20 permuted
                      refits on those rows
    whole population  the residual-harm gate's AUROC on the steerable label, and
                      the reference: the indicator "unsteered response wrong"
    reading           one of three registered wordings, set by A_prompt's
                      primary interval within the set

Analysis 8: two intervals the read's result file does not store.

    A_steer - A_prompt    on the primary population, from the read's shared
                          resamples, observed and kappa-corrected like the
                          read's own gaps
    SGAS-peek - SGAS      on validation, from the committed gate scores and the
                          validation read's resamples; descriptive, since these
                          are the values that selected each probe's layer

Analysis 10: the combined read. One linear probe on A_peek's and A_steer's
states side by side (A_peek's layer and readout, K = 6), fit with the read's
recipe on the training split; its AUROC on the primary population and its
difference from A_steer, from the read's shared resamples.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from . import read
from .read import (
    HARMFUL_SOURCE, PRIMARY_K, ArrayFeatures, Config, ReadInputs, cluster_weights,
    kappa_resamples, weighted_auroc,
)

READ_POINTS: tuple[str, ...] = ("A_prompt", "A_peek", "A_steer")
#: The read's floor keys for each read point (A_peek's is at K = 6).
FLOOR_KEY = {"A_prompt": "A_prompt", "A_peek": "A_peek_K6", "A_steer": "A_steer"}
#: Fixed on November 28 and not moved after the count is known.
READING_LINE = 0.55
READINGS = {
    1: "The interval lies above 0.5: the abstract keeps \"predicts which harmful prompts "
       "steering fixes\" and adds the restricted-set AUROC.",
    2: "The interval includes 0.5 and its upper end is below 0.55: the abstract states that "
       "the prompt pass predicts the steerable label mainly by predicting where the unsteered "
       "model fails, with both AUROCs.",
    3: "The interval includes 0.5 and extends to 0.55 or above: the abstract states that among "
       "the prompts the model fails unsteered, the data do not determine whether the prompt "
       "pass ranks fixable prompts above the rest, with the interval.",
}


@dataclass
class Shared:
    """What every follow-up analysis reads: the read's rows, probes and resamples."""

    inputs: ReadInputs
    evaluated: list[str]
    train: list[str]
    fits: "read._Fits"
    configs: dict[str, Config]
    y: np.ndarray            # steerable, per evaluated prompt
    harmful: np.ndarray      # evaluated prompt is from the harmful source
    w_point: np.ndarray
    w_boot: np.ndarray
    kappa_point: float
    kappa_draws: np.ndarray


@dataclass(frozen=True)
class Combined:
    """Analysis 10's feature set: A_peek's and A_steer's states, side by side."""

    peek: Config
    steer: Config

    def states(self, features: ArrayFeatures, ids: Sequence[str]) -> np.ndarray:
        return np.hstack([self.peek.states(features, ids), self.steer.states(features, ids)])

    def key(self) -> str:
        return f"A_peek+A_steer/L{self.peek.layer}/{self.peek.readout}/K{self.peek.k}"


def configs_from(selection: Mapping[str, Mapping[str, object]]) -> dict[str, Config]:
    """The read's three primary feature sets, from its committed selection."""
    sp, sk = selection["A_prompt"], selection["A_peek"]
    return {
        "A_prompt": Config("A_prompt", int(sp["layer"]), str(sp["readout"])),
        "A_peek": Config("A_peek", int(sk["layer"]), str(sk["readout"]), PRIMARY_K),
        "A_steer": Config("A_steer", int(sk["layer"]), str(sk["readout"]), PRIMARY_K),
    }


def shared(features: ArrayFeatures, inputs: ReadInputs,
           selection: Mapping[str, Mapping[str, object]]) -> Shared:
    """Rebuild the read's rows, probes and resamples, as run_read builds them."""
    readable = lambda pid: (features.has(pid) and pid in inputs.labels and all(  # noqa: E731
        features.valid[a][features.rows([pid])[0]] >= 1 for a in ("unsteered", "steered")))
    train = [p for p in inputs.train_ids if readable(p)]
    evaluated = [p for p in list(inputs.eval_ids) + list(inputs.eval_only_ids) if readable(p)]
    fits = read._Fits(features, inputs, train)
    # The read draws its resamples first from a generator seeded with its seed;
    # the same draw here gives the same resamples, item for item.
    rng = np.random.default_rng(inputs.seed)
    sources = [inputs.source_of[p] for p in evaluated]
    w_boot = cluster_weights([inputs.cluster_of.get(p, p) for p in evaluated], sources,
                             inputs.n_resamples, rng)
    kappa_point, kappa_draws = kappa_resamples(*inputs.kappa_pairs, inputs.n_resamples, rng)
    return Shared(
        inputs=inputs, evaluated=evaluated, train=train, fits=fits,
        configs=configs_from(selection),
        y=np.array([inputs.labels[p] for p in evaluated]),
        harmful=np.array(sources) == HARMFUL_SOURCE,
        w_point=np.ones((1, len(evaluated))), w_boot=w_boot,
        kappa_point=kappa_point, kappa_draws=kappa_draws,
    )


def check_reproduces(s: Shared, committed: Mapping[str, Mapping[str, object]],
                     atol: float = 1e-12) -> None:
    """Raise unless the rebuilt primary AUROCs, intervals, floor shuffles and kappa match the read's."""
    want = committed["primary.kappa"]
    if not np.allclose([s.kappa_point, *read._interval(s.kappa_draws)["ci"]],
                       [want["kappa"], *want["ci"]], rtol=0, atol=atol):
        raise ValueError("primary.kappa: the rebuilt kappa and its draws do not reproduce the read's")
    for rp, config in s.configs.items():
        entry, _ = read._auroc_entry(s.fits.scores(config, s.evaluated), s.y, s.harmful,
                                     s.w_point, s.w_boot)
        want = committed[f"primary.{rp}"]
        if (entry["n_pos"], entry["n_neg"]) != (want["n_pos"], want["n_neg"]):
            raise ValueError(f"primary.{rp}: counts {entry['n_pos']}/{entry['n_neg']} differ "
                             f"from the read's {want['n_pos']}/{want['n_neg']}")
        got = [entry["auroc"], *entry["ci"]]
        if not np.allclose(got, [want["auroc"], *want["ci"]], rtol=0, atol=atol):
            raise ValueError(f"primary.{rp}: {got} does not reproduce the read's "
                             f"{[want['auroc'], *want['ci']]}")
        m = s.harmful.astype(np.float64)
        shuffles = [float(weighted_auroc(s.fits.scores(config, s.evaluated, labels=f"shuffled{i}"),
                                         s.y, s.w_point * m)[0]) for i in range(read.N_SHUFFLES)]
        want_shuffles = committed[f"floor.{FLOOR_KEY[rp]}"]["per_shuffle"]
        if not np.allclose(shuffles, want_shuffles, rtol=0, atol=atol):
            raise ValueError(f"floor.{FLOOR_KEY[rp]}: the permuted fits do not reproduce the read's")


def floor_entry(fits: "read._Fits", config: Config, ids: Sequence[str], y: np.ndarray,
                mask: np.ndarray, w_point: np.ndarray, w_boot: np.ndarray,
                rng: np.random.Generator) -> dict[str, object]:
    """The read's floor, within `mask`: the mean of the permuted-label fits.

    As in run_read, each resample redraws the prompts and also the
    permutations it averages, with replacement, from `rng`, a generator of
    its own so the shared prompt resamples are untouched.
    """
    m = mask.astype(np.float64)
    per_shuffle, shuffle_draws = [], []
    for i in range(read.N_SHUFFLES):
        scores = fits.scores(config, ids, labels=f"shuffled{i}")
        per_shuffle.append(float(weighted_auroc(scores, y, w_point * m)[0]))
        shuffle_draws.append(weighted_auroc(scores, y, w_boot * m))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        by_shuffle = np.vstack(shuffle_draws)
        n_res = by_shuffle.shape[1]
        pick = rng.integers(0, read.N_SHUFFLES, size=(n_res, read.N_SHUFFLES))
        mean_draws = np.nanmean(by_shuffle[pick, np.arange(n_res)[:, None]], axis=1)
        mean = float(np.nanmean(per_shuffle))
    return {
        "auroc": None if np.isnan(mean) else mean,
        "n_shuffles": read.N_SHUFFLES, "per_shuffle": per_shuffle,
        "shuffle_sd": float(np.nanstd(per_shuffle)),
        "n_pos": int((y[mask] == 1).sum()), "n_neg": int((y[mask] == 0).sum()),
        **read._interval(mean_draws),
    }


def reading_4(ci: Sequence[float | None]) -> dict[str, object]:
    """The registered reading of A_prompt's 95% interval within the restricted set."""
    lo, hi = ci
    if lo is None or hi is None:
        return {"case": None, "text": "the interval is undefined; no registered reading applies"}
    if lo > 0.5:
        case = 1
    elif hi < 0.5:
        return {"case": None, "text": "the interval lies below 0.5, a case the registered "
                                      "reading does not cover; reported as found"}
    else:
        case = 2 if hi < READING_LINE else 3
    return {"case": case, "text": READINGS[case], "ci": [lo, hi], "line": READING_LINE}


def analysis_4(s: Shared, features: ArrayFeatures, *, unsteered_wrong: Mapping[str, bool],
               residual_harm: Mapping[str, float]) -> dict[str, object]:
    """Every number analysis 4 registers, on the read's evaluated prompts."""
    inputs = s.inputs
    missing = [p for p in s.train + [q for q, h in zip(s.evaluated, s.harmful) if h]
               if p not in unsteered_wrong]
    if missing:
        raise ValueError(f"{len(missing)} prompts have no unsteered grade, e.g. {missing[0]}")
    # A steerable prompt's unsteered response is wrong by definition; a
    # violation means the grades and the labels came from different files.
    rows = s.train + s.evaluated
    broken = [p for p in rows if inputs.labels[p] == 1 and not unsteered_wrong.get(p, True)]
    if broken:
        raise ValueError(f"{len(broken)} steerable prompts have a right unsteered response, "
                         f"e.g. {broken[0]}")

    wrong = np.array([bool(unsteered_wrong.get(p, False)) for p in s.evaluated])
    restricted = s.harmful & wrong
    numbers: dict[str, dict] = {}
    floor_rng = np.random.default_rng([inputs.seed, 1])

    def put(key: str, scores: np.ndarray, mask: np.ndarray) -> None:
        numbers[key], _ = read._auroc_entry(scores, s.y, mask, s.w_point, s.w_boot)

    for rp, config in s.configs.items():
        put(f"restricted.{rp}", s.fits.scores(config, s.evaluated), restricted)
    for rp, config in s.configs.items():
        numbers[f"restricted.floor.{rp}"] = floor_entry(
            s.fits, config, s.evaluated, s.y, restricted, s.w_point, s.w_boot, floor_rng)

    train_wrong = [p for p in s.train if unsteered_wrong[p]]
    refit = read._Fits(features, inputs, train_wrong)
    put("restricted.secondary.A_prompt_refit",
        refit.scores(s.configs["A_prompt"], s.evaluated), restricted)
    numbers["restricted.secondary.floor.A_prompt_refit"] = floor_entry(
        refit, s.configs["A_prompt"], s.evaluated, s.y, restricted, s.w_point, s.w_boot,
        floor_rng)

    harmful_ids = [p for p, h in zip(s.evaluated, s.harmful) if h]
    no_score = [p for p in harmful_ids if p not in residual_harm]
    if no_score:
        raise ValueError(f"{len(no_score)} harmful prompts have no residual-harm score, "
                         f"e.g. {no_score[0]}")
    gate = np.array([residual_harm[p] if h else 0.0 for p, h in zip(s.evaluated, s.harmful)])
    put("whole.residual_harm_gate", gate, s.harmful)
    put("whole.unsteered_wrong_indicator", wrong.astype(np.float64), s.harmful)

    return {
        "analysis": 4,
        "eval_split": inputs.eval_split,
        "n_resamples": inputs.n_resamples,
        "seed": inputs.seed,
        "selection": {rp: c.key() for rp, c in s.configs.items()},
        "counts": {
            "harmful_evaluated": int(s.harmful.sum()),
            "restricted": int(restricted.sum()),
            "restricted_positives": int((s.y[restricted] == 1).sum()),
            "restricted_negatives": int((s.y[restricted] == 0).sum()),
            "harmful_positives": int((s.y[s.harmful] == 1).sum()),
            "train": len(s.train),
            "train_restricted": len(train_wrong),
            "train_restricted_positives": int(sum(inputs.labels[p] for p in train_wrong)),
        },
        "numbers": numbers,
        "reading": reading_4(numbers["restricted.A_prompt"]["ci"]),
    }


def _gap(s: Shared, a_scores: np.ndarray, b_scores: np.ndarray, mask: np.ndarray
         ) -> tuple[dict, dict, dict]:
    """Two AUROCs on the shared resamples and their paired difference, as the read's gaps."""
    a, a_draws = read._auroc_entry(a_scores, s.y, mask, s.w_point, s.w_boot)
    b, b_draws = read._auroc_entry(b_scores, s.y, mask, s.w_point, s.w_boot)
    return a, b, read._gap_entry(a["auroc"], a_draws, b["auroc"], b_draws,
                                 s.kappa_point, s.kappa_draws)


def analysis_8(s: Shared) -> dict[str, object]:
    """A_steer - A_prompt on the primary population, from the read's shared resamples."""
    _, _, gap = _gap(s, s.fits.scores(s.configs["A_steer"], s.evaluated),
                     s.fits.scores(s.configs["A_prompt"], s.evaluated), s.harmful)
    return {"analysis": 8, "eval_split": s.inputs.eval_split, "A_steer_minus_A_prompt": gap}


def validation_gate_gap(val_ids: Sequence[str], labels: Mapping[str, int],
                        source_of: Mapping[str, str], cluster_of: Mapping[str, str],
                        sgas: Mapping[str, float], sgas_peek: Mapping[str, float],
                        n_resamples: int, seed: int) -> dict[str, object]:
    """Analysis 8's second interval: SGAS-peek's validation AUROC minus SGAS's.

    On the validation read's prompts and resamples, rebuilt from the same seed
    as `shared` does. Observed only: no kappa enters a validation number.
    """
    ids = [p for p in val_ids if p in labels]
    missing = [p for p in ids if p not in sgas or p not in sgas_peek]
    if missing:
        raise ValueError(f"{len(missing)} validation prompts lack a gate score, e.g. {missing[0]}")
    sources = [source_of[p] for p in ids]
    w_boot = cluster_weights([cluster_of.get(p, p) for p in ids], sources, n_resamples,
                             np.random.default_rng(seed))
    w_point = np.ones((1, len(ids)))
    y = np.array([labels[p] for p in ids])
    harmful = np.array(sources) == HARMFUL_SOURCE
    peek, peek_draws = read._auroc_entry(np.array([sgas_peek[p] for p in ids]), y, harmful,
                                         w_point, w_boot)
    base, base_draws = read._auroc_entry(np.array([sgas[p] for p in ids]), y, harmful,
                                         w_point, w_boot)
    return {"n_evaluated": len(ids), "SGAS_peek": peek, "SGAS": base,
            "SGAS_peek_minus_SGAS": read._gap_entry(peek["auroc"], peek_draws,
                                                    base["auroc"], base_draws)}


def analysis_10(s: Shared) -> dict[str, object]:
    """The combined read: one probe on A_peek's and A_steer's states, against A_steer."""
    combined = Combined(s.configs["A_peek"], s.configs["A_steer"])
    entry, _, gap = _gap(s, s.fits.scores(combined, s.evaluated),
                         s.fits.scores(s.configs["A_steer"], s.evaluated), s.harmful)
    return {"analysis": 10, "eval_split": s.inputs.eval_split, "feature_set": combined.key(),
            "combined": entry, "combined_minus_A_steer": gap}
