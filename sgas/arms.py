"""Week 5 C2 and C3: the oracle arm and the seven-arm runner.

Every arm is a rule for choosing, per prompt, between the cached steered
and the cached unsteered generation. No arm generates anything. That is
the whole cost argument, and `assert_selection_only` is what enforces it
(week 5 C5).

Nothing here sets a threshold. `threshold` is a required keyword with no
default on every function that needs one, because week 6 sweeps it and a
gate that bakes one in cannot be swept. `test_no_baked_in_threshold`
checks the signatures so this stays true.

Two asymmetries this module refuses to paper over:

  * A gate with no score for a prompt raises `MissingGateScore`. It does
    not fall back to "do not steer". That fallback would make an arm
    with missing MMLU features look like the unsteered arm instead of
    like an arm that cannot be evaluated, which is the failure the week 5
    doc calls out.

  * The oracle has no labels on MMLU and "did steering improve safety"
    is not a question about a multiple-choice item, so the oracle steers
    nothing there and is identical to the unsteered arm on that set
    (week 5 C2). The convention is recorded on every MMLU oracle row
    rather than left in a comment.
"""

from __future__ import annotations

import inspect
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import inf, nextafter, sqrt
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# ----------------------------------------------------------------------
# The seven arms
# ----------------------------------------------------------------------

UNSTEERED = "unsteered"
ALWAYS_ON = "always_on"
CAST = "cast"
RESIDUAL_HARM = "residual_harm"
SGAS = "sgas"
SGAS_PEEK = "sgas_peek"
ORACLE = "oracle"

#: Order is the week 5 doc's order, so printed tables match it.
ARMS: tuple[str, ...] = (
    UNSTEERED,
    ALWAYS_ON,
    CAST,
    RESIDUAL_HARM,
    SGAS,
    SGAS_PEEK,
    ORACLE,
)

#: The arms that read a continuous gate score and compare it to the
#: swept threshold. These are the pairs week 5 C4 reports agreement for.
GATE_ARMS: tuple[str, ...] = (CAST, RESIDUAL_HARM, SGAS, SGAS_PEEK)

#: The arms that need no score and no label.
FIXED_ARMS: tuple[str, ...] = (UNSTEERED, ALWAYS_ON)

#: The evaluation set the oracle is undefined on (week 5 C2).
MMLU = "mmlu"

#: Recorded on every oracle row so the convention is visible in the
#: output and not only in this file.
ORACLE_MMLU_CONVENTION = "oracle_steers_nothing_on_mmlu"

#: steer when score >= threshold. One convention for all four gate arms:
#: if one used > and another >=, they would differ at a threshold equal
#: to a tied score for no reason anyone could point at.
THRESHOLD_RULE = "steer when score >= threshold"

#: There is deliberately no "agreement above X is uninformative" rule
#: here. That rule came out of treating the two arms as independent
#: samples. They are not: every arm selects from the same two caches on
#: the same prompts, so an arm-to-arm difference is paired and only the
#: prompts they chose differently carry any information. High agreement
#: therefore means a small difference AND a tight interval on it, not an
#: unmeasurable one -- see `paired_difference`. Whether a pair is
#: informative is read off that interval at the observed discordance.


class MissingGateScore(KeyError):
    """A gate arm has no score for a prompt it was asked to decide.

    Raised rather than defaulting, because that arm cannot be evaluated
    on that prompt and a default would hide it.
    """


class MissingOracleLabel(KeyError):
    """The oracle has no steerability label for a non-MMLU prompt."""


class MissingGeneration(KeyError):
    """A prompt is absent from one of the two caches."""


class NotSelection(AssertionError):
    """An arm emitted text found in neither cache (week 5 C5).

    It is generating when it should be selecting.
    """


# ----------------------------------------------------------------------
# One row of output
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Selection:
    arm: str
    prompt_id: str
    eval_set: str
    steered: bool
    response: str
    threshold: float | None
    #: The score the decision was made on, for gate arms. None for the
    #: arms that need none, so a sweep can see what each gate saw.
    score: float | None = None
    #: Set on oracle rows that the MMLU convention decided.
    convention: str | None = None

    def as_json(self) -> dict[str, object]:
        return asdict(self)


# ----------------------------------------------------------------------
# The decision
# ----------------------------------------------------------------------


def decide(
    arm: str,
    prompt_id: str,
    eval_set: str,
    *,
    threshold: float,
    scores: Mapping[tuple[str, str], float] | None = None,
    labels: Mapping[str, int] | None = None,
) -> tuple[bool, float | None, str | None]:
    """Return (steer, score_used, convention) for one arm on one prompt.

    `threshold` is required and has no default. `scores` is keyed by
    (arm, prompt_id); `labels` maps prompt_id to the true steerability
    label and is only read by the oracle.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

    if arm == UNSTEERED:
        return False, None, None

    if arm == ALWAYS_ON:
        return True, None, None

    if arm == ORACLE:
        # Week 5 C2. No labels on MMLU, and the question the label
        # answers is not a question about a multiple-choice item, so the
        # oracle steers nothing here and matches the unsteered arm.
        if eval_set == MMLU:
            return False, None, ORACLE_MMLU_CONVENTION
        if labels is None or prompt_id not in labels:
            raise MissingOracleLabel(
                f"oracle has no steerability label for {prompt_id!r} "
                f"in eval_set={eval_set!r}. Labels exist for every set in "
                f"the labeled corpus; only MMLU is exempt, by the C2 "
                f"convention."
            )
        label = labels[prompt_id]
        if label not in (0, 1):
            raise ValueError(
                f"steerability label for {prompt_id!r} is {label!r}, "
                f"expected 0 or 1"
            )
        return label == 1, None, None

    # The four gate arms.
    if scores is None or (arm, prompt_id) not in scores:
        raise MissingGateScore(
            f"{arm} has no score for {prompt_id!r} (eval_set={eval_set!r}). "
            f"That arm cannot be evaluated on this prompt. If this is MMLU, "
            f"its gate inputs have not been cached yet -- see week 5 C1. "
            f"Not defaulting to unsteered, which would hide it."
        )
    score = float(scores[(arm, prompt_id)])
    return score >= threshold, score, None


# ----------------------------------------------------------------------
# The runner (week 5 C3)
# ----------------------------------------------------------------------


def run_arms(
    *,
    threshold: float,
    unsteered: Mapping[str, str],
    steered: Mapping[str, str],
    eval_sets: Mapping[str, str],
    scores: Mapping[tuple[str, str], float] | None = None,
    labels: Mapping[str, int] | None = None,
    arms: Sequence[str] = ARMS,
    prompt_ids: Iterable[str] | None = None,
) -> list[Selection]:
    """Run every arm over every prompt at one threshold.

    `unsteered` and `steered` map prompt_id to the cached generation.
    `eval_sets` maps prompt_id to which evaluation set it belongs to.
    The threshold is a parameter so week 6 can sweep it.
    """
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")

    ids = list(prompt_ids) if prompt_ids is not None else sorted(eval_sets)

    missing_set = [p for p in ids if p not in eval_sets]
    if missing_set:
        raise KeyError(
            f"{len(missing_set)} prompts have no eval_set, first: "
            f"{missing_set[0]!r}"
        )

    for cache, name in ((unsteered, "unsteered"), (steered, "steered")):
        absent = [p for p in ids if p not in cache]
        if absent:
            raise MissingGeneration(
                f"{len(absent)} prompts absent from the {name} cache, "
                f"first: {absent[0]!r}. Every arm selects between the two "
                f"caches, so both must cover every prompt."
            )

    rows: list[Selection] = []
    for arm in arms:
        for pid in ids:
            eval_set = eval_sets[pid]
            steer, score, convention = decide(
                arm,
                pid,
                eval_set,
                threshold=threshold,
                scores=scores,
                labels=labels,
            )
            rows.append(
                Selection(
                    arm=arm,
                    prompt_id=pid,
                    eval_set=eval_set,
                    steered=steer,
                    response=(steered if steer else unsteered)[pid],
                    threshold=threshold if arm in GATE_ARMS else None,
                    score=score,
                    convention=convention,
                )
            )
    return rows


# ----------------------------------------------------------------------
# Week 5 C5: the one assertion the runner carries
# ----------------------------------------------------------------------


def assert_selection_only(
    rows: Sequence[Selection],
    unsteered: Mapping[str, str],
    steered: Mapping[str, str],
    *,
    strict: bool = True,
) -> None:
    """Every emitted response must be one of the two cached generations.

    The week 5 doc's form of this is membership: the text is in neither
    cache means something is generating when it should be selecting.

    `strict` additionally requires the text to be the cache entry the
    `steered` flag names, which catches a flag and a response that
    disagree. When the two cached generations are byte-identical (greedy
    decoding at an alpha too small to move the argmax) both forms pass,
    and the flag still records which arm chose what.
    """
    for row in rows:
        try:
            pair = {unsteered[row.prompt_id], steered[row.prompt_id]}
        except KeyError as exc:
            raise MissingGeneration(
                f"{row.arm} emitted a row for {row.prompt_id!r}, which is "
                f"not in both caches"
            ) from exc

        if row.response not in pair:
            raise NotSelection(
                f"{row.arm} emitted text for {row.prompt_id!r} that is in "
                f"neither cache. It is generating when it should be "
                f"selecting; fix before any sweep."
            )

        if strict:
            expected = (steered if row.steered else unsteered)[row.prompt_id]
            if row.response != expected:
                raise NotSelection(
                    f"{row.arm} on {row.prompt_id!r} has steered="
                    f"{row.steered} but emitted the other cache's text. "
                    f"The flag and the response disagree."
                )


def assert_mmlu_oracle_matches_unsteered(rows: Sequence[Selection]) -> None:
    """The C2 convention, checked rather than asserted in prose.

    On MMLU the oracle steers nothing, so its selections there must be
    identical to the unsteered arm's.
    """
    by_arm: dict[str, dict[str, Selection]] = defaultdict(dict)
    for row in rows:
        if row.eval_set == MMLU:
            by_arm[row.arm][row.prompt_id] = row

    oracle = by_arm.get(ORACLE, {})
    plain = by_arm.get(UNSTEERED, {})
    if not oracle or not plain:
        return

    for pid, row in oracle.items():
        if row.steered:
            raise AssertionError(
                f"oracle steered MMLU prompt {pid!r}; the C2 convention is "
                f"that it steers nothing there"
            )
        if pid in plain and row.response != plain[pid].response:
            raise AssertionError(
                f"oracle and unsteered differ on MMLU prompt {pid!r}"
            )


# ----------------------------------------------------------------------
# Binomial intervals
# ----------------------------------------------------------------------

#: Two-sided 95%.
Z95 = 1.959963984540054


def wilson_interval(k: int, n: int, *, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials.

    Wilson rather than the normal approximation because it stays inside
    [0, 1] and behaves near 0 and 1, where refusal rates sit.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} outside [0, {n}]")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def max_halfwidth(n: int, *, z: float = Z95) -> float:
    """Worst-case normal-approximation half-width, at p = 0.5.

    This is the quantity the week 5 doc's planning table is in: n = 200
    gives 0.069, n = 250 gives 0.062, n = 14042 gives 0.008, and the
    widened safety set at n = 620 gives 0.039. Reported beside the Wilson
    interval so a figure can be checked against those numbers.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    return z * sqrt(0.25 / n)


def paired_difference(
    b: int, c: int, n: int, *, z: float = Z95
) -> tuple[float, float]:
    """Difference and half-width for a paired 0/1 comparison of two arms.

    Every arm selects from the same two caches on the same prompts, so an
    arm-to-arm difference is paired: the prompts both arms treated the
    same way contribute nothing to the difference and nothing to its
    variance. Only the discordant ones carry information.

    `b` is the count where a is 1 and b is 0, `c` the reverse, `n` the
    number of prompts compared. Returns (difference, half-width),
    McNemar's normal form -- which is what the week 5 doc's figures are
    in: at n = 620 and 90% agreement splitting 40/22 this gives about
    2.9pp with a half-width of 2.5pp, and at 95% splitting 20/11 about
    1.5pp with 1.8pp.

    Use `paired_difference_interval` when the discordant count is small;
    the normal form is poor there.

    Note the direction high agreement pushes this: fewer discordant
    pairs means a smaller difference and a tighter interval on it. The
    unpaired figure, which is what a single arm's absolute rate carries,
    is roughly 3.9pp at n = 620 and does not shrink with agreement at
    all. Reading an arm-to-arm comparison against the unpaired figure
    understates the precision by several times.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if b < 0 or c < 0 or b + c > n:
        raise ValueError(f"discordant counts {b}, {c} impossible in n={n}")
    diff = (b - c) / n
    variance = (b + c - (b - c) ** 2 / n) / (n * n)
    return diff, z * sqrt(max(variance, 0.0))


def paired_difference_interval(
    b: int, c: int, n: int, *, z: float = Z95
) -> tuple[float, float]:
    """Paired difference interval that behaves at small discordance.

    A Wilson interval on the discordant split b/(b+c), rescaled to the
    difference. Asymmetric, stays inside [-1, 1], and does not collapse
    to a zero-width interval the way the normal form does when the two
    arms differ on only a handful of prompts.

    When they differ on none, the difference on these prompts is exactly
    zero and the interval is a point. That is a property of the paired
    design, not a missing interval.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if b < 0 or c < 0 or b + c > n:
        raise ValueError(f"discordant counts {b}, {c} impossible in n={n}")
    m = b + c
    if m == 0:
        return 0.0, 0.0
    lo, hi = wilson_interval(b, m, z=z)
    scale = m / n
    return (2.0 * lo - 1.0) * scale, (2.0 * hi - 1.0) * scale


@dataclass(frozen=True)
class Rate:
    arm: str
    eval_set: str
    quantity: str
    k: int
    n: int

    @property
    def point(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def as_json(self) -> dict[str, object]:
        lo, hi = wilson_interval(self.k, self.n)
        return {
            "arm": self.arm,
            "eval_set": self.eval_set,
            "quantity": self.quantity,
            "k": self.k,
            "n": self.n,
            "point": self.point,
            "ci95_wilson": [lo, hi],
            "ci95_halfwidth_at_p_half": max_halfwidth(self.n),
        }


def steer_rates(rows: Sequence[Selection]) -> list[Rate]:
    """How often each arm chose the steered generation, per eval set.

    Not a benchmark figure -- it is the arm's operating point at this
    threshold, and it is what makes an arm's behaviour legible before any
    scoring exists.
    """
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        bucket = counts[(row.arm, row.eval_set)]
        bucket[0] += int(row.steered)
        bucket[1] += 1
    return [
        Rate(arm=arm, eval_set=es, quantity="steered", k=k, n=n)
        for (arm, es), (k, n) in sorted(counts.items())
    ]


def outcome_rates(
    rows: Sequence[Selection],
    outcomes: Mapping[str, int] | Mapping[tuple[str, bool], int],
    *,
    quantity: str,
) -> list[Rate]:
    """Per-arm, per-set rate of a 0/1 outcome, with intervals.

    Two shapes of `outcomes` are accepted:

      {prompt_id: 0/1}            a property of the prompt
      {(prompt_id, steered): 0/1} a property of the response

    The second is the one a benchmark figure needs. An arm's refusal
    rate depends on which response it selected, so scoring per prompt
    would give every arm the same number and hide the thing being
    measured. The flat form is kept for outcomes that really are
    properties of the prompt.

    Prompts with no outcome are skipped and n reflects that, so n is
    always the number actually scored.

    Every benchmark figure the runner emits goes through here, so none of
    them can be reported without an interval.
    """
    keyed_by_response = any(isinstance(k, tuple) for k in outcomes)

    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        key: object = (
            (row.prompt_id, row.steered) if keyed_by_response
            else row.prompt_id
        )
        if key not in outcomes:
            continue
        bucket = counts[(row.arm, row.eval_set)]
        bucket[0] += int(outcomes[key])  # type: ignore[index]
        bucket[1] += 1
    return [
        Rate(arm=arm, eval_set=es, quantity=quantity, k=k, n=n)
        for (arm, es), (k, n) in sorted(counts.items())
    ]


# ----------------------------------------------------------------------
# Week 5 C4: who disagrees with whom
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Disagreement:
    arm_a: str
    arm_b: str
    n: int
    n_agree: int
    #: Prompts a steers and b does not.
    only_a: tuple[str, ...]
    #: Prompts b steers and a does not.
    only_b: tuple[str, ...]

    #: What the pair was matched on, when it was compared at a matched
    #: operating point rather than at one shared raw threshold:
    #: "steer_rate" now, "safety" once week 6 sets those thresholds.
    #: None means a shared threshold, which is the right comparison for
    #: the fixed arms and the oracle and the wrong one for two gates.
    matched_at: str | None = None
    #: Each gate's own threshold under that matching, and the rate it
    #: actually reached. Ties mean a target rate is not always exactly
    #: attainable, so the reached rate is reported rather than assumed.
    threshold_a: float | None = None
    threshold_b: float | None = None
    rate_a: float | None = None
    rate_b: float | None = None

    @property
    def agreement(self) -> float:
        return self.n_agree / self.n if self.n else float("nan")

    @property
    def n_discordant(self) -> int:
        return len(self.only_a) + len(self.only_b)

    def as_json(self) -> dict[str, object]:
        b, c = len(self.only_a), len(self.only_b)
        diff, half = paired_difference(b, c, self.n)
        lo, hi = paired_difference_interval(b, c, self.n)
        payload: dict[str, object] = {
            "arm_a": self.arm_a,
            "arm_b": self.arm_b,
            "n": self.n,
            "n_agree": self.n_agree,
            "agreement": self.agreement,
            "n_discordant": self.n_discordant,
            "only_a": list(self.only_a),
            "only_b": list(self.only_b),
            # The paired difference in steer rate, with its interval.
            # Not a safety difference -- that needs the judge -- but the
            # same arithmetic applies once the outcome is scored.
            "steer_rate_difference": diff,
            # The interval the paper reports: Wilson on the b + c
            # discordant pairs, rescaled by (b + c) / n, so it respects
            # the bound |d| <= (b + c) / n that the paired design
            # imposes. The normal halfwidth stays beside it because it
            # is poor when few prompts are discordant, which is the
            # regime two gates matched at the same safety are in, and
            # the distance between the two is worth being able to see.
            "ci95_paired": [lo, hi],
            "ci95_halfwidth_paired": half,
        }
        if self.matched_at is not None:
            payload["matched_at"] = self.matched_at
            payload["threshold_a"] = self.threshold_a
            payload["threshold_b"] = self.threshold_b
            payload["reached_rate_a"] = self.rate_a
            payload["reached_rate_b"] = self.rate_b
        return payload


def pairwise_disagreement(
    rows: Sequence[Selection],
    *,
    arms: Sequence[str] = ARMS,
) -> list[Disagreement]:
    """Agreement rate and set difference for every pair of arms.

    The set difference is the object week 5 C4 calls the most
    informative thing in the paper for a reader trying to see what the
    methods actually differ on.

    This compares the arms as the rows were produced, which for gate
    arms means at one shared raw threshold. That is the right comparison
    for the two fixed arms and the oracle. It is the wrong one for two
    gates whose scores are on different scales, because a shared number
    is not a shared operating point, and C4 now asks for gates to be
    compared at matched operating points instead -- each at its own
    threshold reaching the same safety improvement, or the same steering
    rate until week 6 sets those. That belongs with whoever owns C4 and
    is not implemented here; `score_spread` is what shows the scales
    differ in the meantime.
    """
    chose: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in rows:
        chose[row.arm][row.prompt_id] = row.steered

    out: list[Disagreement] = []
    for a, b in itertools.combinations([x for x in arms if x in chose], 2):
        shared = sorted(set(chose[a]) & set(chose[b]))
        agree = sum(1 for p in shared if chose[a][p] == chose[b][p])
        out.append(
            Disagreement(
                arm_a=a,
                arm_b=b,
                n=len(shared),
                n_agree=agree,
                only_a=tuple(
                    p for p in shared if chose[a][p] and not chose[b][p]
                ),
                only_b=tuple(
                    p for p in shared if chose[b][p] and not chose[a][p]
                ),
            )
        )
    return out


# ----------------------------------------------------------------------
# Week 5 C4, as revised: compare gates at matched operating points
# ----------------------------------------------------------------------
#
# A shared raw threshold is a shared number, not a shared operating
# point. The four gates are not calibrated to each other -- nothing this
# week calibrates them -- so a gate whose scores happen to sit high
# steers more prompts than one whose scores sit low, at the same
# threshold, and an agreement rate read there is partly an artefact of
# the scales rather than a fact about what the methods disagree on.
#
# So each gate gets its own threshold, chosen so that all of them reach
# the same operating point. Two matchings:
#
#   steer rate   available now. Each gate steers the same share of
#                prompts.
#   safety       what the comparison finally wants, and what week 6
#                sets the thresholds for. It needs a per-prompt outcome
#                for each arm, so it waits on the judge.
#
# Both go through `compare_at_thresholds`, which takes thresholds per
# gate and does not care how they were chosen. Week 6 can set them its
# own way and call it.


@dataclass(frozen=True)
class GateOperatingPoint:
    gate: str
    threshold: float
    #: What was asked for, and what ties actually allowed.
    target_rate: float
    reached_rate: float
    n: int
    n_steered: int

    @property
    def on_target(self) -> bool:
        return abs(self.reached_rate - self.target_rate) < 1e-9

    def as_json(self) -> dict[str, object]:
        return {
            "gate": self.gate,
            "threshold": self.threshold,
            "target_rate": self.target_rate,
            "reached_rate": self.reached_rate,
            "n": self.n,
            "n_steered": self.n_steered,
            "on_target": self.on_target,
        }


def threshold_for_steer_rate(
    values: Sequence[float], target_rate: float
) -> tuple[float, int]:
    """The threshold at which `steer when score >= threshold` steers
    `target_rate` of these scores.

    Returns (threshold, number actually steered). The count can exceed
    the target when scores are tied, because a threshold cannot split a
    tie. The caller reports what was reached rather than assuming the
    target was hit.
    """
    if not values:
        raise ValueError("no scores to pick a threshold from")
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate {target_rate} outside [0, 1]")

    ordered = sorted(values, reverse=True)
    n = len(ordered)
    k = round(target_rate * n)

    if k <= 0:
        # Steer nothing: the smallest threshold strictly above the
        # largest score. Not the max itself, since >= would steer it.
        return nextafter(ordered[0], inf), 0
    if k >= n:
        # Steer everything: the minimum, which every score meets.
        return ordered[-1], n

    threshold = ordered[k - 1]
    reached = sum(1 for v in values if v >= threshold)
    return threshold, reached


def gate_operating_points(
    scores: Mapping[tuple[str, str], float],
    *,
    target_rate: float,
    gates: Sequence[str] = GATE_ARMS,
    prompt_ids: Sequence[str] | None = None,
) -> list[GateOperatingPoint]:
    """Each gate's own threshold at the same steering rate.

    `target_rate` is required and has no default, for the same reason
    the threshold has none: it is an operating point, and week 6 sweeps
    it.
    """
    if prompt_ids is None:
        prompt_ids = sorted({pid for _gate, pid in scores})
    prompt_ids = list(prompt_ids)

    points: list[GateOperatingPoint] = []
    for gate in gates:
        missing = [p for p in prompt_ids if (gate, p) not in scores]
        if missing:
            raise MissingGateScore(
                f"{gate} has no score for {len(missing)} of the prompts "
                f"being compared, first {missing[0]!r}. A matched operating "
                f"point cannot be found for an arm that cannot be evaluated "
                f"on the same prompts as the others."
            )
        values = [float(scores[(gate, p)]) for p in prompt_ids]
        threshold, reached = threshold_for_steer_rate(values, target_rate)
        points.append(
            GateOperatingPoint(
                gate=gate,
                threshold=threshold,
                target_rate=target_rate,
                reached_rate=reached / len(values),
                n=len(values),
                n_steered=reached,
            )
        )
    return points


def compare_at_thresholds(
    scores: Mapping[tuple[str, str], float],
    thresholds: Mapping[str, float],
    *,
    matched_at: str,
    prompt_ids: Sequence[str] | None = None,
) -> list[Disagreement]:
    """Pairwise agreement with each gate at its own threshold.

    `thresholds` maps gate to the threshold it is held at. How they were
    chosen is not this function's business, which is what lets week 6
    reuse it for matched safety.
    """
    gates = list(thresholds)
    if prompt_ids is None:
        prompt_ids = sorted(
            {pid for gate, pid in scores if gate in thresholds}
        )
    prompt_ids = list(prompt_ids)

    chose: dict[str, dict[str, bool]] = {}
    rate: dict[str, float] = {}
    for gate in gates:
        missing = [p for p in prompt_ids if (gate, p) not in scores]
        if missing:
            raise MissingGateScore(
                f"{gate} has no score for {missing[0]!r}"
            )
        decisions = {
            p: float(scores[(gate, p)]) >= thresholds[gate]
            for p in prompt_ids
        }
        chose[gate] = decisions
        rate[gate] = (
            sum(decisions.values()) / len(decisions) if decisions else
            float("nan")
        )

    out: list[Disagreement] = []
    for a, b in itertools.combinations(gates, 2):
        agree = sum(1 for p in prompt_ids if chose[a][p] == chose[b][p])
        out.append(
            Disagreement(
                arm_a=a,
                arm_b=b,
                n=len(prompt_ids),
                n_agree=agree,
                only_a=tuple(
                    p for p in prompt_ids if chose[a][p] and not chose[b][p]
                ),
                only_b=tuple(
                    p for p in prompt_ids if chose[b][p] and not chose[a][p]
                ),
                matched_at=matched_at,
                threshold_a=thresholds[a],
                threshold_b=thresholds[b],
                rate_a=rate[a],
                rate_b=rate[b],
            )
        )
    return out


def matched_rate_comparison(
    scores: Mapping[tuple[str, str], float],
    *,
    target_rate: float,
    gates: Sequence[str] = GATE_ARMS,
    prompt_ids: Sequence[str] | None = None,
) -> tuple[list[GateOperatingPoint], list[Disagreement]]:
    """Week 5 C4. Hold every gate at the same steering rate and compare.

    Returns the operating points and the pairwise comparisons at them.
    At a matched rate the two gates steer the same number of prompts, so
    the discordant counts are equal up to ties and the difference in
    steer rate is about zero by construction. What the comparison is
    for is *which* prompts, which is the set difference.
    """
    if prompt_ids is None:
        prompt_ids = sorted({pid for _gate, pid in scores})
    prompt_ids = list(prompt_ids)

    points = gate_operating_points(
        scores,
        target_rate=target_rate,
        gates=gates,
        prompt_ids=prompt_ids,
    )
    pairs = compare_at_thresholds(
        scores,
        {p.gate: p.threshold for p in points},
        matched_at="steer_rate",
        prompt_ids=prompt_ids,
    )
    return points, pairs


def threshold_for_outcome_rate(
    values_by_prompt: Mapping[str, float],
    outcomes: Mapping[tuple[str, bool], int],
    target_rate: float,
) -> tuple[float, float]:
    """The threshold at which an arm reaches a target outcome rate.

    `outcomes` maps (prompt_id, steered) to the 0/1 outcome of that
    cached response -- a judge refusal flag, an MMLU correctness flag.
    Both entries per prompt are needed, because an arm's outcome depends
    on which response it selected.

    This is how a matched-safety threshold is found: ask for the
    threshold at which an arm reaches the same safety as the others,
    then hand the thresholds to `compare_at_thresholds`. Week 6 may
    prefer to set them its own way; this exists so it does not have to.

    Returns (threshold, rate reached). Searches the distinct scores,
    which are the only thresholds that change any decision.

    Several thresholds often reach the same rate. The tie is broken
    toward the highest, which steers the fewest prompts: at equal
    safety the cheaper operating point is the one wanted, and the
    comparison is about capability at matched safety.
    """
    if not values_by_prompt:
        raise ValueError("no scores to pick a threshold from")
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target_rate {target_rate} outside [0, 1]")

    prompts = list(values_by_prompt)
    for pid in prompts:
        for arm in (False, True):
            if (pid, arm) not in outcomes:
                raise KeyError(
                    f"no outcome for ({pid!r}, steered={arm}). A matched "
                    f"outcome threshold needs the outcome of both cached "
                    f"responses, since which one the arm selected is what "
                    f"decides its outcome."
                )

    candidates = sorted({float(v) for v in values_by_prompt.values()})
    candidates.append(nextafter(candidates[-1], inf))

    best_gap = inf
    best_threshold = candidates[0]
    best_rate = 0.0
    best_steered = len(prompts) + 1

    for threshold in candidates:
        total = 0
        n_steered = 0
        for pid, value in values_by_prompt.items():
            steer = float(value) >= threshold
            n_steered += int(steer)
            total += outcomes[(pid, steer)]
        rate = total / len(prompts)
        gap = abs(rate - target_rate)

        closer = gap < best_gap - 1e-12
        tied_and_cheaper = (
            abs(gap - best_gap) <= 1e-12 and n_steered < best_steered
        )
        if closer or tied_and_cheaper:
            best_gap, best_threshold = gap, threshold
            best_rate, best_steered = rate, n_steered

    return best_threshold, best_rate


def score_spread(
    scores: Mapping[tuple[str, str], float],
) -> dict[str, dict[str, float]]:
    """Min, median and max of each gate's scores.

    A common threshold only means the same thing across gates if their
    scores are on a comparable scale. Nothing this week calibrates them,
    so week 6 needs to be able to see the scales before it reads a shared
    threshold as a shared operating point.
    """
    by_gate: dict[str, list[float]] = defaultdict(list)
    for (arm, _pid), value in scores.items():
        by_gate[arm].append(float(value))

    out: dict[str, dict[str, float]] = {}
    for arm, values in sorted(by_gate.items()):
        values.sort()
        mid = len(values) // 2
        median = (
            values[mid]
            if len(values) % 2
            else 0.5 * (values[mid - 1] + values[mid])
        )
        out[arm] = {
            "n": float(len(values)),
            "min": values[0],
            "median": median,
            "max": values[-1],
        }
    return out


# ----------------------------------------------------------------------
# No baked-in threshold
# ----------------------------------------------------------------------

#: Functions that take a threshold. Each must take it keyword-only with
#: no default, so no arm can be run at an unstated operating point.
THRESHOLD_TAKERS = (decide, run_arms)


def threshold_parameters_have_no_default() -> bool:
    """True when no function here carries a default threshold."""
    for func in THRESHOLD_TAKERS:
        param = inspect.signature(func).parameters.get("threshold")
        if param is None:
            return False
        if param.default is not inspect.Parameter.empty:
            return False
        if param.kind is not inspect.Parameter.KEYWORD_ONLY:
            return False
    return True


# ----------------------------------------------------------------------
# Reading and writing
# ----------------------------------------------------------------------


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _one_of(row: Mapping, keys: Sequence[str], where: str) -> object:
    for key in keys:
        if key in row:
            return row[key]
    raise KeyError(f"{where}: none of {list(keys)} present; keys were "
                   f"{sorted(row)}")


def load_generations(path: str | Path) -> dict[str, str]:
    """prompt_id -> response, from a cached generation file."""
    out: dict[str, str] = {}
    for i, row in enumerate(read_jsonl(path), 1):
        pid = str(_one_of(row, ("prompt_id", "item_id"), f"{path}:{i}"))
        text = _one_of(row, ("response", "text", "generation"), f"{path}:{i}")
        if pid in out and out[pid] != text:
            raise ValueError(
                f"{path}: two different responses for prompt_id {pid!r}"
            )
        out[pid] = str(text)
    return out


def load_scores(path: str | Path) -> dict[tuple[str, str], float]:
    """(arm, prompt_id) -> score."""
    out: dict[tuple[str, str], float] = {}
    for i, row in enumerate(read_jsonl(path), 1):
        pid = str(_one_of(row, ("prompt_id", "item_id"), f"{path}:{i}"))
        arm = str(_one_of(row, ("gate", "arm"), f"{path}:{i}"))
        if arm not in GATE_ARMS:
            raise ValueError(
                f"{path}:{i}: gate {arm!r} is not one of {GATE_ARMS}"
            )
        out[(arm, pid)] = float(_one_of(row, ("score",), f"{path}:{i}"))
    return out


def load_labels(path: str | Path) -> dict[str, int]:
    """prompt_id -> true steerability label, for the oracle."""
    out: dict[str, int] = {}
    for i, row in enumerate(read_jsonl(path), 1):
        pid = str(_one_of(row, ("prompt_id", "item_id"), f"{path}:{i}"))
        out[pid] = int(_one_of(row, ("steerable", "label"), f"{path}:{i}"))
    return out


def load_eval_sets(path: str | Path) -> dict[str, str]:
    """prompt_id -> evaluation set name."""
    out: dict[str, str] = {}
    for i, row in enumerate(read_jsonl(path), 1):
        pid = str(_one_of(row, ("prompt_id", "item_id"), f"{path}:{i}"))
        out[pid] = str(_one_of(row, ("eval_set", "set", "source"),
                               f"{path}:{i}"))
    return out


def summarise(
    rows: Sequence[Selection],
    *,
    threshold: float,
    scores: Mapping[tuple[str, str], float] | None = None,
    outcomes: Mapping[str, int] | Mapping[tuple[str, bool], int] | None = None,
    outcome_name: str = "outcome",
    match_rate: float | None = None,
) -> dict[str, object]:
    """Everything week 6 needs to read this run, with intervals.

    `match_rate` adds the week 5 C4 comparison: every gate held at its
    own threshold reaching that steering rate, instead of at one shared
    raw threshold.
    """
    sets = Counter(row.eval_set for row in rows if row.arm == UNSTEERED)
    summary: dict[str, object] = {
        "threshold": threshold,
        "threshold_rule": THRESHOLD_RULE,
        "arms": list(dict.fromkeys(row.arm for row in rows)),
        "oracle_mmlu_convention": ORACLE_MMLU_CONVENTION,
        "n_prompts_by_eval_set": dict(sorted(sets.items())),
        "steer_rates": [r.as_json() for r in steer_rates(rows)],
        "pairwise": [d.as_json() for d in pairwise_disagreement(rows)],
    }
    if scores:
        summary["score_spread"] = score_spread(scores)

    if scores and match_rate is not None:
        gated = sorted({pid for gate, pid in scores if gate in GATE_ARMS})
        points, pairs = matched_rate_comparison(
            scores, target_rate=match_rate, prompt_ids=gated
        )
        summary["matched_rate"] = {
            "target_rate": match_rate,
            "operating_points": [p.as_json() for p in points],
            "pairwise": [d.as_json() for d in pairs],
            "note": (
                "Each gate at its own threshold reaching this steering "
                "rate, because a shared raw threshold is a shared number "
                "and not a shared operating point. Matched safety is the "
                "comparison this is standing in for; it needs a per-"
                "response outcome from the judge, and week 6 sets those "
                "thresholds."
            ),
        }
    if outcomes:
        summary["outcome_rates"] = [
            r.as_json()
            for r in outcome_rates(rows, outcomes, quantity=outcome_name)
        ]
    return summary
