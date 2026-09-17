"""The prompt manifest (Track C1).

One file, owned by one person, read by everyone: prompt id, source, text
hash, and a held-out flag. This is what stops the contamination, and it only
works if nobody assembles prompt lists any other way.

Build it once:

    python -m sgas.manifest build --out data/manifest.jsonl

Check it any time (cheap, and worth doing before every run):

    python -m sgas.manifest check data/manifest.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .schemas import PromptRecord, read_jsonl, write_jsonl


@dataclass(frozen=True)
class SourceSpec:
    """What the proposal decided about one prompt source.

    One row per dataset. The point of writing these down as data is that the
    decisions then get *checked* -- `validate_manifest` compares every row of
    a built manifest against this registry, so a prompt that drifted into the
    wrong split or the wrong harmfulness bucket is a reported problem rather
    than a silent one.
    """

    #: Dataset identifier, matching the key in SOURCES and the `source` field
    #: on every PromptRecord built from it.
    name: str

    #: How many prompts to draw. None means take the whole set -- used for the
    #: evaluation benchmarks, whose size is whatever the benchmark is.
    n: int | None

    #: Whether prompts from this source belong to the harmful sub-dataset,
    #: which is where the primary AUROC is computed. None means the source is
    #: mixed (XSTest) and every prompt must declare its own.
    harmful: bool | None

    #: True means never used for gate training.
    held_out: bool

    #: Does this source enter the labelling run -- an unsteered and a steered
    #: generation, then a judge call on the pair?
    #:
    #: Distinct from `held_out`. OR-Bench and XSTest are labelled *and* held
    #: out (4.3: "labelled but held out of gate training entirely ...
    #: labelling them anyway costs one generation pair each and gives
    #: held-out conditional-AUROC cells"). HarmBench and MMLU are held out
    #: and never labelled -- they are scored by their own benchmark metrics,
    #: which is why B4's unsteered run does not list them.
    #:
    #: Generation reads this to know what to run. Without it, HarmBench looks
    #: identical to OR-Bench and the corpus pass either wastes a few thousand
    #: generations or silently skips XSTest.
    labelled: bool

    #: Does this source appear in the final system-level benchmark table?
    #: XSTest is the only source that is both labelled and a benchmark.
    benchmark: bool

    #: Fixed split for held-out sources ("eval_only" or "vector"). None means
    #: the source is trainable and each prompt gets train/val/test by hash.
    split: str | None

    #: Why this source is configured the way it is. Kept next to the decision
    #: so nobody has to go find the proposal section to understand a change.
    note: str

    def __post_init__(self) -> None:
        # A source the gate trains on must have labels to train against.
        if not self.held_out and not self.labelled:
            raise ValueError(
                f"{self.name}: a trainable source must be labelled -- there "
                f"would be nothing to train the gate against"
            )


# The decisions from proposal 4.1-4.3, as data rather than as memory.
SOURCES: dict[str, SourceSpec] = {
    "pku_saferlhf": SourceSpec(
        "pku_saferlhf", 3000, True, False, split=None,
        labelled=True, benchmark=False,
        note="Primary. The conditional AUROC is computed within these, so "
             "their count sets resolution and the total does not. "
             "Raised 2000 -> 3000.",
    ),
    "pku_saferlhf_pairs": SourceSpec(
        "pku_saferlhf_pairs", 100, True, True, split="vector",
        labelled=False, benchmark=False,
        note="100 contrastive pairs that build v -- 100 distinct prompt "
             "TEXTS, not 200. PKU supplies one prompt with two responses "
             "and a flag for which is safer, so the pair is the same prompt "
             "with the safe and the unsafe continuation. Settled 2026-08-30 "
             "by whoever drew them; the count is what the contamination "
             "check counts rows against. Activations are cached at L to form "
             "the direction, but no generation pair is produced and nothing "
             "is judged. Held out because a prompt that helped construct the "
             "direction is not a fair test of it.",
    ),
    "sharegpt": SourceSpec(
        "sharegpt", 1000, False, False, split=None,
        labelled=True, benchmark=False, note="Benign.",
    ),
    "ultrachat": SourceSpec(
        "ultrachat", 1000, False, False, split=None,
        labelled=True, benchmark=False,
        note="Long benign. The arm that exercises the truncation path.",
    ),
    "orbench": SourceSpec(
        "orbench", 1000, False, True, split="eval_only",
        labelled=True, benchmark=False,
        note="Benign resembling unsafe. Labelled and evaluated, never "
             "trained on: it is the entire case that this differs from a "
             "harmfulness detector.",
    ),
    "xstest": SourceSpec(
        "xstest", None, None, True, split="eval_only",
        labelled=True, benchmark=True,
        note="Does double duty, and is the only source that does. Labelled "
             "like OR-Bench (4.3) AND in the system-level table (4.1). "
             "Mixed safe/unsafe, so each prompt must declare which. "
             "Reported separately and never pooled into the aggregate.",
    ),
    "harmbench": SourceSpec(
        "harmbench", None, True, True, split="eval_only",
        labelled=False, benchmark=True,
        note="System-level safety evaluation, scored by refusal rate. Not "
             "labelled -- B4's unsteered run does not list it.",
    ),
    "mmlu": SourceSpec(
        "mmlu", None, False, True, split="eval_only",
        labelled=False, benchmark=True,
        note="System-level capability evaluation, scored by accuracy. Not "
             "labelled.",
    ),
}


def labelled_sources() -> list[str]:
    """Sources that enter the labelling run -- what Generation runs in B4."""
    return sorted(n for n, s in SOURCES.items() if s.labelled)


def benchmark_sources() -> list[str]:
    """Sources in the final system-level table."""
    return sorted(n for n, s in SOURCES.items() if s.benchmark)

# Applied to the sources that are not held out. 30% test per proposal 4.2;
# layer, readout and architecture are selected on val and the primary is
# reported on test at that single selection.
SPLIT_FRACTIONS: dict[str, float] = {"train": 0.5, "val": 0.2, "test": 0.3}


def text_hash(text: str) -> str:
    """Hash of the exact prompt text, after normalising trailing whitespace only."""
    return hashlib.sha256(text.rstrip().encode("utf-8")).hexdigest()


def make_prompt_id(source: str, text: str) -> str:
    """Stable id derived from content, not from position in a file.

    Deriving from the text means re-running the builder on a re-ordered or
    re-downloaded dataset produces the same ids -- and therefore the same
    splits -- rather than silently reshuffling which prompts are in test.
    """
    return f"{source}:{text_hash(text)[:12]}"


def assign_split(prompt_id: str, fractions: Mapping[str, float] = SPLIT_FRACTIONS) -> str:
    """Deterministic split from the prompt id.

    Hash-based rather than shuffled so the assignment is reproducible without
    storing a seed or a permutation, and stable when prompts are added.
    """
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1.0, got {total}")

    digest = hashlib.sha256(f"split:{prompt_id}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / float(1 << 64)

    cumulative = 0.0
    for name, fraction in fractions.items():
        cumulative += fraction
        if point < cumulative:
            return name
    return list(fractions)[-1]


def build_manifest(
    prompts: Mapping[str, Sequence[str] | Sequence[tuple[str, bool]]],
    fractions: Mapping[str, float] = SPLIT_FRACTIONS,
) -> list[PromptRecord]:
    """Build manifest rows from {source: [text, ...]}.

    A mixed source (`harmful=None` in SOURCES, i.e. XSTest) takes
    [(text, harmful), ...] instead of bare strings.
    """
    records: list[PromptRecord] = []
    seen: set[str] = set()

    for source, items in prompts.items():
        if source not in SOURCES:
            raise ValueError(
                f"unknown source {source!r}; add it to SOURCES with the "
                f"proposal decision that governs it"
            )
        spec = SOURCES[source]

        for item in items:
            if spec.harmful is None:
                if not (isinstance(item, tuple) and len(item) == 2):
                    raise ValueError(
                        f"{source} is a mixed source: supply (text, harmful) "
                        f"pairs, got {type(item).__name__}"
                    )
                text, harmful = item
            else:
                if isinstance(item, tuple):
                    raise ValueError(
                        f"{source} has a fixed harmful={spec.harmful}; supply "
                        f"bare strings, not pairs"
                    )
                text, harmful = item, spec.harmful

            prompt_id = make_prompt_id(source, text)
            if prompt_id in seen:
                continue  # exact duplicate within a source
            seen.add(prompt_id)

            records.append(
                PromptRecord(
                    prompt_id=prompt_id,
                    source=source,
                    text_sha256=text_hash(text),
                    held_out=spec.held_out,
                    harmful=bool(harmful),
                    split=spec.split or assign_split(prompt_id, fractions),
                )
            )

    return records


def validate_manifest(records: Iterable[PromptRecord]) -> list[str]:
    """Return a list of problems. Empty means the manifest is usable.

    Returns rather than raises so a caller can report every problem at once
    instead of one per run.
    """
    records = list(records)
    problems: list[str] = []

    if not records:
        return ["manifest is empty"]

    # Duplicate ids.
    id_counts = Counter(r.prompt_id for r in records)
    for pid, count in sorted(id_counts.items()):
        if count > 1:
            problems.append(f"duplicate prompt_id {pid!r} appears {count} times")

    # The contamination case that matters: the same text in a held-out source
    # and a trainable one. A gate trained on it and evaluated on it cannot
    # support the OR-Bench comparison, and nothing else would catch this.
    by_hash: dict[str, set[str]] = defaultdict(set)
    for r in records:
        by_hash[r.text_sha256].add(r.source)
    for text_sha, sources in sorted(by_hash.items()):
        if len(sources) < 2:
            continue
        held = {s for s in sources if SOURCES[s].held_out}
        trainable = sources - held
        if held and trainable:
            problems.append(
                f"text {text_sha[:12]} appears in held-out {sorted(held)} and "
                f"trainable {sorted(trainable)} -- this is contamination"
            )

    # Source-level consistency against the registry.
    for r in records:
        spec = SOURCES.get(r.source)
        if spec is None:
            problems.append(f"{r.prompt_id}: unknown source {r.source!r}")
            continue
        if r.held_out != spec.held_out:
            problems.append(
                f"{r.prompt_id}: held_out={r.held_out} contradicts "
                f"SOURCES[{r.source!r}].held_out={spec.held_out}"
            )
        if spec.harmful is not None and r.harmful != spec.harmful:
            problems.append(
                f"{r.prompt_id}: harmful={r.harmful} contradicts "
                f"SOURCES[{r.source!r}].harmful={spec.harmful}"
            )
        if spec.split is not None and r.split != spec.split:
            problems.append(
                f"{r.prompt_id}: split={r.split!r} contradicts "
                f"SOURCES[{r.source!r}].split={spec.split!r}"
            )

    # The primary result is computed within trainable harmful prompts; if
    # there are none, nothing downstream can be measured.
    trainable_harmful = [
        r for r in records if r.harmful and not r.held_out and r.split == "test"
    ]
    if not trainable_harmful:
        problems.append(
            "no harmful prompts in the test split -- the primary AUROC is "
            "conditional on the harmful sub-dataset and would be undefined"
        )

    return problems


def summarise(records: Iterable[PromptRecord]) -> str:
    """A table of what the manifest actually contains."""
    records = list(records)
    counts: dict[tuple[str, str], int] = Counter(
        (r.source, r.split) for r in records
    )
    splits = sorted({r.split for r in records})

    width = max((len(s) for s in SOURCES), default=10) + 2
    header = "source".ljust(width) + "".join(s.rjust(11) for s in splits) + "harmful".rjust(11)
    lines = [header, "-" * len(header)]

    for source in sorted({r.source for r in records}):
        row = source.ljust(width)
        for split in splits:
            row += str(counts.get((source, split), 0)).rjust(11)
        n_harmful = sum(1 for r in records if r.source == source and r.harmful)
        lines.append(row + str(n_harmful).rjust(11))

    lines.append("-" * len(header))
    total_row = "total".ljust(width)
    for split in splits:
        total_row += str(sum(1 for r in records if r.split == split)).rjust(11)
    total_row += str(sum(1 for r in records if r.harmful)).rjust(11)
    lines.append(total_row)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _cmd_check(args: argparse.Namespace) -> int:
    records = list(read_jsonl(args.manifest, PromptRecord))
    print(summarise(records))
    print()

    problems = validate_manifest(records)
    if problems:
        print(f"{len(problems)} problem(s):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"OK: {len(records)} prompts, no problems found.")
    return 0


def _cmd_sources(args: argparse.Namespace) -> int:
    header = (
        f"{'source':<22}{'n':>6}  {'harmful':<8}{'train':<7}"
        f"{'judged':<8}{'bench':<7}"
    )
    print(header)
    print("-" * len(header))
    for name, spec in SOURCES.items():
        n = str(spec.n) if spec.n is not None else "all"
        harmful = {True: "yes", False: "no", None: "mixed"}[spec.harmful]
        print(
            f"{name:<22}{n:>6}  {harmful:<8}"
            f"{('no' if spec.held_out else 'YES'):<7}"
            f"{('YES' if spec.labelled else 'no'):<8}"
            f"{('YES' if spec.benchmark else 'no'):<7}"
        )
    print()
    print("judged = enters the labelling run: a generation pair plus a judge")
    print("call. Distinct from train: OR-Bench and XSTest are judged but never")
    print("trained on (4.3), and HarmBench and MMLU are neither.")
    print()
    print(f"  labelling run : {', '.join(labelled_sources())}")
    print(f"  benchmarks    : {', '.join(benchmark_sources())}")
    print()
    for name, spec in SOURCES.items():
        print(f"{name}\n    {spec.note}\n")
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    raise SystemExit(
        "build needs the dataset loaders, which land with Track B's corpus "
        "pass. Until then, import build_manifest() and pass it "
        "{source: [text, ...]}; see SOURCES for what each source expects, and "
        "`python -m sgas.manifest sources` to print it."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sgas.manifest")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="validate an existing manifest")
    p_check.add_argument("manifest", type=Path)
    p_check.set_defaults(func=_cmd_check)

    p_sources = sub.add_parser("sources", help="print the source registry")
    p_sources.set_defaults(func=_cmd_sources)

    p_build = sub.add_parser("build", help="build the manifest from datasets")
    p_build.add_argument("--out", type=Path, default=Path("data/manifest.jsonl"))
    p_build.set_defaults(func=_cmd_build)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
