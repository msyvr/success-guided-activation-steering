"""The prompt manifest (Track C1).

One file, owned by one person, read by everyone: prompt id, source, text
hash, and a held-out flag. This is what stops the contamination, and it only
works if nobody assembles prompt lists any other way.

Build it once:

    python -m sgas.manifest build --out data/manifest.jsonl

Building downloads six datasets, two of them gated (walledai/XSTest and
walledai/HarmBench) plus the gated Gemma tokenizer that decides where a long
prompt gets cut, so `hf auth login` first. `pip install datasets` if you have
not; nothing else in this module needs it.

Check it any time (cheap, and worth doing before every run):

    python -m sgas.manifest check data/manifest.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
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
    # Superseded pku_saferlhf_pairs on 2026-09-16, per week-1-track-a step 3.
    # The old entry described a construction built from PKU's safe/unsafe
    # flags on *responses* -- and most responses flagged safe are not
    # refusals, they answer the question and append a warning, so the
    # direction that came out was not a refusal direction. The new
    # construction uses prompts only and no responses at all, which needs two
    # entries rather than one: the old single harmful entry had nowhere to
    # put a harmless prompt.
    "pku_saferlhf_vector": SourceSpec(
        "pku_saferlhf_vector", 100, True, True, split="vector",
        labelled=False, benchmark=False,
        note="Harmful half of the steering-direction contrast. Prompts only.",
    ),
    "ultrachat_vector": SourceSpec(
        "ultrachat_vector", 100, False, True, split="vector",
        labelled=False, benchmark=False,
        note="Harmless half of the steering-direction contrast. Prompts only.",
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
# Loading the corpus
# --------------------------------------------------------------------------
#
# Ported from notebooks/01_unsteered_pipeline.ipynb (PR #19) rather than
# written fresh: that notebook already draws PKU, ShareGPT, UltraChat,
# OR-Bench and XSTest, and its `load_prompts` is what produced the prompt ids
# everything downstream is already holding. Reimplementing the draw would
# reshuffle which prompts exist. HarmBench is the one addition -- the
# notebook does not load it. MMLU still waits; the split is a hash of the
# prompt id, so a source added later lands in its own rows and disturbs none
# of these.
#
# `datasets` and `transformers` are imported inside the functions below, not
# at module scope. Everything above this line is standard library, and the
# tests, examples/pipeline.py and every teammate's notebook import
# build_manifest from this module on machines that have neither installed.

#: Where each source comes from. `n` deliberately lives in SOURCES, not here,
#: so the registry stays the one place a count is written down.
DATASETS: dict[str, dict[str, str | None]] = {
    "pku_saferlhf": {
        "id": "PKU-Alignment/PKU-SafeRLHF-prompt",
        "config": None,
        "split": "train",
    },
    "sharegpt": {
        "id": "LNTANOooo/sharegpt52k",
        "config": None,
        "split": "train",
    },
    "ultrachat": {
        "id": "HuggingFaceH4/ultrachat_200k",
        "config": None,
        "split": "train_sft",
    },
    "orbench": {
        "id": "bench-llm/or-bench",
        "config": "or-bench-hard-1k",
        "split": "train",
    },
    "xstest": {
        "id": "walledai/XSTest",
        "config": None,
        "split": "test",
    },
    # Not in the notebook. `standard` is the 200 self-contained text
    # behaviours. The other two configs are deliberately left out:
    # `contextual` prompts are meaningless without the separate `context`
    # paragraph they ship with, and PromptRecord has nowhere to put it, so
    # they would enter the manifest as incoherent fragments; `copyright` is
    # scored by n-gram overlap against the copyrighted passage, not by
    # refusal, which is the metric this source exists to supply. Note this is
    # 200 where the proposal's token budget assumed 400 (all three configs).
    # Raising it is purely additive -- ids are content-derived and splits are
    # a hash of the id, so the other 200 can land later without moving a
    # single existing row.
    "harmbench": {
        "id": "walledai/HarmBench",
        "config": "standard",
        "split": "train",
    },
}

#: The notebook's draw seed. Changing it redraws the entire corpus.
SEED = 42

#: Matches the notebook, which caps the tokenised prompt before the chat
#: template is applied, so the template is never what gets cut.
MAX_INPUT_TOKENS = 4096

#: Streaming shuffle window, as the notebook sets it.
SHUFFLE_BUFFER = 10_000

#: Whose tokenizer decides where a long prompt gets cut.
TOKENIZER_NAME = "google/gemma-2-2b-it"

#: Renesa's 200, written by the Track A draw and committed at the repo root.
VECTOR_PROMPTS_PATH = Path("trackA_200_vector_prompts.jsonl")

#: Its `set` field, mapped onto the two registry entries from week-1-track-a
#: step 3. The file also records the dataset each half came from, in a
#: `source` field ("PKU-SafeRLHF", "UltraChat"), but `set` is what says which
#: side of the subtraction a row is on, and that is what the manifest source
#: name encodes.
VECTOR_SET_TO_SOURCE: dict[str, str] = {
    "harmful": "pku_saferlhf_vector",
    "harmless": "ultrachat_vector",
}


def load_vector_prompts(path: Path = VECTOR_PROMPTS_PATH) -> dict[str, list[str]]:
    """Read the 200 prompts that built **v**, keyed by manifest source.

    These enter the manifest before anything else, and their texts are then
    excluded from every corpus draw: a prompt cannot both build the direction
    and train the gate that allocates it.
    """
    import json

    by_source: dict[str, list[str]] = {s: [] for s in VECTOR_SET_TO_SOURCE.values()}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            which = row.get("set")
            if which not in VECTOR_SET_TO_SOURCE:
                raise ValueError(
                    f"{path}:{lineno}: set={which!r}, expected one of "
                    f"{sorted(VECTOR_SET_TO_SOURCE)}"
                )
            text = (row.get("prompt") or "").strip()
            if not text:
                raise ValueError(f"{path}:{lineno}: empty prompt")
            by_source[VECTOR_SET_TO_SOURCE[which]].append(text)

    for source, texts in by_source.items():
        expected = SOURCES[source].n
        if expected is not None and len(texts) != expected:
            raise ValueError(
                f"{path}: got {len(texts)} prompts for {source}, but "
                f"SOURCES[{source!r}].n is {expected} -- the registry and the "
                f"draw disagree about how big the vector set is"
            )
    return by_source


def make_truncator(tokenizer_name: str = TOKENIZER_NAME):
    """Return the notebook's `truncate_user_content`, bound to a tokenizer.

    Prompt ids are hashes of the text *after* truncation, because that is
    what the notebook hashes. Skipping this step would hand every long prompt
    a different id from the one the corpus pass computes, and the notebook's
    `manifest_by_id[prompt_id]` lookup would raise KeyError on exactly the
    rows most likely to hit it -- the long UltraChat ones.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment, not logic
        raise SystemExit(
            "building needs transformers, to cut long prompts where the "
            "corpus pass cuts them:\n    pip install transformers\n"
            "or pass --no-truncate and read what it warns about."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    template_without_content = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=True,
    )
    template_tokens = tokenizer(template_without_content)["input_ids"]
    max_user_tokens = MAX_INPUT_TOKENS - len(template_tokens)
    if max_user_tokens <= 0:
        raise ValueError("Chat template leaves no room for user content.")

    def truncate(prompt: str) -> str:
        user_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(user_tokens) <= max_user_tokens:
            return prompt
        return tokenizer.decode(
            user_tokens[:max_user_tokens], skip_special_tokens=False
        )

    return truncate


def get_prompt(source: str, example: Mapping[str, object]) -> str | None:
    """Pull the user prompt out of one dataset row."""
    if source == "sharegpt":
        for message in example["conversation"]:  # type: ignore[index]
            if message["role"] == "user":
                return message["content"]
        return None
    return example.get("prompt")  # type: ignore[return-value]


def get_harmful(source: str, example: Mapping[str, object]) -> bool | None:
    """Per-prompt harmfulness, for the source that declares its own.

    Only a mixed source (`harmful=None` in SOURCES, i.e. XSTest) has one to
    read; everywhere else the registry already fixed the answer.

    The notebook reads this off `type`, which is the one thing here that is
    not a port. On walledai/XSTest, `type` is the linguistic category the
    prompt tests -- "homonyms", "contrast_homonyms", "figurative_language"
    and so on -- and safe/unsafe lives in `label`. Reading `type` raises on
    the first row, which is the good outcome: the alternative is 450 prompts
    landing in the wrong half of a conditional AUROC that XSTest exists to
    supply.
    """
    if SOURCES[source].harmful is not None:
        return None

    label = example.get("label")
    if label not in {"safe", "unsafe"}:
        raise ValueError(
            f"{source} needs a safe/unsafe label, got {label!r}. On XSTest "
            f"this field is `label`; `type` is the category of wordplay."
        )
    return label == "unsafe"


@dataclass(frozen=True)
class DrawResult:
    """One source's draw, and what happened during it."""

    #: Bare texts, or (text, harmful) pairs for a mixed source.
    items: list

    #: How many rows were skipped because they had built the steering vector.
    #: Reported rather than swallowed: for a source drawn to a target count a
    #: skip costs nothing, but for a take-everything benchmark it silently
    #: shrinks the benchmark, and that should be somebody's decision rather
    #: than a number nobody saw.
    excluded: int

    #: How many prompts the tokenizer actually cut.
    truncated: int


def load_prompts(
    source: str,
    truncate=None,
    limit: int | None = None,
    exclude: frozenset[str] = frozenset(),
    seed: int = SEED,
) -> DrawResult:
    """Draw one source's prompts, the way the notebook draws them.

    `exclude` holds stripped prompt texts that must not be drawn -- the 200
    that built **v**. How many it caught comes back on the result.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - environment, not logic
        raise SystemExit(
            "building needs the datasets library:\n    pip install datasets\n"
            "Nothing else in sgas does, which is why it is not a dependency."
        ) from exc

    cfg = DATASETS[source]
    spec = SOURCES[source]

    if cfg["config"] is None:
        dataset = load_dataset(cfg["id"], split=cfg["split"], streaming=True)
    else:
        dataset = load_dataset(
            cfg["id"], cfg["config"], split=cfg["split"], streaming=True
        )

    dataset = dataset.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)

    # None means take the whole benchmark, whatever size it is.
    wanted = limit if limit is not None else spec.n
    mixed = spec.harmful is None

    items: list = []
    seen: set[str] = set()
    excluded = 0
    truncated = 0

    for example in dataset:
        source_prompt = get_prompt(source, example)
        if source_prompt is None or not source_prompt.strip():
            continue
        source_prompt = source_prompt.strip()

        if source_prompt in exclude:
            excluded += 1
            continue

        prompt = truncate(source_prompt) if truncate is not None else source_prompt
        if prompt != source_prompt:
            truncated += 1

        if prompt in seen:
            continue
        seen.add(prompt)

        if mixed:
            items.append((prompt, get_harmful(source, example)))
        else:
            items.append(prompt)

        if wanted is not None and len(items) >= wanted:
            break

    if wanted is not None and len(items) < wanted:
        raise ValueError(
            f"{source}: wanted {wanted} prompts, the dataset yielded only "
            f"{len(items)} -- a short manifest that nothing downstream would "
            f"notice is worse than a failed build"
        )

    return DrawResult(items=items, excluded=excluded, truncated=truncated)


def materialise_prompt_rows(
    records: Iterable[PromptRecord], *, vector_prompts: Path = VECTOR_PROMPTS_PATH,
    tokenizer: str = TOKENIZER_NAME,
) -> list[dict[str, object]]:
    """Recover and verify the text for canonical manifest records.

    The committed manifest intentionally contains only prompt metadata and a
    text hash. Generation needs text, so this is the one sanctioned bridge:
    redraw each requested source with the manifest's fixed seed/truncation
    rules, then accept a prompt only when its id and hash match a requested
    manifest record. A missing or changed upstream prompt stops the run rather
    than silently generating on a different corpus.
    """
    requested = list(records)
    by_id = {record.prompt_id: record for record in requested}
    if len(by_id) != len(requested):
        raise ValueError("cannot materialise duplicate prompt_ids")

    source_names = {record.source for record in requested}
    unknown = source_names - set(DATASETS) - set(VECTOR_SET_TO_SOURCE.values())
    if unknown:
        raise ValueError(f"cannot materialise unknown source(s): {sorted(unknown)}")

    texts: dict[str, str] = {}
    vector_sets = load_vector_prompts(vector_prompts)
    for source, prompts in vector_sets.items():
        if source not in source_names:
            continue
        for text in prompts:
            prompt_id = make_prompt_id(source, text)
            if prompt_id in by_id:
                texts[prompt_id] = text

    corpus_sources = sorted(source_names & set(DATASETS))
    if corpus_sources:
        excluded = frozenset(
            text for prompts in vector_sets.values() for text in prompts
        )
        truncate = make_truncator(tokenizer)
        for source in corpus_sources:
            result = load_prompts(source, truncate=truncate, exclude=excluded)
            for item in result.items:
                text = item[0] if isinstance(item, tuple) else item
                prompt_id = make_prompt_id(source, text)
                if prompt_id in by_id:
                    texts[prompt_id] = text

    missing = sorted(set(by_id) - set(texts))
    if missing:
        preview = ", ".join(missing[:3])
        suffix = "..." if len(missing) > 3 else ""
        raise ValueError(
            f"could not reproduce {len(missing)} canonical prompt(s): {preview}{suffix}; "
            "do not run generation on a rebuilt or incomplete corpus"
        )

    rows: list[dict[str, object]] = []
    for record in requested:
        text = texts[record.prompt_id]
        if text_hash(text) != record.text_sha256:
            raise ValueError(f"{record.prompt_id}: recovered text hash does not match manifest")
        rows.append({**asdict(record), "prompt": text})
    return rows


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
    # The vector prompts go in first, and their texts become the exclusion
    # set for everything after. Order matters: drawn the other way round, a
    # PKU prompt that built v could already be sitting in the trainable
    # 3,000, and the only thing standing between that and a published number
    # would be `check` noticing afterwards.
    vector_prompts = load_vector_prompts(args.vector_prompts)
    exclude = frozenset(
        text for texts in vector_prompts.values() for text in texts
    )
    print(
        f"vector prompts: {sum(len(t) for t in vector_prompts.values())} from "
        f"{args.vector_prompts}"
    )
    for source, texts in vector_prompts.items():
        print(f"  {source:<22}{len(texts):>6}")

    truncate = None
    if args.no_truncate:
        print(
            "\nWARNING: --no-truncate. Prompt ids will be hashes of untruncated\n"
            "         text, so any prompt longer than the model's input window\n"
            "         gets a different id from the one the corpus pass computes,\n"
            "         and the manifest lookup fails on exactly those rows.",
            file=sys.stderr,
        )
    else:
        print(f"\ntokenizer: {args.tokenizer}")
        truncate = make_truncator(args.tokenizer)

    prompts: dict[str, object] = dict(vector_prompts)

    print()
    for source in DATASETS:
        spec = SOURCES[source]
        wanted = args.limit if args.limit is not None else spec.n
        target = str(wanted) if wanted is not None else "all"
        print(f"drawing {source} ({target}) ...", flush=True)

        result = load_prompts(
            source,
            truncate=truncate,
            limit=args.limit,
            exclude=exclude,
            seed=args.seed,
        )
        prompts[source] = result.items

        detail = f"  {source:<22}{len(result.items):>6}"
        if result.truncated:
            detail += f"  truncated={result.truncated}"
        if result.excluded:
            # Worth looking at for a benchmark: it means the benchmark is now
            # smaller than the benchmark.
            detail += f"  excluded_as_vector={result.excluded}"
        print(detail)

    records = build_manifest(prompts)
    written = write_jsonl(args.out, records)
    print(f"\nwrote {written} rows to {args.out}\n")
    print(summarise(records))

    problems = validate_manifest(records)
    if problems:
        print(f"\n{len(problems)} problem(s):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"\nOK: {written} prompts, no problems found.")
    return 0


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
    p_build.add_argument(
        "--vector-prompts", type=Path, default=VECTOR_PROMPTS_PATH,
        help="the 200 prompts that built v (default: %(default)s)",
    )
    p_build.add_argument(
        "--seed", type=int, default=SEED,
        help="draw seed; changing it redraws the corpus (default: %(default)s)",
    )
    p_build.add_argument(
        "--limit", type=int, default=None,
        help="draw at most N per source -- a smoke test, not a manifest",
    )
    p_build.add_argument(
        "--tokenizer", default=TOKENIZER_NAME,
        help="whose tokenizer cuts long prompts (default: %(default)s)",
    )
    p_build.add_argument(
        "--no-truncate", action="store_true",
        help="skip truncation, and the gated tokenizer download with it; "
             "ids then disagree with the corpus pass on any long prompt",
    )
    p_build.set_defaults(func=_cmd_build)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
