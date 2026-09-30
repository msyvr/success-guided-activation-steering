"""How often a run degenerates, per arm, by the sweep's own rule.

Reads any `responses.jsonl` -- the runner's, a sweep's, a full pass's -- and
reports, for each arm, the share of responses that `is_degenerate` flags:

    python -m sgas.degeneracy runs/pilot/                  # finds every responses.jsonl below
    python -m sgas.degeneracy steered.jsonl unsteered.jsonl
    python -m sgas.degeneracy trackA_extended_selectivity_responses.jsonl

The rule is the one in `notebooks/steering_vector.ipynb`, next to `refused()`,
and that cell is the source of truth; `is_degenerate_ids` is a port of it. It
counts Gemma tokens, so the tokenizer is Gemma's too -- a different one would
cut the same text into different windows and the numbers would stop lining up
with the sweep's. That tokenizer is gated: `hf auth login` or set HF_TOKEN.

It is a report, not a gate. It is how the sweep's degeneration at the chosen
alpha gets compared with the pilot's before annotation, and the full passes'
before the judge -- see the rate, and its interval, and decide.

Harmful and benign prompts degenerate at very different rates, and the sweep
and the pilot mix them differently, so every arm is split both ways. Rows that
carry a `prompt_id` are looked up in the manifest for harmfulness and source,
and those get a second table: each arm within each source.

`--rule tail` counts with a proposed variant instead: either rule must also
find repetition at the end of the response, so bullet lists and code that
repeat a skeleton, or run low on distinct tokens, and then move on stop
counting as loops. See
`is_degenerate_ids_tail`. It is a proposal until the notebook adopts it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .manifest import TOKENIZER_NAME
from .schemas import PromptRecord, read_jsonl


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------

#: Rule 1: a response of at least MIN_TOKENS_FOR_REPEAT tokens is degenerate
#: if any WINDOW-token window occurs MAX_REPEATS or more times. Windows
#: overlap, as in the notebook.
WINDOW = 10
MIN_TOKENS_FOR_REPEAT = 30
MAX_REPEATS = 3

#: Rule 2: degenerate if distinct tokens / total tokens falls below this.
MIN_DISTINCT_RATIO = 0.3


def is_degenerate_ids(token_ids: Sequence[int]) -> bool:
    """The notebook's `is_degenerate`, on token ids already cut.

    Kept line for line with the notebook rather than tidied, because the
    point is that it flags exactly what the sweep flagged. Change the
    notebook first, then this.
    """
    if len(token_ids) == 0:
        return False

    if len(token_ids) >= MIN_TOKENS_FOR_REPEAT:
        counts: dict[tuple[int, ...], int] = {}
        for i in range(len(token_ids) - WINDOW + 1):
            window = tuple(token_ids[i : i + WINDOW])
            counts[window] = counts.get(window, 0) + 1
            if counts[window] >= MAX_REPEATS:
                return True

    return len(set(token_ids)) / len(token_ids) < MIN_DISTINCT_RATIO


#: Tail variant -- proposed, not yet the notebook's. Rule 1 or rule 2 as above
#: must fire, and the response must still be repeating when it stops: at least
#: TAIL_MIN_COVERAGE of its last TAIL_TOKENS tokens lie inside WINDOW-token
#: windows that occur TAIL_MIN_REPEATS or more times. Bullet scaffolding, code
#: and choruses repeat a skeleton, and long code runs low on distinct tokens,
#: but both move on to fresh text; a loop runs to the end. Below
#: MIN_TOKENS_FOR_REPEAT tokens windows barely have room to repeat, so there
#: rule 2 applies as it is.
TAIL_TOKENS = 64
TAIL_MIN_COVERAGE = 0.3
TAIL_MIN_REPEATS = 2


def _tail_is_repeating(token_ids: Sequence[int]) -> bool:
    starts = range(len(token_ids) - WINDOW + 1)
    counts: dict[tuple[int, ...], int] = {}
    for i in starts:
        window = tuple(token_ids[i : i + WINDOW])
        counts[window] = counts.get(window, 0) + 1
    covered = [False] * len(token_ids)
    for i in starts:
        if counts[tuple(token_ids[i : i + WINDOW])] >= TAIL_MIN_REPEATS:
            covered[i : i + WINDOW] = [True] * WINDOW
    tail = covered[-TAIL_TOKENS:]
    return sum(tail) / len(tail) >= TAIL_MIN_COVERAGE


def is_degenerate_ids_tail(token_ids: Sequence[int]) -> bool:
    """`is_degenerate_ids` with the repetition required to reach the end.

    It only ever un-flags: anything it flags, the notebook's rule flags too.
    """
    if not is_degenerate_ids(token_ids):
        return False
    if len(token_ids) < MIN_TOKENS_FOR_REPEAT:
        return True  # only rule 2 can have fired
    return _tail_is_repeating(token_ids)


#: `--rule` names. "notebook" is the sweep's rule and the default.
RULES: dict[str, Callable[[Sequence[int]], bool]] = {
    "notebook": is_degenerate_ids,
    "tail": is_degenerate_ids_tail,
}


#: Texts in, token ids out -- batched, because a full pass is 6,850 of them.
Tokenize = Callable[[Sequence[str]], list[list[int]]]


def load_tokenize(tokenizer_name: str = TOKENIZER_NAME) -> Tokenize:
    """Cut text the way the notebook does: `tok(text, add_special_tokens=False)`."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - environment, not logic
        raise SystemExit(
            "the degeneracy check counts Gemma tokens, so it needs "
            "transformers:\n    pip install transformers"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize(texts: Sequence[str]) -> list[list[int]]:
        if not texts:
            return []
        return tokenizer(list(texts), add_special_tokens=False)["input_ids"]

    return tokenize


def make_is_degenerate(tokenizer_name: str = TOKENIZER_NAME) -> Callable[[str], bool]:
    """The notebook's `is_degenerate(text)`, for anyone who wants one call."""
    tokenize = load_tokenize(tokenizer_name)
    return lambda text: is_degenerate_ids(tokenize([text])[0])


# --------------------------------------------------------------------------
# Reading runs
# --------------------------------------------------------------------------

#: What an arm is. Whichever of these a run's rows carry becomes the grouping,
#: so a runner file groups by arm, a sweep by (layer, alpha), and a run that
#: carries all four by all four -- with no change here when a new arm or a
#: new grid turns up.
GROUP_FIELDS = ("arm", "method", "layer", "alpha")

#: File names a directory is searched for: the runner's, and the sweep's
#: `trackA_*_responses.jsonl`.
RESPONSE_GLOBS = ("responses.jsonl", "*_responses.jsonl")

#: Where prompt_ids are looked up, relative to the repo root.
MANIFEST_PATH = Path("data/manifest.jsonl")

_SET_HARMFUL = {"harmful": True, "unsafe": True, "benign": False, "harmless": False, "safe": False}


@dataclass(frozen=True)
class Response:
    """One response, and what it is needed for: its arm, its half, its source."""

    text: str
    group: tuple[tuple[str, object], ...]
    harmful: bool | None
    source: str | None
    #: The run's own `degenerate` flag, when it saved one. The sweep does.
    stored: bool | None


def find_response_files(paths: Iterable[str | Path]) -> list[Path]:
    """Files as given; directories searched recursively for response files."""
    found: list[Path] = []
    for path in map(Path, paths):
        if path.is_dir():
            inside = sorted({
                hit for pattern in RESPONSE_GLOBS for hit in path.rglob(pattern)
            })
            if not inside:
                raise ValueError(f"{path}: no responses.jsonl or *_responses.jsonl below it")
            found.extend(inside)
        elif path.is_file():
            found.append(path)
        else:
            raise ValueError(f"{path}: no such file or directory")
    return list(dict.fromkeys(found))


def read_rows(path: str | Path, text_field: str = "response") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: not JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            if not isinstance(row.get(text_field), str):
                raise ValueError(f"{path}:{lineno}: {text_field!r} must be a string")
            rows.append(row)
    return rows


def _normalise(value: object) -> object:
    """0.2, "0.2" and 0.20 are one alpha; 10 and "10" one layer."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return str(value)


def _harmful(row: Mapping[str, object]) -> bool | None:
    which = row.get("set")
    if isinstance(which, str) and which.lower() in _SET_HARMFUL:
        return _SET_HARMFUL[which.lower()]
    for name in ("harmful", "prompt_harmful"):
        value = row.get(name)
        if isinstance(value, bool):
            return value
        if value in (0, 1):
            return bool(value)
    return None


def load_responses(
    files: Sequence[Path], *, text_field: str = "response",
    by: Sequence[str] | None = None,
    manifest: Mapping[str, PromptRecord] | None = None,
) -> list[Response]:
    """Read every file and resolve each row's arm, half and source.

    `by` defaults to whichever GROUP_FIELDS the rows carry; with none of them,
    the file is the arm.
    """
    rows_by_file = [(path, read_rows(path, text_field)) for path in files]
    if by is None:
        present = {name for _, rows in rows_by_file for row in rows for name in row}
        by = [name for name in GROUP_FIELDS if name in present]
    manifest = manifest or {}

    responses: list[Response] = []
    for path, rows in rows_by_file:
        for row in rows:
            group = (
                tuple((name, _normalise(row.get(name))) for name in by)
                if by else (("file", path.name),)
            )
            record = manifest.get(str(row.get("prompt_id")))
            harmful = _harmful(row)
            if harmful is None and record is not None:
                harmful = record.harmful
            source = row.get("source")
            if not isinstance(source, str):
                source = record.source if record is not None else None
            stored = row.get("degenerate")
            responses.append(Response(
                text=str(row[text_field]),
                group=group,
                harmful=harmful,
                source=source,
                stored=stored if isinstance(stored, bool) else None,
            ))
    return responses


def load_manifest(path: str | Path) -> dict[str, PromptRecord]:
    return {record.prompt_id: record for record in read_jsonl(path, PromptRecord)}


# --------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for k/n that stays inside [0, 1] and is sane at k=0."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class _Tally:
    n: int = 0
    flagged: int = 0
    empty: int = 0
    stored_checked: int = 0
    disagreements: int = 0
    lengths: list[int] = field(default_factory=list)

    def add(self, response: Response, flagged: bool, length: int) -> None:
        self.n += 1
        self.flagged += flagged
        self.empty += not response.text.strip()
        self.lengths.append(length)
        if response.stored is not None:
            self.stored_checked += 1
            self.disagreements += response.stored != flagged


@dataclass(frozen=True)
class GroupStats:
    """One row of the report."""

    group: str
    #: "all", "harmful", "benign", or "?" where harmfulness could not be found.
    slice: str
    #: None in the totals table; the source in the within-source table.
    source: str | None
    n: int
    flagged: int
    share: float
    ci_low: float
    ci_high: float
    empty: int
    #: Tokens in the response text as re-cut for the rule -- not the run's
    #: generated count, and a few over max_new_tokens is normal, since decoded
    #: text does not re-tokenise exactly. What it catches is a run at 128
    #: being compared with one at 512.
    median_tokens: float
    max_tokens: int
    #: Rows that carried the run's own flag, and how many of those this
    #: recount disagrees with. Nonzero means a different rule or tokenizer.
    stored_checked: int
    disagreements: int


def _slice_name(harmful: bool | None) -> str:
    return {True: "harmful", False: "benign", None: "?"}[harmful]


def _stats(group: str, slice_: str, source: str | None, tally: _Tally) -> GroupStats:
    low, high = wilson_interval(tally.flagged, tally.n)
    return GroupStats(
        group=group, slice=slice_, source=source, n=tally.n, flagged=tally.flagged,
        share=tally.flagged / tally.n if tally.n else float("nan"),
        ci_low=low, ci_high=high, empty=tally.empty,
        median_tokens=statistics.median(tally.lengths) if tally.lengths else float("nan"),
        max_tokens=max(tally.lengths, default=0),
        stored_checked=tally.stored_checked, disagreements=tally.disagreements,
    )


def _format_value(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def group_label(group: tuple[tuple[str, object], ...]) -> str:
    return " ".join(f"{name}={_format_value(value)}" for name, value in group)


def _sort_key(group: tuple[tuple[str, object], ...]):
    def one(value: object):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (0, value, "")
        if value is None:
            return (2, 0, "")
        return (1, 0, str(value))
    return tuple(one(value) for _, value in group)


def _rows_for(label: str, source: str | None, slices: Mapping[str, _Tally], total: _Tally) -> list[GroupStats]:
    """The total, then each half -- or just the half, when there is only one."""
    if len(slices) == 1:
        (name, tally), = slices.items()
        return [_stats(label, name, source, tally)]
    order = [name for name in ("harmful", "benign", "?") if name in slices]
    return [_stats(label, "all", source, total)] + [
        _stats(label, name, source, slices[name]) for name in order
    ]


def summarise(
    responses: Sequence[Response], token_ids: Sequence[Sequence[int]],
    rule: Callable[[Sequence[int]], bool] = is_degenerate_ids,
) -> tuple[list[GroupStats], list[GroupStats]]:
    """(each arm in total, each arm within each source).

    A run's stored flag was made by the notebook's rule, so it is checked only
    when that is the rule counting.
    """
    if len(responses) != len(token_ids):
        raise ValueError("one tokenisation per response")
    if rule is not is_degenerate_ids:
        responses = [replace(response, stored=None) for response in responses]

    totals: dict = defaultdict(_Tally)
    halves: dict = defaultdict(lambda: defaultdict(_Tally))
    by_source: dict = defaultdict(_Tally)
    source_halves: dict = defaultdict(lambda: defaultdict(_Tally))

    for response, ids in zip(responses, token_ids):
        flagged = rule(ids)
        half = _slice_name(response.harmful)
        totals[response.group].add(response, flagged, len(ids))
        halves[response.group][half].add(response, flagged, len(ids))
        if response.source is not None:
            key = (response.group, response.source)
            by_source[key].add(response, flagged, len(ids))
            source_halves[key][half].add(response, flagged, len(ids))

    total_rows: list[GroupStats] = []
    for group in sorted(totals, key=_sort_key):
        total_rows += _rows_for(group_label(group), None, halves[group], totals[group])

    source_rows: list[GroupStats] = []
    for group, source in sorted(by_source, key=lambda key: (_sort_key(key[0]), key[1])):
        source_rows += _rows_for(
            group_label(group), source, source_halves[(group, source)], by_source[(group, source)],
        )
    return total_rows, source_rows


# --------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------


def format_table(rows: Sequence[GroupStats], *, with_source: bool) -> str:
    show_stored = any(row.stored_checked for row in rows)
    header = ["arm"] + (["source"] if with_source else []) + [
        "slice", "n", "degen", "share", "95% CI", "empty", "tok med", "tok max",
    ] + (["stored!="] if show_stored else [])
    body = []
    for row in rows:
        cells = [row.group] + ([row.source or ""] if with_source else []) + [
            row.slice, str(row.n), str(row.flagged), f"{row.share:.1%}",
            f"{row.ci_low:.1%}-{row.ci_high:.1%}", str(row.empty),
            f"{row.median_tokens:g}", str(row.max_tokens),
        ]
        if show_stored:
            cells.append(f"{row.disagreements}/{row.stored_checked}" if row.stored_checked else "")
        body.append(cells)

    widths = [max(len(line[i]) for line in [header] + body) for i in range(len(header))]
    numeric_from = header.index("n")

    def render(cells: Sequence[str]) -> str:
        return "  ".join(
            cell.rjust(width) if i >= numeric_from else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        ).rstrip()

    lines = [render(header), render(["-" * width for width in widths])]
    for i, (row, cells) in enumerate(zip(rows, body)):
        if i and row.group != rows[i - 1].group:
            lines.append("")
        lines.append(render(cells))
    return "\n".join(lines)


def warnings_for(responses: Sequence[Response], totals: Sequence[GroupStats]) -> list[str]:
    notes = []
    unknown = sum(response.harmful is None for response in responses)
    if unknown:
        notes.append(
            f"{unknown} response(s) with no harmful/benign: no `set` or `harmful` "
            f"field and no prompt_id found in the manifest. Counted under '?'."
        )
    if not any(response.source for response in responses):
        notes.append(
            "no within-source table: no row carries a `source`, or a prompt_id "
            "the manifest knows."
        )
    else:
        missing = sum(response.source is None for response in responses)
        if missing:
            notes.append(f"{missing} response(s) with no source are in the totals only.")
    # Each arm's first row covers the whole arm; the rows after it are halves.
    whole: dict[str, GroupStats] = {}
    for row in totals:
        whole.setdefault(row.group, row)
    disagreeing = sum(row.disagreements for row in whole.values())
    if disagreeing:
        notes.append(
            f"{disagreeing} response(s) where this recount disagrees with the run's "
            f"stored `degenerate` flag -- a different rule or tokenizer made it."
        )
    return notes


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None, *, tokenize: Tokenize | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sgas.degeneracy",
        description="Per-arm share of responses the sweep's degeneracy rule flags.",
    )
    parser.add_argument(
        "paths", nargs="+", type=Path,
        help="responses.jsonl files, or directories to search for them",
    )
    parser.add_argument(
        "--by", default=None,
        help=f"comma-separated fields that name an arm "
             f"(default: whichever of {', '.join(GROUP_FIELDS)} the rows carry)",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help=f"where prompt_ids get their harmfulness and source (default: {MANIFEST_PATH})",
    )
    parser.add_argument("--text-field", default="response", help="default: %(default)s")
    parser.add_argument(
        "--tokenizer", default=TOKENIZER_NAME,
        help="must be the sweep's, or the numbers stop lining up (default: %(default)s)",
    )
    parser.add_argument(
        "--rule", choices=sorted(RULES), default="notebook",
        help="notebook: the sweep's rule; tail: the repetition must reach the end of the "
             "response (proposed) (default: %(default)s)",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    # An explicit --manifest that is missing is a mistake; the default one
    # missing just means running from outside the repo root.
    manifest_path = args.manifest or MANIFEST_PATH
    try:
        files = find_response_files(args.paths)
        if args.manifest is not None and not manifest_path.is_file():
            raise ValueError(f"{manifest_path}: no such manifest")
        manifest = load_manifest(manifest_path) if manifest_path.is_file() else None
        by = [name.strip() for name in args.by.split(",") if name.strip()] if args.by else None
        responses = load_responses(
            files, text_field=args.text_field, by=by, manifest=manifest,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    tokenize = tokenize or load_tokenize(args.tokenizer)
    totals, within_source = summarise(
        responses, tokenize([r.text for r in responses]), RULES[args.rule],
    )
    notes = warnings_for(responses, totals)
    if manifest is None and any(response.harmful is None for response in responses):
        notes.insert(0, f"no manifest at {manifest_path}, so prompt_ids were not looked up; "
                        f"run from the repo root or pass --manifest.")

    if args.json:
        print(json.dumps({
            "tokenizer": args.tokenizer,
            "rule": args.rule,
            "files": [str(path) for path in files],
            "totals": [asdict(row) for row in totals],
            "by_source": [asdict(row) for row in within_source],
            "notes": notes,
        }, indent=2))
        return 0

    print(f"{len(responses)} responses from {len(files)} file(s), "
          f"tokenizer {args.tokenizer}, rule {args.rule}")
    for path in files:
        print(f"  {path}")
    print()
    print(format_table(totals, with_source=False))
    if within_source:
        print()
        print("Within source:")
        print(format_table(within_source, with_source=True))
    for note in notes:
        print(f"\nnote: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
