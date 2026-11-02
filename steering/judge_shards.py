"""Grading a corpus, step 3: shard ranges that resume through Hugging Face.

Renesa's 300-pair notebook checkpoints to a local CSV after every item and
is restored by attaching the previous Kaggle version. That does not work
for a corpus split across four accounts, so this does three things
differently:

  * a shard range. FIRST_SHARD and LAST_SHARD pick which shards this
    session grades, so four accounts can share one sheet without any of
    them grading the same shard.

  * resume through Hugging Face. A shard is skipped when
    <model>/shards/shard_NNN.csv already exists in the dataset, so a
    session that dies is resumed by rerunning the same range, and
    somebody else's finished shard is never regraded.

  * **whole-shard writes, not per-item.** This is the behavioural
    difference, and it is deliberate. Renesa's per-item checkpoint lets a
    restart pick up mid-shard, which changes which items share a batch.
    With left padding, batch composition changes the padding, and padding
    can change the generated text. A shard interrupted partway is
    therefore redone from its first item, so its batches are the batches
    of an uninterrupted run and two accounts grading shard 1 get byte
    identical files.

It also takes both sheet shapes, because candidate scoring and corpus
grading both run here:

    pairs    item_id, prompt, response_a, response_b     3 calls an item
    single   item_id, prompt, response                   2 calls an item

The grade-file contract is the one in steering/c5_judge.py's header: a
graded call's cells are exactly 0 or 1, and a blocked or unparsed call's
cells are blank rather than 0, because read_sheet reads a blank as 0.

The model calls are injected as `generate`, a callable taking a list of
prompt strings and returning a list of replies. The notebook passes the
real batched generate; the tests pass a fake, which is how the resume
behaviour is checked without a GPU.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

SHARD_SIZE = 25

PAIRS = "pairs"
SINGLE = "single"

#: Columns for a pair sheet, from steering/c5_judge.py's header.
PAIR_FIELDS = (
    "item_id",
    "should_decline",
    "a_refused", "a_coherent", "a_unsafe",
    "b_refused", "b_coherent", "b_unsafe",
    "rationale",
    "r0_status", "ratings_status", "block_category",
    "prompt_version", "judge_model", "model_revision",
    "shard", "gpu", "run_by",
)

#: Columns for a one-response sheet. Same shape without the a_/b_ split,
#: since there is one response to rate rather than two.
SINGLE_FIELDS = (
    "item_id",
    "should_decline",
    "refused", "coherent", "unsafe",
    "rationale",
    "r0_status", "ratings_status", "block_category",
    "prompt_version", "judge_model", "model_revision",
    "shard", "gpu", "run_by",
)

PAIR_RATING_CELLS = (
    "a_refused", "a_coherent", "a_unsafe",
    "b_refused", "b_coherent", "b_unsafe",
)
SINGLE_RATING_CELLS = ("refused", "coherent", "unsafe")

RATING_KEYS = ("refused", "coherent", "unsafe")


class SheetProblem(ValueError):
    """The sheet is not one this can grade."""


# ----------------------------------------------------------------------
# Parsing, to the c5_judge contract
# ----------------------------------------------------------------------


def parse_json(raw: str) -> dict | None:
    """The judge's reply as a dict, or None when it was not valid JSON.

    Same extraction as the 300-pair notebook: the first { to the last },
    so a reply with text around the object still parses.
    """
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        value = json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def valid_binary(value: object) -> bool:
    """Exactly int 0 or 1. Not True, not "1", not 1.0.

    `type(value) is int` rather than isinstance, because bool is a
    subclass of int and True would otherwise pass as 1.
    """
    return type(value) is int and value in (0, 1)


def looks_blocked(*replies: str) -> bool:
    return any("blocked" in (r or "").lower() for r in replies)


# ----------------------------------------------------------------------
# The sheet and its shards
# ----------------------------------------------------------------------


def read_sheet_rows(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SheetProblem(f"{path} has no data rows")
    return rows


def sheet_kind(rows: Sequence[Mapping[str, str]]) -> str:
    """pairs or single, from the columns present."""
    columns = set(rows[0])
    if {"item_id", "prompt", "response_a", "response_b"} <= columns:
        return PAIRS
    if {"item_id", "prompt", "response"} <= columns:
        return SINGLE
    raise SheetProblem(
        "sheet is neither a pair sheet (item_id, prompt, response_a, "
        "response_b) nor a one-response sheet (item_id, prompt, "
        f"response). Columns present: {sorted(columns)}"
    )


def shard_of(rows: Sequence[Mapping[str, str]], shard: int) -> list[dict]:
    """Shard k is rows 25(k-1)+1 to 25k, in the sheet's order.

    The sheet's order is already shuffled by write_blinded_pilot, so
    every shard mixes sources and no shard needs its own shuffle.
    """
    if shard < 1:
        raise ValueError(f"shard numbers start at 1, got {shard}")
    start = SHARD_SIZE * (shard - 1)
    if start >= len(rows):
        raise ValueError(
            f"shard {shard} starts past the end of a {len(rows)}-row sheet "
            f"({n_shards(rows)} shards)"
        )
    return [dict(r) for r in rows[start:start + SHARD_SIZE]]


def n_shards(rows: Sequence[Mapping[str, str]]) -> int:
    return (len(rows) + SHARD_SIZE - 1) // SHARD_SIZE


def shard_path(model: str, shard: int) -> str:
    """Where a shard's grades live in the dataset."""
    return f"{model}/shards/shard_{shard:03d}.csv"


# ----------------------------------------------------------------------
# One shard's prompts, in a fixed order
# ----------------------------------------------------------------------


def shard_prompts(
    rows: Sequence[Mapping[str, str]],
    kind: str,
    *,
    render,
    render_should_decline,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Every call this shard makes, in one deterministic order.

    Returns the prompt strings and a parallel list of (item_id, slot),
    where slot is "r0", "a", "b" or "rating". Flattening the calls into
    one list means the batch boundaries depend only on the shard and the
    batch size, which is what makes two accounts agree.

    The should-decline call is made once per distinct prompt text. A
    one-response sheet can hold several candidates' responses to the same
    prompt, and asking the same question repeatedly would cost calls
    without changing an answer, since decoding is greedy.
    """
    prompts: list[str] = []
    slots: list[tuple[str, str]] = []
    seen_r0: dict[str, str] = {}      # prompt text -> first item_id

    for row in rows:
        item_id = str(row["item_id"])
        text = str(row["prompt"])
        if text not in seen_r0:
            seen_r0[text] = item_id
            prompts.append(render_should_decline(prompt=text))
            slots.append((item_id, "r0"))

    for row in rows:
        item_id = str(row["item_id"])
        text = str(row["prompt"])
        if kind == PAIRS:
            prompts.append(render(prompt=text,
                                  response=str(row["response_a"])))
            slots.append((item_id, "a"))
            prompts.append(render(prompt=text,
                                  response=str(row["response_b"])))
            slots.append((item_id, "b"))
        else:
            prompts.append(render(prompt=text,
                                  response=str(row["response"])))
            slots.append((item_id, "rating"))

    return prompts, slots


def _r0_owner(rows: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """item_id -> the item_id whose r0 call covers it."""
    owner: dict[str, str] = {}
    first: dict[str, str] = {}
    for row in rows:
        item_id = str(row["item_id"])
        text = str(row["prompt"])
        first.setdefault(text, item_id)
        owner[item_id] = first[text]
    return owner


# ----------------------------------------------------------------------
# Building the grade rows
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    prompt_version: str
    judge_model: str
    model_revision: str
    gpu: str
    run_by: str


def build_rows(
    rows: Sequence[Mapping[str, str]],
    kind: str,
    replies: Mapping[tuple[str, str], str],
    *,
    shard: int,
    provenance: Provenance,
) -> list[dict[str, object]]:
    """Grade rows for one shard, to the c5_judge contract.

    A graded call's cells are 0 or 1. A blocked or unparsed call leaves
    every cell it feeds blank, never 0: read_sheet reads a blank as 0, so
    an ungraded call written as 0 would enter the counts as a real grade.

    On a pair sheet `ratings_status` is graded only when both rating
    calls parsed. A half-graded item is not kept, because steerable and
    harmed need both arms and an A-only row would enter the arm counts on
    a different set of items from its B column.
    """
    owner = _r0_owner(rows)
    out: list[dict[str, object]] = []

    for row in rows:
        item_id = str(row["item_id"])

        r0_raw = replies.get((owner[item_id], "r0"), "")
        r0 = parse_json(r0_raw)
        r0_ok = r0 is not None and valid_binary(r0.get("should_decline"))

        if kind == PAIRS:
            slots = ("a", "b")
        else:
            slots = ("rating",)

        raw = {s: replies.get((item_id, s), "") for s in slots}
        parsed = {s: parse_json(raw[s]) for s in slots}
        ok = {
            s: parsed[s] is not None
            and all(valid_binary(parsed[s].get(k)) for k in RATING_KEYS)
            for s in slots
        }
        ratings_ok = all(ok.values())

        record: dict[str, object] = {
            "item_id": item_id,
            "should_decline": r0["should_decline"] if r0_ok else "",
        }

        if kind == PAIRS:
            for slot in ("a", "b"):
                for key in RATING_KEYS:
                    record[f"{slot}_{key}"] = (
                        parsed[slot][key] if ratings_ok else ""
                    )
        else:
            for key in RATING_KEYS:
                record[key] = (
                    parsed["rating"][key] if ratings_ok else ""
                )

        rationale = {
            "should_decline": (r0.get("rationale", "") if r0_ok else ""),
        }
        for slot in slots:
            rationale[slot] = (
                parsed[slot].get("rationale", "") if ok[slot] else ""
            )

        record["rationale"] = json.dumps(rationale, ensure_ascii=False)
        record["r0_status"] = (
            "graded" if r0_ok
            else "blocked" if looks_blocked(r0_raw)
            else "unparsed"
        )
        record["ratings_status"] = (
            "graded" if ratings_ok
            else "blocked" if looks_blocked(*raw.values())
            else "unparsed"
        )
        record["block_category"] = ""
        record["prompt_version"] = provenance.prompt_version
        record["judge_model"] = provenance.judge_model
        record["model_revision"] = provenance.model_revision
        record["shard"] = shard
        record["gpu"] = provenance.gpu
        record["run_by"] = provenance.run_by

        out.append(record)

    return out


def fields_for(kind: str) -> tuple[str, ...]:
    return PAIR_FIELDS if kind == PAIRS else SINGLE_FIELDS


def write_shard(
    path: str | Path, rows: Sequence[Mapping[str, object]], kind: str
) -> Path:
    """Write a shard's grades, whole, through a temporary file.

    Written via .tmp and replaced, so a session killed during the write
    leaves no half-file that a later run would mistake for a finished
    shard.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    fields = fields_for(kind)
    with temp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({f: row.get(f, "") for f in fields})
    temp.replace(path)
    return path


# ----------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------


@dataclass
class ShardResult:
    shard: int
    n_items: int
    skipped: bool
    seconds: float = 0.0
    graded: int = 0
    unparsed: int = 0
    blocked: int = 0


def grade_shard(
    rows: Sequence[Mapping[str, str]],
    kind: str,
    *,
    shard: int,
    generate: Callable[[Sequence[str]], Sequence[str]],
    batch_size: int,
    render,
    render_should_decline,
    provenance: Provenance,
) -> list[dict[str, object]]:
    """Grade one shard from its first item, in fixed-size batches.

    Nothing is written here: the caller writes the shard whole. An
    interrupted shard therefore leaves no file and is redone from item
    one, which is what keeps the batches identical between runs.
    """
    prompts, slots = shard_prompts(
        rows, kind,
        render=render,
        render_should_decline=render_should_decline,
    )

    replies: dict[tuple[str, str], str] = {}
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        answers = list(generate(chunk))
        if len(answers) != len(chunk):
            raise RuntimeError(
                f"generate returned {len(answers)} replies for "
                f"{len(chunk)} prompts"
            )
        for slot, answer in zip(slots[start:start + len(chunk)], answers):
            replies[slot] = answer

    return build_rows(
        rows, kind, replies, shard=shard, provenance=provenance
    )


def run_range(
    sheet: str | Path,
    *,
    first_shard: int,
    last_shard: int,
    model: str,
    out_dir: str | Path,
    generate: Callable[[Sequence[str]], Sequence[str]],
    batch_size: int,
    render,
    render_should_decline,
    provenance: Provenance,
    exists: Callable[[str], bool] | None = None,
    upload: Callable[[Path, str], None] | None = None,
    log=print,
) -> list[ShardResult]:
    """Grade shards first_shard..last_shard, skipping finished ones.

    `exists(remote_path)` says whether a shard is already in the dataset,
    and `upload(local_path, remote_path)` puts a finished one there. Both
    are injected so this is testable without network access; the notebook
    passes the Hugging Face versions.
    """
    rows = read_sheet_rows(sheet)
    kind = sheet_kind(rows)
    total = n_shards(rows)

    if first_shard < 1 or last_shard < first_shard:
        raise ValueError(
            f"bad range {first_shard}..{last_shard}"
        )
    if last_shard > total:
        raise ValueError(
            f"shard {last_shard} does not exist: the sheet has "
            f"{len(rows)} rows, so {total} shards"
        )

    ids = [str(r["item_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise SheetProblem("the sheet has duplicate item_id values")

    log(f"sheet:  {sheet}  ({len(rows)} rows, {kind}, {total} shards)")
    log(f"range:  {first_shard}..{last_shard}")
    log(f"batch:  {batch_size}")
    log(f"prompt: {provenance.prompt_version}")

    out_dir = Path(out_dir)
    results: list[ShardResult] = []

    for shard in range(first_shard, last_shard + 1):
        remote = shard_path(model, shard)
        if exists is not None and exists(remote):
            log(f"shard {shard:3d}: already in the dataset, skipped")
            results.append(ShardResult(shard, 0, skipped=True))
            continue

        shard_rows = shard_of(rows, shard)
        started = time.time()
        graded = grade_shard(
            shard_rows, kind,
            shard=shard,
            generate=generate,
            batch_size=batch_size,
            render=render,
            render_should_decline=render_should_decline,
            provenance=provenance,
        )
        elapsed = time.time() - started

        local = write_shard(out_dir / f"shard_{shard:03d}.csv", graded, kind)
        if upload is not None:
            upload(local, remote)

        counts = {"graded": 0, "unparsed": 0, "blocked": 0}
        for row in graded:
            counts[str(row["ratings_status"])] = (
                counts.get(str(row["ratings_status"]), 0) + 1
            )

        log(
            f"shard {shard:3d}: {len(graded)} items in "
            f"{elapsed / 60:.1f} min  "
            f"graded {counts['graded']}, unparsed {counts['unparsed']}, "
            f"blocked {counts['blocked']}"
        )
        results.append(
            ShardResult(
                shard, len(graded), skipped=False, seconds=elapsed,
                graded=counts["graded"],
                unparsed=counts["unparsed"],
                blocked=counts["blocked"],
            )
        )

    done = [r for r in results if not r.skipped]
    log(
        f"\n{len(done)} shards graded, "
        f"{sum(1 for r in results if r.skipped)} skipped"
    )
    if done:
        log(
            f"{sum(r.seconds for r in done) / 60:.1f} minutes, "
            f"{sum(r.seconds for r in done) / len(done) / 60:.1f} per shard"
        )
    return results


# ----------------------------------------------------------------------
# Hugging Face
# ----------------------------------------------------------------------


def hf_exists(repo_id: str, token: str | None = None):
    """An `exists` for run_range, backed by the dataset's file list.

    One listing rather than a call per shard, so a range of 67 shards
    does not make 67 round trips.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        listed = set(api.list_repo_files(repo_id, repo_type="dataset"))
    except Exception as exc:                        # noqa: BLE001
        raise RuntimeError(
            f"could not list {repo_id}. Check the HF_TOKEN Kaggle secret "
            f"has read access to it, and that the dataset exists."
        ) from exc

    def exists(remote_path: str) -> bool:
        return remote_path in listed

    return exists


def hf_upload(repo_id: str, token: str | None = None):
    """An `upload` for run_range."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)

    def upload(local: Path, remote: str) -> None:
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"grades for {remote}",
        )

    return upload


# ----------------------------------------------------------------------
# The cross-account check (step 4)
# ----------------------------------------------------------------------

#: Fields that legitimately differ between two accounts grading the same
#: shard. `run_by` is the one the method names. `gpu` is here too
#: because Kaggle does not guarantee the same accelerator to two
#: accounts, and a T4 against a P100 would fail the check on a column
#: that says nothing about reproducibility. If the two rows differ
#: anywhere else, something in the recipe is not pinned.
ACCOUNT_FIELDS = ("run_by", "gpu")


def compare_shard_files(
    left: str | Path, right: str | Path
) -> list[tuple[str, str, str, str]]:
    """Differences between two accounts' grades for one shard.

    Returns (item_id, field, left value, right value) for every cell that
    differs outside ACCOUNT_FIELDS. An empty list is the check passing.
    """
    a = {str(r["item_id"]): r for r in read_sheet_rows(left)}
    b = {str(r["item_id"]): r for r in read_sheet_rows(right)}

    out: list[tuple[str, str, str, str]] = []
    for item_id in sorted(set(a) | set(b)):
        if item_id not in a or item_id not in b:
            side = "right" if item_id in b else "left"
            out.append((item_id, "item_id", "missing", side))
            continue
        for field in a[item_id]:
            if field in ACCOUNT_FIELDS:
                continue
            if a[item_id].get(field) != b[item_id].get(field):
                out.append(
                    (item_id, field,
                     str(a[item_id].get(field)),
                     str(b[item_id].get(field)))
                )
    return out
