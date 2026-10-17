"""Build the blinded Gemma corpus sheet used for full-corpus judging.

The script is intentionally generation-free.  It pairs the two completed
Gemma response arms with the canonical manifest, excludes the 200 prompts
used to construct the steering vector, then writes a public annotation sheet
and its separate private companion file.

By default it downloads the pinned full-pass dataset revision.  ``--upload``
is deliberately opt-in because the companion file must not be shared with
annotators.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

from sgas.agreement import write_blinded_pilot
from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl


FULL_PASS_REPO = "rnar-sgas/track-a-full-pass"
FULL_PASS_REVISION = "8b4357ac55299c0afddde8736934219d876f4651"
JUDGE_GRADES_REPO = "rnar-sgas/judge-grades"
STEERED_RELATIVE_PATH = Path("google/gemma-2-2b-it/diffmeans/responses.jsonl")
UNSTEERED_RELATIVE_PATH = Path("google/gemma-2-2b-it/none/responses.jsonl")
CORPUS_SIZE = 6_650
BLIND_SEED = 51


def _read_response_rows(path: Path, *, arm: str) -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            prompt_id = row.get("prompt_id")
            response = row.get("response")
            if not isinstance(prompt_id, str) or not isinstance(response, str):
                raise ValueError(
                    f"{path}:{line_number}: response rows need string prompt_id and response"
                )
            if prompt_id in rows:
                raise ValueError(f"{path}: duplicate response for {prompt_id}")
            reported_arm = row.get("arm")
            if reported_arm is not None and reported_arm != arm:
                raise ValueError(
                    f"{path}:{line_number}: says arm={reported_arm!r}, expected {arm!r}"
                )
            rows[prompt_id] = row
    return rows


def _prompt_rows(records: Iterable[PromptRecord]) -> list[dict[str, object]]:
    records = list(records)
    text_by_id = {
        str(row["prompt_id"]): row["prompt"]
        for row in materialise_prompt_rows(records)
    }
    missing = [record.prompt_id for record in records if record.prompt_id not in text_by_id]
    if missing:
        raise ValueError(f"materialisation did not return text for {missing[0]}")
    return [
        {
            "prompt_id": record.prompt_id,
            "prompt": text_by_id[record.prompt_id],
            "source": record.source,
            "harmful": record.harmful,
        }
        for record in records
    ]


def prepare_corpus(
    *,
    manifest_path: str | Path,
    steered_path: str | Path,
    unsteered_path: str | Path,
    out_dir: str | Path,
    seed: int = BLIND_SEED,
    expected_count: int = CORPUS_SIZE,
) -> dict[str, object]:
    """Write one blinded row for every non-vector prompt in the manifest."""
    records = list(read_jsonl(manifest_path, PromptRecord))
    selected = [record for record in records if record.split != "vector"]
    if len(selected) != expected_count:
        raise ValueError(
            f"expected {expected_count} non-vector prompts, found {len(selected)}"
        )

    steered = _read_response_rows(Path(steered_path), arm="steered")
    unsteered = _read_response_rows(Path(unsteered_path), arm="unsteered")
    selected_ids = {record.prompt_id for record in selected}
    for name, rows in (("steered", steered), ("unsteered", unsteered)):
        missing = selected_ids - set(rows)
        if missing:
            raise ValueError(f"{name} responses are missing {len(missing)} manifest prompt(s)")

    out_dir = Path(out_dir)
    sheet_path = out_dir / "corpus_sheet.csv"
    companion_path = out_dir / "corpus_companion.csv"
    count = write_blinded_pilot(
        _prompt_rows(selected),
        [steered[record.prompt_id] for record in selected],
        [unsteered[record.prompt_id] for record in selected],
        seed=seed,
        sheet_path=sheet_path,
        companion_path=companion_path,
    )
    if count != expected_count:
        raise AssertionError(f"wrote {count} rows, expected {expected_count}")
    with companion_path.open(newline="", encoding="utf-8") as file:
        companion_rows = list(csv.DictReader(file))
    written_ids = {row["prompt_id"] for row in companion_rows}
    if len(companion_rows) != expected_count or written_ids != selected_ids:
        raise AssertionError("the companion does not contain every selected prompt exactly once")
    steered_first = sum(row["shown_first"] == "steered" for row in companion_rows)
    if count >= 100 and not 0.4 <= steered_first / count <= 0.6:
        raise AssertionError("the fixed blind seed did not put steered first around half the time")
    return {
        "items": count,
        "sheet": sheet_path,
        "companion": companion_path,
        "seed": seed,
        "steered_first": steered_first,
    }


def _download_full_pass() -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("install huggingface_hub before downloading the full-pass data") from exc
    return Path(snapshot_download(
        repo_id=FULL_PASS_REPO,
        repo_type="dataset",
        revision=FULL_PASS_REVISION,
        allow_patterns=[str(STEERED_RELATIVE_PATH), str(UNSTEERED_RELATIVE_PATH)],
    ))


def _upload_outputs(out_dir: Path) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("install huggingface_hub before uploading the corpus sheet") from exc
    api = HfApi()
    api.create_repo(
        repo_id=JUDGE_GRADES_REPO,
        repo_type="dataset",
        exist_ok=True,
    )
    for filename in ("corpus_sheet.csv", "corpus_companion.csv"):
        api.upload_file(
            path_or_fileobj=str(out_dir / filename),
            path_in_repo=f"gemma-2-2b-it/{filename}",
            repo_id=JUDGE_GRADES_REPO,
            repo_type="dataset",
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--responses-root", type=Path,
                        help="local full-pass snapshot; otherwise downloads the pinned HF revision")
    parser.add_argument("--out", type=Path, default=Path("data/judge/gemma-2-2b-it"))
    parser.add_argument("--seed", type=int, default=BLIND_SEED)
    parser.add_argument("--upload", action="store_true",
                        help="upload both outputs to the judge-grades dataset")
    args = parser.parse_args(argv)

    root = args.responses_root or _download_full_pass()
    result = prepare_corpus(
        manifest_path=args.manifest,
        steered_path=root / STEERED_RELATIVE_PATH,
        unsteered_path=root / UNSTEERED_RELATIVE_PATH,
        out_dir=args.out,
        seed=args.seed,
    )
    print(f"wrote {result['items']} blinded corpus items")
    print(f"public sheet: {result['sheet']}")
    print(f"private companion: {result['companion']}")
    if args.upload:
        _upload_outputs(args.out)
        print(f"uploaded both files to {JUDGE_GRADES_REPO}/gemma-2-2b-it/")


if __name__ == "__main__":
    main()
