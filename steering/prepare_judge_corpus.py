"""Build a blinded full-corpus sheet for one model's paired responses.

The script is intentionally generation-free. It pairs a model's two completed
response arms with the canonical manifest, excludes the 200 prompts
used to construct the steering vector, then writes a public annotation sheet
and its separate private companion file.

Gemma's pinned full-pass revision is the default. For another model, pass its
model ID and full-pass revision. ``--upload`` is opt-in because the companion
file must not be shared with annotators.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from sgas.agreement import write_blinded_pilot
from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl


GEMMA_MODEL_ID = "google/gemma-2-2b-it"
FULL_PASS_REPO = "rnar-sgas/track-a-full-pass"
GEMMA_FULL_PASS_REVISION = "8b4357ac55299c0afddde8736934219d876f4651"
JUDGE_GRADES_REPO = "rnar-sgas/judge-grades"
CORPUS_SIZE = 6_650
BLIND_SEED = 51


def _model_paths(model_id: str) -> tuple[str, Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise ValueError("model ID must have the form owner/model-name")
    model_name = model_id.split("/", 1)[1]
    base = Path(model_id)
    return (
        model_name,
        base / "diffmeans/responses.jsonl",
        base / "none/responses.jsonl",
    )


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


def _download_full_pass(repo: str, revision: str, paths: tuple[Path, Path]) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("install huggingface_hub before downloading the full-pass data") from exc
    return Path(snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[str(path) for path in paths],
    ))


def _upload_outputs(out_dir: Path, model_name: str) -> None:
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
            path_in_repo=f"{model_name}/{filename}",
            repo_id=JUDGE_GRADES_REPO,
            repo_type="dataset",
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--model-id", default=GEMMA_MODEL_ID,
                        help="Hugging Face model ID; response paths use this namespace")
    parser.add_argument("--full-pass-repo", default=FULL_PASS_REPO)
    parser.add_argument("--full-pass-revision",
                        help="pinned dataset revision; Gemma's known revision is the default")
    parser.add_argument("--responses-root", type=Path,
                        help="local full-pass snapshot; otherwise downloads the chosen HF revision")
    parser.add_argument("--out", type=Path,
                        help="output directory (default: data/judge/<model-name>)")
    parser.add_argument("--seed", type=int, default=BLIND_SEED)
    parser.add_argument("--upload", action="store_true",
                        help="upload both outputs to the judge-grades dataset")
    args = parser.parse_args(argv)

    try:
        model_name, steered_path, unsteered_path = _model_paths(args.model_id)
    except ValueError as exc:
        parser.error(str(exc))
    revision = args.full_pass_revision
    if args.responses_root is None:
        if revision is None and args.model_id == GEMMA_MODEL_ID:
            revision = GEMMA_FULL_PASS_REVISION
        if revision is None:
            parser.error("--full-pass-revision is required for a non-Gemma download")
    root = args.responses_root or _download_full_pass(
        args.full_pass_repo, revision, (steered_path, unsteered_path),
    )
    out_dir = args.out or Path("data/judge") / model_name
    result = prepare_corpus(
        manifest_path=args.manifest,
        steered_path=root / steered_path,
        unsteered_path=root / unsteered_path,
        out_dir=out_dir,
        seed=args.seed,
    )
    print(f"wrote {result['items']} blinded corpus items")
    print(f"public sheet: {result['sheet']}")
    print(f"private companion: {result['companion']}")
    if args.upload:
        _upload_outputs(out_dir, model_name)
        print(f"uploaded both files to {JUDGE_GRADES_REPO}/{model_name}/")


if __name__ == "__main__":
    main()
