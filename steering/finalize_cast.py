"""Select CAST's legal layer and export gate scores from GPU similarities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sgas.arms import load_scores
from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split

MANIFEST = Path("data/manifest.jsonl")
SPLIT = Path("data/b5/split.jsonl")
RAW = Path("outputs/cast/raw_scores_all_layers.jsonl")
OUTPUT = Path("results/gates/scores_cast_h2oai_h2o-danube2-1.8b-chat.jsonl")


def f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def choose_layer(raw: dict[str, dict], manifest: dict[str, PromptRecord],
                 val_ids: list[str], steering_layer: int,
                 threshold_min: float = 0.0, threshold_max: float = 0.2,
                 threshold_step: float = 0.0005) -> dict:
    positives = {pid for pid in val_ids if manifest[pid].harmful}
    best: dict | None = None
    for layer in range(steering_layer + 1):
        for step in range(round((threshold_max - threshold_min) / threshold_step)):
            threshold = threshold_min + step * threshold_step
            for direction in ("larger", "smaller"):
                # IBM's pinned library names the *threshold*: larger means
                # similarity < threshold, smaller means similarity > threshold.
                selected = {
                    pid for pid in val_ids
                    if ((raw[pid][str(layer)] > threshold) ==
                        (direction == "smaller"))
                }
                tp = len(selected & positives)
                score = f1(tp, len(selected) - tp, len(positives) - tp)
                if best is None or score > best["f1"]:
                    best = {"layer": layer, "threshold": threshold,
                            "direction": direction, "f1": score}
    assert best is not None
    best["always_harmful_f1"] = f1(len(positives), len(val_ids) - len(positives), 0)
    best["candidate_layers"] = steering_layer + 1
    return best


def read_plain_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steering-layer", type=int, required=True,
                        help="Danube's chosen steering layer L")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--search", type=Path,
                        default=Path("data/cast/selection_search.json"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--include-test", action="store_true",
                        help="only after the predictor's test read; logs this read")
    parser.add_argument("--mmlu", type=Path,
                        help="canonical data/mmlu/mmlu_questions.jsonl when available")
    args = parser.parse_args()

    manifest = {r.prompt_id: r for r in read_jsonl(MANIFEST, PromptRecord)}
    split = read_split(SPLIT, MANIFEST, allow_test=args.include_test,
                       purpose="CAST score export after predictor test read" if args.include_test else "")
    val_ids = split.ids("val")
    expected = set(split.ids("train") + val_ids)
    expected.update(pid for pid, row in manifest.items() if row.split == "eval_only")
    if args.include_test:
        expected.update(split.ids("test"))
    mmlu_ids = set()
    if args.mmlu:
        mmlu_ids = {row["prompt_id"] for row in read_plain_jsonl(args.mmlu)}
        expected.update(mmlu_ids)

    raw: dict[str, dict] = {}
    for row in read_plain_jsonl(args.raw):
        pid = row["prompt_id"]
        if pid in raw:
            raise ValueError(f"duplicate raw CAST score: {pid}")
        raw[pid] = row["raw"]
    split.guard(raw)
    missing = expected - set(raw)
    extra = set(raw) - expected
    if missing or extra:
        raise ValueError(f"raw CAST scores: {len(missing)} missing, {len(extra)} extra; "
                         f"examples {sorted(missing)[:2]}, {sorted(extra)[:2]}")
    if args.steering_layer < 0 or any(
        str(args.steering_layer) not in scores for scores in raw.values()
    ):
        raise ValueError("steering layer is outside the scored CAST layers")

    search = json.loads(args.search.read_text())
    selected = choose_layer(raw, manifest, val_ids, args.steering_layer,
                            search["threshold_min"], search["threshold_max"],
                            search["threshold_step"])
    layer = str(selected["layer"])
    # IBM's comparator is reversed from the usual reading of the label.
    # The arm runner requires a larger exported score to steer sooner.
    sign = -1 if selected["direction"] == "larger" else 1
    rows = []
    for pid in sorted(expected):
        score = sign * float(raw[pid][layer])
        if not math.isfinite(score):
            raise ValueError(f"non-finite CAST score for {pid}")
        rows.append({"prompt_id": pid, "gate": "cast", "score": score})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    loaded = load_scores(args.output)
    if len(loaded) != len(rows):
        raise ValueError("sgas.arms.load_scores did not load every CAST score")
    summary = {**selected, "steering_layer": args.steering_layer,
               "score_sign": sign, "n_scores": len(rows),
               "n_mmlu": len(mmlu_ids),
               "includes_test": args.include_test,
               "comparison": "IBM threshold larger => similarity < threshold; smaller => similarity > threshold"}
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
