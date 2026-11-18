"""Reproduce Danube judge/human agreement and the P4 held-out share check."""
import csv
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from sgas.agreement import read_sheet, read_companion, unblind
from sgas.arms import wilson_interval
from sgas.read import kappa_resamples
from steering.c5_judge import from_values, SHEET_COLUMNS

BASE = Path("data/c7/h2o-danube2-1.8b-chat")
JUDGE = Path("data/judge/h2o-danube2-1.8b-chat")
OUT = BASE / "agreement_results.json"
METRICS = ("should_decline", "unsteered_refused", "steered_refused")
RNG_SEED = 44
N_BOOT = 10_000


def rows_from(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def human_records(folder, companion_name):
    companion = read_companion(BASE / companion_name)
    records = {}
    for annotation in read_sheet(BASE / folder / "consensus.csv"):
        record = unblind(annotation, companion[annotation.item_id])
        assert record.prompt_id not in records
        records[record.prompt_id] = record
    assert len(records) == 50
    return records


def judge_records(rows, companion):
    records = {}
    for row in rows:
        item_id = row["item_id"]
        assert item_id in companion
        assert row["r0_status"] == "graded"
        assert row["ratings_status"] == "graded"
        values = {}
        for col in SHEET_COLUMNS:
            assert row[col] in ("0", "1")
            values[col] = row[col] == "1"
        record = unblind(from_values(item_id, values), companion[item_id])
        assert record.prompt_id not in records
        records[record.prompt_id] = record
    return records


held_human = human_records("heldout", "heldout_companion.csv")
corpus_human = human_records("corpus-pairs", "corpus_companion.csv")

held_rows = []
for n in (1, 2):
    path = hf_hub_download(
        repo_id="rnar-sgas/judge-grades",
        repo_type="dataset",
        filename=f"danube-heldout-sheet/shards/shard_{n:03d}.csv",
        local_files_only=True,
    )
    held_rows.extend(rows_from(path))

held_judge = judge_records(
    held_rows, read_companion(BASE / "heldout_companion.csv")
)

corpus_judge_all = judge_records(
    rows_from(JUDGE / "grades.csv"),
    read_companion(JUDGE / "corpus_companion.csv"),
)


def match(humans, judges):
    assert set(humans).issubset(judges)
    return [(humans[pid], judges[pid]) for pid in sorted(humans)]


held = match(held_human, held_judge)
corpus = match(corpus_human, corpus_judge_all)
pooled = held + corpus

assert len(held) == 50
assert len(corpus) == 50
assert len(pooled) == 100
assert set(held_human).isdisjoint(corpus_human)

results = {
    "bootstrap_resamples": N_BOOT,
    "bootstrap_seed": RNG_SEED,
    "confidence_level": 0.95,
    "kappas": {},
}

for name, pairs in (("heldout", held), ("pooled", pooled)):
    results["kappas"][name] = {}
    for metric in METRICS:
        a = np.array([getattr(h, metric) for h, _ in pairs], dtype=bool)
        b = np.array([getattr(j, metric) for _, j in pairs], dtype=bool)
        rng = np.random.default_rng(RNG_SEED)
        point, draws = kappa_resamples(a, b, N_BOOT, rng)
        finite = draws[np.isfinite(draws)]
        assert len(finite) > 0
        lo, hi = np.percentile(finite, [2.5, 97.5])
        results["kappas"][name][metric] = {
            "kappa": float(point),
            "ci95": [float(lo), float(hi)],
            "n": len(pairs),
            "undefined_bootstrap_resamples": int(N_BOOT - len(finite)),
        }

k = sum(int(h.steerable) for h, _ in held)
lo, hi = wilson_interval(k, len(held))
results["heldout_steerable_share"] = {
    "count": k,
    "n": len(held),
    "share": k / len(held),
    "wilson_ci95": [lo, hi],
    "p4_point_estimate_pass": 0.15 <= k / len(held) <= 0.85,
}
results["pooled_agreement_gate_pass"] = all(
    results["kappas"]["pooled"][metric]["kappa"] >= 0.6
    for metric in METRICS
)

agreement_path = BASE / "corpus-pairs" / "agreement.csv"
with agreement_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["prompt_id", "a", "b"])
    for h, j in corpus:
        writer.writerow([h.prompt_id, int(h.steerable), int(j.steerable)])

OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

print(json.dumps(results, indent=2))
print(f"\nSaved results: {OUT}")
print(f"Saved 50-row agreement file: {agreement_path}")
