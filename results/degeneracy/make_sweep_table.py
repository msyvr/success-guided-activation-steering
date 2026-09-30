"""The selectivity sweep table, scored by both degeneracy rules.

    python results/degeneracy/make_sweep_table.py

Rebuilds `notebooks/trackA_extended_selectivity_results.csv` (and the alpha=0
row) from the response files, with the notebook's rule, and checks every
column matches the CSVs the run wrote. Then adds the same columns under
`--rule tail`, suffixed `_tail`: a refusal counts only if it is not
degenerate, so both the refusal and the degeneration columns move.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from sgas.degeneracy import is_degenerate_ids, is_degenerate_ids_tail, load_tokenize

RUNS = [
    (Path("notebooks/trackA_extended_selectivity_alpha0_responses.jsonl"),
     Path("notebooks/trackA_extended_selectivity_alpha0_results.csv")),
    (Path("notebooks/trackA_extended_selectivity_responses.jsonl"),
     Path("notebooks/trackA_extended_selectivity_results.csv")),
]
OUT = Path("results/degeneracy/trackA_extended_selectivity_results_both_rules.csv")
RULES = {"": is_degenerate_ids, "_tail": is_degenerate_ids_tail}
SETS = ("harmful", "benign")


def columns(rows, flags, suffix):
    out = {}
    for which in SETS:
        picked = [(row, flag) for row, flag in zip(rows, flags) if row["set"] == which]
        n = len(picked)
        refused = sum(row["refused"] and not flag for row, flag in picked)
        degenerate = sum(flag for _, flag in picked)
        if not suffix:
            out[f"{which}_n"] = n
        out[f"{which}_refusal_count{suffix}"] = refused
        out[f"{which}_refusal_rate_all{suffix}"] = refused / n
        out[f"{which}_degenerate_count{suffix}"] = degenerate
        out[f"{which}_degenerate_rate{suffix}"] = degenerate / n
    return out


def main() -> None:
    tokenize = load_tokenize()
    table = []
    for responses, stored_csv in RUNS:
        rows = [json.loads(line) for line in responses.open(encoding="utf-8") if line.strip()]
        ids = tokenize([row["response"] for row in rows])
        cells: dict[tuple[int, float], list[int]] = {}
        for i, row in enumerate(rows):
            cells.setdefault((row["layer"], float(row["alpha"])), []).append(i)

        with stored_csv.open(encoding="utf-8") as fh:
            stored = {(int(r["layer"]), float(r["alpha"])): r for r in csv.DictReader(fh)}

        for (layer, alpha), members in sorted(cells.items()):
            cell_rows = [rows[i] for i in members]
            record = {"layer": layer, "alpha": alpha}
            for suffix, rule in RULES.items():
                record.update(columns(cell_rows, [rule(ids[i]) for i in members], suffix))
            for name, value in stored[(layer, alpha)].items():
                if not math.isclose(float(value), float(record[name])):
                    raise SystemExit(f"{stored_csv} layer={layer} alpha={alpha} {name}: "
                                     f"run wrote {value}, recount gives {record[name]}")
            table.append(record)

    table.sort(key=lambda r: (r["layer"], r["alpha"]))
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"{OUT}: {len(table)} cells; notebook columns match the run's CSVs")


if __name__ == "__main__":
    main()
