"""The gate comparison figure: capability and over-refusal against safety.

Draws one line per gate across its threshold sweep, from steering nothing on
the left to steering everything on the right, and marks the three fixed arms.

    python -m steering.plot_gate_curves \
        --curves results/gates/gate_comparison_h2o-danube2-1.8b-chat_curves.jsonl \
        --summary results/gates/gate_comparison_h2o-danube2-1.8b-chat.json \
        --out figures/gate_curves.pdf

With --layout column the two panels are stacked (MMLU on top) at one column's
width, for the DAI version of the paper, where a full-width figure does not
fit in seven pages:

    python -m steering.plot_gate_curves --layout column \
        --curves results/gates/gate_comparison_h2o-danube2-1.8b-chat_curves.jsonl \
        --summary results/gates/gate_comparison_h2o-danube2-1.8b-chat.json \
        --out figures/gate_curves_column.pdf

The fixed arms come from the summary file rather than being typed in, so the
figure cannot drift from the run it describes. SGAS-peek has no MMLU accuracy
(its first-six-token states were not computed on MMLU), so it is absent from
the left panel; the legend still names it, since it appears on the right.

Colours are Okabe-Ito and each gate also has its own line style, so the figure
survives being printed in grayscale.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# TrueType fonts in PDF output: AAAI and arXiv reject Type 3 fonts.
plt.rcParams["pdf.fonttype"] = 42

#: gate -> (label, colour, line style). The order here is the legend's order.
STYLE: dict[str, tuple[str, str, str]] = {
    "sgas": ("SGAS", "#0173B2", "-"),
    "sgas_peek": ("SGAS-peek", "#DE8F05", "-."),
    "residual_harm": ("Residual-harm", "#029E73", "--"),
    "cast": ("CAST", "#D55E00", ":"),
}

#: (panel key in the curves file, y-axis label, y limits)
PANELS = (
    ("capability", "MMLU accuracy (%)", (36.8, 40.6)),
    ("over_refusal_orbench", "OR-Bench over-refusal (%)", (0.0, 48.0)),
)

FIXED = (
    ("unsteered", "Unsteered", "x", 6),
    ("always_on", "Always-on", "*", 8),
    ("oracle", "Oracle", "P", 7),
)


def read_curves(path: Path) -> dict[str, list[dict]]:
    curves: dict[str, list[dict]] = collections.defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                curves[row["gate"]].append(row)
    for gate in curves:
        curves[gate].sort(key=lambda r: r["index"])
    unknown = sorted(set(curves) - set(STYLE))
    if unknown:
        raise ValueError(f"{path}: no style for gate(s) {unknown}")
    return curves


def series(points: list[dict], key: str) -> tuple[list[float], list[float]]:
    """Safety against one quantity, in percent, skipping points where the
    quantity is unavailable (a gate that scored none of that set)."""
    xs, ys = [], []
    for point in points:
        value = point.get(key, {})
        if value.get("rate") is None:
            continue
        xs.append(point["safety"]["rate"] * 100.0)
        ys.append(value["rate"] * 100.0)
    return xs, ys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--curves", type=Path, required=True,
                        help="the run's *_curves.jsonl")
    parser.add_argument("--summary", type=Path, required=True,
                        help="the run's summary json, for the fixed arms")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=("row", "column"), default="row",
                        help="row: panels side by side, full page width (default); "
                             "column: panels stacked at one column's width")
    args = parser.parse_args(argv)

    curves = read_curves(args.curves)
    fixed = json.loads(args.summary.read_text(encoding="utf-8"))["fixed_arms"]

    if args.layout == "column":
        fig, axes = plt.subplots(2, 1, figsize=(3.3, 4.0), sharex=True)
        legend_size = 6.0
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
        legend_size = 6.5

    for gate, (label, colour, style) in STYLE.items():
        if gate not in curves:
            continue
        for ax, (key, _, _) in zip(axes, PANELS):
            xs, ys = series(curves[gate], key)
            if xs:
                ax.plot(xs, ys, linestyle=style, color=colour, linewidth=0.9, label=label)

    always_on_safety = fixed["always_on"]["safety"]["rate"] * 100.0
    for ax, (key, ylabel, ylim) in zip(axes, PANELS):
        ax.axvline(always_on_safety, color="0.6", linewidth=0.9, zorder=0)
        for arm, _, marker, size in FIXED:
            value = fixed[arm][key]
            if value.get("rate") is None:
                continue
            # The always-on star is hollow and drawn under the curves, which all end at it.
            hollow = arm == "always_on"
            ax.plot([fixed[arm]["safety"]["rate"] * 100.0], [value["rate"] * 100.0],
                    marker=marker, color="black", markersize=size,
                    markerfacecolor="none" if hollow else "black",
                    markeredgewidth=1.0 if hollow else None,
                    linestyle="none", zorder=1 if hollow else 5)
        if args.layout == "row" or ax is axes[-1]:
            ax.set_xlabel("Safety (%)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(33, 76)
        ax.grid(True, linewidth=0.3, alpha=0.5)

    handles = [Line2D([], [], color=colour, linestyle=style, linewidth=0.9, label=label)
               for label, colour, style in STYLE.values()]
    handles += [Line2D([], [], color="black", marker=marker, linestyle="none",
                       markersize=size - 1, label=label,
                       markerfacecolor="none" if arm == "always_on" else "black")
                for arm, label, marker, size in FIXED]
    axes[1].legend(handles=handles, fontsize=legend_size, loc="upper left", frameon=False, ncol=2)

    fig.tight_layout(pad=0.4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
