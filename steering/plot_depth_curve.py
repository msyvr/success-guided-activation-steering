"""Draw the paper's depth curve: A_prompt at every layer, from the one test read.

    python -m steering.plot_depth_curve --out ../rnar-paper/figures/read-points-by-layer.pdf

Reads the exploratory depth curve the test read wrote
(`numbers["exploratory.depth_curve.<readout>.L<n>"]` in
results/read/test_labels_h2o-danube2-1.8b-chat.json): a linear probe on the
prompt pass at each layer, both readouts, on Danube's harmful test prompts.
Layers above the steering layer L are shaded, since a gate deciding before
steering can't read them. Nothing is fit or chosen here; it only plots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TrueType fonts in PDF output: AAAI and arXiv reject Type 3 fonts.
plt.rcParams["pdf.fonttype"] = 42

READ = Path("results/read/test_labels_h2o-danube2-1.8b-chat.json")
READOUTS = (("last_token", "final prompt token", "#2a78d6"),
            ("mean_pool", "mean over prompt tokens", "#eb6834"))
INK, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#e6e5e1", "#f0efec"


def curve(numbers: dict, readout: str) -> list[tuple[int, float]]:
    prefix = f"exploratory.depth_curve.{readout}.L"
    points = [(int(k[len(prefix):]), v["auroc"]) for k, v in numbers.items() if k.startswith(prefix)]
    return sorted(points)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--read", type=Path, default=READ)
    parser.add_argument("--steering-layer", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    numbers = json.loads(args.read.read_text(encoding="utf-8"))["numbers"]
    L = args.steering_layer

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    layers = [l for l, _ in curve(numbers, "last_token")]
    ax.axvspan(L + 0.5, max(layers) + 0.5, color=SHADE, lw=0, zorder=0)
    ax.text(L + 0.9, 0.746, "past $L$: not readable by a gate", color=MUTED,
            fontsize=6.5, va="top")
    ax.axvline(L, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(L - 0.3, 0.745, f"$L = {L}$", color=MUTED, fontsize=7, ha="right", va="top")
    ax.axhline(0.5, color=MUTED, lw=0.6, zorder=1)
    ax.text(0, 0.503, "chance", color=MUTED, fontsize=6.5, va="bottom")

    for readout, label, color in READOUTS:
        xs, ys = zip(*curve(numbers, readout))
        ax.plot(xs, ys, color=color, lw=1.5, marker="o", ms=2.6, label=label, zorder=3)
        ax.text(xs[-1] + 0.4, ys[-1], label.split(" ")[0], color=INK, fontsize=6.5, va="center")

    ax.set_xlim(-0.5, max(layers) + 2.6)
    ax.set_ylim(0.5, 0.75)
    ax.set_xticks(range(0, max(layers) + 1, 4))
    ax.set_xlabel("Layer the probe reads")
    ax.set_ylabel("Prediction of steering success\nfrom the prompt (AUROC)")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=6.5, handlelength=1.6,
              bbox_to_anchor=(1.0, 0.02))
    fig.tight_layout(pad=0.3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    if args.out.suffix == ".pdf":
        fig.savefig(args.out.with_suffix(".png"), dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
