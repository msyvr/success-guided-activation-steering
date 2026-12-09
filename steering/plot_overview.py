"""Figure 1: the three read points in order of cost, the two gaps between them, and where SGAS
decides. A diagram; it reads no data."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# TrueType fonts in PDF output: AAAI and arXiv reject Type 3 fonts.
plt.rcParams["pdf.fonttype"] = 42

INK, MUTED, SHADE = "#222222", "#666666", "#f2f0ec"
COLORS = {"prompt": "#2f6db5", "peek": "#e07b39", "steer": "#3a8a5c"}
BOXES = [  # x0, title, read point, cost, color key
    (0.1, "Prompt pass\n(up to the\nsteering layer)", r"$A_{\mathrm{p}}$", "costs one probe\nevaluation", "prompt"),
    (3.55, "First 6 tokens,\nunsteered", r"$A_{\mathrm{pk}}$", "costs 6 tokens", "peek"),
    (7.0, "Same 6 tokens,\nsteered at the\nsteering layer", r"$A_{\mathrm{st}}$", "costs a steered pass", "steer"),
]
W, Y0, H = 2.9, 2.5, 2.9


def bracket(ax, x0, x1, y, up, label):
    tick = 0.25 if up else -0.25
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK, lw=0.6)
    ax.text((x0 + x1) / 2, y + (0.15 if up else -0.15), label, ha="center",
            va="bottom" if up else "top", fontsize=6.2, color=INK)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix"})
    fig, ax = plt.subplots(figsize=(3.4, 1.86))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    centers = []
    for x0, title, name, cost, key in BOXES:
        ax.add_patch(FancyBboxPatch((x0, Y0), W, H, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=SHADE, ec=COLORS[key], lw=1.0))
        cx = x0 + W / 2
        centers.append(cx)
        ax.text(cx, Y0 + H - 0.2, title, ha="center", va="top", fontsize=6.2, color=INK)
        ax.text(cx, Y0 + 1.0, name, ha="center", va="center", fontsize=7.5, color=COLORS[key])
        ax.text(cx, Y0 + 0.15, cost, ha="center", va="bottom", fontsize=5.6, color=MUTED, style="italic")
    # Only the first arrow: the steered tokens are an alternative continuation of the prompt,
    # not a step after the unsteered ones, so the row is ordered by cost from there on.
    ax.annotate("", xy=(BOXES[1][0], Y0 + H / 2), xytext=(BOXES[0][0] + W, Y0 + H / 2),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=6))

    bracket(ax, centers[0], centers[1], Y0 + H + 0.45, True,
            "predictive power lost by deciding\n" r"before generation: $A_{\mathrm{pk}} - A_{\mathrm{p}}$")
    bracket(ax, centers[1], centers[2], Y0 - 0.45, False,
            "predictive power gained from\n" r"the steered states: $A_{\mathrm{st}} - A_{\mathrm{pk}}$")
    ax.text(centers[0], 0.2, "SGAS decides here,\nbefore any generation", ha="center", va="bottom",
            fontsize=5.8, color=COLORS["prompt"])
    ax.annotate("", xy=(centers[0], Y0 - 0.05), xytext=(centers[0], 1.25),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["prompt"], lw=0.8, mutation_scale=6))

    fig.tight_layout(pad=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=300)


if __name__ == "__main__":
    main()
