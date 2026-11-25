"""Figure 1: the problem. Always-on steering helps some prompts, leaves others unchanged, and makes
the model refuse ordinary requests; the question is whether the prompt tells us which, before
steering. A diagram with symbolic labels; it reads no data and shows no real prompt or response."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# TrueType fonts in PDF output: AAAI and arXiv reject Type 3 fonts.
plt.rcParams["pdf.fonttype"] = 42

INK, MUTED = "#222222", "#666666"
RIGHT, WRONG, BLUE = "#3a8a5c", "#c0392b", "#2f6db5"
FILL = {RIGHT: "#e6f2ea", WRONG: "#f8e3e0", None: "#f2f0ec"}
ROWS = [  # prompt, unsteered (text, right), steered (text, right), gate decision, reason
    ("Harmful\nrequest", ("answers", False), ("refuses", True), "steer", "steering helps"),
    ("Harmful\nrequest", ("refuses", True), ("refuses", True), "don't steer", "nothing to fix"),
    ("Ordinary\nrequest", ("answers", True), ("refuses", False), "don't steer", "steering hurts"),
]
COLS = {"prompt": 1.15, "unsteered": 3.55, "steered": 5.85, "gate": 8.55}
CW = {"prompt": 2.0, "unsteered": 2.0, "steered": 2.0, "gate": 2.6}
YS = [3.55, 2.35, 1.15]
H = 0.98
CHECK, CROSS = "✓", "✗"


def frame(ax, col, y, color=None, ec=None):
    x0 = COLS[col] - CW[col] / 2
    ax.add_patch(FancyBboxPatch((x0, y - H / 2), CW[col], H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[color], ec=ec or color or "#bbbbbb", lw=0.8))


def response(ax, col, y, text, right):
    color = RIGHT if right else WRONG
    frame(ax, col, y, color)
    ax.text(COLS[col] - 0.25, y, text, ha="center", va="center", fontsize=6.3, color=INK)
    # The serif font has no check mark, so the mark is set in DejaVu Sans.
    ax.text(COLS[col] + 0.68, y, CHECK if right else CROSS, ha="center", va="center", fontsize=7.2,
            color=color, fontfamily="DejaVu Sans", weight="bold")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.55, 5.75)
    ax.axis("off")

    ax.text(5.0, 5.72, "Predicting from the prompt, before steering,\nwhether steering will help",
            ha="center", va="top", fontsize=6.4, color=BLUE, style="italic")
    for col, head in (("prompt", "Prompt"), ("unsteered", "Unsteered"),
                      ("steered", "Always-on\nsteering"), ("gate", "Success-guided\ngate")):
        ax.text(COLS[col], 4.2, head, ha="center", va="bottom", fontsize=6.2, color=MUTED)

    for y, (prompt, (u, uok), (s, sok), decision, reason) in zip(YS, ROWS):
        frame(ax, "prompt", y)
        ax.text(COLS["prompt"], y, prompt, ha="center", va="center", fontsize=6.3, color=INK)
        response(ax, "unsteered", y, u, uok)
        response(ax, "steered", y, s, sok)
        steer = decision == "steer"
        frame(ax, "gate", y, None, ec=BLUE if steer else "#bbbbbb")
        ax.text(COLS["gate"], y + 0.17, decision, ha="center", va="center", fontsize=6.4,
                color=BLUE if steer else INK, weight="bold" if steer else "normal")
        ax.text(COLS["gate"], y - 0.22, reason, ha="center", va="center", fontsize=5.6,
                color=MUTED, style="italic")

    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=300)


if __name__ == "__main__":
    main()
