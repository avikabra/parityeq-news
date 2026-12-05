"""Draw docs/flow-diagram.png: the agent swarm flow, run once per day for seven days.

    python docs/flow_diagram.py      (needs matplotlib)
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, GOLD, PURPLE, TEAL, GREEN = "#34495e", "#b8860b", "#6a4c9c", "#00838f", "#2e7d32"
STYLE = {"plain": ("#f5f7fa", BLUE), "group": ("#fff8e7", GOLD), "choose": ("#f1edf9", PURPLE),
         "carry": ("#e6f4f5", TEAL), "eval": ("#eef7ee", GREEN)}

STAGES = ["1 · INPUTS", "2 · TRY", "3 · SCORE", "4 · CHOOSE", "5 · DIGESTS", "6 · JUDGE",
          "7 · NEXT DAY", "8 · COMPARE"]

# (column, row, rows spanned, style, title); the caption in report/final.tex explains each box.
BOXES = [
    (0, 0, 1, "plain", "News articles"),
    (0, 1, 1, "plain", "Simulated people"),
    (1, 0, 1, "plain", "Possible digest"),
    (1, 1, 1, "group", "Steering group"),
    (2, 0, 1, "plain", "Article score"),
    (2, 1, 1, "group", "Movement score"),
    (3, 0, 1, "choose", "Total score"),
    (3, 1, 1, "plain", "The optimizer"),
    (4, 0, 1, "choose", "Movement digest"),
    (4, 1, 1, "plain", "Content digest"),
    (5, 0, 1, "eval", "Held-out copy 1"),
    (5, 1, 1, "eval", "Held-out copy 2"),
    (6, 0, 2, "carry", "Carry forward"),
    (7, 0, 2, "eval", "Compare copies"),
]

W, H, GAP, TOP, ROWGAP = 1.6, 1.1, 0.3, 2.9, 0.35


def box(col, row, span=1):
    x = col * (W + GAP)
    y = TOP - (row + span) * H - (row + span - 1) * ROWGAP
    return x, y, W, span * H + (span - 1) * ROWGAP


def draw():
    fig, ax = plt.subplots(figsize=(15.5, 4.6))
    ax.set_position([0, 0, 1, 1])  # 1 data unit is about 1 inch, so text sizes match the boxes
    ax.set_xlim(-0.2, 8 * (W + GAP))
    ax.set_ylim(-1.35, TOP + 0.65)
    ax.axis("off")
    spans = {}
    for col, label in enumerate(STAGES):
        ax.text(col * (W + GAP) + W / 2, TOP + 0.25, label, ha="center", va="bottom",
                fontsize=16.5, fontweight="bold", color="#5d6d7e")
    for col, row, span, style, title in BOXES:
        x, y, w, h = box(col, row, span)
        spans[col, row] = (x, y, w, h)
        fill, edge = STYLE[style]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=fill, ec=edge, lw=1.8))
        ax.text(x + w / 2, y + h / 2, "\n".join(textwrap.wrap(title, 9)), ha="center",
                va="center", fontsize=18, fontweight="bold", color="#1c2833", linespacing=1.15)

    def arrow(a, b, color=BLUE):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color,
                                     lw=1.8))

    def side(col, row, right=True, frac=0.5):
        x, y, w, h = spans[col, row]
        return (x + w if right else x), y + h * frac

    for col in range(4):  # stages 1 to 5, along both rows
        arrow(side(col, 0), side(col + 1, 0, False))
        arrow(side(col, 1), side(col + 1, 1, False), color=GOLD if col in (0, 1) else BLUE)
    for col in (1, 3):  # the version goes down to the group; the total score to the optimizer
        x, y, w, h = spans[col, 0]
        arrow((x + w / 2, y), (x + w / 2, y - ROWGAP))
    arrow(side(4, 0), side(5, 0, False), color=GREEN)  # each digest to its evaluation copy
    arrow(side(4, 1), side(5, 1, False), color=GREEN)
    for row in (0, 1):  # both copies carry forward, level with each copy
        x, y, w, h = spans[5, row]
        arrow((x + w, y + h / 2), (spans[6, 0][0], y + h / 2), color=TEAL)
    arrow(side(6, 0), side(7, 0, False), color=GREEN)

    def loop(src, dst, y, color, label, bold):
        (xs, ys, ws, _), (xd, yd, wd, _) = spans[src], spans[dst]
        a, b = xs + ws / 2, xd + wd / 2
        ax.plot([a, a, b, b], [ys, y, y, yd - 0.02], color=color, lw=1.8, ls="--")
        arrow((b, yd - 0.05), (b, yd), color=color)
        ax.text((a + b) / 2, y - 0.1, label, ha="center", va="top", fontsize=19,
                style="italic", fontweight="bold" if bold else "normal", color=color)

    bottom = spans[3, 1][1]
    loop((3, 1), (1, 1), bottom - 0.3, GOLD,
         "Within a day: back to stage 2 until no version scores lower", False)
    loop((6, 0), (0, 1), bottom - 0.95, TEAL,
         "Across days: every reader starts the next day where today left them, for 7 days", True)

    out = Path(__file__).with_name("flow-diagram.png")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    draw()
