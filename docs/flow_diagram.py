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

STAGES = ["STAGE 1 · INPUTS", "STAGE 2 · TRY A VERSION", "STAGE 3 · SCORE", "STAGE 4 · CHOOSE",
          "STAGE 5 · TWO DIGESTS", "STAGE 6 · EVALUATE", "STAGE 7 · NEXT DAY", "AFTER DAY 7"]

# (column, row, rows spanned, style, title, text); row 0 is the top row.
BOXES = [
    (0, 0, 1, "plain", "News articles",
     "Every article GDELT collected about the day's biggest event."),
    (0, 1, 1, "plain", "Simulated people",
     "Made-up people matching the public in age and politics."),
    (1, 0, 1, "plain", "A possible digest",
     "A few of the articles, picked and put in an order."),
    (1, 1, 1, "group", "Demographic group",
     "Each person reads the version and answers the questions again."),
    (2, 0, 1, "plain", "Article score",
     "How one-sided the picked articles are, and how often a claim repeats."),
    (2, 1, 1, "group", "Movement score",
     "How far people moved beyond what all the articles would cause, and since day 1."),
    (3, 0, 1, "choose", "Total score",
     "The article score plus the movement score, each with a weight."),
    (3, 1, 1, "plain", "The optimizer",
     "Keeps the version with the lowest total score."),
    (4, 0, 1, "choose", "First digest",
     "Chosen with the total score."),
    (4, 1, 1, "plain", "Second digest",
     "Chosen with the article score only."),
    (5, 0, 1, "eval", "Evaluation copy 1",
     "A held-out group reads the first digest."),
    (5, 1, 1, "eval", "Evaluation copy 2",
     "The same held-out group, in a second copy, reads the second digest."),
    (6, 0, 2, "carry", "Carry forward",
     "Every person keeps what they now believe, the claims they have seen, and an interest "
     "profile rewritten from what they opened. The next day starts from here."),
    (7, 0, 2, "eval", "The comparison",
     "How far each evaluation copy moved over the week, above all among people who began "
     "undecided."),
]

W, H, GAP, TOP, ROWGAP = 2.55, 1.75, 0.42, 4.6, 0.4


def box(col, row, span=1):
    x = col * (W + GAP)
    y = TOP - (row + span) * H - (row + span - 1) * ROWGAP
    return x, y, W, span * H + (span - 1) * ROWGAP


def draw():
    fig, ax = plt.subplots(figsize=(24, 6.2))
    ax.set_xlim(-0.2, 8 * (W + GAP))
    ax.set_ylim(-0.75, TOP + 0.7)
    ax.axis("off")
    spans = {}
    for col, label in enumerate(STAGES):
        ax.text(col * (W + GAP) + W / 2, TOP + 0.25, label, ha="center", va="bottom",
                fontsize=10.5, fontweight="bold", color="#5d6d7e")
    for col, row, span, style, title, text in BOXES:
        x, y, w, h = box(col, row, span)
        spans[col, row] = (x, y, w, h)
        fill, edge = STYLE[style]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=fill, ec=edge, lw=1.8))
        cy = y + h / 2
        ax.text(x + w / 2, cy + 0.22, title, ha="center", va="bottom", fontsize=12,
                fontweight="bold", color="#1c2833")
        ax.text(x + w / 2, cy + 0.1, "\n".join(textwrap.wrap(text, 26)), ha="center",
                va="top", fontsize=9.2, color="#2c3e50", linespacing=1.4)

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
    arrow(side(5, 0), side(6, 0, False, 0.75), color=TEAL)  # both copies carry forward
    arrow(side(5, 1), side(6, 0, False, 0.25), color=TEAL)
    arrow(side(6, 0), side(7, 0, False), color=GREEN)

    def loop(src, dst, y, color, label, bold):
        (xs, ys, ws, _), (xd, yd, wd, _) = spans[src], spans[dst]
        a, b = xs + ws / 2, xd + wd / 2
        ax.plot([a, a, b, b], [ys, y, y, yd - 0.02], color=color, lw=1.8, ls="--")
        arrow((b, yd - 0.05), (b, yd), color=color)
        ax.text((a + b) / 2, y - 0.1, label, ha="center", va="top", fontsize=10,
                style="italic", fontweight="bold" if bold else "normal", color=color)

    bottom = spans[3, 1][1]
    loop((3, 1), (1, 1), bottom - 0.3, GOLD,
         "Within a day: each new version goes back to Stage 2 until none scores lower", False)
    loop((6, 0), (0, 1), bottom - 0.8, TEAL,
         "Across days: everyone starts the next day where today left them, for seven days", True)

    out = Path(__file__).with_name("flow-diagram.png")
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    draw()
