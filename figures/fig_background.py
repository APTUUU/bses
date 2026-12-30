"""Figure 2.1: a race that rejects a good candidate with a slow start. This is a drawing and shows no data.

Usage:  python fig_background.py [output folder]

A curve is given by its loss after 1/9 of a full training, its loss after a full training, and the speed of its decline.
Makes fig_bg_race.pdf.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_results as fr

SLOW = (0.73, 0.28, 0.25)                       # starts slowly, but has the lowest loss after a full training
OTHERS = [(0.55, 0.37, 0.7), (0.605, 0.50, 0.7), (0.655, 0.56, 0.7),
          (0.785, 0.63, 0.7), (0.835, 0.68, 0.7), (0.885, 0.73, 0.7), (0.935, 0.78, 0.7), (0.985, 0.83, 0.7)]
LEVELS = (1 / 9, 1 / 3, 1)
START, RIGHT = 0.072, 2.05                      # ends of the horizontal axis; the space on the right is for the labels


def loss(curve, x):
    first, full, speed = curve
    shrink = 9 ** -speed
    floor = (full - first * shrink) / (1 - shrink)
    return floor + (first - floor) * (9 * np.asarray(x, float)) ** -speed


def check():
    """The drawing has to tell the story of the caption."""
    curves = [SLOW, *OTHERS]
    order = {x: [int(i) for i in np.argsort([loss(c, x) for c in curves])] for x in LEVELS}
    kept = order[LEVELS[0]][:3]
    assert 0 not in kept, "the slow candidate must miss the first cut"
    assert order[1][0] == 0, "the slow candidate must have the lowest loss after a full training"
    return kept, min(kept, key=lambda i: loss(curves[i], LEVELS[1]))


def race_figure():
    kept, winner = check()
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    fig.subplots_adjust(left=0.045, right=0.995, bottom=0.15, top=0.985)
    for i, c in enumerate([SLOW, *OTHERS]):
        end = 1 if i == winner else LEVELS[1] if i in kept else LEVELS[0]
        color, width = (fr.HIGHER, 1.8) if i == 0 else (fr.INK, 1.8) if i == winner else ("#949494", 1.0)
        x = np.geomspace(START * 1.03, end, 200)
        ax.plot(x, loss(c, x), color=color, lw=width, zorder=4 if i in (0, winner) else 2, solid_capstyle="round")
        for u in LEVELS:
            if u <= end:
                rejected = u == end and i != winner
                ax.plot(u, loss(c, u), marker="o", ms=4.8 if i in (0, winner) else 4.0, mfc="white" if rejected else color,
                        mec=color, mew=1.1, zorder=5)
    x = np.geomspace(LEVELS[0], 1, 200)
    ax.plot(x, loss(SLOW, x), color=fr.HIGHER, lw=1.4, ls=(0, (3.2, 2.2)), zorder=3)
    ax.plot(1, loss(SLOW, 1), marker="o", ms=4.8, mfc="white", mec=fr.HIGHER, mew=1.1, zorder=5)

    for u, text in ((LEVELS[0], "first cut: 3 of 9 continue"), (LEVELS[1], "second cut: 1 of 3 continues")):
        ax.axvline(u, color=fr.GREY, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.text(u * 1.035, 1.075, text, fontsize=fr.SMALL, color=fr.GREY, va="top", ha="left")
    small = dict(fontsize=fr.SMALL, va="center", ha="left", linespacing=1.2)
    ax.annotate("slow start, so rejected at the first cut", (LEVELS[0], loss(SLOW, LEVELS[0])), xytext=(13, 17),
                textcoords="offset points", color=fr.HIGHER_TEXT, fontsize=fr.SMALL, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.7, color=fr.HIGHER_TEXT, shrinkA=1, shrinkB=3))
    ax.text(1.06, loss(OTHERS[winner - 1], 1), "winner of the race", color=fr.INK, **small)
    ax.text(1.06, loss(SLOW, 1) - 0.004, "lowest loss, but only\nif trained in full", color=fr.HIGHER_TEXT, **small)
    ax.text(LEVELS[0] * 1.035, 0.2, "drawing, not data", fontsize=fr.SMALL, color=fr.GREY, va="bottom", ha="left", style="italic")

    ax.set_xscale("log")
    ax.set(xlim=(START, RIGHT), ylim=(0.18, 1.09), xlabel="Length of the training (share of a full training)",
           ylabel="Loss on validation data")
    ax.set_xticks(LEVELS, ["1/9", "1/3", "1"])
    ax.minorticks_off()
    ax.set_yticks([])
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    figure = race_figure()
    figure.savefig(out / "fig_bg_race.pdf")
    plt.close(figure)
