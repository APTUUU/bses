"""Figure 1.1: the ranks of 40 random GPT configurations after a very short and after a full training.

Usage:  python fig_intro.py <fidelity-check folder> [output folder]

<fidelity-check folder> holds part0 ... part3/rows.jsonl, the 160 trainings of the 40 configurations (Chapter 6).
Makes fig_intro_ranks.pdf and prints the counts that Chapters 1 and 6 state.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_results as fr

SHORT, FULL, GOOD = 48, 1296, 5          # training steps; number of configurations that are drawn in color


def load(folder):
    rows = [json.loads(line) for p in sorted(Path(folder).glob("part*")) for line in open(p / "rows.jsonl")]
    loss = {s: {r["config_index"]: r["loss"] for r in rows if r["steps"] == s} for s in (SHORT, FULL)}
    assert len(loss[SHORT]) == len(loss[FULL]) == 40
    return {s: {c: i + 1 for i, c in enumerate(sorted(d, key=d.get))} for s, d in loss.items()}


def counts(rank):
    n = len(rank[FULL])
    best = sorted(rank[FULL], key=rank[FULL].get)[:GOOD]
    kept = n // 3                         # a race with a factor of 3 keeps the best third
    return dict(best=best, kept=kept, short_ranks=[rank[SHORT][c] for c in best],
                rejected=sum(rank[SHORT][c] > kept for c in best))


def rank_figure(rank):
    k = counts(rank)
    n = len(rank[FULL])
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    fig.subplots_adjust(left=0.235, right=0.735, bottom=0.035, top=0.875)
    ax.axhspan(0.2, k["kept"] + 0.5, xmin=0, xmax=0.09, color="black", alpha=0.07, lw=0)
    for c in rank[FULL]:
        good = c in k["best"]
        lost = good and rank[SHORT][c] > k["kept"]
        color = fr.HIGHER if good else "#B4B4B4"
        ax.plot([0, 1], [rank[SHORT][c], rank[FULL][c]], color=color, lw=1.7 if good else 0.7, zorder=4 if good else 2,
                ls=(0, (3.2, 1.8)) if lost else "-")
        for x, s in ((0, SHORT), (1, FULL)):
            ax.plot(x, rank[s][c], marker="o", ms=4.4 if good else 2.8, color=color, mfc="white" if lost and x == 0 else color,
                    mew=1.1 if good else 0.6, zorder=5 if good else 3, clip_on=False)
    small = dict(fontsize=fr.SMALL, linespacing=1.25)
    ax.plot([-0.10, 0.05], [k["kept"] + 0.5] * 2, color=fr.INK, lw=0.9, ls=(0, (2, 2)), clip_on=False, zorder=6)
    ax.text(-0.13, (k["kept"] + 1) / 2, f"kept by a race:\nthe best {k['kept']} of {n}", ha="right", va="center", color=fr.INK, **small)
    ax.text(-0.13, (k["kept"] + 1 + n) / 2, "rejected after the\nshortest training", ha="right", va="center", color=fr.GREY, **small)
    ax.text(1.09, (GOOD + 1) / 2, f"the {GOOD} best after\na full training", ha="left", va="center", color=fr.HIGHER_TEXT, **small)
    ax.text(1.09, 12.5, f"{k['rejected']} of them (broken lines)\nwould be rejected", ha="left", va="center", color=fr.HIGHER_TEXT, **small)
    ax.text(0, -1.6, "Rank after 1/27\nof the training", ha="center", va="bottom", color=fr.INK, **small)
    ax.text(1, -1.6, "Rank after the\nfull training", ha="center", va="bottom", color=fr.INK, **small)
    for x, side in ((-0.035, "right"), (1.035, "left")):
        for y in (1, n):
            ax.text(x, y, str(y), ha=side, va="center", fontsize=fr.SMALL, color=fr.GREY)
    ax.set(xlim=(-0.1, 1.02), ylim=(n + 0.8, 0.2))
    ax.axis("off")
    return fig


if __name__ == "__main__":
    ranks = load(sys.argv[1])
    print(counts(ranks))
    figure = rank_figure(ranks)
    figure.savefig(Path(sys.argv[2] if len(sys.argv) > 2 else ".") / "fig_intro_ranks.pdf")
    plt.close(figure)
