"""Figure 5.8: the first cut of the race and the regret that BSES loses by selection (post hoc).

Usage:  python fig_discussion.py <runs> <scores> <tables> <measurement folder> [output folder] [cache file]

<runs>, <scores>, <tables>  as in fig_results.py
<measurement folder>        candidates.csv.gz and random_values.csv.gz (see short_trainings.py)
Makes fig_dis_selection.pdf.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_results as fr
import results_data as rd
import short_trainings as st

LABELS = {"hpo_rl_bench/SAC/Ant-v2": ("SAC on Ant", 8, 0, "left"),
          "yahpo/rbv2_aknn/40996/trainsize": ("nearest neighbors, Fashion-MNIST", -6, 9, "right"),
          "yahpo/rbv2_aknn/4541/trainsize": ("nearest neighbors, Diabetes130US", 7, -7, "left"),
          "yahpo/rbv2_svm/41164/trainsize": ("support vector\nmachine, fabert", -7, 0, "right"),
          "pd1/imagenet_resnet_512": ("ResNet, ImageNet", 0, 10, "right")}
LINEAR = 0.001


def height(v):
    """Vertical position: linear up to 0.001, one unit per factor of 10 above it."""
    v = np.asarray(v, float)
    return np.where(v < LINEAR, 0.6 * v / LINEAR, 0.6 + np.log10(np.maximum(v, LINEAR) / LINEAR))


def selection_figure(quality, selection, lost):
    fig, ax = plt.subplots(figsize=(6.3, 3.35))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.135, top=0.90)
    rng = np.random.default_rng(3)
    for t in quality.index:
        big = t in LABELS
        noisy = rd.noisy(t)
        x, y = quality.passed[t], height(selection[t])
        if not big and quality.passed[t] > 0.9:                     # many tasks share the right edge
            x += rng.uniform(-0.012, 0.012)
        color = fr.HIGHER if t in lost else fr.INK
        ax.plot(x, y, marker="D" if noisy else "o", ms=4.6 if not noisy else 4.4, mfc="white" if noisy else color, mec=color, mew=1.0, ls="",
                zorder=4 if t in lost else 3, clip_on=False)
        if big:
            text, dx, dy, ha = LABELS[t]
            ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fr.SMALL, color=fr.INK, ha=ha, va="center")
    ax.axvline(1 / 3, color=fr.GREY, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(1 / 3 + 0.008, float(height(1.0)) + 0.02, "random choice", fontsize=fr.SMALL, color=fr.GREY, va="top", ha="left")
    ticks = [0, 0.001, 0.01, 0.1, 1]
    ax.set_yticks(height(ticks), ["0", "0.001", "0.01", "0.1", "1"])
    ax.set(xlim=(-0.02, 1.025), ylim=(-0.12, float(height(1.0)) + 0.05),
           xlabel="Share of the good configurations that pass the first cut", ylabel="Selection part of the regret of BSES")
    mark = lambda m, c, f: Line2D([], [], ls="", marker=m, ms=4.6, mfc=f, mec=c, mew=1.0)  # noqa: E731
    fig.legend([mark("o", fr.HIGHER, fr.HIGHER), mark("o", fr.INK, fr.INK), mark("D", fr.INK, "white")],
               ["BSES loses to random search", "other tasks", "diamonds: noisy tasks"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.545, 1.005), handletextpad=0.3, columnspacing=1.8)
    return fig


if __name__ == "__main__":
    runs, scores, tables, folder = sys.argv[1:5]
    out = Path(sys.argv[5] if len(sys.argv) > 5 else ".")
    task_list = pd.read_csv(Path(tables) / "task_portfolio.csv").iloc[:, 0].tolist()
    res = rd.Results(rd.load_runs(runs, sys.argv[6] if len(sys.argv) > 6 else None), scores, task_list)
    selection = st.parts_per_task(st.parts_per_run(folder, res), "selection").bses
    fig = selection_figure(st.ranking_quality(folder, task_list), selection, st.lost_tasks(res.medians(rd.B)))
    fig.savefig(out / "fig_dis_selection.pdf")
    plt.close(fig)
