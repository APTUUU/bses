"""Figures 6.1 and 6.2: the case study with a small GPT, drawn from the raw result files.

Usage:  python fig_gpt.py <runs folder> <retraining rows> <fidelity-check folder> [output folder]

<runs folder>           holds <method>/o1__tinystories_gpt/seed<s>/evals.jsonl for the 16 tuning runs
<retraining rows>       the rows.jsonl of the final retraining (validation and test loss of the 16 final configurations)
<fidelity-check folder> holds part0 ... part3/rows.jsonl, the 160 trainings of the 40 configurations

Makes fig_gpt_budget.pdf (Figure 6.1) and fig_gpt_fidelity.pdf (Figure 6.2) in the output folder.
The incumbent at cost c is the lowest validation loss among the full trainings whose cumulative cost is at most c
(Equation 4.2); the training that crosses the budget is not seen at the budget.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.stats import rankdata, spearmanr

for f in glob.glob("/usr/share/tex*/**/texgyreheros-*.otf", recursive=True):
    font_manager.fontManager.addfont(f)
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.bbox": "standard"}
plt.rcParams.update(STYLE)
SMALL = 7.5
INK, GREY = "#222222", "#6E6E6E"

# One style per method, as in the figures of the analysis code: BSES black and thicker; a dotted line for the
# method that trains in full only. Random search is a darker shade of the analysis code's gold, for contrast on white.
METHODS = ["bses", "random_search", "dehb", "smac_mf"]
NAMES = {"bses": "BSES", "random_search": "Random search", "dehb": "DEHB", "smac_mf": "SMAC with Hyperband"}
COLORS = {"bses": "#111111", "random_search": "#a8842e", "dehb": "#009d62", "smac_mf": "#ff3b14"}
DASHES = {"bses": "-", "random_search": (0, (1, 1.3)), "dehb": "-", "smac_mf": "-"}
MARKERS = {"bses": "o", "random_search": "s", "dehb": "^", "smac_mf": "D"}
WIDTHS = {"bses": 2.2, "random_search": 1.6, "dehb": 1.5, "smac_mf": 1.5}
B, SMALL_BUDGET, S_MAX = 50.0, 10.0, 1296
LEVELS = (48, 144, 432, 1296)


def load_runs(root):
    """(method, seed) -> arrays of cumulative cost, value and the full-training flag, in the order of the run."""
    runs = {}
    for m in METHODS:
        for d in sorted(Path(root, m, "o1__tinystories_gpt").glob("seed*")):
            ev = [json.loads(line) for line in open(d / "evals.jsonl")]
            runs[(m, int(d.name[4:]))] = (np.array([e["cum_cost"] for e in ev], float),
                                          np.array([e["value"] for e in ev], float),
                                          np.array([bool(e["is_full_fidelity"]) for e in ev]))
    return runs


def incumbent(cum, val, full, grid):
    """Incumbent at every cost of the grid; NaN before the first full training."""
    out = np.full(grid.shape, np.nan)
    best = np.inf
    order = np.flatnonzero(full)
    j = 0
    for i, c in enumerate(grid):
        while j < len(order) and cum[order[j]] <= c + 1e-9:
            best = min(best, val[order[j]])
            j += 1
        if np.isfinite(best):
            out[i] = best
    return out


def curves(runs, grid):
    """method -> (median, min, max) over the seeds, where every seed has a full training; else NaN."""
    out = {}
    for m in METHODS:
        c = np.array([incumbent(*runs[k], grid) for k in sorted(runs) if k[0] == m])
        ok = np.all(np.isfinite(c), axis=0)
        med, lo, hi = (np.where(ok, f(np.where(ok, c, 0), axis=0), np.nan) for f in (np.median, np.min, np.max))
        out[m] = (med, lo, hi)
    return out


DODGE = dict(zip(METHODS, (-0.72, -0.24, 0.24, 0.72)))     # horizontal offsets of the range bars, in FFE


def _legend(ax, loc, **kw):
    handles = [Line2D([], [], color=COLORS[m], ls=DASHES[m], lw=WIDTHS[m], marker=MARKERS[m], ms=4.6,
                      mfc=COLORS[m], mec="white", mew=0.6) for m in METHODS]
    ax.legend(handles, [NAMES[m] for m in METHODS], loc=loc, handlelength=2.6, borderaxespad=0.2, **kw)


def budget_figure(runs, retrain):
    """Figure 6.1. (a) Validation loss of the incumbent from cost 10 to 50: the median over the 4 runs as a line, and
    the lowest to the highest run as a bar at cost 10 and at cost 50 (bars set apart sideways). (b) Test loss of the
    16 final configurations on the same scale, one dot per run, with the median as a tick."""
    grid = np.round(np.linspace(0, B, 5001), 6)
    cur = curves(runs, grid)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.85), sharey=True, gridspec_kw=dict(width_ratios=[4.3, 1]))
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.165, top=0.975, wspace=0.05)
    for m in METHODS:
        med, lo, hi = cur[m]
        a.plot(grid, med, color=COLORS[m], ls=DASHES[m], lw=WIDTHS[m], zorder=4 if m == "bses" else 3,
               drawstyle="steps-post")
        for x in (SMALL_BUDGET, B):
            i = np.flatnonzero(grid >= x - 1e-9)[0]
            a.plot([x + DODGE[m]] * 2, [lo[i], hi[i]], color=COLORS[m], lw=1.1, solid_capstyle="butt", zorder=5)
            a.plot([x + DODGE[m]], [med[i]], ls="none", marker=MARKERS[m], ms=4.6, mfc=COLORS[m], mec="white",
                   mew=0.6, zorder=6)
    a.set(xlim=(9.0, 51.4), ylim=(1.975, 2.29), xticks=[10, 20, 30, 40, 50],
          xlabel="Budget spent (FFE)", ylabel="Loss (nats per token)")
    a.set_yticks([2.0, 2.05, 2.1, 2.15, 2.2, 2.25])
    a.text(0.985, 0.985, "Validation loss of the incumbent", transform=a.transAxes, ha="right", va="top",
           fontsize=SMALL, color=INK)
    _legend(a, "upper right", bbox_to_anchor=(1.0, 0.93))
    for i, m in enumerate(METHODS):
        rows = sorted((r for r in retrain if r["method"] == m), key=lambda r: r["run_seed"])
        y = np.array([r["half_b_loss"] for r in rows])
        b.plot(i + np.array((-0.16, -0.055, 0.055, 0.16)), y, ls="none", marker=MARKERS[m], ms=4.6, mfc=COLORS[m],
               mec="white", mew=0.6, zorder=3)
        b.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color=COLORS[m], lw=1.2, zorder=2)
    b.set(xlim=(-0.6, len(METHODS) - 0.4), xticks=[], xlabel="Final configurations")
    b.text(0.5, 0.985, "Test loss", transform=b.transAxes, ha="center", va="top", fontsize=SMALL, color=INK)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.axvspan(-0.6, len(METHODS) - 0.4, color="black", alpha=0.035, lw=0, zorder=0)
    for ax, letter, x in ((a, "a", -0.115), (b, "b", 0.02)):
        ax.text(x, 1.0, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="top",
                ha="right" if letter == "a" else "left")
    return fig


def load_fidelity(folder):
    rows = [json.loads(line) for p in sorted(Path(folder).glob("part*")) for line in open(p / "rows.jsonl")]
    idx = sorted({r["config_index"] for r in rows})
    loss = {lv: np.array([next(r["loss"] for r in rows if r["config_index"] == i and r["steps"] == lv) for i in idx])
            for lv in LEVELS}
    lr = np.array([next(r["config"]["learning_rate"] for r in rows if r["config_index"] == i) for i in idx])
    return np.array(idx), loss, lr


def top5(values, idx):
    """The 5 configurations with the lowest loss; ties are broken by the configuration index."""
    return {int(i) for _, i in sorted(zip(values, idx))[:5]}


def fidelity_figure(folder):
    """Figure 6.2: loss after 48, 144 and 432 steps against the loss after 1,296 steps; colour = learning rate."""
    idx, loss, lr = load_fidelity(folder)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.45), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.865, bottom=0.185, top=0.97, wspace=0.1)
    norm = LogNorm(1e-4, 3e-2)
    full = loss[S_MAX]
    for ax, lv, letter in zip(axes, LEVELS[:3], "abc"):
        rho = spearmanr(rankdata(loss[lv]), rankdata(full))[0]
        shared = len(top5(loss[lv], idx) & top5(full, idx))
        sc = ax.scatter(loss[lv], full, c=lr, cmap="viridis", norm=norm, s=17, edgecolors="#333333", linewidths=0.4,
                        zorder=3)
        ax.text(0.05, 0.97, f"Spearman {rho:.3f}\nTop 5 shared: {shared}", transform=ax.transAxes, va="top",
                ha="left", fontsize=SMALL, color=INK, linespacing=1.25)
        ax.set_xlabel(f"Loss after {lv:,} steps")
        ax.text(-0.03 if letter != "a" else -0.17, 1.0, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=9.5, va="top", ha="right")
    axes[0].set_ylabel("Loss after 1,296 steps")
    axes[0].set_ylim(1.85, 4.75)
    cb = fig.colorbar(sc, cax=fig.add_axes([0.88, 0.185, 0.015, 0.785]))
    cb.set_ticks([1e-4, 1e-3, 1e-2], labels=["0.0001", "0.001", "0.01"])
    cb.ax.minorticks_off()
    cb.set_label("Learning rate", fontsize=SMALL)
    cb.ax.tick_params(labelsize=SMALL)
    cb.outline.set_linewidth(0.6)
    return fig


if __name__ == "__main__":
    runs_root, retrain_rows, fid_folder = sys.argv[1:4]
    out = Path(sys.argv[4] if len(sys.argv) > 4 else ".")
    retrain = [json.loads(line) for line in open(retrain_rows)]
    budget_figure(load_runs(runs_root), retrain).savefig(out / "fig_gpt_budget.pdf")
    fidelity_figure(fid_folder).savefig(out / "fig_gpt_fidelity.pdf")
