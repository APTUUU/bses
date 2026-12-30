"""Figures 7.1 and 7.2: BSES with several GPUs, simulated from the logged trainings of the GPT case study.

Usage:  python fig_par.py <runs folder> <parallel folder> [output folder]

<runs folder>      holds <method>/o1__tinystories_gpt/seed<s>/evals.jsonl and meta.json (the GPT tuning runs)
<parallel folder>  the tables of the parallel check: bses_rungs.csv (the rungs of each BSES run, from the replay),
                   speedup.csv and speedup_per_run.csv (the simulated minutes and speed-ups)

Makes fig_par_speedup.pdf (Figure 7.1) and fig_par_waiting.pdf (Figure 7.2) in the output folder.

The simulation follows the rules of the parallel check: each training takes its logged time on its own GPU; the trainings
of a rung go, in row order, to the GPU that is free first; a rung starts when the one before it has ended; random search
sends its 50 trainings in order. A GPU is ready after the start-up time, and every training waits the dispatch delay first.
Before it draws anything, the script checks that this simulation gives the minutes of speedup_per_run.csv for every run.

Figure 7.2 is a post hoc reading (decided before it was computed): the validation loss of the incumbent against the
waiting time. The incumbent at time t is the lowest validation loss among the full trainings that have ended by t and that
lie within the budget; the training that crosses the budget does not count. The optimizer's own time (at most 0.22 s per
run for these two methods) is left out of the curves.
"""
import glob
import heapq
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

for f in glob.glob("/usr/share/tex*/**/texgyreheros-*.otf", recursive=True):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.bbox": "standard"})
SMALL = 7.5
INK, GREY = "#222222", "#6E6E6E"
COLORS = {"bses": "#111111", "random_search": "#a8842e"}           # as in Figures 6.1 and 6.2
DASHES = {"bses": "-", "random_search": (0, (1, 1.3))}
NAMES = {"bses": "BSES", "random_search": "Random search"}
B = 50.0
WORKERS = (1, 2, 4, 8, 16, 27, 32, 64)
REALISTIC = (30.0, 1.0)                                            # start-up seconds per GPU, dispatch seconds per training


def load_runs(root):
    """(method, seed) -> (evaluations, logged training times in seconds, logged optimizer time in seconds)."""
    out = {}
    for m in ("bses", "random_search"):
        for s in range(4):
            d = Path(root, m, "o1__tinystories_gpt", f"seed{s}")
            ev = [json.loads(line) for line in open(d / "evals.jsonl")]
            meta = json.loads((d / "meta.json").read_text())
            log = meta["task_info"]["evals"]
            if [e["eval_index"] for e in log] != [e["eval_index"] for e in ev]:
                raise ValueError(f"{m} seed {s}: the training log does not fit the evaluations")
            out[(m, s)] = (ev, [float(e["wall_s"]) for e in log], float(meta["optimizer_time_s"]))
    return out


def groups(rungs, method, seed, n, version="strict"):
    """Evaluation indices per rung. Random search has one group; in the merged version the upward probes join the
    race rung before them."""
    if method == "random_search":
        return [list(range(n))]
    out = []
    for _, r in rungs[rungs.seed == seed].sort_values("rung").iterrows():
        idx = list(range(int(r.first_eval_index), int(r.first_eval_index) + int(r.trainings_run)))
        if version == "merged" and r.kind == "probes":
            out[-1] += idx
        else:
            out.append(idx)
    if sum(map(len, out)) != n:
        raise ValueError(f"BSES seed {seed}: the rungs do not cover the run")
    return out


def finish_times(grp, t, gpus, startup=0.0, dispatch=0.0):
    """Finish time of every training and the end of the run, in seconds."""
    free = [float(startup)] * gpus
    heapq.heapify(free)
    now, fin = 0.0, {}
    for g in grp:
        end = now
        for i in g:
            done = max(heapq.heappop(free), now) + dispatch + t[i]
            heapq.heappush(free, done)
            fin[i] = done
            end = max(end, done)
        now = end
    return fin, now


def check_against_tables(runs, rungs, per_run):
    worst = 0.0
    for _, row in per_run.iterrows():
        m = {"BSES": "bses", "Random search": "random_search"}[row.method]
        v = "merged" if str(row.version).startswith("merged") else "strict"
        ev, t, opt = runs[(m, int(row.seed))]
        _, end = finish_times(groups(rungs, m, int(row.seed), len(t), v), t, int(row.workers), row.startup_s, row.dispatch_s)
        worst = max(worst, abs((end + opt) / 60 - row.minutes))
    if worst > 1e-9:
        raise ValueError(f"the simulation differs from the tables by {worst} minutes")
    return len(per_run)


def incumbent_steps(runs, rungs, method, seed, gpus, startup, dispatch):
    """(times in minutes, incumbent values) at every improvement, and the end of the run in minutes."""
    ev, t, _ = runs[(method, seed)]
    fin, end = finish_times(groups(rungs, method, seed, len(t)), t, gpus, startup, dispatch)
    full = sorted((fin[i] / 60, ev[i]["value"]) for i in range(len(ev))
                  if ev[i]["is_full_fidelity"] and ev[i]["cum_cost"] <= B + 1e-9)
    steps, best = [], np.inf
    for tm, v in full:
        if v < best:
            best = v
            steps.append((tm, v))
    return steps, end / 60


def waiting_curves(runs, rungs, gpus, startup, dispatch, grid):
    """method -> (median, min, max over the 4 runs where all have an incumbent, end of the last run in minutes)."""
    out = {}
    for m in ("bses", "random_search"):
        c, ends = [], []
        for s in range(4):
            steps, end = incumbent_steps(runs, rungs, m, s, gpus, startup, dispatch)
            y = np.full(grid.shape, np.nan)
            for tm, v in steps:
                y[grid >= tm] = v
            c.append(y)
            ends.append(end)
        c = np.array(c)
        ok = np.all(np.isfinite(c), axis=0) & (grid <= max(ends) + 1e-9)
        med, lo, hi = (np.where(ok, f(np.where(ok, c, 0), axis=0), np.nan) for f in (np.median, np.min, np.max))
        out[m] = (med, lo, hi, max(ends))
    return out


def speedup_figure(table):
    """Figure 7.1: speed-up against the run as logged, by number of GPUs, realistic scenario."""
    fig, ax = plt.subplots(figsize=(6.3, 2.95))
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.165, top=0.975)
    x = np.array(WORKERS, float)
    ax.plot(x, x, color=GREY, lw=0.8, zorder=1)
    ax.text(12.5, 15.3, "perfect speed-up", color=GREY, fontsize=SMALL, rotation=0, ha="right")
    ceiling = 5616 / 2064                                          # strict, start level 0 (Table 7.1)
    ax.axhline(ceiling, color=GREY, lw=0.8, ls=(0, (6, 2, 1, 2)), zorder=1)
    ax.text(62, ceiling * 0.86, f"design ceiling {ceiling:.2f} (steps only, start level 0)", color=GREY, fontsize=SMALL,
            ha="right", va="top")
    t = table[table.scenario == "realistic"]
    lines = (("BSES", "strict", "BSES", dict(color=COLORS["bses"], ls="-", lw=2.2, marker="o", ms=4.4, zorder=5)),
             ("BSES", "merged, not tested", "BSES, merged rungs (not tested)",
              dict(color=COLORS["bses"], ls=(0, (4, 2)), lw=0.9, marker="o", ms=2.8, zorder=4)),
             ("Random search", "-", "Random search", dict(color=COLORS["random_search"], ls=(0, (1, 1.3)), lw=1.6,
                                                          marker="s", ms=4.0, zorder=3)))
    handles = []
    for method, version, label, style in lines:
        g = t[(t.method == method) & (t.version == version)].set_index("workers").loc[list(WORKERS)]
        ax.fill_between(x, g.vs_sequential_min, g.vs_sequential_max, color=style["color"], alpha=0.13, lw=0, zorder=2)
        handles.append(ax.plot(x, g.vs_sequential_median, mfc=style["color"], mec="white", mew=0.6, **style)[0])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(list(WORKERS), [str(w) for w in WORKERS])
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set(xlim=(0.92, 70), ylim=(0.78, 72), xlabel="GPUs (log scale)", ylabel="Speed-up against the logged run\n(log scale)")
    ax.legend(handles, [label for _, _, label, _ in lines], loc="upper left", handlelength=3.0, borderaxespad=0.2)
    return fig


def waiting_figure(runs, rungs):
    """Figure 7.2: validation loss of the incumbent against the waiting time, with 1 GPU (the runs as logged) and with
    4 and 27 GPUs (realistic scenario)."""
    cases = ((1, (0.0, 0.0), "1 GPU, as logged", 55), (4, REALISTIC, "4 GPUs", 28.5), (27, REALISTIC, "27 GPUs", 21.5))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.55), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.175, top=0.9, wspace=0.12)
    for ax, (gpus, (su, di), title, xmax), letter in zip(axes, cases, "abc"):
        grid = np.linspace(0, xmax, 4001)
        cur = waiting_curves(runs, rungs, gpus, su, di, grid)
        for m in ("random_search", "bses"):
            med, lo, hi, end = cur[m]
            ax.fill_between(grid, np.minimum(lo, 2.35), np.minimum(hi, 2.35), color=COLORS[m], alpha=0.12, lw=0,
                            step="post", zorder=1)
            ax.plot(grid, med, color=COLORS[m], ls=DASHES[m], lw=2.0 if m == "bses" else 1.6, drawstyle="steps-post",
                    zorder=4 if m == "bses" else 3)
            j = np.flatnonzero(np.isfinite(med))[-1]
            ax.plot([grid[j]], [med[j]], marker="o" if m == "bses" else "s", ms=4.2, mfc=COLORS[m], mec="white",
                    mew=0.6, zorder=5, clip_on=False)
        ax.set(xlim=(0, xmax), ylim=(1.98, 2.30), xlabel="Waiting time (minutes)")
        ax.text(0.0, 1.035, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left")
        ax.text(0.075 if letter != "a" else 0.06, 1.035, title, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")
    axes[0].set_ylabel("Validation loss of the incumbent\n(nats per token)")
    axes[0].set_yticks([2.0, 2.05, 2.1, 2.15, 2.2, 2.25, 2.3])
    handles = [Line2D([], [], color=COLORS[m], ls=DASHES[m], lw=2.0 if m == "bses" else 1.6,
                      marker="o" if m == "bses" else "s", ms=4.2, mfc=COLORS[m], mec="white", mew=0.6)
               for m in ("bses", "random_search")]
    axes[2].legend(handles, ["BSES", "Random search"], loc="upper right", handlelength=2.6, borderaxespad=0.2)
    return fig


if __name__ == "__main__":
    runs_root, par = sys.argv[1], Path(sys.argv[2])
    out = Path(sys.argv[3] if len(sys.argv) > 3 else ".")
    runs = load_runs(runs_root)
    rungs = pd.read_csv(par / "bses_rungs.csv")
    check_against_tables(runs, rungs, pd.read_csv(par / "speedup_per_run.csv"))
    speedup_figure(pd.read_csv(par / "speedup.csv")).savefig(out / "fig_par_speedup.pdf")
    waiting_figure(runs, rungs).savefig(out / "fig_par_waiting.pdf")
