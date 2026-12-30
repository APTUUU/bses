"""Figure 3.3: one BSES run on the GPT task, drawn from the stored logs of the run.

Usage:  python fig_run.py <folder of the run> [output file]
The folder is .../o1/bses/o1__tinystories_gpt/seed1 and holds bses_logs.json and evals.jsonl.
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
from matplotlib.patches import Rectangle

for f in glob.glob("/usr/share/tex*/**/texgyreheros-*.otf", recursive=True):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out"})
SWARM, ES, RANDOM, CTRL, FIN, INK, GREY = "#23527C", "#E08214", "#8C8C8C", "#6A3D9A", "#00695C", "#222222", "#6E6E6E"
SMALL = 7.5

folder = Path(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "fig_run.pdf"
log = json.load(open(folder / "bses_logs.json"))
evals = [json.loads(line) for line in open(folder / "evals.jsonl")]

gen, tau = log["gen_log"], np.array(log["tau_log"], float)     # tau: cost, start level, correlation, standard error
end = [g[0] for g in gen]
start = [0.0] + end[:-1]
cum = np.array([float(e["cum_cost"]) for e in evals])
level = np.array([{48: 0, 144: 1, 432: 2, 1296: 3}[int(float(e["fidelity"]))] for e in evals])
total, finisher = cum[-1], log["h2_log"][0]
raised = log["start_log"][0][0]
is_open = tau[:, 2] - tau[:, 3] > 0.3
closes = tau[np.argmin(is_open), 0]                            # first check with a closed gate

fig, (a, b, c, d) = plt.subplots(4, 1, figsize=(6.3, 5.75), sharex=True, gridspec_kw=dict(
    height_ratios=[1.75, 1.35, 1.35, 1.15], hspace=0.17, left=0.095, right=0.985, top=0.925, bottom=0.075))
for ax in (a, b, c, d):
    ax.axvspan(finisher, total, color=FIN, alpha=0.08, lw=0, zorder=0)
    for x in (closes, raised, finisher):
        ax.axvline(x, color=GREY, lw=0.7, ls=(0, (4, 2.5)), zorder=1)
    ax.set_xlim(0, 50.6)

# (a) rank agreement with one standard error on each side
a.axhline(0.3, color=INK, lw=0.9, zorder=1)
a.errorbar(tau[:, 0], tau[:, 2], yerr=tau[:, 3], fmt="none", ecolor=CTRL, elinewidth=1.1, capsize=2.2, capthick=1.1, zorder=3)
for mask, face in ((is_open, CTRL), (~is_open, "white")):
    a.plot(tau[mask, 0], tau[mask, 2], "o", ms=5.2, mfc=face, mec=CTRL, mew=1.2, zorder=4)
a.set(ylim=(-0.05, 1.08), yticks=[0, 0.3, 0.6, 0.9], ylabel=r"Rank agreement $\tau_W$")
for y, face, text in ((0.985, CTRL, "gate open"), (0.865, "white", "gate closed")):
    a.plot([40.4], [y], "o", ms=5.2, mfc=face, mec=CTRL, mew=1.2, zorder=4)
    a.text(41.3, y, text, va="center", fontsize=SMALL, color=INK)
a.text(42.96, 0.36, "fewer than\n12 pairs", ha="center", va="bottom", fontsize=SMALL, color=GREY, linespacing=1.15)
for x, text, color in ((closes, "gate closes", INK), (raised - 0.3, "start level\n0 to 1", INK), ((finisher + total) / 2, "finisher", FIN)):
    a.text(x, 1.105, text, ha="center", va="bottom", fontsize=SMALL, color=color, linespacing=1.1)

# (b) trainings on each level, with the probes in purple
probes = {(0, 1): 3, (1, 2): 1, (1, 0): 4}                     # (start level, level): number of probes
edges = [0.0] + end + [total]
b.set(ylim=(-0.6, 3.6), yticks=range(4), ylabel="Level")
b.tick_params(axis="y", length=0)
for i, (x0, x1) in enumerate(zip(edges[:-1], edges[1:])):
    if i % 2 == 0:
        b.axvspan(x0, x1, color="black", alpha=0.035, lw=0, zorder=0)
    s = int(x0 > raised - 0.01)
    inside = (cum > x0 + 0.01) & (cum <= x1 + 0.01)
    for k in range(4):
        n, p, x = int(np.sum(level[inside] == k)), probes.get((s, k), 0), (x0 + x1) / 2
        if n and n == p:
            b.text(x, k, str(n), ha="center", va="center", fontsize=SMALL, color=CTRL)
        elif n and p:
            b.text(x + 0.05, k, str(n - p), ha="right", va="center", fontsize=SMALL, color=INK)
            b.text(x + 0.05, k, f"+{p}", ha="left", va="center", fontsize=SMALL, color=CTRL)
        elif n:
            b.text(x, k, str(n), ha="center", va="center", fontsize=SMALL, color=INK)

# (c) candidates from each source
for x0, x1, g in zip(start, end, gen):
    bottom = 0
    for count, color in ((g[2], SWARM), (g[3], ES), (g[4], RANDOM)):
        c.bar(x0 + 0.14, count, bottom=bottom, width=x1 - x0 - 0.28, align="edge", lw=0, color=color, zorder=2)
        bottom += count
c.set(ylim=(0, 29), yticks=[0, 9, 18, 27], ylabel="Candidates")
for y, color, text in ((26.0, RANDOM, "random"), (21.6, ES, "evolution strategy"), (17.2, SWARM, "particle swarm")):
    c.add_patch(Rectangle((39.9, y - 1.45), 1.05, 2.9, facecolor=color, lw=0, zorder=5))
    c.text(41.4, y, text, va="center", fontsize=SMALL, color=INK, zorder=5)

# (d) mean step of the evolution strategy
d.plot(end, [g[5] for g in gen], "o-", color=ES, lw=1.4, ms=4.6, zorder=3)
d.set_yscale("log")
d.set(ylim=(0.026, 0.9), ylabel="Mean step", xlabel="Budget spent (FFE)")
d.set_yticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
d.minorticks_off()

for ax, letter in zip((a, b, c, d), "abcd"):
    ax.text(-0.088, 1.0, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="top")
fig.align_ylabels((a, b, c, d))
fig.savefig(out)
