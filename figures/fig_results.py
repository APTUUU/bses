"""Figures 5.1 to 5.7: the results on the 47 test tasks, drawn from the raw result files.

Usage:  python fig_results.py <runs> <scores> <tables> <bayes table> [output folder] [cache file]

<runs>, <scores>  as in results_data.py
<tables>          the folder with task_portfolio.csv (the list of the 47 tasks) and rl_interquartile_mean.csv (the interquartile
                  means with their bootstrap intervals; the means are computed again here and compared)
<bayes table>     bayes_all_rope_widths.csv, the probabilities of the Bayesian signed-rank test for 41 widths

Makes, in the output folder:
  fig_res_differences.pdf  Figure 5.1  differences on every task, BSES against the eight baselines
  fig_res_ranks.pdf        Figure 5.2  mean ranks and critical differences at 10 and 50 FFE
  fig_res_rank_curve.pdf   Figure 5.3  mean rank over the budget
  fig_res_domains.pdf      Figure 5.4  regret over the budget in the five domains
  fig_res_rl.pdf           Figure 5.5  interquartile means in reinforcement learning
  fig_res_parts.pdf        Figure 5.6  differences on every task, BSES against the versions without one part
  fig_res_bayes.pdf        Figure 5.7  Bayesian probabilities against the width of practical equivalence
"""
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results_data as rd

for f in glob.glob("/usr/share/tex*/**/texgyreheros-*.otf", recursive=True):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "cm", "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.bbox": "standard"})
SMALL, INK, GREY, LIGHT = 7.5, "#222222", "#6E6E6E", "#C9C9C9"

# One style per method, the same as in Figures 6.1 and 7.1. Solid lines: methods with short trainings.
COLORS = {"bses": "#111111", "smac_mf": "#ff3b14", "tpe": "#b1009d", "hyperband": "#0089ff", "dehb": "#009d62",
          "random_search": "#a8842e", "cmaes": "#2714ff", "pso": "#d4589c", "de": "#892714"}
DASHES = {"tpe": (0, (5, 1.6)), "random_search": (0, (1, 1.3)), "cmaes": (0, (5, 1.4, 1, 1.4)), "pso": (0, (2.6, 1.2)),
          "de": (0, (7, 1.4, 1, 1.4, 1, 1.4))}
WIDTHS = {"bses": 2.2, "smac_mf": 1.5, "tpe": 1.5, "hyperband": 1.5, "dehb": 1.5}
LEGEND_ORDER = ["bses", "smac_mf", "tpe", "hyperband", "dehb", "cmaes", "de", "pso", "random_search"]


def line_style(m):
    return dict(color=COLORS[m], ls=DASHES.get(m, "-"), lw=WIDTHS.get(m, 1.0), zorder=5 if m == "bses" else 3)


# ------------------------------------------------------------------------------------------------ Figures 5.1 and 5.6
LINEAR, STRIP, INNER = 1e-4, 0.3, 0.5     # the axis has a strip for "equal", then a linear part up to 0.0001, then log steps
HIGHER, HIGHER_TEXT = "#E07B00", "#A85B00"


def _axis(d):
    """Position on the axis of Figures 5.1 and 5.6: 0 lies in the middle of the strip, one unit is a factor of 10."""
    d = np.asarray(d, float)
    a = np.abs(d)
    outer = INNER + np.log10(np.maximum(a, LINEAR) / LINEAR)
    return np.sign(d) * (STRIP + np.where(a < LINEAR, INNER * a / LINEAR, outer))


def _swarm(x_pt, size_pt, limit_pt):
    """Vertical offsets in points: every dot goes as close to the row as possible without touching an earlier one."""
    off, placed = np.zeros(len(x_pt)), []
    for i in np.argsort(np.abs(x_pt - np.median(x_pt))):
        for y in [0.0] + [s * k * size_pt / 8 for k in range(1, 240) for s in (1, -1)]:
            if abs(y) <= limit_pt and all((x_pt[i] - a) ** 2 + (y - b) ** 2 >= (size_pt * 0.98) ** 2 for a, b in placed):
                break
        else:
            raise ValueError("the row is too low for its dots")
        off[i] = y
        placed.append((x_pt[i], y))
    return off


def _block(n, size_pt, per_column=5):
    """Positions in points of n dots in a compact block around the center of the strip."""
    columns = [per_column] * (n // per_column) + ([n % per_column] if n % per_column else [])
    return np.array([((c - (len(columns) - 1) / 2) * size_pt * 1.12, (r - (k - 1) / 2) * size_pt * 1.12)
                     for c, k in enumerate(columns) for r in range(k)]).reshape(-1, 2)


def difference_figure(med, rows, height, left, xlabel, notes=()):
    """One row per comparison and one dot per task: median regret of the other method minus median regret of BSES.
    notes: (row, task, text, dx, dy) for a dot that gets a name, with the offset of the text in points."""
    fig, ax = plt.subplots(figsize=(6.3, height))
    fig.subplots_adjust(left=left, right=0.95, bottom=0.42 / height, top=1 - 0.27 / height)
    n, half, size = len(rows), STRIP + INNER + 4.12, 3.3
    ax.set(xlim=(-half, half), ylim=(-0.5, n - 0.5))
    box = ax.get_window_extent()
    pt_x, pt_y = box.width / fig.dpi * 72 / (2 * half), box.height / fig.dpi * 72 / n     # points per unit of the axis
    ax.axvspan(-STRIP, STRIP, color="black", alpha=0.045, lw=0, zorder=0)
    for i, m in enumerate(rows):
        y = n - 1 - i
        d = (med[m] - med["bses"]).round(12)
        for part, color in ((d[d > 0], INK), (d[d < 0], HIGHER)):
            x = _axis(part)
            off = _swarm(x * pt_x, size, pt_y / 2 - size * 0.55) / pt_y
            ax.plot(x, y + off, ls="none", marker="o", ms=size, mfc=color, mec="none", zorder=3)
            for row, task, text, dx, dy in notes:
                if row == m and task in part.index:
                    j = list(part.index).index(task)
                    ax.annotate(text, (x[j], y + off[j]), xytext=(dx, dy), textcoords="offset points", fontsize=SMALL,
                                color=INK, ha="right", va="center")
        equal = _block(int((d == 0).sum()), size)
        ax.plot(equal[:, 0] / pt_x, y + equal[:, 1] / pt_y, ls="none", marker="o", ms=size - 0.7, mfc="white", mec=GREY,
                mew=0.7, zorder=3)
        ax.text(1.012, y, f"{(d > 0).sum()}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL,
                color=INK)
        ax.text(0.008, y, f"{(d < 0).sum()}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=SMALL,
                color=HIGHER_TEXT)
        if i:
            ax.axhline(y + 0.5, color="#E4E4E4", lw=0.6, zorder=0)
    ax.set_yticks(range(n), [rd.NAMES[m] for m in rows][::-1])
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    marks = [1, 0.1, 0.01, 0.001, LINEAR]                         # the inner mark stays without a number
    labels = ["1", "0.1", "0.01", "0.001", ""]
    ax.set_xticks([-_axis(v) for v in marks] + [0] + [_axis(v) for v in marks],
                  [f"\u2212{t}" if t else "" for t in labels] + ["equal"] + labels)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.text(0.008, 1.012, "BSES has the higher regret", transform=ax.transAxes, ha="left", va="bottom", fontsize=SMALL,
            color=HIGHER_TEXT)
    ax.text(1.035, 1.012, "BSES has the lower regret", transform=ax.transAxes, ha="right", va="bottom", fontsize=SMALL,
            color=INK)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5.2
def _cd_panel(ax, ranks, cd, letter, title):
    r = ranks.sort_values()
    k = len(r)
    ax.set(xlim=(-3.15, k + 3.2), ylim=(-2.76, 1.12))
    ax.axis("off")
    ax.plot([1, k], [0, 0], color=INK, lw=0.9, solid_capstyle="butt")
    for i in range(1, k + 1):
        ax.plot([i, i], [0, 0.1], color=INK, lw=0.9)
        ax.text(i, 0.17, str(i), ha="center", va="bottom", fontsize=SMALL, color=INK)
    v, groups = r.to_numpy(), []
    for i in range(k):                                            # the longest runs within one critical difference
        j = max(j for j in range(i, k) if v[j] - v[i] <= cd)
        if j > i and (not groups or j > groups[-1][1]):
            groups.append((i, j))
    for g, (i, j) in enumerate(groups):
        ax.plot([v[i] - 0.04, v[j] + 0.04], [-0.2 - 0.16 * g] * 2, color="#9A9A9A", lw=3.2, solid_capstyle="round", zorder=2)
    top = -0.2 - 0.16 * len(groups) - 0.14
    half = (k + 1) // 2
    step = (2.62 + top - 0.06) / max(half - 1, 1)
    for i, m in enumerate(r.index):
        left = i < half
        y = top - step * (i if left else k - 1 - i)
        end = 0.72 if left else k + 0.28
        ax.plot([v[i], v[i], end], [0, y, y], color=COLORS[m] if m == "bses" else "#B8B8B8", lw=1.1 if m == "bses" else 0.7,
                zorder=1)
        ax.plot([v[i]], [0], marker="o", ms=5.4 if m == "bses" else 4.6, mfc=COLORS[m], mec="white", mew=0.6, zorder=4)
        ax.text(end + (-0.1 if left else 0.1), y, f"{rd.NAMES[m]}  {v[i]:.2f}" if left else f"{v[i]:.2f}  {rd.NAMES[m]}",
                ha="right" if left else "left", va="center", fontsize=8.5 if m == "bses" else 8,
                fontweight="bold" if m == "bses" else "normal", color=INK)
    ax.plot([1, 1 + cd], [0.78, 0.78], color=INK, lw=1.2)
    for x in (1, 1 + cd):
        ax.plot([x, x], [0.71, 0.85], color=INK, lw=1.2)
    ax.text(1 + cd + 0.12, 0.78, f"critical difference {cd:.2f}", va="center", fontsize=SMALL, color=INK)
    ax.text(-3.15, 1.1, letter, fontweight="bold", fontsize=9.5, va="top", ha="left")
    ax.text(-2.78, 1.1, title, fontsize=8.5, va="top", ha="left")


def rank_figure(res):
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.25))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.985, hspace=0.06)
    for ax, b, letter in zip(axes, (rd.SMALL_BUDGET, rd.B), "ab"):
        ranks, cd, _ = rd.rank_test(res.medians(b))
        _cd_panel(ax, ranks, cd, letter, f"{b:.0f} FFE")
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5.3
def _spread(values, gap):
    """Label positions at least `gap` apart, in the order of the values and close to them."""
    order = np.argsort(values)
    y = np.array(values, float)[order]
    for _ in range(200):
        for i in range(1, len(y)):
            if y[i] - y[i - 1] < gap:
                m = (y[i] + y[i - 1]) / 2
                y[i - 1], y[i] = m - gap / 2 - 1e-9, m + gap / 2 + 1e-9
    out = np.empty(len(y))
    out[order] = y
    return out


def rank_curve_figure(res):
    c = res.rank_curve()
    x = c.index.to_numpy()
    k = x >= 5 - 1e-9
    fig, ax = plt.subplots(figsize=(6.3, 2.95))
    fig.subplots_adjust(left=0.075, right=0.785, bottom=0.145, top=0.975)
    for m in LEGEND_ORDER[::-1]:
        ax.plot(x[k], c[m][k], **line_style(m))
    ends = c.iloc[-1][LEGEND_ORDER].to_numpy()
    for m, v, y in zip(LEGEND_ORDER, ends, _spread(ends, 0.36)):
        ax.plot([50.3, 51.6], [v, y], color=COLORS[m], lw=0.7, clip_on=False)
        ax.text(52.0, y, rd.NAMES[m], va="center", fontsize=8, color=INK, fontweight="bold" if m == "bses" else "normal")
    ax.axvline(10, color=GREY, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.text(10.4, 7.62, "small budget", fontsize=SMALL, color=GREY, va="center")
    ax.set(xlim=(5, 50), ylim=(7.8, 2.6), xlabel="Budget spent (FFE)", ylabel="Mean rank (1 = best)")
    ax.set_xticks([5, 10, 20, 30, 40, 50])
    ax.set_yticks([3, 4, 5, 6, 7])
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5.4
def domain_figure(res):
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.0))
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.105, top=0.945, wspace=0.27, hspace=0.36)
    limits = {"Classical learners": (1.4e-3, 0.4), "Tabular deep learning": (0.03, 0.6), "Vision": (4e-3, 0.4),
              "Language": (0.05, 0.6), "Reinforcement learning": (0.05, 1.0)}
    ticks = {"Classical learners": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], "Tabular deep learning": [0.05, 0.1, 0.2, 0.5],
             "Vision": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], "Language": [0.05, 0.1, 0.2, 0.5],
             "Reinforcement learning": [0.05, 0.1, 0.2, 0.5, 1]}
    for ax, d, letter in zip(axes.ravel(), rd.DOMAINS, "abcde"):
        ts = [t for t in res.tasks if res.domains[t] == d]
        cube = {m: np.stack([res.median_curves["main"][m, t] for t in ts]) for m in rd.MAIN}
        lo, hi = np.quantile(cube["bses"], [0.25, 0.75], axis=0)
        y0, y1 = limits[d]
        ax.fill_between(rd.GRID, np.clip(lo, y0, y1), np.clip(hi, y0, y1), color=COLORS["bses"], alpha=0.10, lw=0, step="post",
                        zorder=1)
        for m in LEGEND_ORDER[::-1]:
            ax.plot(rd.GRID, np.median(cube[m], axis=0), drawstyle="steps-post", **line_style(m))
        ax.set_yscale("log")
        ax.set(xlim=(0, 50), ylim=(y0, y1))
        ax.set_yticks(ticks[d], [f"{v:g}" for v in ticks[d]])
        ax.minorticks_off()
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left")
        ax.text(0.075, 1.03, f"{d} ({len(ts)})", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")
        ax.tick_params(axis="y", pad=1.5)
    for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
        ax.set_xlabel("Budget spent (FFE)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Regret (log scale)")
    leg = axes[1, 2]
    leg.axis("off")
    leg.legend([Line2D([], [], **{k: v for k, v in line_style(m).items() if k != "zorder"}) for m in LEGEND_ORDER],
               [rd.NAMES[m] for m in LEGEND_ORDER], loc="lower left", bbox_to_anchor=(0.02, -0.08), handlelength=3.2,
               labelspacing=0.55, borderaxespad=0)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5.5
def rl_figure(res, table):
    ts = [t for t in res.tasks if res.domains[t] == "Reinforcement learning"]
    ids = {v: k for k, v in rd.NAMES.items()}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, bottom=0.265, top=0.92, wspace=0.07)
    y = np.arange(len(LEGEND_ORDER))[::-1]
    for ax, b, letter in zip(axes, (10, 50), "ab"):
        for off, value, rule in ((0.17, "scoring value", "main"), (-0.17, "search value", "search")):
            t = table[(table.budget == b) & (table.value == value)].assign(method=lambda x: x.method.map(ids)).set_index("method")
            for yy, m in zip(y, LEGEND_ORDER):
                r = t.loc[m]
                if abs(rd.iqm(res.run_values(m, ts, b, rule)) - r.iqm) > 1e-9:
                    raise ValueError(f"{m}: the interquartile mean differs from the table")
                main = rule == "main"
                ax.plot([r.lower, r.upper], [yy + off] * 2, color=COLORS[m], lw=1.7 if main else 0.9, solid_capstyle="butt",
                        zorder=2)
                ax.plot([r.iqm], [yy + off], marker="o" if main else "D", ms=4.8 if main else 3.6,
                        mfc=COLORS[m] if main else "white", mec=COLORS[m], mew=0.9, zorder=3, clip_on=False)
        for yy in y[:-1]:
            ax.axhline(yy - 0.5, color="#E9E9E9", lw=0.6, zorder=0)
        ax.set(xlim=(-0.012, 0.44), ylim=(-0.55, len(y) - 0.45), xlabel="Interquartile mean of the regret")
        ax.set_yticks(y, [rd.NAMES[m] for m in LEGEND_ORDER])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        ax.spines["left"].set_visible(False)
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left")
        ax.text(0.05, 1.02, f"{b} FFE", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")
    fig.legend([Line2D([], [], color=INK, marker="o", ms=4.8, mfc=INK, lw=1.7),
                Line2D([], [], color=INK, marker="D", ms=3.6, mfc="white", mew=0.9, lw=0.9)],
               ["Scoring value (main analysis)", "Search loss"], loc="lower center", bbox_to_anchor=(0.59, 0.0), ncol=2,
               handlelength=2.6, columnspacing=2.4, borderaxespad=0.2)
    return fig


# ------------------------------------------------------------------------------------------------ Figure 5.7
def bayes_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.175, top=0.91, wspace=0.09)
    width = [c for c in table.columns if "rope" in c.lower()][0]
    for ax, m, letter in zip(axes, ("smac_mf", "tpe"), "ab"):
        t = table[(table.data == "budget_50") & (table.family == "baselines") & (table.method == rd.NAMES[m])].sort_values(width)
        x = t[width].to_numpy()
        for col, style, label in (("P(BSES better)", dict(color=COLORS["bses"], lw=2.2), "BSES is better"),
                                  ("P(practically equivalent)", dict(color="#8C8C8C", lw=1.5, ls=(0, (3, 1.5))),
                                   "practically equivalent"),
                                  ("P(other better)", dict(color=COLORS[m], lw=1.5), "SMAC with Hyperband\nis better" if m == "smac_mf" else "TPE is better")):
            ax.plot(x, t[col], **style)
            at = {("smac_mf", "P(BSES better)"): (0.0027, 0.065), ("smac_mf", "P(practically equivalent)"): (0.0062, 0.76),
                  ("smac_mf", "P(other better)"): (0.0013, 0.93), ("tpe", "P(BSES better)"): (0.0008, 0.68),
                  ("tpe", "P(practically equivalent)"): (0.0063, 0.64), ("tpe", "P(other better)"): (0.0002, 0.30)}[m, col]
            ax.text(*at, label, fontsize=SMALL, color=INK, ha="left", va="center")
        ax.set(xlim=(0, 0.01), ylim=(0, 1.02), xlabel="Width of practical equivalence (regret)")
        ax.set_xticks([0, 0.0025, 0.005, 0.0075, 0.01], ["0", "0.0025", "0.005", "0.0075", "0.01"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="left")
        ax.text(0.05, 1.03, f"BSES and {rd.NAMES[m]}", transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")
    axes[0].set_ylabel("Probability")
    return fig


ROWS = ["random_search", "hyperband", "dehb", "cmaes", "pso", "de", "tpe", "smac_mf"]


def figures(res, rl_table, bayes_table):
    med = res.medians(rd.B)
    yield "fig_res_differences", difference_figure(med, ROWS, 4.5, 0.215, "Regret of the baseline minus regret of BSES")
    yield "fig_res_ranks", rank_figure(res)
    yield "fig_res_rank_curve", rank_curve_figure(res)
    yield "fig_res_domains", domain_figure(res)
    yield "fig_res_rl", rl_figure(res, rl_table)
    yield "fig_res_parts", difference_figure(med, rd.PARTS, 3.05, 0.265, "Regret of the version without the part minus regret of BSES",
                                             [("bses_A3", "hpo_rl_bench/DQN/CartPole-v1", "CartPole", -4, 0)])
    yield "fig_res_bayes", bayes_figure(bayes_table)


if __name__ == "__main__":
    runs, scores, tables, bayes = sys.argv[1:5]
    out = Path(sys.argv[5] if len(sys.argv) > 5 else ".")
    cache = sys.argv[6] if len(sys.argv) > 6 else None
    task_list = pd.read_csv(Path(tables) / "task_portfolio.csv").iloc[:, 0].tolist()
    results = rd.Results(rd.load_runs(runs, cache), scores, task_list)
    for name, fig in figures(results, pd.read_csv(Path(tables) / "rl_interquartile_mean.csv"), pd.read_csv(bayes)):
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
