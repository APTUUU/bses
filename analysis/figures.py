"""Figures. One fixed style per method in every figure.

BSES is black, the strongest color on white, and its line is thicker. The 8 baselines and the 5 ablations have one
color each, chosen so that every pair (black included) stays apart for readers with protanopia and deuteranopia, not only
neighbors in a list (tests/test_analysis_figures.py checks it). Because no 9 lines can be told apart by color alone, each method also
has a fixed dash pattern: solid lines are multi-fidelity methods, broken lines evaluate at full fidelity only. The dev
settings that stand in for BSES and its ablations use the styles of the method they stand for.

Every figure is saved as PNG and PDF, without dates inside, so a rebuild gives the same files.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.phases import ABLATIONS, BASELINES, BOLT_PANEL, BSES, DOMAIN_ORDER, MAIN  # noqa: E402

COLORS = {
    "bses": "#111111",
    "random_search": "#d8b162", "hyperband": "#0089ff", "dehb": "#009d62", "smac_mf": "#ff3b14",
    "tpe": "#b1009d", "cmaes": "#2714ff", "pso": "#ff89c4", "de": "#892714",
    "bses_A1": "#62b1ff", "bses_A2": "#eb0089", "bses_A3": "#7627ff", "bses_A4": "#9dc414", "bses_A5": "#146200",
}
DASHES = {
    "random_search": (0, (1, 1.2)), "tpe": (0, (5, 1.6)), "cmaes": (0, (5, 1.4, 1, 1.4)), "pso": (0, (2.6, 1.2)),
    "de": (0, (7, 1.4, 1, 1.4, 1, 1.4)),
    "bses_A1": (0, (5, 1.6)), "bses_A2": (0, (1, 1.2)), "bses_A3": (0, (5, 1.4, 1, 1.4)), "bses_A4": (0, (2.6, 1.2)),
    "bses_A5": (0, (7, 1.4, 1, 1.4, 1, 1.4)),
}
BASELINE_ORDER = list(BASELINES)
NEUTRAL = "#7a7a7a"
TEXT = "#333333"
GRID = "#e6e6e6"
LEVELS = ["#c9c9c9", "#a0a0a0", "#6e6e6e", "#333333"]  # fidelity levels, lowest to full: an ordered grey ramp
REGRET_FLOOR = 1e-3  # log axis of the pilot report: regret 0 is drawn at the floor
FLOOR = 1e-5  # log axis of the figures


def style(method: str) -> dict:
    if method in COLORS:
        return {"color": COLORS[method], "linestyle": DASHES.get(method, "-")}
    return {"color": NEUTRAL, "linestyle": (0, (4, 2))}


def plot_regret(task_id: str, curves: dict[str, np.ndarray], grid: np.ndarray, labels: dict[str, str],
                out: Path, note: str = "") -> Path:
    """Median over seeds (line) and min-max over seeds (band) of normalized regret against cost."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    order = [m for m in BASELINE_ORDER if m in curves] + [m for m in curves if m not in BASELINE_ORDER]
    for m in order:
        c = np.clip(curves[m], REGRET_FLOOR, None)
        s = style(m)
        with np.errstate(all="ignore"):
            med = np.nanmedian(c, axis=0)
            lo, hi = np.nanmin(c, axis=0), np.nanmax(c, axis=0)
        ax.fill_between(grid, lo, hi, color=s["color"], alpha=0.12, linewidth=0)
        ax.plot(grid, med, linewidth=2, label=f"{labels.get(m, m)} (n={c.shape[0]})", **s)
    ax.set_yscale("log")
    ax.set_xlim(0, grid[-1])
    ax.set_xlabel("cost (full-fidelity equivalents)", color=TEXT)
    ax.set_ylabel(f"normalized regret (log; 0 drawn at {REGRET_FLOOR:g})", color=TEXT)
    ax.set_title(task_id, color=TEXT, fontsize=11, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if note:
        fig.text(0.01, 0.01, note, fontsize=6.5, color=NEUTRAL)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---- figures of the phases -------------------------------------------------------------------------------------------------

def save(fig, out: Path) -> list[Path]:
    """out without suffix -> out.png and out.pdf, both without a date inside."""
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_name(out.name + ".png"), out.with_name(out.name + ".pdf")]
    fig.savefig(paths[0], bbox_inches="tight", dpi=160)
    fig.savefig(paths[1], bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return paths


def _clean(ax, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b5b5")
    ax.tick_params(colors=TEXT, labelsize=8)


def _line(ax, x, y, method: str, label: str | None = None, below: bool = False):
    """below: draw BSES under the others. Its ablations often give the same curve, and their broken lines then show on
    top of the thick black one."""
    return ax.plot(x, y, linewidth=2.6 if method == BSES else 1.6, zorder=(2.5 if below else 5) if method == BSES else 3,
                   label=label, **style(method))[0]


def _regret_axis(ax, budget: float, floor: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(floor, 1.15)
    ax.set_xlim(0, budget)
    _clean(ax)


def _legend(fig, handles, labels, ncol: int, y: float = 0.0) -> None:
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=8.5,
               handlelength=3.4, labelcolor=TEXT)


def _floor(values) -> float:
    """A power of ten below the lowest line drawn, but not below FLOOR."""
    v = np.concatenate([np.ravel(x) for x in values])
    v = v[v > 0]
    return max(FLOOR, 10.0 ** np.floor(np.log10(v.min()))) if len(v) else FLOOR


def regret_by_domain(curves: dict, grid: np.ndarray, domains: dict[str, list[str]], methods: list[str],
                     labels: dict[str, str], out: Path, note: str) -> list[Path]:
    """One panel per domain, BoLT also on its own: median over the domain's tasks of the per-task median regrets, with the
    interquartile range over the tasks as the band. curves: (task, method) -> per-task median curve."""
    panels = list(DOMAIN_ORDER) + [BOLT_PANEL]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharex=True, sharey=True)
    stats = {}
    for p in panels:
        for m in methods if domains.get(p) else []:
            stats[p, m] = np.quantile(np.stack([curves[t, m] for t in domains[p]]), [0.25, 0.5, 0.75], axis=0)
    floor = _floor([s[1] for s in stats.values()])
    handles = {}
    for ax, p in zip(axes.flat, panels):
        _regret_axis(ax, grid[-1], floor)
        n = len(domains.get(p, []))
        ax.set_title(f"{p} ({n} task{'s' if n != 1 else ''})", fontsize=9.5, loc="left", color=TEXT)
        if not n:
            ax.text(0.5, 0.5, "no task in this phase", transform=ax.transAxes, ha="center", color=NEUTRAL, fontsize=9)
            continue
        for m in methods:
            lo, mid, hi = np.clip(stats[p, m], floor, None)
            if n > 1:
                ax.fill_between(grid, lo, hi, color=COLORS[m], alpha=0.07, linewidth=0)
            handles[m] = _line(ax, grid, mid, m, below=not set(methods) & set(BASELINES))
    for ax in axes[1]:
        ax.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("normalized regret (log)", fontsize=9, color=TEXT)
    fig.tight_layout()
    _legend(fig, [handles[m] for m in methods], [labels[m] for m in methods], 5)
    fig.text(0.01, -0.115, note + f" Regrets below {floor:g} are drawn at the lower edge.", fontsize=7.5, color=NEUTRAL)
    return save(fig, out)


def regret_of_task(task: str, runs: dict[str, np.ndarray], grid: np.ndarray, labels: dict[str, str], out: Path,
                   note: str) -> list[Path]:
    """The appendix figure of one task: median over the seeds, band = interquartile range over the seeds. Left the 9 main
    methods, right BSES and its ablations."""
    groups = [("BSES and the baselines", [m for m in MAIN if m in runs]),
              ("BSES and its ablations", [m for m in (BSES,) + ABLATIONS if m in runs])]
    groups = [g for g in groups if len(g[1]) > 1]
    stats = {m: np.quantile(v, [0.25, 0.5, 0.75], axis=0) for m, v in runs.items()}
    floor = _floor([s[1] for s in stats.values()])
    fig, axes = plt.subplots(1, len(groups), figsize=(5.6 * len(groups), 4.0), sharey=True, squeeze=False)
    for ax, (title, methods) in zip(axes[0], groups):
        _regret_axis(ax, grid[-1], floor)
        for m in methods:
            lo, mid, hi = np.clip(stats[m], floor, None)
            ax.fill_between(grid, lo, hi, color=COLORS[m], alpha=0.08, linewidth=0)
            _line(ax, grid, mid, m, labels[m], below=not set(methods) & set(BASELINES))
        ax.set_title(title, fontsize=9, loc="left", color=TEXT)
        ax.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=TEXT)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, handlelength=3.2,
                  labelcolor=TEXT)
    axes[0][0].set_ylabel("normalized regret (log)", fontsize=9, color=TEXT)
    fig.suptitle(task, fontsize=11, x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.text(0.01, -0.03, note + f" Regrets below {floor:g} are drawn at the lower edge.", fontsize=7, color=NEUTRAL)
    return save(fig, out)


def mean_rank_over_budget(ranks: pd.DataFrame, grid: np.ndarray, n_tasks: int, labels: dict[str, str], out: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    _clean(ax)
    methods = list(ranks.columns)
    for m in methods:
        _line(ax, grid, ranks[m], m)
    # direct labels at the right end, moved apart where the lines end close together
    ends = ranks.iloc[-1].sort_values()
    gap, y = (ranks.to_numpy().max() - ranks.to_numpy().min()) * 0.052, []
    for v in ends:
        y.append(max(v, y[-1] + gap) if y else v)
    shift = (np.mean(y) - ends.mean())
    for (m, v), yy in zip(ends.items(), y):
        ax.plot([grid[-1], grid[-1] * 1.03], [v, yy - shift], color=COLORS[m], linewidth=0.8, clip_on=False)
        ax.text(grid[-1] * 1.035, yy - shift, labels[m], va="center", fontsize=8.5, color=TEXT,
                fontweight="bold" if m == BSES else "normal")
    ax.set_xlim(0, grid[-1])
    ax.invert_yaxis()
    ax.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=TEXT)
    ax.set_ylabel("mean rank (1 = best, top)", fontsize=9, color=TEXT)
    ax.set_title(f"Mean rank of the {len(methods)} main methods over {n_tasks} tasks", fontsize=10, loc="left", color=TEXT)
    return save(fig, out)


def critical_difference(test, budget: float, labels: dict[str, str], out: Path) -> list[Path]:
    """Mean ranks on one axis; a grey bar joins methods whose mean ranks differ by at most the critical difference.
    test: analysis/stats.py::RankTest."""
    ranks = test.mean_ranks
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(8.2, 3.1))
    ax.set_xlim(1 - 0.05, k + 0.05)
    ax.axis("off")
    ax.plot([1, k], [0, 0], color=TEXT, linewidth=1.1)
    for i in range(1, k + 1):
        ax.plot([i, i], [0, 0.12], color=TEXT, linewidth=1)
        ax.text(i, 0.2, str(i), ha="center", va="bottom", fontsize=8.5, color=TEXT)
    r = ranks.to_numpy()
    groups = []  # the longest runs of neighbors within one critical difference
    for i in range(k):
        j = i
        while j + 1 < k and r[j + 1] - r[i] <= test.cd:
            j += 1
        if j > i and (not groups or j > groups[-1][1]):
            groups.append((i, j))
    if not test.rejected:
        groups = [(0, k - 1)]
    base = -0.22
    for g, (i, j) in enumerate(groups):
        ax.plot([r[i] - 0.03, r[j] + 0.03], [base - 0.17 * g] * 2, color="#9a9a9a", linewidth=4, solid_capstyle="round")
    top = base - 0.17 * len(groups) - 0.12
    half = (k + 1) // 2
    for i, m in enumerate(ranks.index):
        left = i < half
        y = top - 0.27 * (i if left else k - 1 - i)
        x_end = 1 - 0.1 if left else k + 0.1
        ax.plot([r[i], r[i], x_end], [0, y, y], color="#b5b5b5", linewidth=0.8, zorder=1)
        ax.plot([r[i]], [0], "o", color=COLORS[m], markersize=9 if m == BSES else 7, markeredgecolor="white", zorder=6,
                clip_on=False)
        ax.plot([x_end], [y], "o", color=COLORS[m], markersize=6, clip_on=False)
        ax.text(x_end + (-0.1 if left else 0.1), y, f"{labels[m]} ({r[i]:.2f})", ha="right" if left else "left", va="center",
                fontsize=8.5, color=TEXT, fontweight="bold" if m == BSES else "normal")
    ax.plot([1, 1 + test.cd], [0.72, 0.72], color=TEXT, linewidth=1.6)
    for x in (1, 1 + test.cd):
        ax.plot([x, x], [0.66, 0.78], color=TEXT, linewidth=1.6)
    verdict = "" if test.rejected else "; not below 0.05, so no pair is called different"
    ax.text(1 + test.cd + 0.12, 0.72, f"critical difference {test.cd:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_title(f"Mean rank at budget {budget:g} over {test.n_tasks} tasks (1 = best). Friedman p = {fmt_p(test.p_friedman)}"
                 f"{verdict}", fontsize=9.5, loc="left", color=TEXT, pad=8)
    ax.set_ylim(top - 0.27 * half, 0.95)
    return save(fig, out)


def fmt_p(p: float) -> str:
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def paired_comparison(table: pd.DataFrame, labels: dict[str, str], out: Path, title: str, note: str = "") -> list[Path]:
    """BSES against each method: on how many tasks it is better, equal or worse, and the effect size with the Holm p."""
    n = len(table)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 0.42 * n + 1.5), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]})
    y = np.arange(n)[::-1]
    left = np.zeros(n)
    for col, color, name, ink in (("tasks_better", "#111111", "BSES better", "white"), ("tasks_equal", "#d6d6d6", "equal", TEXT),
                                  ("tasks_worse", "#9a9a9a", "BSES worse", "#111111")):
        w = table[col].to_numpy(dtype=float)
        a.barh(y, w, left=left, color=color, height=0.62, label=name, edgecolor="white", linewidth=1.5)
        for yy, ww, ll in zip(y, w, left):
            if ww > 0:
                a.text(ll + ww / 2, yy, f"{ww:.0f}", ha="center", va="center", fontsize=8, color=ink)
        left += w
    a.set_yticks(y, [labels[m] for m in table.index])
    a.set_xlabel("number of tasks", fontsize=9, color=TEXT)
    a.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=TEXT)
    b.axvline(0, color="#9a9a9a", linewidth=1)
    for yy, m, r in zip(y, table.index, table.itertuples()):
        b.plot([0, r.effect_size], [yy, yy], color=COLORS[m], linewidth=2.2)
        filled = r.p_holm < 0.05
        b.plot([r.effect_size], [yy], "o", markersize=8, markerfacecolor=COLORS[m] if filled else "white",
               markeredgecolor=COLORS[m], markeredgewidth=1.8)
        b.text(1.08, yy, fmt_p(r.p_holm), va="center", fontsize=8, color=TEXT, fontweight="bold" if filled else "normal")
    b.text(1.08, n - 0.35, "Holm p", fontsize=8, color=TEXT, va="bottom")
    b.set_xlim(-1.05, 1.05)
    b.set_ylim(-0.6, n - 0.4)
    b.set_xlabel("effect size (rank-biserial): right = BSES better", fontsize=9, color=TEXT)
    for ax in (a, b):
        _clean(ax, "x")
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left", color=TEXT, y=0.99)
    fig.tight_layout()
    fig.text(0.01, -0.03, "Filled circle: Holm p below 0.05. " + note, fontsize=7.5, color=NEUTRAL)
    return save(fig, out)


def rl_iqm(table: pd.DataFrame, labels: dict[str, str], out: Path, note: str) -> list[Path]:
    """Interquartile mean of the regret on the RL tasks, with 95% intervals. table: method, budget, value ("scoring value" or
    "search value"), iqm, lower, upper."""
    budgets = sorted(table["budget"].unique())
    methods = [m for m in MAIN if m in set(table["method"])]
    y = np.arange(len(methods))[::-1]
    fig, axes = plt.subplots(1, len(budgets), figsize=(10.4, 3.9), sharey=True)
    for ax, b in zip(axes, budgets):
        for off, value, face in ((0.16, "scoring value", True), (-0.16, "search value", False)):
            t = table[(table["budget"] == b) & (table["value"] == value)].set_index("method").loc[methods]
            for yy, m, r in zip(y, methods, t.itertuples()):
                ax.plot([r.lower, r.upper], [yy + off] * 2, color=COLORS[m], linewidth=2.2 if face else 1.2)
                ax.plot([r.iqm], [yy + off], "o" if face else "D", markersize=7 if face else 5, markeredgecolor=COLORS[m],
                        markerfacecolor=COLORS[m] if face else "white", markeredgewidth=1.4)
        ax.set_yticks(y, [labels[m] for m in methods])
        ax.set_title(f"budget {b:g}", fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlabel("interquartile mean of the normalized regret", fontsize=9, color=TEXT)
        ax.set_xlim(left=-0.03 * table["upper"].max())  # so that markers at 0 are whole
        _clean(ax, "x")
    fig.tight_layout()
    fig.text(0.01, -0.05, note, fontsize=7.5, color=NEUTRAL)
    return save(fig, out)


def behaviour(tasks: list[str], runs: dict[str, list[dict]], budget: float, out: Path, note: str) -> list[Path]:
    """BSES on example tasks. Top: diversity of each generation's candidates (thin: one run; thick: median over the runs).
    Bottom: cumulative cost spent on each fidelity level (mean over the runs). runs: task -> behavior records of
    analysis/collect.py."""
    fig, axes = plt.subplots(2, len(tasks), figsize=(5.4 * len(tasks), 6.0), sharex=True, sharey="row", squeeze=False)
    grid = np.linspace(0, budget, 501)
    for col, task in enumerate(tasks):
        top, bottom = axes[0, col], axes[1, col]
        lines = []
        for b in runs[task]:
            d = np.array([(c, v) for _, c, v in b["diversity_log"]], dtype=float)
            top.plot(d[:, 0], d[:, 1], color=COLORS[BSES], alpha=0.18, linewidth=0.9)
            lines.append(np.interp(grid, d[:, 0], d[:, 1], left=np.nan, right=np.nan))
        lines = np.array(lines)
        enough = (~np.isnan(lines)).sum(axis=0) >= (len(lines) + 1) // 2
        med = np.full(len(grid), np.nan)
        med[enough] = np.nanmedian(lines[:, enough], axis=0)
        top.plot(grid, med, color=COLORS[BSES], linewidth=2.6)
        h2 = [b["h2_log"][0] for b in runs[task] if b["h2_log"]]
        for ax in (top, bottom):
            if h2:
                ax.axvline(np.median(h2), color="#9a9a9a", linewidth=1, linestyle=(0, (3, 2)))
        if h2:
            top.text(np.median(h2) + 0.6, 0.98, "H2 starts", transform=top.get_xaxis_transform(), fontsize=7.5, color=NEUTRAL,
                     va="top")
        top.set_title(task, fontsize=9.5, loc="left", color=TEXT)
        levels = sorted((int(k), v) for k, v in runs[task][0]["level_fidelity"].items())
        spent = np.zeros((len(levels), len(grid)))
        for b in runs[task]:
            s = np.array(b["spent"], dtype=float)
            for i, (_, f) in enumerate(levels):
                mine = np.isclose(s[:, 1], f, rtol=1e-9)
                total = np.concatenate([[0.0], np.cumsum(s[mine, 2])])
                spent[i] += total[np.searchsorted(s[mine, 0], grid, side="right")]
        spent /= len(runs[task])
        shades = LEVELS[-len(levels):]
        bottom.stackplot(grid, spent, colors=shades, linewidth=0.8, edgecolor="white")
        base = np.cumsum(spent[:, -1]) - spent[:, -1] / 2
        for (lvl, f), yy in zip(levels, base):
            bottom.text(budget * 1.012, yy, f"level {lvl}: {f:.3g}", fontsize=7.5, va="center", color=TEXT)
        bottom.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=TEXT)
        for ax in (top, bottom):
            _clean(ax)
            ax.set_xlim(0, budget)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(0, budget)
    axes[0, 0].set_ylabel("diversity of the candidates", fontsize=9, color=TEXT)
    axes[1, 0].set_ylabel("cost spent per fidelity level", fontsize=9, color=TEXT)
    fig.tight_layout(w_pad=4)
    fig.text(0.01, -0.02, note, fontsize=7.5, color=NEUTRAL)
    return save(fig, out)
