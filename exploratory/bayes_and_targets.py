"""Extra views of the test results: Bayesian test and fixed targets. Exploratory: chosen after the
test results had been read. It changes no result of docs/protocols/test_phase.md. Every choice
was fixed before any output existed.

Usage: .venv-explore/bin/python -m exploratory.bayes_and_targets

Part 1: Bayesian signed-rank test (Benavoli et al. 2017) with baycomp, on the per-task median regrets the main analysis wrote.
Part 2: fixed-target curves on the 39 deterministic tasks, from the raw runs.
Writes paper_assets/test/exploratory/: report_o4.md, tables/ (CSV and LaTeX) and figures/ (PNG and PDF). analysis/ is only used as a
library, and nothing is asked from Modal: the deterministic tasks need no scoring value.
"""
from __future__ import annotations

import shutil
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis import collect, figures, guard, metrics, parallel, stats, tables  # noqa: E402
from analysis.phases import ABLATIONS, BASELINES, BSES, MAIN, PHASES, SCORED_BENCHMARKS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASE = "test"
TABLES = ROOT / "paper_assets" / PHASE / "tables"
OUT = ROOT / "paper_assets" / PHASE / "exploratory"
SMALL, B = 10.0, 50.0

# Part 1
ROPES = np.arange(41) / 4000  # 0 to 0.01 in steps of 0.00025
MARKED = (0.001, 0.0025, 0.005)
SAMPLES, SEED = 50_000, 2026
PRIOR = 0.5  # baycomp 1.0.3's default strength, a pseudo-observation at difference 0; used only in `probabilities_fast`
FAMILIES = {"baselines": BASELINES, "ablations": ABLATIONS}
DATA = {  # name in file names -> (table of the main analysis, words)
    "budget_50": ("regret_medians_budget_50", "primary regret at budget 50"),
    "budget_10": ("regret_medians_budget_10", "primary regret at budget 10"),
    "search_value_budget_50": ("regret_medians_search_value_budget_50", "search-value regret at budget 50"),
}
PROBS = ("P(BSES better)", "P(practically equivalent)", "P(other better)")
EQUIVALENT = "#bdbdbd"  # the grey of "equal" in the main figures, a little darker because it is a line here

# Part 2
TARGETS = (0.1, 0.05, 0.01)
N_DETERMINISTIC, N_SEEDS = 39, 20


# ---- Part 1: Bayesian signed-rank test -------------------------------------------------------------------------

def differences(bses: pd.Series, other: pd.Series) -> np.ndarray:
    """Other minus BSES over the tasks, rounded as in analysis/stats.py::paired_test. Positive = BSES has the lower regret."""
    if not bses.index.equals(other.index) or bses.isna().any() or other.isna().any():
        raise ValueError("the pairs are not complete")
    return stats.tie_round(stats.tie_round(other) - stats.tie_round(bses)).to_numpy()


def probabilities(d: np.ndarray, rope: float, samples: int = SAMPLES, seed: int = SEED) -> tuple[float, float, float]:
    """(P(BSES better), P(practically equivalent), P(other better)) for the ROPE [-rope, rope]. d: see `differences`.

    baycomp takes scores x and y, assumes that higher is better, uses only y - x, and gives (x better, rope, y better). With
    x = d and y = 0, x is better where d is above the ROPE, that is, where BSES is better; and its differences are the rounded ones.
    At ROPE 0 baycomp has no region of equivalence: it splits ties between both sides, and the middle value is 0. If every task
    is a tie, each posterior draw is then exactly 0.5 against 0.5 and baycomp's winner is float noise, so the result is NaN."""
    from baycomp import SignedRankTest

    if rope == 0 and not d.any():
        return (float("nan"),) * 3
    p = SignedRankTest(d, np.zeros(len(d)), rope, nsamples=samples, random_state=seed).probs()
    return tuple(float(v) for v in p)


def probabilities_fast(d: np.ndarray, ropes, samples: int = SAMPLES, seed: int = SEED) -> list[tuple[float, float, float]]:
    """`probabilities` for many ROPE widths at once: the formula of baycomp 1.0.3 on the same random draws, with matrix products
    in place of its loop over the samples (one baycomp call takes about 2.6 s). `rope_curves` compares it with baycomp."""
    diff = np.concatenate([[0.0], -d])  # y - x of `probabilities`, after the prior's pseudo-observation at 0
    weights = np.ones(len(diff))
    weights[0] = PRIOR
    w = np.random.RandomState(seed).dirichlet(weights, samples)
    sums = diff[:, None] + diff[None, :]
    out = []
    for rope in ropes:
        if rope == 0 and not d.any():  # as in `probabilities`
            out.append((float("nan"),) * 3)
            continue

        def mass(a, limit=2 * rope):  # posterior mass of the pairs above the limit, pairs exactly on it counted half
            return ((w @ ((a > limit) + 0.5 * (a == limit))) * w).sum(axis=1)

        right = mass(sums)
        left = mass(-sums) if rope > 0 else 1 - right
        middle = 1 - left - right if rope > 0 else np.zeros(samples)
        winners = np.argmax(np.column_stack([left, middle, right]), axis=1)
        out.append(tuple(float(v) for v in np.bincount(winners, minlength=3) / samples))
    return out


def check_direction(samples: int = 2000) -> tuple[tuple, tuple]:
    """A constructed example in which BSES has a regret 0.05 lower on every one of 47 tasks, and the same with the roles
    exchanged. Raises if baycomp's answer points the wrong way."""
    low = pd.Series(np.linspace(0.0, 0.4, 47))
    good, bad = (probabilities(differences(a, b), 0.0025, samples) for a, b in ((low, low + 0.05), (low + 0.05, low)))
    if not (good[0] > 0.99 and bad[2] > 0.99):
        raise RuntimeError(f"the direction is wrong: {good}, {bad}")
    return good, bad


def read_medians(name: str, labels: dict[str, str], folder: Path = TABLES) -> pd.DataFrame:
    """A table of the main analysis, tasks x method ids, with the exact numbers of the file."""
    t = pd.read_csv(folder / f"{name}.csv", index_col="task_id", float_precision="round_trip")
    return t.rename(columns={v: k for k, v in labels.items()})[list(labels)]


def check_against_main(med: pd.DataFrame, name: str, labels: dict[str, str], folder: Path = TABLES) -> None:
    """The differences used here must give the numbers of a table of the main analysis: tasks better, worse and equal, and the
    median difference."""
    t = pd.read_csv(folder / f"{name}.csv", index_col=0, float_precision="round_trip")
    ids = {v: k for k, v in labels.items()}
    for label, r in t.iterrows():
        d = differences(med[BSES], med[ids[label]])
        mine = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()), float(np.median(d)))
        if mine != (r["tasks_better"], r["tasks_worse"], r["tasks_equal"], r["median_difference"]):
            raise RuntimeError(f"{name}, {label}: {mine} is not what the main analysis has")


def rope_curves(medians: dict[str, pd.DataFrame], ropes=ROPES, samples: int = SAMPLES) -> pd.DataFrame:
    """One row per data set, comparison and ROPE width. At 0 and at the marked widths baycomp itself is called; the other widths
    come from `probabilities_fast`, which must agree with baycomp at those four widths of every comparison."""
    keys = [(data, fam, m) for data in medians for fam, ms in FAMILIES.items() for m in ms]
    diffs = [differences(medians[data][BSES], medians[data][m]) for data, _, m in keys]
    direct = [float(r) for r in (0.0, *MARKED)]
    fast = parallel.starmap(probabilities_fast, [(d, ropes, samples) for d in diffs])
    own = iter(parallel.starmap(probabilities, [(d, r, samples) for d in diffs for r in direct], chunksize=2))
    rows = []
    for (data, fam, m), f in zip(keys, fast):
        byrope = dict(zip([float(r) for r in ropes], f))
        for r in direct:
            p = next(own)
            if not np.allclose(p, byrope[r], rtol=0, atol=1e-12, equal_nan=True):
                raise RuntimeError(f"{data}, {m}, ROPE {r:g}: baycomp gives {p}, the matrix form {byrope[r]}")
            byrope[r] = p
        rows += [{"data": data, "family": fam, "method": m, "rope": r, **dict(zip(PROBS, p))} for r, p in byrope.items()]
    return pd.DataFrame(rows)


def empty_at_zero(curves: pd.DataFrame, labels: dict[str, str]) -> str:
    e = curves[curves[PROBS[0]].isna()]
    return f" ({'; '.join(f'{labels[r.method]}, {DATA[r.data][1]}' for r in e.itertuples())})" if len(e) else ""


def marked_table(curves: pd.DataFrame, data: str, family: str, labels: dict[str, str]) -> pd.DataFrame:
    """The three probabilities at the marked ROPE widths, one row per comparison."""
    c = curves[(curves["data"] == data) & (curves["family"] == family)].set_index(["method", "rope"])
    out = pd.DataFrame({f"ROPE {r:g}: {p}": [c.loc[(m, r), p] for m in FAMILIES[family]] for r in MARKED for p in PROBS})
    out.index = pd.Index([labels[m] for m in FAMILIES[family]], name="BSES against")
    return out


def plot_rope(curves: pd.DataFrame, data: str, family: str, labels: dict[str, str], n_tasks: int, out: Path) -> list[Path]:
    """The three probabilities against the ROPE width, one panel per comparison."""
    methods = FAMILIES[family]
    ncol = 4 if len(methods) > 6 else 3
    fig, axes = plt.subplots(2, ncol, figsize=(11.5, 6.0), sharex=True, sharey=True)
    for ax in axes.flat[len(methods):]:
        ax.axis("off")
        axes[0, -1].tick_params(labelbottom=True)
    looks = {PROBS[0]: {**figures.style(BSES), "linewidth": 2.6, "zorder": 4},
             PROBS[1]: {"color": EQUIVALENT, "linestyle": "-", "linewidth": 4.0, "zorder": 3}}
    sel = curves[(curves["data"] == data) & (curves["family"] == family)]
    for ax, m in zip(axes.flat, methods):
        looks[PROBS[2]] = {**figures.style(m), "linewidth": 1.9, "zorder": 5}
        c = sel[sel["method"] == m].sort_values("rope")
        x = c["rope"].to_numpy()
        figures._clean(ax)
        for r in MARKED:
            ax.axvline(r, color="#c9c9c9", linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        for p in PROBS:
            y = c[p].to_numpy()
            ax.plot(x[x > 0], y[x > 0], **looks[p])
            ax.plot(x[x == 0], y[x == 0], "o", markersize=4.5, color=looks[p]["color"], zorder=looks[p]["zorder"], clip_on=False)
        ax.set_title(labels[m], fontsize=9.5, loc="left", color=figures.TEXT)
        ax.set_xlim(0, x.max())
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.0025, 0.005, 0.0075, 0.01], ["0", "0.0025", "0.005", "0.0075", "0.01"])
    for i, ax in enumerate(axes.flat[:len(methods)]):
        if i + ncol >= len(methods):
            ax.set_xlabel("ROPE width (normalized regret)", fontsize=9, color=figures.TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("posterior probability", fontsize=9, color=figures.TEXT)
    empty = [labels[m] for m in methods if sel.loc[sel["method"] == m, PROBS[0]].isna().any()]
    ties = f" No dots where every task is a tie: {', '.join(empty)}." if empty else ""
    fig.suptitle(f"Bayesian signed-rank test, BSES against {'each baseline' if family == 'baselines' else 'its ablations'}: "
                 f"{DATA[data][1]}, {n_tasks} tasks (exploratory)", fontsize=10.5, x=0.01, ha="left", color=figures.TEXT)
    fig.tight_layout()
    lines = [Line2D([], [], color=looks[p]["color"], linewidth=looks[p]["linewidth"]) for p in PROBS[:2]]
    others = tuple(Line2D([], [], color=figures.COLORS[m], linewidth=2.4) for m in methods)
    fig.legend([*lines, others], [*PROBS[:2], "P(other better), in the colour of the other method"], loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=8.5, handlelength=5, labelcolor=figures.TEXT,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    fig.text(0.01, -0.12, "ROPE width r: a difference in normalized regret from -r to r counts as practically equivalent. Dashed "
             f"verticals: {', '.join(f'{r:g}' for r in MARKED)}.\nDots at 0: without a ROPE the test has no region of equivalence and "
             "splits ties between both sides, so the lines start at the first width above 0." + ties, fontsize=7.5, color=figures.NEUTRAL)
    return figures.save(fig, out)


# ---- Part 2: fixed-target curves ---------------------------------------------------------------------------------

def first_cost(changes: list, best: float, worst: float, target: float, budget: float = B) -> float:
    """The first cost at which the regret is at or below the target; NaN if that does not happen by the budget. changes: the
    incumbent changes of analysis/collect.py, (cost, search value, configuration)."""
    for cost, value, _ in changes:
        if cost > budget:
            break
        if metrics.normalize(np.array([value]), best, worst)[0] <= target:
            return float(cost)
    return float("nan")


def first_costs(runs: pd.DataFrame, bounds: pd.DataFrame, budget: float = B) -> pd.DataFrame:
    """One row per run and target, with the first cost."""
    return pd.DataFrame([
        {"task_id": r.task_id, "method": r.method_id, "seed": r.seed, "target": t,
         "cost": first_cost(r.changes if r.status != "failed" else [], bounds.loc[r.task_id, "best"],
                            bounds.loc[r.task_id, "worst"], t, budget)}
        for r in runs.itertuples() for t in TARGETS])


def check_first_costs(costs: pd.DataFrame, reg: metrics.Regrets) -> None:
    """The regret curves never rise, and the share of runs at or below a target, read from the main analysis's curves, is the
    share computed from the first costs at every point of the budget grid."""
    for (task, method), c in reg.curves.items():
        if (np.diff(c, axis=1) > 0).any():
            raise RuntimeError(f"{task}, {method}: a regret curve rises")
    for (method, target), g in costs.groupby(["method", "target"], sort=False):
        curves = np.vstack([reg.curves[t, method] for t in reg.tasks])
        mine = (g["cost"].to_numpy()[:, None] <= reg.grid).sum(axis=0)
        if len(g) != len(curves) or (mine != (curves <= target).sum(axis=0)).any():
            raise RuntimeError(f"{method}, target {target}: the first costs do not fit the regret curves")


def target_table(costs: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    """Per method and target: the share of all runs that reached it by budget 10 and by B, and the median cost of those that did."""
    rows = {}
    for m in dict.fromkeys(costs["method"]):
        rows[labels[m]] = row = {}
        for t in TARGETS:
            c = costs.loc[(costs["method"] == m) & (costs["target"] == t), "cost"]
            row[f"regret {t:g}: reached by {SMALL:g}"] = float((c <= SMALL).mean())
            row[f"regret {t:g}: reached by {B:g}"] = float((c <= B).mean())
            row[f"regret {t:g}: median cost"] = float(c.median()) if c.notna().any() else np.nan
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("method")


def plot_targets(costs: pd.DataFrame, labels: dict[str, str], out: Path) -> list[Path]:
    methods = list(dict.fromkeys(costs["method"]))
    n_tasks, n_runs = costs["task_id"].nunique(), len(costs) // len(methods) // len(TARGETS)
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11.5, 4.2), sharex=True, sharey=True)
    handles = {}
    for ax, t in zip(axes, TARGETS):
        figures._clean(ax)
        for m in methods:
            c = costs.loc[(costs["method"] == m) & (costs["target"] == t), "cost"].dropna().sort_values().to_numpy()
            y = np.arange(len(c) + 1) / n_runs
            handles[m] = figures._line(ax, np.concatenate([[0], c, [B]]), np.concatenate([y, y[-1:]]), m)
            handles[m].set_drawstyle("steps-post")
        ax.set_title(f"target: normalized regret {t:g}", fontsize=9.5, loc="left", color=figures.TEXT)
        ax.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=figures.TEXT)
        ax.set_xlim(0, B)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of runs that reached the target", fontsize=9, color=figures.TEXT)
    fig.tight_layout()
    figures._legend(fig, [handles[m] for m in methods], [labels[m] for m in methods], 5)
    fig.text(0.01, -0.21, f"Exploratory. Share of all {n_runs} runs per method ({n_tasks} tasks x {n_runs // n_tasks} seeds) whose primary "
             "regret was at or below the target by each cost.\nOnly the 39 deterministic tasks, because their regret curves never rise: "
             "the 6 HPO-RL-Bench and 2 BoLT tasks are left out.", fontsize=7.5, color=figures.NEUTRAL)
    return figures.save(fig, out)


def deterministic_runs(results_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(runs of the 9 main methods on the 39 deterministic tasks, bounds of the regret from all 14 methods)."""
    from experiments import manifest
    from experiments.runner import load_tasks

    entries = {t: e for t, (_, e) in load_tasks().items()}
    jobs = [j for j in manifest.read(PHASE) if j["benchmark"] not in SCORED_BENCHMARKS]
    runs = collect.load_runs(results_root, PHASE, jobs, entries)
    if (runs["task_id"].nunique(), runs["seed"].nunique(), len(runs)) != (N_DETERMINISTIC, N_SEEDS, N_DETERMINISTIC * N_SEEDS * 14):
        raise RuntimeError("not the 39 tasks x 14 methods x 20 seeds")
    if (runs["status"] == "missing").any() or any(runs["problems"]):
        raise RuntimeError("a run is missing or has a problem")
    bounds = metrics.bounds_table(runs, None, "primary")  # no scoring value is needed on these tasks
    main = runs[runs["method_id"].isin(MAIN)]
    return main.sort_values("method_id", key=lambda s: s.map({m: i for i, m in enumerate(MAIN)}), kind="stable"), bounds


def check_medians(reg: metrics.Regrets, med: pd.DataFrame) -> None:
    """The per-task medians at B must be exactly those of the main analysis."""
    mine = reg.medians(B)
    if not mine.equals(med.loc[mine.index, mine.columns]):
        raise RuntimeError("the regrets at B are not those of the main analysis")


# ---- output ----------------------------------------------------------------------------------------------------------

def fmt_share(v: float) -> str:
    """Three decimals, but never a 0 or 1 that is only rounded."""
    if np.isnan(v):
        return "-"
    return "<0.001" if 0 < v < 0.0005 else ">0.999" if 0.9995 <= v < 1 else f"{v:.3f}"


def write_table(df: pd.DataFrame, folder: Path, name: str) -> str:
    """CSV with full precision, LaTeX with rounded numbers; returns the rounded table as Markdown."""
    shown = df.reset_index() if df.index.name else df.copy()
    for c in shown.columns:
        if c.startswith("P(") or ": P(" in c or ": reached" in c:
            shown[c] = shown[c].map(fmt_share)
        elif c.endswith("median cost"):
            shown[c] = shown[c].map(lambda v: "-" if np.isnan(v) else f"{v:.1f}")
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=bool(df.index.name))
    (folder / f"{name}.tex").write_text(shown.to_latex(index=False, escape=True))
    return tables.markdown(shown)


def main() -> int:
    from analysis.run import method_labels

    guard.check(PHASE)
    labels = method_labels(PHASES[PHASE])
    good, bad = check_direction()
    medians = {data: read_medians(name, labels) for data, (name, _) in DATA.items()}
    for data, names in (("budget_50", ("tests_baselines", "tests_ablations")),
                        ("search_value_budget_50", ("sensitivity_search_baselines",))):
        for name in names:
            check_against_main(medians[data], name, labels)
    print("Part 2: reading the runs", flush=True)
    runs, bounds = deterministic_runs(ROOT / "results")
    reg = metrics.Regrets(runs, bounds, None, "primary", B)
    check_medians(reg, medians["budget_50"])
    costs = first_costs(runs, bounds)
    check_first_costs(costs, reg)
    print("Part 1: Bayesian signed-rank tests", flush=True)
    curves = rope_curves(medians)

    shutil.rmtree(OUT, ignore_errors=True)
    tab, fig = OUT / "tables", OUT / "figures"
    n = len(medians["budget_50"])
    text = [
        "# Bayesian signed-rank test and fixed-target curves (exploratory)",
        "Built by `python -m exploratory.bayes_and_targets`. Chosen after the test results had been "
        "read. It adds views and changes no result of docs/protocols/test_phase.md.",
        "## Part 1. Bayesian signed-rank test",
        f"baycomp {version('baycomp')}, `SignedRankTest`, its default prior, {SAMPLES:,} samples, random seed {SEED}. Data: the per-task "
        f"median regrets of the main analysis on {n} tasks, rounded with `tie_round`. ROPE width r: a difference in normalized regret from "
        f"-r to r counts as practically equivalent; {len(ROPES)} widths from 0 to {ROPES[-1]:g}. At width 0 baycomp has no region of "
        "equivalence and splits ties between both sides; where every task is a tie, its answer there would be float noise and is left empty"
        f"{empty_at_zero(curves, labels)}. Widths 0, 0.001, 0.0025 and 0.005 (all tables below) are baycomp's own output; the "
        "other points of the curves apply its formula to the same random draws in matrix form, checked to give baycomp's numbers at those "
        "four widths of every comparison.",
        "Direction, on a constructed example in which BSES has a regret 0.05 lower on each of 47 tasks (ROPE 0.0025): "
        f"P(BSES better) = {good[0]:.3f}, P(other better) = {good[2]:.3f}; with the roles exchanged {bad[0]:.3f} and {bad[2]:.3f}."]
    for data, (_, words) in DATA.items():
        text.append(f"### {words[0].upper()}{words[1:]}")
        for fam in FAMILIES:
            text.append(f"BSES against {'each baseline' if fam == 'baselines' else 'its ablations'}:")
            text.append(write_table(marked_table(curves, data, fam, labels), tab, f"bayes_{fam}_{data}"))
            plot_rope(curves, data, fam, labels, n, fig / f"bayes_{fam}_{data}")
            text.append(f"![bayes_{fam}_{data}](figures/bayes_{fam}_{data}.png)")
    write_table(curves.assign(method=curves["method"].map(labels)), tab, "bayes_all_rope_widths")
    text += [
        "Every ROPE width: `tables/bayes_all_rope_widths.csv`",
        "## Part 2. Fixed-target curves",
        f"The {N_DETERMINISTIC} deterministic tasks only, because their regret curves never rise; the 9 main methods, primary regret, "
        f"{N_SEEDS} seeds. For each run: the first cost at which its regret is at or below the target. Shares are of all "
        f"{N_DETERMINISTIC * N_SEEDS} runs of a method; the median cost is over the runs that reached the target by budget {B:g}. No tests.",
        f"Checked: the per-task medians at budget {B:g} equal those of `regret_medians_budget_50.csv` exactly.",
        write_table(target_table(costs, labels), tab, "fixed_targets")]
    plot_targets(costs, labels, fig / "fixed_targets")
    text.append("![fixed_targets](figures/fixed_targets.png)")
    (OUT / "report_o4.md").write_text("\n\n".join(text) + "\n")
    print(OUT / "report_o4.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
