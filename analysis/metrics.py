"""Incumbent curves cut at B and normalized regret.

- Incumbent at cost c = best full-fidelity value among evaluations with cum_cost <= c (the evaluation
  that crosses B finishes after B, so the curve at B excludes it: "the analysis cuts every curve at
  exactly B"). Undefined (NaN) before the first full-fidelity evaluation. A run that ended with status
  exhausted (no new configuration before B) keeps its last incumbent flat up to B:
  the curve is the last value at every grid point after its last evaluation.
- Normalized regret = (incumbent - best) / (worst - best), with best and worst the best and worst
  full-fidelity values seen in all runs of all methods on the task; where the true optimum is known
  (HPO-RL-Bench grids) it replaces the best value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cost_grid(budget: float, n: int = 501) -> np.ndarray:
    return np.linspace(0.0, float(budget), n)


def incumbent_on_grid(run_evals: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    e = run_evals.sort_values("eval_index")
    cum = e["cum_cost"].to_numpy()
    inc = e["incumbent_value"].to_numpy(dtype=float)  # None -> NaN
    idx = np.searchsorted(cum, grid, side="right") - 1  # last evaluation with cum_cost <= c
    out = np.full(grid.shape, np.nan)
    ok = idx >= 0
    out[ok] = inc[idx[ok]]
    return out


def task_bounds(evals: pd.DataFrame, best_known: dict[str, float] | None = None) -> pd.DataFrame:
    full = evals[evals["is_full_fidelity"]]
    b = full.groupby("task_id")["value"].agg(best="min", worst="max")
    if best_known:
        for t, v in best_known.items():
            if t in b.index:
                b.loc[t, "best"] = v
    return b


def regret_curves(evals: pd.DataFrame, bounds: pd.DataFrame, budget: float, n: int = 501):
    """{task_id: {method_id: array (n_seeds, n)}} of normalized regret on the cost grid, and the grid."""
    grid = cost_grid(budget, n)
    out: dict = {}
    for (task, method, seed), g in evals.groupby(["task_id", "method_id", "seed"]):
        best, worst = bounds.loc[task, "best"], bounds.loc[task, "worst"]
        inc = incumbent_on_grid(g, grid)
        reg = (inc - best) / (worst - best) if worst > best else np.zeros_like(inc)
        out.setdefault(task, {}).setdefault(method, []).append(reg)
    return {t: {m: np.vstack(v) for m, v in d.items()} for t, d in out.items()}, grid


# ---- the regret of docs/protocols/test_phase.md, section 2 ---------------------------------------------------
# Works on the reduced runs of analysis/collect.py::load_runs (one row per run, with its incumbent changes).

RULES = ("primary", "search", "development")
NO_VALUE_REGRET = 1.0  # no full-fidelity value yet (Q7), and failed runs at every budget (Q10)


class MetricError(RuntimeError):
    """A regret that cannot be right (outside [0, 1], or a value or bound that is missing)."""


def step_curve(costs, values, grid: np.ndarray) -> np.ndarray:
    """The value of the last change with cost <= c at every grid point c; NaN before the first change. After the last
    change it stays flat, so an exhausted run is held up to B, and a change after B is never seen on a grid up to B."""
    out = np.full(len(grid), np.nan)
    if len(costs):
        idx = np.searchsorted(np.asarray(costs, dtype=float), grid, side="right") - 1
        out[idx >= 0] = np.asarray(values, dtype=float)[idx[idx >= 0]]
    return out


def uses_score(benchmark: str, rule: str) -> bool:
    """HPO-RL-Bench and BoLT: the primary regret uses the incumbent's scoring value (Q4)."""
    return rule == "primary" and benchmark in ("hpo_rl_bench", "bolt")


def bounds_table(runs: pd.DataFrame, scores, rule: str) -> pd.DataFrame:
    """Best and worst value of each task, from all runs of all methods given (index task_id; best, worst, source).

    - deterministic tasks: the best and worst full-fidelity search value of any run, the evaluation that crosses B included;
    - HPO-RL-Bench: the best and worst value over the whole grid at index 100, scoring value (primary) or search value;
    - BoLT: the best and worst noiseless value over every configuration any run evaluated at full fidelity (primary),
      or the best and worst search value of those evaluations (search);
    - rule "development", the rule of the development phase (docs/protocols/development_phase.md, only for reproducing the selection): search values, best and worst seen, and on
      HPO-RL-Bench the best search value of the grid instead of the best seen."""
    if rule not in RULES:
        raise ValueError(rule)
    rows = []
    for task, g in runs.groupby("task_id", sort=False):
        bench = g["benchmark"].iloc[0]
        seen = (g["full_min"].min(), g["full_max"].max())
        source = "full-fidelity search values seen"
        if bench == "hpo_rl_bench":
            search, score = scores.grid(task)
            if rule == "primary":
                seen, source = (min(score.values()), max(score.values())), "scoring value, whole grid"
            elif rule == "search":
                seen, source = (min(search.values()), max(search.values())), "search value, whole grid"
            else:
                seen, source = (min(search.values()), seen[1]), "best: search value of the grid; worst: seen"
        elif bench == "bolt" and rule == "primary":
            v = scores.all_values(task)
            seen, source = (min(v), max(v)), "noiseless value of every configuration evaluated at full fidelity"
        if not np.isfinite(np.asarray(seen, dtype=float)).all():
            raise MetricError(f"{task}: no finite bounds")
        rows.append({"task_id": task, "best": float(seen[0]), "worst": float(seen[1]), "source": source})
    return pd.DataFrame(rows).set_index("task_id")


def normalize(values: np.ndarray, best: float, worst: float) -> np.ndarray:
    """(value - best) / (worst - best); regret 1 where there is no value yet (NaN). A task on which every value is
    the same gives regret 0."""
    v = np.asarray(values, dtype=float)
    r = (v - best) / (worst - best) if worst > best else np.where(np.isnan(v), np.nan, 0.0)
    return np.where(np.isnan(r), NO_VALUE_REGRET, r)


class Regrets:
    """Normalized regret of every run on a common budget grid, for one rule (see bounds_table)."""

    def __init__(self, runs: pd.DataFrame, bounds: pd.DataFrame, scores, rule: str, budget: float, n: int = 501):
        """runs: the runs to compute (their bounds may come from more runs). scores: analysis/scores.py::Scores."""
        self.rule, self.bounds, self.grid = rule, bounds, cost_grid(budget, n)
        self.tasks = list(dict.fromkeys(runs["task_id"]))
        self.methods = list(dict.fromkeys(runs["method_id"]))
        self.curves: dict[tuple[str, str], np.ndarray] = {}  # (task, method) -> (seeds, grid points)
        self.defined: dict[tuple[str, str], np.ndarray] = {}  # is there a full-fidelity value yet?
        for (task, method), g in runs.sort_values("seed", kind="stable").groupby(["task_id", "method_id"], sort=False):
            best, worst = bounds.loc[task, "best"], bounds.loc[task, "worst"]
            regs, defs = [], []
            for r in g.itertuples():
                changes = r.changes if r.status != "failed" else []
                costs = [c for c, _, _ in changes]
                if uses_score(r.benchmark, rule):
                    vals = [scores.value(task, cfg) for _, _, cfg in changes]
                else:
                    vals = [v for _, v, _ in changes]
                raw = step_curve(costs, vals, self.grid)
                regs.append(normalize(raw, best, worst))
                defs.append(~np.isnan(raw))
            reg = np.vstack(regs)
            if reg.min() < 0 or reg.max() > 1:
                raise MetricError(f"{task}, {method}: a regret is outside [0, 1]")
            self.curves[task, method], self.defined[task, method] = reg, np.vstack(defs)

    def column(self, budget: float) -> int:
        i = int(np.argmin(np.abs(self.grid - budget)))
        if self.grid[i] != budget:
            raise ValueError(f"budget {budget} is not on the grid")
        return i

    def median_curves(self) -> dict[tuple[str, str], np.ndarray]:
        """(task, method) -> median over the seeds at every grid point."""
        return {k: np.median(v, axis=0) for k, v in self.curves.items()}

    def medians(self, budget: float) -> pd.DataFrame:
        """Tasks x methods: the median over the seeds at one budget, not rounded (every comparison rounds it)."""
        i = self.column(budget)
        return pd.DataFrame({m: [float(np.median(self.curves[t, m][:, i])) for t in self.tasks]
                             for m in self.methods}, index=pd.Index(self.tasks, name="task_id"))

    def run_values(self, method: str, tasks: list[str], budget: float) -> np.ndarray:
        """Seeds x tasks: the regret of every run at one budget (section 7)."""
        i = self.column(budget)
        return np.column_stack([self.curves[t, method][:, i] for t in tasks])

    def without_value(self, budget: float) -> pd.Series:
        """Number of runs per method with no full-fidelity value at a budget (Q7), failed runs included."""
        i = self.column(budget)
        n = {m: sum(int((~self.defined[t, m][:, i]).sum()) for t in self.tasks) for m in self.methods}
        return pd.Series(n, name=budget)


def incumbent_config(changes: list, budget: float) -> dict | None:
    """The configuration of the incumbent at a budget, or None before the first full-fidelity value."""
    last = [cfg for c, _, cfg in changes if c <= budget]
    return last[-1] if last else None


def rank_curves(median_curves: dict[tuple[str, str], np.ndarray], tasks: list[str], methods: list[str]) -> pd.DataFrame:
    """Mean rank over the tasks at every grid point (rank 1 = lowest per-task median regret, ties get the average
    rank, medians rounded with the tie tolerance). Rows = grid points, columns = methods."""
    from scipy.stats import rankdata

    from analysis.stats import tie_round

    cube = np.stack([[median_curves[t, m] for m in methods] for t in tasks])  # tasks x methods x grid
    return pd.DataFrame(rankdata(tie_round(cube), axis=1).mean(axis=0).T, columns=methods)
