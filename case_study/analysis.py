"""The analysis of the GPT case study (docs/protocols/gpt_case_study.md, section 4): F1, T1, T2, F2/T3, the diverged counts and S1.

The case study is exploratory and every output is descriptive (medians, ranges, counts); no statistical test is made. This module
reads the result files only; it never trains and never reads half B itself. Half B enters only through the T1 result
files, which case_study/t1.py writes (the one place, with this module, that reads half B; allow_test=True there).
The functions that choose the T1 recipes and the S1 runs (final_recipe, median_run) are defined here and used by
case_study/t1.py, so the T1 container and the report apply the same rule.

Readings of the protocol (fixed with this code, before any result was read):
- Incumbent at a cost c = the best half-A value among the full-fidelity (1,296-step) evaluations whose cumulative cost
  is at most c (benchmarks/cost.py's rule: a strictly lower value replaces it, so among equal values the first one
  stays). The last evaluation of a run may cross B; as in the main study (analysis/metrics.py::step_curve), a change
  after B is not seen at B. "The incumbent at B" and "the final recipe" are therefore taken over the evaluations with
  cumulative cost <= B; the T1 table says for each run whether the evaluation that crossed B would have changed it.
- F1: on the main study's grid (501 points from 0 to B). Each run's curve starts at its first full-fidelity evaluation
  (NaN before). The median and the range (min to max) over the seeds are drawn where every seed of the method has
  a curve, as np.median over the seeds does in the main study; the first cost at which each run has an incumbent is
  in the table f1_first_full_fidelity. Two panels: the whole budget, and B/5 to B (the main study's small budget
  10 to B), each with the y-axis set by the lines it shows.
- T1: the median and the range (min to max) over the seeds of the half-B loss of each run's T1 retraining, and the
  same for its half-A loss. The half-B loss is measured on the first 1,048,576 target tokens of half B, as the
  half-A value is on half A. A diverged retraining gets ln(4096) on both halves (the protocol's rule for a training).
- Half-A check: retrained half-A loss minus the stored value of the evaluation that made the incumbent; every
  difference is listed (exact equality is the expectation).
- T2: per run, wall-clock = meta.json's process_wall_time_s (the job's process); training = the sum of the
  evaluations' wall_s (train() calls, half-A evaluation included); optimizer = meta.json's optimizer_time_s (its ask and
  tell calls in the loop; the set-up before the loop is the separate column optimizer_setup_s); BSES's own CPU time =
  bses_logs.json's cpu_time. Median and range per method.
- F2/T3: Spearman's rank correlation with average ranks for ties (Pearson's correlation of the average ranks), and
  the top-5 overlap with ties broken by configuration index, for 48, 144 and 432 steps against 1,296 steps, over the
  40 configurations of the reliability set. A diverged training enters with its value ln(4096). F2 is the scatter
  of the 40 losses at each lower level against 1,296 steps; T3 is the table.
- S1: the median run of a method is the run with the median incumbent half-A value at B; the runs are ordered by
  (value, seed) and the one at position (n - 1) // 2 is taken, so with 4 seeds the lower of the two middle runs.
- Failed runs are listed with their error (study rule 4) and left out of the medians, which then say how many
  runs they cover (column n).

Usage (main environment; writes paper_assets/o1/):
    python -m case_study.analysis --runs results/o1_volume/o1 --t1 results/o1_t1/t1
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bses", "random_search", "dehb", "smac_mf")  # the main study's order (analysis/phases.py, MAIN)
N_SEEDS = 4
BUDGET = 50.0
SMALL_BUDGET = 10.0  # the main study's small budget (analysis/phases.py, BUDGETS): left edge of F1's second panel
S_MAX = 1296
LEVELS = (48, 144, 432, 1296)
TOP_K = 5
GRID_N = 501  # analysis/metrics.py::cost_grid's default
TASK_SLUG = "o1__tinystories_gpt"
DIVERGED_VALUE = math.log(4096)


class O1AnalysisError(RuntimeError):
    """A result file that does not agree with the rules (a missing run, a wrong incumbent, a wrong seed)."""


# ---- reading ----------------------------------------------------------------------------------------------------

def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def load_tuning_runs(runs_root: str | Path, methods=METHODS, n_seeds: int = N_SEEDS) -> list[dict]:
    """Every tuning run: method, seed, status, error, meta, rows (evals.jsonl), bses_cpu_time_s. Every
    (method, seed) must have a finished result (DONE); a missing one is an error, never skipped."""
    root = Path(runs_root)
    runs = []
    for m in methods:
        for s in range(n_seeds):
            d = root / m / TASK_SLUG / f"seed{s}"
            if not (d / "DONE").exists():
                raise O1AnalysisError(f"no finished result for {m} seed {s} in {d}")
            meta = json.loads((d / "meta.json").read_text())
            if meta.get("method_id") != m or int(meta.get("seed")) != s:
                raise O1AnalysisError(f"{d}: meta.json is for {meta.get('method_id')} seed {meta.get('seed')}")
            rows = _jsonl(d / "evals.jsonl")
            cpu = None
            if (d / "bses_logs.json").exists():
                cpu = json.loads((d / "bses_logs.json").read_text()).get("cpu_time")
            runs.append({"method": m, "seed": s, "status": meta.get("status"), "error": meta.get("error"),
                         "meta": meta, "rows": rows, "bses_cpu_time_s": cpu, "dir": str(d)})
    return runs


def load_reliability(rel_root: str | Path, n_parts: int = 4) -> pd.DataFrame:
    """The reliability rows of all parts: config_index, steps, loss, diverged. Every part must be ok and complete."""
    root = Path(rel_root)
    rows = []
    for k in range(n_parts):
        d = root / f"part{k}"
        if not (d / "DONE").exists():
            raise O1AnalysisError(f"reliability part {k} has no result in {d}")
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("status") != "ok" or meta.get("n_trainings") != meta.get("n_trainings_expected"):
            raise O1AnalysisError(f"reliability part {k}: status {meta.get('status')}, {meta.get('error')}")
        rows += [{"part": k, **{c: r[c] for c in ("config_index", "steps", "loss", "diverged", "seed")}}
                 for r in _jsonl(d / "rows.jsonl")]
    df = pd.DataFrame(rows)
    want = {(i, s) for i in range(10 * n_parts) for s in LEVELS}
    got = set(zip(df["config_index"], df["steps"]))
    if got != want or len(df) != len(want):
        raise O1AnalysisError(f"the reliability set has {len(df)} rows; expected one per configuration and level")
    return df


def load_t1(t1_dir: str | Path) -> tuple[dict, pd.DataFrame, list[dict]]:
    """meta.json, the T1 rows and the S1 stories of the T1 container."""
    d = Path(t1_dir)
    if not (d / "DONE").exists():
        raise O1AnalysisError(f"the T1 retraining has no result in {d}")
    meta = json.loads((d / "meta.json").read_text())
    rows = pd.DataFrame(_jsonl(d / "rows.jsonl"))
    s1 = _jsonl(d / "s1.jsonl") if (d / "s1.jsonl").exists() else []
    return meta, rows, s1


# ---- the incumbent and the recipes --------------------------------------------------------------------------------

def incumbent_changes(rows: list[dict], budget: float = BUDGET) -> list[tuple[float, float, int]]:
    """(cum_cost, value, eval_index) of every change of the incumbent with cum_cost <= budget. Checked against the
    ledger's stored incumbent_value at every row (study rule 3)."""
    best = None
    out = []
    for r in sorted(rows, key=lambda r: r["eval_index"]):
        if r["is_full_fidelity"] and (best is None or r["value"] < best):
            best = r["value"]
            if r["cum_cost"] <= budget:
                out.append((float(r["cum_cost"]), float(best), int(r["eval_index"])))
        stored = r["incumbent_value"]
        if (stored is None) != (best is None) or (stored is not None and stored != best):
            raise O1AnalysisError(f"evaluation {r['eval_index']}: stored incumbent {stored}, recomputed {best}")
    return out


def incumbent_curve(rows: list[dict], grid: np.ndarray, budget: float = BUDGET) -> np.ndarray:
    """The incumbent's half-A value at every grid cost (NaN before the first full-fidelity evaluation)."""
    ch = incumbent_changes(rows, budget)
    out = np.full(len(grid), np.nan)
    if ch:
        idx = np.searchsorted(np.array([c for c, _, _ in ch]), grid, side="right") - 1
        out[idx >= 0] = np.array([v for _, v, _ in ch])[idx[idx >= 0]]
    return out


def band(curves: np.ndarray) -> dict[str, np.ndarray]:
    """Median, min and max over the seeds (rows); NaN wherever a seed has no value yet."""
    c = np.asarray(curves, dtype=float)
    defined = ~np.isnan(c).any(axis=0)
    med, lo, hi = (np.full(c.shape[1], np.nan) for _ in range(3))
    med[defined] = np.median(c[:, defined], axis=0)
    lo[defined] = c[:, defined].min(axis=0)
    hi[defined] = c[:, defined].max(axis=0)
    return {"median": med, "min": lo, "max": hi}


def final_recipe(run: dict, budget: float = BUDGET) -> dict:
    """The incumbent configuration at B and the evaluation that made it the incumbent (its index, seed, value)."""
    from case_study.task import eval_seed

    ch = incumbent_changes(run["rows"], budget)
    if not ch:
        raise O1AnalysisError(f"{run['method']} seed {run['seed']}: no full-fidelity evaluation by cost {budget}")
    cum, value, i = ch[-1]
    row = next(r for r in run["rows"] if r["eval_index"] == i)
    ev = next(e for e in run["meta"]["task_info"]["evals"] if e["eval_index"] == i)
    if ev["seed"] != eval_seed(run["seed"], i):
        raise O1AnalysisError(f"{run['method']} seed {run['seed']}, evaluation {i}: seed {ev['seed']} is not "
                              f"eval_seed({run['seed']}, {i})")
    if int(ev["steps"]) != S_MAX or int(round(row["fidelity"])) != S_MAX or ev["loss"] != value:
        raise O1AnalysisError(f"{run['method']} seed {run['seed']}, evaluation {i}: not a {S_MAX}-step evaluation "
                              f"of value {value}")
    last_all = incumbent_changes(run["rows"], float("inf"))[-1]
    return {"method": run["method"], "run_seed": run["seed"], "job_id": run["meta"]["job_id"], "eval_index": i,
            "seed": int(ev["seed"]), "steps": S_MAX, "config": row["config"], "stored_value": value,
            "cum_cost": cum, "changed_after_B": last_all[2] != i}


def median_run(values: dict[int, float]) -> int:
    """The seed of the median run: ordered by (value, seed), position (n - 1) // 2 (the lower of the two middle runs
    for an even n)."""
    if not values:
        raise O1AnalysisError("no run to take the median of")
    order = sorted(values, key=lambda s: (values[s], s))
    return order[(len(order) - 1) // 2]


def s1_runs(runs: list[dict], budget: float = BUDGET) -> dict[str, int]:
    """method -> the seed of its median run (ok runs only)."""
    out = {}
    for m in dict.fromkeys(r["method"] for r in runs):
        vals = {r["seed"]: final_recipe(r, budget)["stored_value"] for r in runs if r["method"] == m
                and r["status"] == "ok"}
        out[m] = median_run(vals)
    return out


# ---- fidelity reliability -------------------------------------------------------------------------------------------

def average_ranks(x) -> np.ndarray:
    """Ranks 1..n, ties get the average of the ranks they span."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    """Spearman's rank correlation with average ranks for ties (NaN if either side is constant)."""
    rx, ry = average_ranks(x), average_ranks(y)
    dx, dy = rx - rx.mean(), ry - ry.mean()
    den = math.sqrt(float((dx ** 2).sum() * (dy ** 2).sum()))
    return float((dx * dy).sum() / den) if den > 0 else float("nan")


def top_k(values, index, k: int = TOP_K) -> list[int]:
    """The k configurations with the lowest values; ties broken by configuration index (lower first)."""
    return [i for _, i in sorted(zip(values, index))[:k]]


def top_k_overlap(low, full, index, k: int = TOP_K) -> int:
    return len(set(top_k(low, index, k)) & set(top_k(full, index, k)))


def reliability_table(rel: pd.DataFrame) -> pd.DataFrame:
    wide = rel.pivot(index="config_index", columns="steps", values="loss").sort_index()
    idx = list(wide.index)
    out = []
    for lv in LEVELS[:-1]:
        out.append({"steps": lv, "against": S_MAX, "n_configurations": len(idx),
                    "spearman": spearman(wide[lv], wide[S_MAX]),
                    f"top{TOP_K}_overlap": top_k_overlap(list(wide[lv]), list(wide[S_MAX]), idx),
                    f"top{TOP_K}_at_level": " ".join(map(str, top_k(list(wide[lv]), idx))),
                    f"top{TOP_K}_at_{S_MAX}": " ".join(map(str, top_k(list(wide[S_MAX]), idx)))})
    return pd.DataFrame(out)


# ---- tables ------------------------------------------------------------------------------------------------------

def _labels() -> dict[str, str]:
    from experiments.runner import load_methods

    return {m: s["label"] for m, s in load_methods()["methods"].items()}


def runs_table(runs: list[dict], labels: dict) -> pd.DataFrame:
    return pd.DataFrame([{"method": labels.get(r["method"], r["method"]), "seed": r["seed"], "status": r["status"],
                          "error": r["error"] or "", "stop_reason": r["meta"].get("stop_reason"),
                          "n_evals": r["meta"].get("n_evals"), "total_cost": r["meta"].get("total_cost"),
                          "n_full_fidelity_evals": r["meta"].get("n_full_fidelity_evals")} for r in runs])


def t2_runs(runs: list[dict]) -> pd.DataFrame:
    out = []
    for r in runs:
        m, ti = r["meta"], r["meta"].get("task_info") or {}
        cpu = r["bses_cpu_time_s"]
        if r["method"] == "bses" and m.get("bses_cpu_time_s") is not None and cpu != m["bses_cpu_time_s"]:
            raise O1AnalysisError(f"bses seed {r['seed']}: bses_logs.json cpu_time {cpu} != meta {m['bses_cpu_time_s']}")
        out.append({"method": r["method"], "seed": r["seed"], "status": r["status"],
                    "wall_clock_s": m.get("process_wall_time_s"),
                    "training_s": float(sum(e["wall_s"] for e in ti.get("evals", []))),
                    "optimizer_s": m.get("optimizer_time_s"), "optimizer_setup_s": m.get("optimizer_setup_s"),
                    "bses_cpu_s": cpu})
    return pd.DataFrame(out)


def t2_table(t2: pd.DataFrame, labels: dict) -> pd.DataFrame:
    ok = t2[t2["status"] == "ok"]
    rows = []
    for m in METHODS:
        g = ok[ok["method"] == m]
        row = {"method": labels.get(m, m), "n": len(g)}
        for c in ("wall_clock_s", "training_s", "optimizer_s", "bses_cpu_s"):
            v = g[c].dropna().astype(float)
            for name, f in (("median", np.median), ("min", np.min), ("max", np.max)):
                row[f"{c} {name}"] = float(f(v)) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def t1_tables(t1: pd.DataFrame, recipes: list[dict], labels: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The T1 table (per method), the T1 rows (per run) and the half-A check (per run)."""
    want = {(r["method"], r["run_seed"]): r for r in recipes}
    got = {(r.method, int(r.run_seed)) for r in t1.itertuples()}
    if got != set(want) or len(t1) != len(want):
        raise O1AnalysisError(f"the T1 rows cover {sorted(got)}, expected {sorted(want)}")
    for r in t1.itertuples():
        w = want[r.method, int(r.run_seed)]
        if (int(r.eval_index), int(r.seed), float(r.stored_value)) != (w["eval_index"], w["seed"], w["stored_value"]):
            raise O1AnalysisError(f"T1 row {r.method} seed {r.run_seed} is not the final recipe of that run")
    t1 = t1.assign(half_a_difference=t1["half_a_loss"] - t1["stored_value"],
                   half_a_equal=t1["half_a_loss"] == t1["stored_value"])
    t1 = t1.assign(order=t1["method"].map({m: i for i, m in enumerate(METHODS)})).sort_values(["order", "run_seed"])
    rows = []
    for m in METHODS:
        g = t1[t1["method"] == m]
        b, a = g["half_b_loss"].astype(float), g["half_a_loss"].astype(float)
        rows.append({"method": labels.get(m, m), "n": len(g),
                     "half-B median": float(np.median(b)), "half-B min": float(b.min()), "half-B max": float(b.max()),
                     "half-A median": float(np.median(a)), "half-A min": float(a.min()), "half-A max": float(a.max())})
    per_run = pd.DataFrame({"method": [labels.get(m, m) for m in t1["method"]], "seed": t1["run_seed"].astype(int),
                            "eval_index": t1["eval_index"].astype(int), "half_B_loss": t1["half_b_loss"],
                            "half_A_loss": t1["half_a_loss"], "diverged": t1["diverged"],
                            "incumbent_changed_after_B": [want[m, int(s)]["changed_after_B"]
                                                          for m, s in zip(t1["method"], t1["run_seed"])]})
    check = pd.DataFrame({"method": [labels.get(m, m) for m in t1["method"]], "seed": t1["run_seed"].astype(int),
                          "stored_half_A": t1["stored_value"], "retrained_half_A": t1["half_a_loss"],
                          "difference": t1["half_a_difference"], "equal": t1["half_a_equal"]})
    return pd.DataFrame(rows), per_run, check


def diverged_table(runs: list[dict], rel: pd.DataFrame, t1: pd.DataFrame, labels: dict) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        rs = [r for r in runs if r["method"] == m]
        rows.append({"set": f"tuning runs: {labels.get(m, m)}", "runs": len(rs),
                     "trainings": sum(len(r["meta"].get("task_info", {}).get("evals", [])) for r in rs),
                     "diverged": sum(int(r["meta"].get("task_info", {}).get("n_diverged", 0)) for r in rs)})
    rows.append({"set": "reliability set", "runs": int(rel["part"].nunique()), "trainings": len(rel),
                 "diverged": int(rel["diverged"].astype(bool).sum())})
    rows.append({"set": "T1 retraining", "runs": 1, "trainings": len(t1), "diverged": int(t1["diverged"].astype(bool).sum())})
    return pd.DataFrame(rows)


# ---- figures -----------------------------------------------------------------------------------------------------

def figure_f1(curves: dict[str, np.ndarray], grid: np.ndarray, labels: dict, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from analysis import figures as F

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    handles = []
    for k, ax in enumerate(axes):
        x0 = 0.0 if k == 0 else SMALL_BUDGET
        sel = grid >= x0
        shown = []
        for m in METHODS:
            b = band(curves[m])
            s = F.style(m)
            ax.fill_between(grid[sel], b["min"][sel], b["max"][sel], color=s["color"], alpha=0.12, linewidth=0)
            h = F._line(ax, grid[sel], b["median"][sel], m, label=labels.get(m, m))
            if k == 0:
                handles.append(h)
            shown += [b["min"][sel], b["max"][sel]]
        v = np.concatenate(shown)
        v = v[~np.isnan(v)]
        if len(v):
            pad = 0.04 * (v.max() - v.min() or 1.0)
            ax.set_ylim(v.min() - pad, v.max() + pad)
        ax.set_xlim(x0, BUDGET)
        F._clean(ax)
        ax.set_xlabel("cost (full-fidelity equivalents)", fontsize=9, color=F.TEXT)
        ax.set_title("whole budget" if k == 0 else f"cost {SMALL_BUDGET:g} to {BUDGET:g}", fontsize=9.5, loc="left",
                     color=F.TEXT)
    axes[0].set_ylabel("incumbent half-A loss (nats per token)", fontsize=9, color=F.TEXT)
    F._legend(fig, handles, [labels.get(m, m) for m in METHODS], ncol=4, y=0.0)
    fig.text(0.01, -0.12, f"Median over {N_SEEDS} seeds (line) and range (band), drawn where every seed has a "
             f"full-fidelity ({S_MAX}-step) evaluation. Exploratory.", fontsize=7.5, color=F.NEUTRAL)
    fig.tight_layout()
    return F.save(fig, out)


def figure_f2(rel: pd.DataFrame, table: pd.DataFrame, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from analysis import figures as F

    wide = rel.pivot(index="config_index", columns="steps", values="loss").sort_index()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for ax, lv, color, t in zip(axes, LEVELS[:-1], F.LEVELS[1:], table.itertuples()):
        ax.scatter(wide[lv], wide[S_MAX], s=16, color=color, edgecolor=F.TEXT, linewidth=0.4)
        ax.set_xlabel(f"half-A loss at {lv} steps", fontsize=9, color=F.TEXT)
        ax.set_title(f"{lv} vs {S_MAX} steps\nSpearman {t.spearman:.3f}, top-{TOP_K} overlap "
                     f"{getattr(t, f'top{TOP_K}_overlap')}", fontsize=8.5, loc="left", color=F.TEXT)
        F._clean(ax)
    axes[0].set_ylabel(f"half-A loss at {S_MAX} steps", fontsize=9, color=F.TEXT)
    fig.text(0.01, -0.04, f"Reliability set: {len(wide)} configurations (ConfigSpace seed 2026), one training per level "
             "with the same seed. Exploratory.", fontsize=7.5, color=F.NEUTRAL)
    fig.tight_layout()
    return F.save(fig, out)


# ---- the report --------------------------------------------------------------------------------------------------

def _times(meta: dict) -> str:
    """Start and end of a container. The stored files hold seconds since the first start of the phase, a new run holds clock times."""
    a, b = meta.get("start_time"), meta.get("end_time")
    return f"from second {a} to second {b} of the phase" if isinstance(a, (int, float)) else f"{a} to {b}"


def _git_state() -> dict:
    from experiments import history

    if history.commit_or_none(ROOT) is None:
        return {"commit": "no Git repository", "case_study_dirty": False}

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "case_study_dirty": bool(git("status", "--porcelain", "--", "case_study"))}


def run(runs_root: str | Path, t1_dir: str | Path, out_dir: str | Path, rel_root: str | Path | None = None) -> dict:
    """Make every output of protocol section 4 in out_dir. Returns the tables (for the tests)."""
    from analysis import tables as T

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = _labels()
    runs = load_tuning_runs(runs_root)
    rel = load_reliability(rel_root or Path(runs_root) / "reliability")
    t1_meta, t1_rows, s1 = load_t1(t1_dir)
    if t1_meta.get("status") != "ok":
        raise O1AnalysisError(f"the T1 retraining did not end ok: {t1_meta.get('status')}, {t1_meta.get('error')}")
    ok = [r for r in runs if r["status"] == "ok"]
    recipes = [final_recipe(r) for r in ok]
    tabs: dict[str, pd.DataFrame] = {}

    tabs["runs"] = T.write(runs_table(runs, labels), out, "o1_runs")
    grid = np.linspace(0.0, BUDGET, GRID_N)
    curves = {m: np.vstack([incumbent_curve(r["rows"], grid) for r in ok if r["method"] == m]) for m in METHODS}
    f1_paths = figure_f1(curves, grid, labels, out / "f1_incumbent_half_a")
    first = [{"method": labels.get(r["method"], r["method"]), "seed": r["seed"],
              "first_full_fidelity_cost": incumbent_changes(r["rows"])[0][0] if incumbent_changes(r["rows"]) else np.nan,
              "incumbent_half_A_at_B": final_recipe(r)["stored_value"]} for r in ok]
    tabs["f1_first"] = T.write(pd.DataFrame(first), out, "f1_first_full_fidelity")
    f1_at = []
    for m in METHODS:
        b = band(curves[m])
        for c in (SMALL_BUDGET, BUDGET):
            i = int(np.argmin(np.abs(grid - c)))
            f1_at.append({"method": labels.get(m, m), "cost": c, "median": b["median"][i], "min": b["min"][i],
                          "max": b["max"][i]})
    tabs["f1_at"] = T.write(pd.DataFrame(f1_at), out, "f1_incumbent_at_budgets")

    t1_table, t1_per_run, check = t1_tables(t1_rows, recipes, labels)
    tabs["t1"] = T.write(t1_table, out, "t1_test_loss")
    tabs["t1_runs"] = T.write(t1_per_run, out, "t1_test_loss_per_run")
    tabs["half_a_check"] = T.write(check, out, "t1_half_a_check")

    t2 = t2_runs(runs)
    tabs["t2_runs"] = T.write(t2.assign(method=[labels.get(m, m) for m in t2["method"]]), out, "t2_times_per_run")
    tabs["t2"] = T.write(t2_table(t2, labels), out, "t2_times")

    tabs["t3"] = T.write(reliability_table(rel), out, "t3_fidelity_reliability")
    f2_paths = figure_f2(rel, tabs["t3"], out / "f2_fidelity_reliability")

    tabs["diverged"] = T.write(diverged_table(runs, rel, t1_rows, labels), out, "diverged_counts")

    chosen = s1_runs(runs)
    t1_s1 = t1_meta.get("s1_runs") or {}
    if {m: int(s) for m, s in t1_s1.items()} != chosen:
        raise O1AnalysisError(f"the T1 container sampled from {t1_s1}, the median runs are {chosen}")
    s1_df = pd.DataFrame([{"method": labels.get(x["method"], x["method"]), "seed": x["run_seed"],
                           "prompt": x["prompt"], "text": x["text"]} for x in s1])
    s1_df.to_csv(out / "s1_stories.csv", index=False)
    tabs["s1"] = s1_df

    g = _git_state()
    md = [
        "# Report of the small-GPT case study (exploratory)",
        "",
        "Made by `case_study/analysis.py` (docs/protocols/gpt_case_study.md, section 4). The case study is **exploratory**: it was chosen after the test "
        "results of the main study had been read, and every output is descriptive (medians, ranges, counts; no test).",
        "",
        f"- Analysis code: commit `{g['commit']}`" + (" (case_study/ has uncommitted changes)" if g["case_study_dirty"] else ""),
        f"- Tuning runs: `{runs_root}`; reliability set: `{rel_root or Path(runs_root) / 'reliability'}`; T1 and S1: `{t1_dir}`",
        f"- T1 container: commit `{t1_meta.get('code_commit')}`, GPU {(t1_meta.get('environment') or {}).get('gpu')}, "
        + _times(t1_meta),
        "",
        "## Runs", "", T.markdown(tabs["runs"]), "",
        "## F1: incumbent half-A loss over the budget", "",
        f"![F1](f1_incumbent_half_a.png)", "",
        "Median and range over the seeds at the main study's two budgets:", "", T.markdown(tabs["f1_at"]), "",
        "First full-fidelity evaluation of each run and its incumbent at B:", "", T.markdown(tabs["f1_first"]), "",
        "## T1: half-B test loss of the final recipe at B (T1 retraining)", "", T.markdown(tabs["t1"]), "",
        "Per run:", "", T.markdown(tabs["t1_runs"]), "",
        "### Half-A check (retrained half-A loss against the stored incumbent value)", "",
        f"{int(check['equal'].sum())} of {len(check)} equal.", "", T.markdown(tabs["half_a_check"]), "",
        "## T2: times (seconds)", "", T.markdown(tabs["t2"]), "", "Per run:", "", T.markdown(tabs["t2_runs"]), "",
        "## F2/T3: fidelity reliability", "", "![F2](f2_fidelity_reliability.png)", "", T.markdown(tabs["t3"]), "",
        "## Diverged trainings", "", T.markdown(tabs["diverged"]), "",
        "## S1: sample stories", "",
        "From each method's median run (the lower of the two middle runs by incumbent half-A value at B), its T1 "
        "retraining; 200 new tokens, temperature 0.8, full softmax, generator seed 2026 per prompt. Shown as written.", "",
    ]
    for m in METHODS:
        md += [f"### {labels.get(m, m)} (seed {chosen[m]})", ""]
        for x in (x for x in s1 if x["method"] == m):
            md += [f"Prompt: \"{x['prompt']}\"", "", "```text", x["text"], "```", ""]
    (out / "report_o1.md").write_text("\n".join(md))
    return {"tables": tabs, "figures": f1_paths + f2_paths, "s1_runs": chosen, "recipes": recipes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, help="the results folder of the GPT case study (holds <method>/ and reliability/)")
    ap.add_argument("--t1", required=True, help="the T1 result folder (meta.json, rows.jsonl, s1.jsonl, DONE)")
    ap.add_argument("--reliability", default=None)
    ap.add_argument("--out", default=str(ROOT / "paper_assets" / "o1"))
    a = ap.parse_args(argv)
    r = run(a.runs, a.t1, a.out, a.reliability)
    print(f"wrote {len(r['tables'])} tables and {len(r['figures'])} figure files to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
