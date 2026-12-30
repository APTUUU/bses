"""The selection rule of docs/protocols/development_phase.md (D2-a, the challenger rule) on the dev results.

Usage: python -m analysis.selection [--results-root results]
Reads only the dev phase. Writes to results/dev/selection/:
- run_regret_at_B.csv: normalized regret at B of every run (all 25 methods), with the task bounds used
- median_regret_at_B.csv: step 1, the per-task medians over the 10 seeds (31 tasks x 25 methods)
- wilcoxon_vs_S01.csv: steps 2 and 3, S02-S17 against S01
- mean_ranks.csv: mean rank at B of the 17 settings (step 4)
- heatmap.csv, heatmap.png: S01 and S10-S17 over b1_raise x h2_at (step 5)
- selection.json, report.md: the chosen setting and every step of the rule
It reports; it changes no setting (that happens at the freeze).

`tie_decimals` (default None: medians used as computed) keeps the outputs of the development phase reproducible. Comparisons made
after the freeze use analysis.stats.TIE_DECIMALS.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests

from analysis import metrics
from analysis.stats import tie_round
from bses.defaults import resolve

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "bses_S01"
ALPHA = 0.05
OFF = {"cat_handling": "continuous", "b1": "off", "b3": "off", "split": "fixed", "h2": "off"}


# ---- the rule -------------------------------------------------------------------------------------

def active_components(settings: dict) -> int:
    """Prototype gains that are on: categorical ES, B1 (any form), B3 (any form), adaptive split, H2."""
    s = resolve(settings)
    return sum(s[k] != off for k, off in OFF.items())


def distance_to_default(settings: dict) -> tuple[int, float]:
    s, d = resolve(settings), resolve({})
    diffs = [abs(s[k] - d[k]) for k in ("b1_raise", "h2_at")]
    return sum(x > 0 for x in diffs), round(sum(diffs), 9)


def compare_with_default(med: pd.DataFrame, default: str = DEFAULT, tie_decimals: int | None = None) -> pd.DataFrame:
    """Steps 2 and 3. med: tasks x settings, the per-task median regrets. One row per challenger."""
    med = tie_round(med, tie_decimals)
    if med.isna().any().any():
        raise ValueError("a per-task median regret is missing")
    base = med[default]
    rows = []
    for s in [c for c in med.columns if c != default]:
        d = tie_round(med[s] - base, tie_decimals).to_numpy()
        ranks = rankdata(np.abs(d))  # zero differences split: half of their ranks to each side
        zero = ranks[d == 0].sum() / 2
        m, m0 = float(med[s].median()), float(base.median())
        rows.append({"setting": s, "median_regret": m, "median_regret_S01": m0,
                     "direction": "lower" if m < m0 else "higher" if m > m0 else "equal",
                     "tasks_better": int((d < 0).sum()), "tasks_worse": int((d > 0).sum()),
                     "tasks_equal": int((d == 0).sum()),
                     "rank_sum_better": ranks[d < 0].sum() + zero, "rank_sum_worse": ranks[d > 0].sum() + zero,
                     "p_raw": float(wilcoxon(d, zero_method="zsplit").pvalue)})
    out = pd.DataFrame(rows).set_index("setting")
    out["p_holm"] = multipletests(out["p_raw"], alpha=ALPHA, method="holm")[1]
    out["passes"] = (out["direction"] == "lower") & (out["p_holm"] < ALPHA)
    return out


def mean_ranks(med: pd.DataFrame, tie_decimals: int | None = None) -> pd.Series:
    """On each task, rank the settings by their median regret (ties: average rank); mean over the tasks."""
    return tie_round(med, tie_decimals).rank(axis=1, method="average").mean(axis=0)


def choose(med: pd.DataFrame, settings: dict[str, dict], default: str = DEFAULT, tie_decimals: int | None = None):
    """(chosen setting, comparison table, mean ranks, passing challengers in the order of step 4)."""
    table, ranks = compare_with_default(med, default, tie_decimals), mean_ranks(med, tie_decimals)
    passing = sorted(table.index[table["passes"]], key=lambda s: (
        round(ranks[s], 9), active_components(settings[s]), *distance_to_default(settings[s]), s))
    return (passing[0] if passing else default), table, ranks, passing


# ---- the dev results ------------------------------------------------------------------------------

def _read_run(args: tuple[Path, dict]) -> tuple[dict, pd.DataFrame]:
    """One run: its incumbent at B, and its best and worst full-fidelity evaluation."""
    from experiments.runner import job_dir

    results_root, j = args
    d = job_dir(results_root, j)
    if not (d / "DONE").exists():
        raise RuntimeError(f"missing: {d}")
    meta = json.loads((d / "meta.json").read_text())
    if meta["job_id"] != j["job_id"] or meta["status"] not in ("ok", "exhausted"):
        raise RuntimeError(f"{d}: wrong job id, or status {meta['status']}")
    e = pd.DataFrame([json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()])
    e = e[["eval_index", "cum_cost", "value", "is_full_fidelity", "incumbent_value"]].assign(task_id=j["task_id"])
    full = e[e["is_full_fidelity"]].sort_values("value")
    row = {"task_id": j["task_id"], "method_id": j["method_id"], "seed": j["seed"], "status": meta["status"],
           "total_cost": meta["total_cost"],
           "incumbent_at_B": metrics.incumbent_on_grid(e, np.array([j["budget"]]))[0]}
    return row, full.iloc[[0, -1]]


def run_regrets(results_root: Path, jobs: list[dict], best_known: dict[str, float]) -> pd.DataFrame:
    """Normalized regret at B of every job, in job order. Raises if a job is missing or failed."""
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as pool:
        rows, extremes = zip(*pool.map(_read_run, [(results_root, j) for j in jobs], chunksize=100))
    b = metrics.task_bounds(pd.concat(extremes), best_known)
    r = pd.DataFrame(list(rows)).join(b, on="task_id")
    r["regret_at_B"] = (r["incumbent_at_B"] - r["best"]) / (r["worst"] - r["best"])
    if not r["regret_at_B"].between(0, 1).all():
        raise RuntimeError("a regret at B is missing or outside [0, 1]")
    return r


def heatmap_table(med: pd.DataFrame, ranks: pd.Series, settings: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for s in [DEFAULT] + [f"bses_S{i}" for i in range(10, 18)]:
        r = resolve(settings[s])
        rows.append({"setting": s, "b1_raise": r["b1_raise"], "h2_at": r["h2_at"],
                     "median_regret": float(med[s].median()), "mean_rank": float(ranks[s])})
    return pd.DataFrame(rows).sort_values(["b1_raise", "h2_at"]).reset_index(drop=True)


def plot_heatmap(h: pd.DataFrame, out: Path, n_tasks: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # one hue per panel, light = low (better); the dataviz skill's blue and an orange ramp
    ramps = {"median_regret": ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"],
             "mean_rank": ["#fde3d4", "#f9b08c", "#f47230", "#b34a14", "#7a2f0a"]}
    panels = [("median_regret", "Median normalized regret at B", 1e3, "{:.2f}", "median over tasks, ×10⁻³"),
              ("mean_rank", "Mean rank at B among the 17 settings", 1, "{:.2f}", "mean rank")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    for ax, (col, title, scale, fmt, unit) in zip(axes, panels):
        grid = h.pivot(index="b1_raise", columns="h2_at", values=col) * scale
        ids = h.pivot(index="b1_raise", columns="h2_at", values="setting")
        v = grid.to_numpy()
        im = ax.imshow(v, cmap=LinearSegmentedColormap.from_list(col, ramps[col]), origin="lower")
        lo, hi = v.min(), v.max()
        for i in range(v.shape[0]):
            for k in range(v.shape[1]):
                dark = hi > lo and (v[i, k] - lo) / (hi - lo) > 0.45
                name = ids.iloc[i, k].removeprefix("bses_")
                ax.text(k, i, fmt.format(v[i, k]) + f"\n{name}{' (default)' if name == 'S01' else ''}",
                        ha="center", va="center", fontsize=9, color="white" if dark else "#333333")
        ax.set_xticks(range(3), [f"{x:.2f}" for x in grid.columns])
        ax.set_yticks(range(3), [f"{x:.2f}" for x in grid.index])
        ax.set_xticks(np.arange(-0.5, 3), minor=True)
        ax.set_yticks(np.arange(-0.5, 3), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="both", length=0, colors="#333333", labelsize=9)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("h2_at (share of B when H2 starts)", color="#333333")
        ax.set_ylabel("b1_raise (B1 raise threshold)", color="#333333")
        ax.set_title(title, fontsize=10.5, loc="left", color="#333333")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(unit + " (lower is better)", fontsize=8, color="#333333")
        cb.ax.tick_params(labelsize=8, colors="#333333")
        cb.outline.set_visible(False)
    fig.text(0.01, 0.01, f"{n_tasks} development tasks, 10 seeds, B = 50. Each colour scale spans only the "
             "range of its own nine cells.", fontsize=7.5, color="#7a7a7a")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def report(chosen, table, ranks, passing, med, settings, labels) -> str:
    fmt_p = lambda p: f"{p:.3g}"  # noqa: E731
    med17 = med[list(settings)]
    L = ["# Selection of the default setting (rule D2-a, docs/protocols/development_phase.md)", "",
         f"**Chosen setting: {chosen.removeprefix('bses_')}**", "", "## Steps", "",
         f"1. Per-task median normalized regret at B over 10 seeds: {len(med)} tasks, {len(settings)} settings.",
         f"2. Two-sided paired Wilcoxon (zsplit) of each of {len(table)} challengers against S01 over the "
         f"{len(med)} medians, Holm over {len(table)} tests. Smallest raw p {fmt_p(table['p_raw'].min())} "
         f"({table['p_raw'].idxmin()}), smallest Holm p {fmt_p(table['p_holm'].min())}.",
         f"3. Challengers with a lower median regret than S01 ({med17[DEFAULT].median():.6g}): "
         f"{', '.join(table.index[table['direction'] == 'lower']) or 'none'}. With Holm p < {ALPHA}: "
         f"{', '.join(table.index[table['p_holm'] < ALPHA]) or 'none'}. Both: {', '.join(passing) or 'none'}."]
    if not passing:
        L.append("4. Not needed: no challenger passes step 3, so S01 stays.")
    else:
        L.append("4. Among the passing challengers, best mean rank, then fewer active components, then closest "
                 "to S01: " + "; ".join(f"{s} (mean rank {ranks[s]:.3f}, {active_components(settings[s])} "
                                        "components)" for s in passing) + ".")
    L += ["5. All 17 settings below; heatmap in heatmap.png and heatmap.csv.", "", "## S02-S17 against S01", "",
          "| setting | median regret | direction vs S01 | tasks better/worse/equal | rank sum better/worse | raw p | Holm p | passes |",
          "|---|---|---|---|---|---|---|---|",
          f"| S01 (default) | {med17[DEFAULT].median():.6f} | - | - | - | - | - | - |"]
    for s, r in table.iterrows():
        L.append(f"| {labels[s]} | {r.median_regret:.6f} | {r.direction} | {r.tasks_better}/{r.tasks_worse}/"
                 f"{r.tasks_equal} | {r.rank_sum_better:g}/{r.rank_sum_worse:g} | {fmt_p(r.p_raw)} | {fmt_p(r.p_holm)} | "
                 f"{'yes' if r.passes else 'no'} |")
    L += ["", "## Mean rank at B among the 17 settings (lower is better)", "", "| setting | mean rank | active components |",
          "|---|---|---|"]
    L += [f"| {labels[s]} | {v:.3f} | {active_components(settings[s])} |" for s, v in ranks.sort_values().items()]
    L += ["", "Bounds of the normalized regret: best and worst full-fidelity value seen in all 7,750 dev runs (any "
          "evaluation, also the one that crosses B); on the 3 HPO-RL-Bench tasks best = the grid optimum. The "
          "incumbent at B leaves out the evaluation that crosses B. Test tasks and test metrics were not read.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    from experiments import manifest
    from experiments.runner import load_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    root = ap.parse_args(argv).results_root
    out = root / "dev" / "selection"
    out.mkdir(parents=True, exist_ok=True)
    entries = load_settings()
    settings = {s: e["settings"] for s, e in entries.items()}
    jobs = manifest.build("dev")
    best_known = json.loads((ROOT / "results" / "setup_data" / "rl_grid_optima.json").read_text())

    runs = run_regrets(root, jobs, best_known)
    runs.to_csv(out / "run_regret_at_B.csv", index=False)
    med_all = runs.pivot_table(index="task_id", columns="method_id", values="regret_at_B", aggfunc="median")
    med_all = med_all[list(dict.fromkeys(j["method_id"] for j in jobs))]
    n = runs.groupby(["task_id", "method_id"]).size()
    if med_all.shape != (31, 25) or not (n == 10).all():
        raise SystemExit(f"expected 31 x 25 medians over 10 seeds, got {med_all.shape}")
    med_all.to_csv(out / "median_regret_at_B.csv")

    med = med_all[list(settings)]
    chosen, table, ranks, passing = choose(med, settings)
    table.to_csv(out / "wilcoxon_vs_S01.csv")
    ranks.sort_values().rename("mean_rank").rename_axis("setting").to_csv(out / "mean_ranks.csv")
    h = heatmap_table(med, ranks, settings)
    h.to_csv(out / "heatmap.csv", index=False)
    plot_heatmap(h, out / "heatmap.png", len(med))

    labels = {s: e["label"].removeprefix("BSES ") for s, e in entries.items()}
    text = report(chosen, table, ranks, passing, med, settings, labels)
    (out / "report.md").write_text(text)
    (out / "selection.json").write_text(json.dumps({
        "rule": "D2-a, docs/protocols/development_phase.md", "chosen": chosen, "chosen_overrides": settings[chosen],
        "chosen_settings": resolve(settings[chosen]), "alpha": ALPHA,
        "step3_lower_median": list(table.index[table["direction"] == "lower"]),
        "step3_holm_below_alpha": list(table.index[table["p_holm"] < ALPHA]),
        "step3_passing": passing, "step4_needed": len(passing) > 1,
        "dev_code_commit": manifest.protocol_commit(manifest.PROTOCOL_DEVELOPMENT.read_text())}, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
