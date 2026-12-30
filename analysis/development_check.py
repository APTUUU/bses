"""Does the analysis pipeline give the numbers of the selection of the development phase (docs/protocols/development_phase.md)?

The per-task medians are computed again by the analysis code, with the rules of the development phase: search values, all 25 dev methods in the bounds, the
grid optimum as the best value on HPO-RL-Bench, and no tie tolerance. They and everything the selection rule derives from
them are compared with the files that the development phase wrote to results/dev/selection/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import metrics, selection


def compare(runs: pd.DataFrame, scores, budget: float, saved: Path) -> tuple[dict, pd.DataFrame]:
    """(what was compared and the largest difference, the recomputed medians). runs: every dev run, own method ids."""
    from experiments.runner import load_settings

    bounds = metrics.bounds_table(runs, scores, "development")
    reg = metrics.Regrets(runs, bounds, scores, "development", budget)
    if reg.without_value(budget).any():
        raise metrics.MetricError("a dev run has no full-fidelity value at B")
    med = reg.medians(budget)
    settings = {s: e["settings"] for s, e in load_settings().items()}
    chosen, table, ranks, passing = selection.choose(med[list(settings)], settings, tie_decimals=None)
    old_med = pd.read_csv(saved / "median_regret_at_B.csv", index_col=0, float_precision="round_trip")
    old_table = pd.read_csv(saved / "wilcoxon_vs_S01.csv", index_col=0, float_precision="round_trip")
    old_ranks = pd.read_csv(saved / "mean_ranks.csv", index_col=0, float_precision="round_trip")["mean_rank"]
    old_runs = pd.read_csv(saved / "run_regret_at_B.csv", float_precision="round_trip").set_index(["task_id", "method_id", "seed"])["regret_at_B"]
    own_runs = pd.Series({(t, m, s): v for (t, m), c in reg.curves.items() for s, v in enumerate(c[:, -1])})
    numeric = old_table.select_dtypes("number").columns
    out = {
        "medians compared": int(old_med.size),
        "largest difference, regret of a run": float((own_runs.reindex(old_runs.index) - old_runs).abs().max()),
        "largest difference, per-task median": float((med.loc[old_med.index, old_med.columns] - old_med).abs().max().max()),
        "largest difference, any number of the Wilcoxon table": float(
            (table.loc[old_table.index, numeric].astype(float) - old_table[numeric]).abs().max().max()),
        "largest difference, mean rank": float((ranks.loc[old_ranks.index] - old_ranks).abs().max()),
        "directions and passes equal": bool((table["direction"] == old_table["direction"]).all()
                                            and (table["passes"] == old_table["passes"]).all()),
        "chosen": chosen, "chosen in the development phase": json.loads((saved / "selection.json").read_text())["chosen"]}
    same = med.shape == old_med.shape and len(own_runs) == len(old_runs) and passing == []
    out["identical"] = bool(same and out["directions and passes equal"] and out["chosen"] == out["chosen in the development phase"]
                            and all(v == 0 for k, v in out.items() if k.startswith("largest") and np.isfinite(v)))
    return out, med
