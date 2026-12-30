"""Data of Sections 5.9 and 5.10: short trainings and rejected candidates (post hoc measurement).

Used by fig_discussion.py and make_appendix.py. The measurement is the folder post_hoc/short_trainings/out with
  candidates.csv.gz     every candidate of BSES, Hyperband, DEHB and SMAC with Hyperband on the 47 test tasks, with its value
                        after a full training
  random_values.csv.gz  random configurations of every task, trained at every fidelity level of BSES
The rules are in the docstrings below. They were written down before any value was computed.
"""
from __future__ import annotations

import json
import tarfile
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import results_data as rd

SHORT = ["bses", "hyperband", "dehb", "smac_mf"]                   # the four methods with short trainings
TINY = 0.001                                                      # losses below this size get no reason


def parts_per_run(folder, res: rd.Results) -> pd.DataFrame:
    """Per run: search part = regret of its best candidate; selection part = final regret at 50 FFE minus the search part."""
    c = pd.read_csv(Path(folder) / "candidates.csv.gz", float_precision="round_trip")
    low = c.task_id.map({t: res.bounds["main"][t][0] for t in res.tasks})
    high = c.task_id.map({t: res.bounds["main"][t][1] for t in res.tasks})
    c["regret"] = (c.main_value_full - low) / (high - low)
    key = ["method_id", "task_id", "seed"]
    g = c.groupby(key, sort=False)
    out = pd.DataFrame({"search": g.regret.min(), "candidates": g.size(), "full": g.full_in_run.sum()})
    best = c[c.regret == c.set_index(key).index.map(out.search)]
    out["highest"] = best.groupby(key).highest_fidelity.max()
    out["final"] = [res.curves["main"][m, t][s, -1] for m, t, s in out.index]
    out["selection"] = out.final - out.search
    return out


def parts_per_task(runs: pd.DataFrame, value: str) -> pd.DataFrame:
    """Tasks x methods: the median over the 20 runs."""
    return runs[value].groupby(["task_id", "method_id"], sort=False).median().unstack()[SHORT]


def search_part_same_number(folder, res: rd.Results, other: str) -> pd.DataFrame:
    """Median search parts of BSES and `other` if both methods of a pair of runs (same task, same seed) may only use their first n
    candidates, where n is the smaller number of candidates of the two runs. Added after the main numbers were known."""
    c = pd.read_csv(Path(folder) / "candidates.csv.gz", float_precision="round_trip")
    c = c[c.method_id.isin(["bses", other])].sort_values(["method_id", "task_id", "seed", "first_cost"], kind="stable")
    key = ["method_id", "task_id", "seed"]
    c["k"] = c.groupby(key).cumcount()
    n = c.groupby(key).size().unstack(0).min(axis=1)
    c = c[c.k.to_numpy() < pd.MultiIndex.from_frame(c[["task_id", "seed"]]).map(n.to_dict()).to_numpy()]
    low = c.task_id.map({t: res.bounds["main"][t][0] for t in res.tasks})
    high = c.task_id.map({t: res.bounds["main"][t][1] for t in res.tasks})
    c["regret"] = (c.main_value_full - low) / (high - low)
    return c.groupby(key).regret.min().groupby(["task_id", "method_id"]).median().unstack().loc[res.tasks, ["bses", other]]


def own_signal(runs_folder, tasks: list[str]) -> pd.DataFrame:
    """The rank agreement that BSES measured itself at its lowest level: per task the number of checks, the median of tau, and the
    share of checks below the limit of fidelity control (tau + SE < 0.3)."""
    want = {t.replace("/", "__"): t for t in tasks}
    rows = {t: [] for t in tasks}
    with tarfile.open(Path(runs_folder) / "test__bses.tar.gz") as f:
        for m in f:
            q = m.name.split("/")
            if q[-1] == "bses_logs.json" and q[-3] in want:
                rows[want[q[-3]]] += json.loads(f.extractfile(m).read())["tau_log"]
    out = {}
    for t, r in rows.items():
        x = pd.DataFrame(r, columns=["cost", "level", "tau", "se"])
        x = x[x.level == x.level.min()]
        out[t] = dict(checks=len(x), tau=x.tau.median(), below=float((x.tau + x.se < 0.3).mean()))
    return pd.DataFrame(out).T


def ranking_quality(folder, tasks: list[str]) -> pd.DataFrame:
    """Per task, for the random configurations: Kendall's tau-b between the lowest level of BSES and the full training, and the
    share of the best 5% after a full training that is among the best third at the lowest level (passed). Also tau between the
    lowest and the next level, and the same share if the race started one level higher (passed_second)."""
    v = pd.read_csv(Path(folder) / "random_values.csv.gz", float_precision="round_trip")
    rows = {}
    for t, g in v.groupby("task_id", sort=False):
        s = g.pivot(index="config_id", columns="fidelity", values="search_loss")
        full = g[g.fidelity == g.fidelity.max()].set_index("config_id").main_value.reindex(s.index).to_numpy()
        cheap, n = s.iloc[:, 0].to_numpy(), len(s)
        good = full <= np.sort(full)[ceil(0.05 * n) - 1]
        kept = cheap <= np.sort(cheap)[n // 3 - 1]
        above = s.iloc[:, 1].to_numpy() if s.shape[1] > 2 else full
        second = s.iloc[:, 1].to_numpy() if s.shape[1] > 2 else np.full(n, np.nan)
        rows[t] = dict(n=n, levels=s.shape[1], tau=stats.kendalltau(cheap, full, variant="b").statistic,
                       tau_next=stats.kendalltau(cheap, above, variant="b").statistic,
                       good=int(good.sum()), passed=float(kept[good].mean()),
                       passed_second=float((second <= np.sort(second)[n // 3 - 1])[good].mean()) if s.shape[1] > 2 else np.nan)
    return pd.DataFrame(rows).T.loc[tasks]


def lost_tasks(med: pd.DataFrame) -> list[str]:
    """The tasks on which BSES has a higher median regret than random search, largest loss first."""
    d = med.bses - med.random_search
    return list(d[d > 0].sort_values(ascending=False).index)
