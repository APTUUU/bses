"""Writes the four population_10_*.csv files of the result tables, the numbers behind Table C.6.

PSO and DE ran again on the 47 test tasks with a population of 10 (post hoc check, Sections 4.5 and 5.6).

Usage: python population_tables.py CHECK_FOLDER TASKS_CSV OUTPUT_FOLDER
  CHECK_FOLDER   the output of the check: regret_per_run.csv, task_medians.csv, and mean_ranks.csv
  TASKS_CSV      the list of the 47 test tasks (tasks.csv of the result tables)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

check, tasks_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
NAMES = {"pso_pop10": "PSO, population 10", "de_pop10": "DE, population 10"}
number = pd.read_csv(tasks_csv).set_index("task")["number"]


def save(table, name):
    table.to_csv(out / name, index=False, float_format="%.10g")


# regret of every run
runs = pd.read_csv(check / "regret_per_run.csv")
runs = runs[runs.method.isin(NAMES)].assign(number=lambda r: r.task_id.map(number), method=lambda r: r.method.map(NAMES))
assert len(runs) == 1880 and runs.number.notna().all() and (runs.status == "ok").all()
runs = runs.rename(columns={"task_id": "task", "regret_budget_10": "regret at 10 FFE", "regret_budget_50": "regret at 50 FFE"})
runs = runs.sort_values(["number", "method", "seed"], ascending=[True, False, True])
save(runs[["number", "task", "method", "seed", "regret at 10 FFE", "regret at 50 FFE"]], "population_10_regret_of_every_run.csv")

# median of the 20 runs on every task, rounded to 12 decimals as in the main analysis
median = {b: runs.groupby(["number", "method"])[f"regret at {b} FFE"].median().round(12).unstack() for b in (10, 50)}
table = pd.DataFrame({"number": median[50].index, "task": [number.index[number == n][0] for n in median[50].index]})
for b in (10, 50):
    for name in NAMES.values():
        table[f"{name}, {b} FFE"] = median[b][name].values
save(table, "population_10_medians.csv")

# the two tests of Table C.6: Wilcoxon signed-rank test, zero differences split, Holm correction over the two tests
bses = pd.read_csv(check / "task_medians.csv").query("budget == 50")
bses = bses.assign(number=bses.task_id.map(number)).set_index("number").sort_index()["bses"].round(12)
rows = []
for name in NAMES.values():
    other = median[50][name]
    d = other - bses
    rank, zero = d.abs().rank(), d == 0
    better, worse = (rank[side].sum() + rank[zero].sum() / 2 for side in (d > 0, d < 0))
    rows.append([name, int((d > 0).sum()), int((d < 0).sum()), int(zero.sum()), (better - worse) / (better + worse),
                 wilcoxon(other, bses, zero_method="zsplit").pvalue, other.median(), bses.median(), d.median()])
tests = pd.DataFrame(rows, columns=["BSES against", "tasks with lower regret of BSES", "tasks with higher regret of BSES", "tasks with the same regret",
                                    "effect size", "raw p", "median_other", "median_bses", "median_difference"])
p = tests["raw p"].to_numpy()
order = np.argsort(p)
holm = np.empty(2)
holm[order[0]] = min(1, 2 * p[order[0]])
holm[order[1]] = max(holm[order[0]], p[order[1]])
save(tests.assign(**{"corrected p": holm}), "population_10_tests.csv")

# mean ranks of the nine methods
DISPLAY = {"bses": "BSES", "random_search": "Random search", "hyperband": "Hyperband", "dehb": "DEHB", "smac_mf": "SMAC with Hyperband", "tpe": "TPE",
           "cmaes": "CMA-ES", "pso": "PSO", "de": "DE", "pso_pop10": "PSO", "de_pop10": "DE"}
ORDER = ["BSES", "Random search", "Hyperband", "DEHB", "SMAC with Hyperband", "TPE", "CMA-ES", "PSO", "DE"]
ranks = pd.read_csv(check / "mean_ranks.csv")
ranks["method"] = ranks.method.map(DISPLAY)
ranks["populations of PSO and DE"] = ranks.versions.map({"new": "10 and 10", "default": "40 and 30"})
ranks["tasks"] = ranks.tasks.map(lambda t: "all 47 tasks" if t == "all" else "23 deep learning tasks")
wide = ranks.pivot_table(index=["tasks", "budget", "populations of PSO and DE"], columns="method", values="mean_rank")[ORDER].reset_index()
save(wide.rename(columns={"budget": "FFE"}).sort_values(["tasks", "FFE"], ascending=[False, True], kind="stable"), "population_10_mean_ranks.csv")
print(tests.round(4).to_string(index=False))
