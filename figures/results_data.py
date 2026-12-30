"""The test results of Chapter 5, computed from the raw result files of the test phase.

Used by fig_results.py, fig_discussion.py, make_appendix.py and results/rebuild_tables.py. It does not use the analysis code of the study, so it is
a second implementation of the rules in Sections 4.6 to 4.8:

- The best configuration at cost c is the one with the lowest search loss among the full trainings with a total cost of at
  most c (Equation 4.2). The training that exceeds the budget does not count.
- The regret is (value - best) / (worst - best), and 1 before the first full training (Equation 4.3). On 39 tasks the value
  is the search loss, and best and worst are the extremes of all full trainings of all runs. On the 8 noisy tasks the value
  is the scoring value of the best configuration, with the extremes of the whole grid (HPO-RL-Bench) or of all configurations
  that any run trained in full (BoLT). The rule "search" uses the search loss on all 47 tasks.
- One value per task and method: the median over the 20 runs, rounded to 12 decimals.

Input
-----
runs    a folder with one archive per method (test__<method>.tar.gz) or with the unpacked files
        (<method>/<task>/seed<s>/evals.jsonl, meta.json and, for BSES, bses_logs.json)
scores  the folder with the scoring values and test metrics (<task>.json for HPO-RL-Bench, BoLT, LCBench and JAHS-Bench-201)
"""
from __future__ import annotations

import json
import os
import pickle
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

B, SMALL_BUDGET, SEEDS = 50.0, 10.0, 20
GRID = np.linspace(0.0, B, 501)                                   # 0, 0.1, ..., 50 FFE

BASELINES = ["random_search", "hyperband", "dehb", "smac_mf", "tpe", "cmaes", "pso", "de"]
MAIN = ["bses", *BASELINES]                                       # the nine methods
PARTS = ["bses_A1", "bses_A2", "bses_A3", "bses_A4", "bses_A5"]   # BSES without one part
METHODS = MAIN + PARTS
NAMES = {"bses": "BSES", "random_search": "Random search", "hyperband": "Hyperband", "dehb": "DEHB",
         "smac_mf": "SMAC with Hyperband", "tpe": "TPE", "cmaes": "CMA-ES", "pso": "PSO", "de": "DE",
         "bses_A1": "Without the swarm", "bses_A2": "Without the evolution strategy",
         "bses_A3": "Without fidelity control", "bses_A4": "Without gated shape learning",
         "bses_A5": "Without the finisher"}
DOMAINS = ["Classical learners", "Tabular deep learning", "Vision", "Language", "Reinforcement learning"]


def domain(task: str) -> str:
    bench, rest = task.split("/", 1)
    if bench == "yahpo":
        return "Tabular deep learning" if rest.startswith("lcbench") else "Classical learners"
    if bench == "hpo_rl_bench":
        return "Reinforcement learning"
    if bench == "jahs_bench_201" or rest.startswith(("cifar100", "imagenet")):
        return "Vision"
    return "Language"                                             # BoLT and the two language tasks of PD1


def noisy(task: str) -> bool:
    return task.startswith(("hpo_rl_bench/", "bolt/"))


def test_only(task: str) -> bool:
    """The 11 tasks with a test metric that is not used in the regret."""
    return task.startswith(("yahpo/lcbench/", "jahs_bench_201/"))


# ------------------------------------------------------------------------------------------------ reading the runs
def _reduce(files: dict[str, bytes], with_config: bool) -> dict:
    """One run: every change of its best configuration, the extremes of its full trainings, its counts and times."""
    changes, low, high, best, n, full = [], np.inf, -np.inf, np.inf, 0, 0
    for line in files["evals.jsonl"].splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        n += 1
        if e["is_full_fidelity"]:
            v = float(e["value"])
            full += 1
            low, high = min(low, v), max(high, v)
            if v < best:
                best = v
                changes.append((float(e["cum_cost"]), v, json.dumps(e["config"], sort_keys=True) if with_config else None))
    meta = json.loads(files["meta.json"])
    out = {"changes": changes, "low": low, "high": high, "trainings": n, "full": full, "status": meta["status"],
           "optimizer_s": float(meta["optimizer_time_s"]), "total_cost": float(meta["total_cost"])}
    if "bses_logs.json" in files:
        log = json.loads(files["bses_logs.json"])
        out["logs"] = {k: log[k] for k in ("level_fidelity", "start_log", "gen_log", "h2_log")}
    return out


WANTED = ("evals.jsonl", "meta.json", "bses_logs.json")


def _read_method(job) -> dict:
    folder, method = job
    archive = Path(folder) / f"test__{method}.tar.gz"
    raw: dict = {}
    if archive.exists():
        with tarfile.open(archive, "r:gz") as t:
            for m in t:
                p = m.name.split("/")
                if m.isfile() and p[-1] in WANTED:
                    raw.setdefault((p[-3], int(p[-2][4:])), {})[p[-1]] = t.extractfile(m).read()
    else:
        for d in sorted((Path(folder) / method).glob("*/seed*")):
            raw[(d.parent.name, int(d.name[4:]))] = {f: (d / f).read_bytes() for f in WANTED if (d / f).exists()}
    out = {}
    for (name, s), files in raw.items():
        task = original_name(name)
        out[method, task, s] = _reduce(files, noisy(task) or test_only(task))
    return out


def original_name(folder_name: str) -> str:
    """The folder of a task replaces every slash of its name by two underscores."""
    return folder_name.replace("__", "/")


def load_runs(folder, cache=None) -> dict:
    """(method, task, seed) -> reduced run, for all 13,160 runs. `cache` is a file that keeps the reduced runs."""
    if cache and Path(cache).exists():
        return pickle.loads(Path(cache).read_bytes())
    runs: dict = {}
    with ProcessPoolExecutor(min(len(METHODS), os.cpu_count() or 1)) as pool:
        for part in pool.map(_read_method, [(str(folder), m) for m in METHODS]):
            runs.update(part)
    if len(runs) != len(METHODS) * 47 * SEEDS:
        raise ValueError(f"{len(runs)} runs instead of {len(METHODS) * 47 * SEEDS}")
    if cache:
        Path(cache).write_bytes(pickle.dumps(runs))
    return runs


# ------------------------------------------------------------------------------------------------ regret
class Results:
    """Normalized regret of every run on the cost grid. rule: "main" or "search" (the search loss on all tasks)."""

    def __init__(self, runs: dict, scores_folder, tasks: list[str]):
        self.runs, self.tasks, self.scores_folder = runs, tasks, Path(scores_folder)
        self.domains = pd.Series({t: domain(t) for t in tasks})
        self.bounds = {"main": {}, "search": {}}
        self._score: dict[str, dict[str, float]] = {}
        for t in tasks:
            seen = (min(runs[m, t, s]["low"] for m in METHODS for s in range(SEEDS)),
                    max(runs[m, t, s]["high"] for m in METHODS for s in range(SEEDS)))
            self.bounds["main"][t] = self.bounds["search"][t] = seen
            if noisy(t):
                d = json.loads((Path(scores_folder) / f"{t.replace('/', '__')}.json").read_text())
                if t.startswith("hpo_rl"):
                    self._score[t] = {json.dumps(r["config"], sort_keys=True): float(r["score"]) for r in d["rows"]}
                    search = [float(r["search"]) for r in d["rows"]]
                    self.bounds["search"][t] = (min(search), max(search))
                else:
                    self._score[t] = {json.dumps(c, sort_keys=True): float(v) for c, v in zip(d["configs"], d["values"])}
                self.bounds["main"][t] = (min(self._score[t].values()), max(self._score[t].values()))
        self.curves = {rule: {(m, t): np.vstack([self._curve(m, t, s, rule) for s in range(SEEDS)])
                              for m in METHODS for t in tasks} for rule in ("main", "search")}
        self.median_curves = {rule: {k: np.median(v, axis=0) for k, v in c.items()} for rule, c in self.curves.items()}

    def _curve(self, m, t, s, rule) -> np.ndarray:
        ch = self.runs[m, t, s]["changes"]
        best, worst = self.bounds[rule][t]
        values = [self._score[t][c] if rule == "main" and noisy(t) else v for _, v, c in ch]
        i = np.searchsorted(np.array([c for c, _, _ in ch]), GRID, side="right") - 1
        r = (np.array(values)[np.maximum(i, 0)] - best) / (worst - best)
        return np.where(i >= 0, r, 1.0)

    def medians(self, budget: float, rule: str = "main") -> pd.DataFrame:
        """Tasks x methods: median regret over the 20 runs, rounded to 12 decimals."""
        i = int(np.argmin(np.abs(GRID - budget)))
        return pd.DataFrame({m: [self.median_curves[rule][m, t][i] for t in self.tasks] for m in METHODS},
                            index=self.tasks).round(12)

    def rank_curve(self) -> pd.DataFrame:
        """Mean rank of the nine methods over the 47 tasks at every cost of the grid."""
        cube = np.stack([[self.median_curves["main"][m, t] for m in MAIN] for t in self.tasks]).round(12)
        return pd.DataFrame(stats.rankdata(cube, axis=1).mean(axis=0).T, columns=MAIN, index=GRID)

    def test_metrics(self) -> pd.DataFrame:
        """Tasks x methods: median test metric of the best configuration at 50 FFE, for the 11 tasks of test_only. Higher is
        better: balanced accuracy on the test data for LCBench, test accuracy in percent for JAHS-Bench-201."""
        rows = {}
        for t in filter(test_only, self.tasks):
            d = json.loads((self.scores_folder / f"{t.replace('/', '__')}.json").read_text())
            sign = -1.0 if t.startswith("jahs") else 1.0          # that server returns the negative accuracy
            value = {json.dumps(c, sort_keys=True): sign * float(v) for c, v in zip(d["configs"], d["values"])}
            rows[t] = {m: np.median([value[[c for cost, _, c in self.runs[m, t, s]["changes"] if cost <= B][-1]]
                                     for s in range(SEEDS)]) for m in METHODS}
        return pd.DataFrame(rows).T

    def run_values(self, m: str, tasks: list[str], budget: float, rule: str) -> np.ndarray:
        i = int(np.argmin(np.abs(GRID - budget)))
        return np.concatenate([self.curves[rule][m, t][:, i] for t in tasks])


# ------------------------------------------------------------------------------------------------ statistics (Section 4.8)
def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    out, run = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def paired_family(med: pd.DataFrame, others: list[str]) -> pd.DataFrame:
    """BSES against each other method: two-sided Wilcoxon signed-rank test, zero differences split, Holm over the family."""
    rows = {}
    for m in others:
        d = (med[m] - med["bses"]).round(12).to_numpy()
        ranks = stats.rankdata(np.abs(d))
        zero = ranks[d == 0].sum() / 2
        plus, minus = ranks[d > 0].sum() + zero, ranks[d < 0].sum() + zero
        rows[m] = dict(better=int((d > 0).sum()), worse=int((d < 0).sum()), equal=int((d == 0).sum()),
                       effect=(plus - minus) / (plus + minus), p=stats.wilcoxon(d, zero_method="zsplit").pvalue,
                       median_other=med[m].median(), median_bses=med["bses"].median(), median_difference=np.median(d))
    t = pd.DataFrame(rows).T
    t["p_holm"] = holm(t["p"])
    return t


def rank_test(med: pd.DataFrame) -> tuple[pd.Series, float, float]:
    """(mean ranks of the nine methods, critical difference of the Nemenyi test, p-value of the Friedman test)."""
    x = med[MAIN]
    m, n = len(MAIN), len(x)
    q = stats.studentized_range.ppf(0.95, m, np.inf) / np.sqrt(2)
    return (x.rank(axis=1).mean(), q * np.sqrt(m * (m + 1) / (6 * n)),
            stats.friedmanchisquare(*[x[c] for c in MAIN]).pvalue)


def leading_group(ranks: pd.Series, cd: float) -> list[str]:
    """All methods that do not differ significantly from the method with the best mean rank."""
    return [m for m in ranks.sort_values().index if ranks[m] - ranks.min() <= cd]


def bayes_signed_rank(d, widths, samples: int = 50_000, seed: int = 1) -> np.ndarray:
    """Bayesian signed-rank test (Benavoli et al., 2017) for the differences d = other minus BSES over the tasks.

    Per width: the probabilities that BSES is better, that the two are practically equivalent, and that the other method is
    better. Prior: one pseudo-observation of strength 0.5 at the difference 0."""
    z = np.concatenate([[0.0], np.asarray(d, float)])
    w = np.random.default_rng(seed).dirichlet(np.r_[0.5, np.ones(len(z) - 1)], samples)
    pairs = z[:, None] + z[None, :]
    out = []
    for r in widths:
        def mass(x):
            return ((w @ ((x > 2 * r) + 0.5 * (x == 2 * r))) * w).sum(axis=1)
        plus = mass(pairs)
        minus = mass(-pairs) if r > 0 else 1 - plus
        middle = 1 - plus - minus if r > 0 else np.zeros(samples)
        out.append(np.bincount(np.argmax(np.column_stack([plus, middle, minus]), axis=1), minlength=3) / samples)
    return np.array(out)


def iqm(values) -> float:
    """Interquartile mean: the mean of the middle half of the values."""
    return float(stats.trim_mean(np.asarray(values).ravel(), 0.25))


# ------------------------------------------------------------------------------------------------ post hoc analyses
def cost_to_reach(res: Results, method: str, target_of: str) -> pd.Series:
    """Per task: the first cost at which the median regret of `method` is at most the median regret of `target_of` at 50 FFE.
    Infinite if this does not happen up to 50 FFE."""
    out = {}
    for t in res.tasks:
        goal = res.median_curves["main"][target_of, t][-1].round(12)
        hit = np.flatnonzero(res.median_curves["main"][method, t].round(12) <= goal)
        out[t] = GRID[hit[0]] if len(hit) else np.inf
    return pd.Series(out)


def part_counts(run: dict) -> dict:
    """How often the parts of BSES acted in one run, from its logs. A generation is counted if it finished within the budget.

    A row of gen_log is written at the end of a generation. Its start level and its gate are the ones after the update, so
    they hold for the next generation; its candidate counts are the ones of the generation itself."""
    log = run["logs"]
    lowest = min(int(k) for k in log["level_fidelity"])
    gens = [g for g in log["gen_log"] if g[0] <= B]
    start = [lowest] + [g[1] for g in gens[:-1]]
    gate = [False] + [bool(g[6]) for g in gens[:-1]]
    begin = [0.0] + [g[0] for g in gens[:-1]]
    h2 = log["h2_log"][0] if log["h2_log"] else np.inf
    before = [b < h2 for b in begin]
    return dict(generations=len(gens), moved=len(log["start_log"]) > 0, above=sum(s > lowest for s in start),
                learned=sum(gate), swarm=sum(g[2] for g, f in zip(gens, before) if f),
                es=sum(g[3] for g, f in zip(gens, before) if f), random=sum(g[4] for g, f in zip(gens, before) if f),
                finisher=np.isfinite(h2), finisher_cost=h2, finisher_generations=sum(not f for f in before))


def part_table(res: Results) -> pd.DataFrame:
    """The counts of part_counts for all tasks and per domain."""
    rows = pd.DataFrame([{**part_counts(res.runs["bses", t, s]), "task": t, "domain": res.domains[t]}
                         for t in res.tasks for s in range(SEEDS)])
    out = {}
    for name in ["All tasks", *DOMAINS]:
        r = rows if name == "All tasks" else rows[rows.domain == name]
        g, c = r.generations.sum(), r.swarm.sum() + r.es.sum() + r.random.sum()
        out[name] = dict(runs=len(r), generations=g, runs_moved=r.moved.mean(), generations_above=r.above.sum() / g,
                         runs_learned=(r.learned > 0).mean(), generations_learned=r.learned.sum() / g,
                         swarm=r.swarm.sum() / c, es=r.es.sum() / c, random=r.random.sum() / c,
                         finisher=r.finisher.mean(), finisher_cost=r.finisher_cost[r.finisher].median(),
                         finisher_generations=r.finisher_generations.median())
    return pd.DataFrame(out)
