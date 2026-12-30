"""The analysis of the population check (POST HOC).

Usage (from the repository root, `.venv-main/bin/python -m post_hoc.population_check.analyse ...`):
    --rehearsal   before the launch: the stored runs of pso and de stand in for the new versions; must give the stored results of PSO and DE
    --run         the analysis: checks 1 to 4, the two main tests, the descriptive tables; writes out/

Regret, medians, tie rule and tests are those of docs/protocols/test_phase.md, sections 2 and 4, with the functions of analysis/ unchanged. One thing
differs: a regret below 0 or above 1 (a new run found a value outside the stored bounds) is kept and counted; analysis/metrics.py::Regrets would stop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import collect, guard, metrics, stats
from analysis.phases import BSES, MAIN
from analysis.scores import Scores
from post_hoc.population_check import versions
from post_hoc.population_check.versions import PHASE

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS, TABLES = ROOT / "results", ROOT / "paper_assets" / "test" / "tables"
SCORES_NEW = RESULTS / "population_check_scores"  # BoLT's noiseless values of the new incumbents
BUDGETS = (10, 50)
DEEP_LEARNING = {"lcbench": 8, "pd1": 4, "jahs_bench_201": 3, "bolt": 2, "hpo_rl_bench": 6}
MAX_BOLT_DIFFERENCE = 1e-6  # in regret; above it the work stops
NEW = versions.defaults(PHASE)  # new version -> default method
LABELS = {"bses": "BSES", "random_search": "Random search", "hyperband": "Hyperband", "dehb": "DEHB", "smac_mf": "SMAC with Hyperband", "tpe": "TPE",
          "cmaes": "CMA-ES", "pso": "PSO", "de": "DE", **{m: s["label"] for m, s in versions.own_methods().items()}}


# ---- reading ---------------------------------------------------------------------------------------------------------------

def test_entries() -> dict[str, dict]:
    from experiments.runner import load_tasks

    return {t: e for t, (lst, e) in load_tasks().items() if lst == "test"}


test_entries.__test__ = False  # not a pytest function


def family(entry: dict) -> str:
    return "lcbench" if entry.get("scenario") == "lcbench" else entry["benchmark"]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", index_col="task_id", float_precision="round_trip")


def stored_medians(budget: int) -> pd.DataFrame:
    return table(f"regret_medians_budget_{budget}").rename(columns={LABELS[m]: m for m in MAIN})[list(MAIN)]


def load_runs(phase: str, methods: dict[str, str], jobs: list[dict], entries: dict) -> pd.DataFrame:
    """analysis.collect.load_runs for some methods. methods: id in the files -> id in this analysis."""
    guard.check("test")  # test tasks: the same condition as for the main analysis
    runs = collect.load_runs(RESULTS, phase, [j for j in jobs if j["method_id"] in methods], entries)
    return runs.assign(method_id=runs["method_id"].map(methods))


def stored_scores(entries: dict) -> Scores:
    """The scoring values of the main analysis (results/test/scores/) for the 8 scored tasks."""
    tables, search = {}, {}
    for t, e in entries.items():
        if e["benchmark"] not in ("hpo_rl_bench", "bolt"):
            continue
        a = json.loads((RESULTS / "test" / "scores" / f"{t.replace('/', '__')}.json").read_text())
        if e["benchmark"] == "hpo_rl_bench":
            tables[t] = {collect.config_key(r["config"]): r["score"] for r in a["rows"]}
            search[t] = {collect.config_key(r["config"]): r["search"] for r in a["rows"]}
        else:
            tables[t] = {collect.config_key(c): v for c, v in zip(a["configs"], a["values"])}
    return Scores(tables, search)


def ask_bolt(todo: dict[str, tuple[str, list[dict]]]) -> dict[str, dict]:
    """One container per task, the function of the main analysis."""
    from analysis import modal_scores as ms

    with ms.app.run():
        calls = {t: ms.bolt_noiseless.spawn(variant, configs) for t, (variant, configs) in todo.items()}
        return {t: c.get() for t, c in calls.items()}


def add_bolt_scores(scores: Scores, runs: pd.DataFrame, entries: dict, bounds: pd.DataFrame, ask=ask_bolt) -> dict:
    """The noiseless value of every new incumbent that has no stored one. Up to 200 stored configurations per task are asked for again in the same
    container. A stored value is never replaced. Returns the largest differences."""
    todo, again, report = {}, {}, {}
    for t, e in entries.items():
        if e["benchmark"] != "bolt":
            continue
        have = scores.tables[t]
        need = {collect.config_key(c): c for ch in runs.loc[runs["task_id"] == t, "changes"] for _, _, c in ch}
        new = [need[k] for k in sorted(need) if k not in have]
        if new:
            keys = sorted(have)
            pick = np.random.default_rng(2027).choice(len(keys), size=min(200, len(keys)), replace=False)
            again[t] = [keys[i] for i in sorted(pick)]
            todo[t] = (e["variant"], new + [json.loads(k) for k in again[t]])
        report[t] = {"incumbent_configurations": len(need), "without_a_stored_value": len(new)}
    if not todo:
        return report
    digest = hashlib.sha256(json.dumps(todo, sort_keys=True).encode()).hexdigest()
    f = SCORES_NEW / "bolt.json"
    stored = json.loads(f.read_text()) if f.exists() else None
    if stored is None or stored["request_sha256"] != digest:
        stored = {"request_sha256": digest, "request": todo, "answers": ask(todo)}
        SCORES_NEW.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(stored) + "\n")
    for t, (_, configs) in todo.items():
        a = stored["answers"][t]
        values, n = a["values"], len(configs) - len(again[t])
        if len(values) != len(configs) or not np.isfinite(values).all():
            raise RuntimeError(f"{t}: a noiseless value is missing or not finite")
        worst = max(abs(v - scores.tables[t][k]) for k, v in zip(again[t], values[n:]))
        in_regret = worst / (bounds.loc[t, "worst"] - bounds.loc[t, "best"])
        report[t].update(asked_again=len(again[t]), largest_difference=worst, largest_difference_in_regret=in_regret, host=a["host"]["cpu_id"])
        if in_regret > MAX_BOLT_DIFFERENCE:
            raise RuntimeError(f"{t}: stored and repeated noiseless values differ by {in_regret} in regret")
        scores.tables[t].update({collect.config_key(c): v for c, v in zip(configs[:n], values)})
    return report


# ---- regret ------------------------------------------------------------------------------------------------------------------

def run_regrets(runs: pd.DataFrame, bounds: pd.DataFrame, scores: Scores) -> pd.DataFrame:
    """One row per run: the main value of its incumbent and the regret at both budgets, not cut off at 0 or 1."""
    rows = []
    for r in runs.itertuples():
        best, worst = bounds.loc[r.task_id, "best"], bounds.loc[r.task_id, "worst"]
        changes = r.changes if r.status != "failed" else []
        costs = [c for c, _, _ in changes]
        values = [scores.value(r.task_id, cfg) if metrics.uses_score(r.benchmark, "primary") else v for _, v, cfg in changes]
        raw = metrics.step_curve(costs, values, np.array(BUDGETS, dtype=float))
        reg = metrics.normalize(raw, best, worst)
        rows.append({"method": r.method_id, "task_id": r.task_id, "seed": r.seed, "status": r.status,
                     **{f"incumbent_value_budget_{b}": raw[i] for i, b in enumerate(BUDGETS)}, **{f"regret_budget_{b}": reg[i] for i, b in enumerate(BUDGETS)}})
    return pd.DataFrame(rows)


def medians(regrets: pd.DataFrame, budget: int, tasks: list[str]) -> pd.DataFrame:
    g = regrets.groupby(["task_id", "method"], sort=False)[f"regret_budget_{budget}"]
    return g.agg(lambda x: float(np.median(x))).unstack().loc[tasks]


def describe(first: pd.Series, second: pd.Series) -> dict:
    """The descriptive part of analysis.stats.paired_test: a positive difference (second minus first) means that `first` is better."""
    a, b = stats.tie_round(first), stats.tie_round(second)
    d = stats.tie_round(b - a).to_numpy()
    return {"n_tasks": len(d), "median_regret_first": float(a.median()), "median_regret_second": float(b.median()), "median_difference": float(np.median(d)),
            "tasks_better": int((d > 0).sum()), "tasks_worse": int((d < 0).sum()), "tasks_equal": int((d == 0).sum())}


def mean_ranks(med: pd.DataFrame) -> pd.Series:
    """As in stats.rank_test: rank 1 = lowest rounded median, ties get the average rank."""
    from scipy.stats import rankdata

    return pd.Series(rankdata(stats.tie_round(med).to_numpy(), axis=1).mean(axis=0), index=med.columns)


def outside(regrets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, g in regrets.groupby("method", sort=False):
        for b in BUDGETS:
            r = g[f"regret_budget_{b}"]
            rows.append({"method": m, "budget": b, "runs": len(r), "below_0": int((r < 0).sum()), "tasks_below_0": g.loc[r < 0, "task_id"].nunique(),
                         "lowest_regret": r.min(), "above_1": int((r > 1).sum()), "highest_regret": r.max()})
    return pd.DataFrame(rows)


# ---- checks ------------------------------------------------------------------------------------------------------------------

def _raw(phase: str, method: str, task: str, seed: int) -> tuple[Path, dict, list[dict]]:
    from experiments.runner import task_slug

    d = RESULTS / phase / method / task_slug(task) / f"seed{seed}"
    return d, json.loads((d / "meta.json").read_text()), [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()]


def inspect_run(job: dict, phase: str, fidelity_max: float, with_population: bool = True) -> list[str]:
    """Checks 2 and 3 for one finished run, and whether it ran in the environment of the stored default run."""
    method, task, seed = job["method_id"], job["task_id"], job["seed"]
    old = NEW[method]
    d, meta, rows = _raw(phase, method if phase == PHASE else old, task, seed)
    _, meta0, rows0 = _raw("test", old, task, seed)
    bad = []
    if meta["status"] == "failed":
        return []  # reported by check 1; it has no complete run to look at
    if len(rows) != 50 or not all(r["is_full_fidelity"] and r["fidelity"] == fidelity_max and r["cost"] == 1.0 for r in rows):
        bad.append("2: an evaluation is not at full fidelity, or there are not 50")
    if [r["config"] for r in rows[:10]] != [r["config"] for r in rows0[:10]]:
        bad.append("2: the first 10 configurations are not those of the stored default run")
    if with_population:
        p = json.loads((d / "population.json").read_text())
        if p["random_start"] != [True] * 10 + [False] * 40 or p["generation"][:10] != [0] * 10 or min(p["generation"][10:]) < 1:
            bad.append("2: Nevergrad's random start is not exactly the first 10 configurations")
        if not (p["population_size"] == p["popsize_setting"] == p["population_at_end"] == versions.POPULATION[method]):
            bad.append(f"3: population {p['population_size']}, setting {p['popsize_setting']}, at the end {p['population_at_end']}")
        if (p["optimizer"], p["budget"], p["num_workers"]) != ({"pso": "_PSO", "de": "_DE"}[old], 50, 1):
            bad.append(f"3: optimizer {p['optimizer']}, budget {p['budget']}, workers {p['num_workers']}")
    for k in ("packages", "packages_server", "lock_sha256", "blas_env", "numpy_dispatch", "python"):
        if meta.get(k) != meta0.get(k):
            bad.append(f"environment: {k} differs from the stored default run")
    if meta.get("exit_code") != 0:
        bad.append(f"environment: exit code {meta.get('exit_code')}")
    return [f"{method} {task} seed {seed}: check {x}" for x in bad]


def check_medians(med: dict[int, pd.DataFrame]) -> dict:
    """Check 4: largest difference between the medians computed here and the stored ones."""
    return {f"{m}, budget {b}": float((med[b][m] - stored_medians(b)[m]).abs().max()) for b in BUDGETS for m in (BSES, *NEW.values())}


# ---- everything ----------------------------------------------------------------------------------------------------------------

def compute(rehearsal: bool) -> dict:
    from experiments import manifest

    entries = test_entries()
    tasks = list(entries)
    deep = [t for t in tasks if family(entries[t]) in DEEP_LEARNING]
    if len(tasks) != 47 or Counter(family(entries[t]) for t in deep) != DEEP_LEARNING:
        raise RuntimeError("not the 47 test tasks, or not the 23 deep learning tasks")
    test_jobs = manifest.read("test")
    old = load_runs("test", {m: m for m in (BSES, *NEW.values())}, test_jobs, entries)
    jobs = versions.jobs(PHASE)
    if rehearsal:
        new = load_runs("test", {v: k for k, v in NEW.items()}, test_jobs, entries)
    else:
        new = load_runs(PHASE, {m: m for m in NEW}, jobs, entries)
    status = Counter(zip(new["method_id"], new["status"]))
    checks: dict = {"1_status": {"counts": {f"{m}: {s}": n for (m, s), n in sorted(status.items())}, "total": len(new), "expected": 1880,
                                 "failed_runs": new.loc[new["status"] == "failed", ["method_id", "task_id", "seed", "error"]].to_dict("records"),
                                 "problems": [f"{r.method_id} {r.task_id} seed {r.seed}: {p}" for r in new.itertuples() for p in r.problems]}}
    checks["1_status"]["pass"] = len(new) == 1880 and "missing" not in set(new["status"]) and not checks["1_status"]["problems"]
    if not checks["1_status"]["pass"]:
        raise RuntimeError(json.dumps(checks["1_status"], indent=1)[:3000])

    with ThreadPoolExecutor(8) as ex:
        found = [x for part in ex.map(lambda j: inspect_run(j, "test" if rehearsal else PHASE, float(entries[j["task_id"]]["fidelity_max"]), not rehearsal), jobs)
                 for x in part]
    inspected = len(new) - status_total(status, "failed")
    checks["2_full_fidelity_and_random_start"] = {"runs_inspected": inspected, "evaluations": int(new["n_evals"].sum()),
                                                  "problems": [x for x in found if ": check 2" in x], "pass": not any(": check 2" in x for x in found)}
    checks["3_population_of_10"] = {"runs_inspected": 0 if rehearsal else inspected, "problems": [x for x in found if ": check 3" in x],
                                    "pass": not any(": check 3" in x for x in found)}
    checks["environment_as_in_the_test_runs"] = {"problems": [x for x in found if ": check environment" in x],
                                                 "pass": not any(": check environment" in x for x in found),
                                                 "cpu_types": {k: int(v) for k, v in cpu_types(jobs, rehearsal).items()}}

    bounds, scores = table("regret_bounds")[["best", "worst"]], stored_scores(entries)
    bolt = add_bolt_scores(scores, new, entries, bounds)
    regrets = pd.concat([run_regrets(old, bounds, scores), run_regrets(new, bounds, scores)], ignore_index=True)
    med = {b: medians(regrets, b, tasks) for b in BUDGETS}
    diff = check_medians(med)
    checks["4_stored_medians_again"] = {"largest_difference": diff, "pass": all(v == 0.0 for v in diff.values())}
    if bad := [k for k, c in checks.items() if not c["pass"]]:
        raise RuntimeError(f"checks failed: {bad}\n" + json.dumps({k: checks[k] for k in bad}, indent=1)[:4000])

    allmed = {b: pd.concat([stored_medians(b), med[b][list(NEW)]], axis=1) for b in BUDGETS}
    main = stats.paired_family(allmed[50], list(NEW))
    pairs = [{"budget": b, "first": BSES, "second": m, **describe(allmed[b][BSES], allmed[b][m])} for b in BUDGETS for m in NEW]
    pairs += [{"budget": b, "first": m, "second": o, **describe(allmed[b][m], allmed[b][o])} for b in BUDGETS for m, o in NEW.items()]
    nine = [{v: k for k, v in NEW.items()}.get(m, m) for m in MAIN]
    ranks = pd.DataFrame([{"versions": name, "tasks": label, "n_tasks": len(ts), "budget": b, "method": m, "mean_rank": r}
                          for name, methods in (("new", nine), ("default", list(MAIN))) for label, ts in (("all", tasks), ("deep learning", deep))
                          for b in BUDGETS for m, r in mean_ranks(allmed[b].loc[ts, methods]).sort_values().items()])
    long = pd.concat([m.reset_index().assign(budget=b, deep_learning=lambda d: d["task_id"].isin(deep)) for b, m in allmed.items()], ignore_index=True)
    return {"checks": checks, "regrets": regrets, "medians": long[["task_id", "deep_learning", "budget", *allmed[50].columns]], "main": main,
            "pairs": pd.DataFrame(pairs), "ranks": ranks, "outside": outside(regrets), "bolt": bolt, "runs": new}


def status_total(status: Counter, which: str) -> int:
    return sum(n for (_, s), n in status.items() if s == which)


def cpu_types(jobs: list[dict], rehearsal: bool) -> Counter:
    if rehearsal:
        return Counter()
    with ThreadPoolExecutor(8) as ex:
        ids = ex.map(lambda j: _raw(PHASE, j["method_id"], j["task_id"], j["seed"])[1].get("cpu_id") or {}, jobs)
        return Counter(f"{c.get('vendor')} family {c.get('family')} model {c.get('model_number')}" for c in ids)


def rehearse() -> None:
    """The stored PSO and DE runs under the names of the new versions: every number must be the stored one."""
    r = compute(rehearsal=True)
    old = pd.read_csv(TABLES / "tests_baselines.csv", index_col=0, float_precision="round_trip")
    for m, o in NEW.items():
        a, b = r["main"].loc[m], old.loc[LABELS[o]]
        for k in ("median_regret_bses", "median_regret_other", "median_difference", "tasks_better", "tasks_worse", "tasks_equal", "effect_size", "p_raw"):
            if not np.isclose(a[k], b[k], rtol=1e-12, atol=1e-15):
                raise RuntimeError(f"{m} {k}: {a[k]}, stored {b[k]}")
    fr = pd.read_csv(TABLES / "friedman_nemenyi.csv", float_precision="round_trip")
    got = r["ranks"][(r["ranks"]["tasks"] == "all") & (r["ranks"]["versions"] == "new")]
    for q in got.itertuples():
        want = fr.loc[(fr["budget"] == q.budget) & (fr["method"] == LABELS[NEW.get(q.method, q.method)]), "mean rank"].item()
        if not np.isclose(q.mean_rank, want, rtol=1e-12):
            raise RuntimeError(f"mean rank of {q.method} at {q.budget}: {q.mean_rank}, stored {want}")
    same = r["pairs"][r["pairs"]["first"].isin(NEW)]
    if not (same["tasks_equal"] == 47).all() or r["outside"][["below_0", "above_1"]].to_numpy().any():
        raise RuntimeError("the stand-ins are not the default runs")
    print("rehearsal: the stored results of PSO and DE come out again (tests, medians, 2 x 9 mean ranks); checks 1, 2 and 4 pass on them")


def main() -> None:
    r = compute(rehearsal=False)
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    r["regrets"].to_csv(out / "regret_per_run.csv", index=False)
    r["medians"].to_csv(out / "task_medians.csv", index=False)
    r["main"].reset_index().to_csv(out / "tests_main.csv", index=False)
    r["pairs"].to_csv(out / "descriptive_counts.csv", index=False)
    r["ranks"].to_csv(out / "mean_ranks.csv", index=False)
    r["outside"].to_csv(out / "regret_outside_bounds.csv", index=False)
    (out / "checks.json").write_text(json.dumps({**r["checks"], "bolt_noiseless_values": r["bolt"]}, indent=1) + "\n")
    print(r["main"].T.to_string(), r["pairs"].to_string(), r["outside"].to_string(), sep="\n\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearsal", action="store_true")
    g.add_argument("--run", action="store_true")
    rehearse() if ap.parse_args().rehearsal else main()
