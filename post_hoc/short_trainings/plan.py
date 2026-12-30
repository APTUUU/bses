"""What has to be asked: random configurations (part A), candidates without a logged value (part B), logged values again (check 1).

POST HOC. Usage: .venv-main/bin/python -m post_hoc.short_trainings.plan
Reads the stored runs in results/test/, writes one file per task to work/plan/ and asks for no value.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

from experiments.cpu_env import CPU_ENV, avx512_active, numpy_dispatch

os.environ.update(CPU_ENV)  # before numpy is loaded, here and in the worker processes: the draws are those of the study's setting

import numpy as np

from analysis import guard, parallel
from analysis.collect import config_key
from post_hoc.short_trainings import rules

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
RESULTS = ROOT / "results"
SEEDS = range(20)
NOISY = ("hpo_rl_bench", "bolt")


class PlanError(RuntimeError):
    """Something the definitions do not allow; the work stops."""


def slug(task_id: str) -> str:
    return task_id.replace("/", "__")


def entries() -> dict[str, dict]:
    """The 47 test tasks, in the order of experiments/tasks/test.yaml."""
    from experiments.runner import load_tasks

    out = {t: e for t, (phase, e) in load_tasks().items() if phase == "test"}
    if len(out) != 47:
        raise PlanError(f"{len(out)} test tasks")
    return out


def run_dir(method: str, task_id: str, seed: int) -> Path:
    return RESULTS / "test" / method / slug(task_id) / f"seed{seed}"


def read_rows(method: str, task_id: str, seed: int) -> list[dict]:
    d = run_dir(method, task_id, seed)
    if not (d / "DONE").exists():
        raise PlanError(f"{d}: no finished run")
    return [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()]


def bses_levels(entry: dict) -> list[tuple[int, float]]:
    """(BSES's level number, evaluated fidelity), lowest first; the same in all 20 seeds, and the last one is full fidelity."""
    from benchmarks.cost import FidelitySpec

    found = {json.dumps(json.loads((run_dir("bses", entry["id"], s) / "bses_logs.json").read_text())["level_fidelity"]) for s in SEEDS}
    if len(found) != 1:
        raise PlanError(f"{entry['id']}: the seeds have different levels: {found}")
    spec = FidelitySpec.from_task(entry)
    levels = sorted((int(k), spec.evaluated(v)) for k, v in json.loads(found.pop()).items())
    if [f for _, f in levels] != sorted({f for _, f in levels}) or not spec.is_full(levels[-1][1]):
        raise PlanError(f"{entry['id']}: unexpected levels {levels}")
    return levels


def random_configs(entry: dict) -> list[dict]:
    """Part A, 1: the different random configurations in the order of the draw, or the complete grid."""
    from experiments.runner import _jsonable, search_space

    if entry["benchmark"] == "hpo_rl_bench":
        from benchmarks.hporlbench import THIRD, grid_configs

        names = ("lr", "gamma", THIRD[entry["algorithm"]])
        return [dict(zip(names, c)) for c in grid_configs(entry["algorithm"])]
    if active := avx512_active(numpy_dispatch()):
        raise PlanError(f"numpy uses AVX-512 code ({active}): the draw would not be the one of the study's CPU setting")
    cs = search_space(entry)
    cs.seed(rules.SEED)
    found: dict[str, dict] = {}
    for _ in range(1000):
        missing = rules.N_RANDOM - len(found)
        if not missing:
            return list(found.values())
        drawn = cs.sample_configuration(missing)
        for c in drawn if isinstance(drawn, list) else [drawn]:
            cfg = {k: _jsonable(v) for k, v in dict(c).items()}
            found.setdefault(config_key(cfg), cfg)
    raise PlanError(f"{entry['id']}: only {len(found)} different configurations after 1,000 draws")


def logged(entry: dict, lowest: float) -> tuple[dict, dict, dict, list[float]]:
    """From the 80 runs of a task: every candidate (key -> configuration), the logged values at full fidelity and at the lowest level
    (key -> value; trainings that crossed B included), and the evaluation times."""
    full_f, noisy = float(entry["fidelity_max"]), entry["benchmark"] in NOISY
    cand, full, low, times = {}, {}, {}, []
    for method in rules.METHODS:
        for seed in SEEDS:
            for r in read_rows(method, entry["id"], seed):
                key = config_key(r["config"])
                if r["cum_cost"] <= rules.BUDGET:
                    cand.setdefault(key, r["config"])
                times.append(r["eval_time_s"])
                for level, table in ((full_f, full), (lowest, low)):
                    if r["fidelity"] == level and not noisy and table.setdefault(key, r["value"]) != r["value"]:
                        raise PlanError(f"{entry['id']}: two logged values at fidelity {level} for {key}")
    return cand, full, low, times


def plan_task(entry: dict) -> dict:
    """The plan of one task, written to work/plan/<task>.json.gz. Returns its counts."""
    task, bench = entry["id"], entry["benchmark"]
    levels = bses_levels(entry)
    cand, full, low, times = logged(entry, float(levels[0][1]))
    rng = np.random.default_rng(rules.SEED)

    def sample(table: dict) -> list:
        keys = sorted(table)
        if len(keys) > rules.CHECK_SAMPLE:
            keys = [keys[i] for i in sorted(rng.choice(len(keys), rules.CHECK_SAMPLE, replace=False))]
        return [[json.loads(k), table[k]] for k in keys]

    if bench == "hpo_rl_bench":
        new, stored = [], []
    elif bench == "bolt":
        s = json.loads((RESULTS / "test" / "scores" / f"{slug(task)}.json").read_text())
        table = {config_key(c): v for c, v in zip(s["configs"], s["values"], strict=True)}
        new, stored = [cand[k] for k in sorted(cand) if k not in table], sample(table)
    else:
        new, stored = [cand[k] for k in sorted(cand) if k not in full], []
    p = {"task_id": task, "benchmark": bench, "levels": levels, "random": random_configs(entry), "new": new,
         "check_full": sample(full), "check_low": sample(low), "stored_again": stored, "eval_time_median_s": float(np.median(times))}
    out = WORK / "plan" / f"{slug(task)}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(json.dumps(p).encode(), 3, mtime=0))
    return {"task_id": task, "benchmark": bench, "levels": len(levels), "random": len(p["random"]), "candidates": len(cand),
            "new": len(new), "check_full": len(p["check_full"]), "check_low": len(p["check_low"]), "stored_again": len(stored),
            "eval_time_median_s": p["eval_time_median_s"]}


def read_plan(task_id: str) -> dict:
    return json.loads(gzip.decompress((WORK / "plan" / f"{slug(task_id)}.json.gz").read_bytes()))


def items_of(p: dict) -> list[list]:
    """Every search-loss query of a task as [configuration, fidelity, running index]: part A first (configuration by configuration, lowest
    level first), then the candidates without a logged value, then check 1. The order is what ties an answer to its question."""
    asked = [(c, f) for c in p["random"] for _, f in p["levels"]]
    if p["benchmark"] not in NOISY:
        top, bottom = p["levels"][-1][1], p["levels"][0][1]
        asked += [(c, top) for c in p["new"]] + [(c, top) for c, _ in p["check_full"]] + [(c, bottom) for c, _ in p["check_low"]]
    return [[c, f, i] for i, (c, f) in enumerate(asked)]


def noiseless_configs(p: dict) -> list[dict]:
    """BoLT: what bolt_noiseless is asked for, in this order (part A, part B, stored ones again)."""
    return p["random"] + p["new"] + [c for c, _ in p["stored_again"]] if p["benchmark"] == "bolt" else []


def main() -> None:
    import pandas as pd

    guard.check("test")
    rows = parallel.starmap(plan_task, [(e,) for e in entries().values()])
    t = pd.DataFrame(rows)
    t["search_queries"] = [r["random"] * r["levels"] + (0 if r["benchmark"] in NOISY else r["new"]) + r["check_full"]
                           + r["check_low"] for r in rows]
    t["noiseless_queries"] = [r["random"] + r["new"] + r["stored_again"] if r["benchmark"] == "bolt" else 0 for r in rows]
    t.to_csv(WORK / "plan_counts.csv", index=False)
    print(t.to_string())
    print(t.groupby("benchmark")[["random", "candidates", "new", "search_queries", "noiseless_queries"]].sum())
    print("all:", int(t["search_queries"].sum()), "+", int(t["noiseless_queries"].sum()), "pairs:", int(t["candidates"].sum()))


if __name__ == "__main__":
    main()
