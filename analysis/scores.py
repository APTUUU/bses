"""Scoring values and test metrics of the incumbents (docs/protocols/test_phase.md, sections 2 and 9).

The search never saw these values; nothing outside analysis/ reads them (study rule 5).

| Benchmark | Value | Asked for | Computed |
|---|---|---|---|
| HPO-RL-Bench | minus the mean return over seeds 6-9 at index 100 | the whole grid, with the search values | Modal |
| BoLT | minus the noiseless emulator mean at full fidelity | every configuration a run evaluated at full fidelity | Modal |
| JAHS-Bench-201 | test accuracy (percent) at epoch 200 | the incumbents at B | Modal |
| LCBench | test_balanced_accuracy at epoch 52 | the incumbents at B | here, from the YAHPO surrogate |

Answers are stored in <results_root>/<phase>/scores/, with the list of configurations they answer. A later run of the
analysis uses a stored answer only if it asks for exactly the same list; otherwise it asks again.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from analysis import guard
from analysis.collect import config_key
from analysis.metrics import incumbent_config

ROOT = Path(__file__).resolve().parents[1]
LCBENCH_METRIC = "test_balanced_accuracy"
BOLT_MAX_SIGMA = 6.0  # fixed before any BoLT result was read; about 30,000 noise draws stay within 4 to 5
TEST_METRICS = {  # (name in the paper's table, better direction)
    "lcbench": ("test balanced accuracy at epoch 52", "higher"),
    "jahs_bench_201": ("test accuracy (%) at epoch 200", "higher"),
    "hpo_rl_bench": ("minus the mean return over seeds 6-9 at index 100", "lower"),
    "bolt": ("minus the noiseless score at full fidelity", "lower")}


class ScoreError(RuntimeError):
    """A scoring value is missing, not finite, or contradicts the runs."""


def kind(entry: dict) -> str | None:
    """Which test metric a task has, or None (rbv2, iaml and PD1 store none)."""
    if entry["benchmark"] in ("hpo_rl_bench", "bolt", "jahs_bench_201"):
        return entry["benchmark"]
    return "lcbench" if entry.get("scenario") == "lcbench" else None


class Scores:
    """The scoring values of one phase, by task and configuration."""

    def __init__(self, tables: dict[str, dict[str, float]], search: dict[str, dict[str, float]] | None = None):
        """tables: task -> {configuration key -> scoring value}; search: the same for the search value at full fidelity,
        computed again (HPO-RL-Bench: the whole grid; LCBench and JAHS-Bench-201: the incumbents at B)."""
        self.tables, self.search = tables, search or {}

    def value(self, task: str, config: dict) -> float:
        try:
            return self.tables[task][config_key(config)]
        except KeyError:
            raise ScoreError(f"{task}: no scoring value for {config}") from None

    def grid(self, task: str) -> tuple[dict[str, float], dict[str, float]]:
        """(search value, scoring value) of every grid configuration at index 100."""
        return self.search[task], self.tables[task]

    def all_values(self, task: str) -> list[float]:
        return list(self.tables[task].values())


# ---- what to ask for --------------------------------------------------------------------------------------

def requests(runs: pd.DataFrame, tasks: dict[str, dict], budget: float) -> dict[str, list[dict]]:
    """task -> the configurations to score, each once, in a fixed order. HPO-RL-Bench tasks ask for the whole grid."""
    out: dict[str, list[dict]] = {}
    for task, g in runs.groupby("task_id", sort=False):
        k = kind(tasks[task])
        if k is None:
            continue
        if k == "hpo_rl_bench":
            out[task] = []
            continue
        if k == "bolt":  # the bounds need every one of them
            configs = [c for full in g["full_configs"] if isinstance(full, list) for c in full]
        else:
            configs = [c for c in (incumbent_config(ch, budget) for ch in g["changes"]) if c is not None]
        unique = {config_key(c): c for c in configs}
        out[task] = [unique[x] for x in sorted(unique)]
    return out


# ---- where the answers come from ---------------------------------------------------------------------------

def score_lcbench(entry: dict, configs: list[dict], data_root: Path) -> dict:
    """The test metric of LCBench configurations, and their search value again (compared with the runs)."""
    from yahpo_gym import BenchmarkSet, local_config

    local_config._config = {"data_path": str(data_root / "yahpo_data")}  # as carps does; nothing is written
    bench = BenchmarkSet(scenario="lcbench", instance=str(entry["instance"]), multithread=False)
    res = [bench.objective_function(configuration={**c, "epoch": int(entry["fidelity_max"])})[0] for c in configs]
    return {"values": [float(r[LCBENCH_METRIC]) for r in res], "search": [-float(r["val_accuracy"]) for r in res]}


def ask_modal(todo: dict[str, tuple[dict, list[dict]]]) -> dict[str, dict]:
    """Every open request that needs the data Volume, in one Modal app run."""
    from analysis import modal_scores as ms

    with ms.app.run():
        calls = {}
        for task, (entry, configs) in todo.items():
            k = kind(entry)
            if k == "hpo_rl_bench":
                calls[task] = ms.rl_grid.spawn(entry["algorithm"], entry["environment"])
            elif k == "bolt":
                calls[task] = ms.bolt_noiseless.spawn(entry["variant"], configs)
            else:
                calls[task] = ms.jahs_test.spawn(entry["jahs_task"], configs)
        return {task: c.get() for task, c in calls.items()}


def _digest(configs: list[dict]) -> str:
    return hashlib.sha256("\n".join(config_key(c) for c in configs).encode()).hexdigest()


def collect_scores(results_root: Path, phase: str, runs: pd.DataFrame, tasks: dict[str, dict], budget: float,
                   data_root: Path = ROOT / "data" / "carps_task_data", ask=ask_modal) -> Scores:
    """All scoring values the phase needs: stored answers where they fit, the others asked for now."""
    guard.check(phase)
    folder = Path(results_root) / phase / "scores"
    folder.mkdir(parents=True, exist_ok=True)
    need = requests(runs, tasks, budget)
    answers, todo = {}, {}
    for task, configs in need.items():
        f = folder / f"{task.replace('/', '__')}.json"
        stored = json.loads(f.read_text()) if f.exists() else None
        if stored is not None and stored["request_sha256"] == _digest(configs):
            answers[task] = stored
        elif kind(tasks[task]) == "lcbench":
            answers[task] = score_lcbench(tasks[task], configs, data_root)
        else:
            todo[task] = (tasks[task], configs)
    if todo:
        print(f"asking Modal for the scoring values of {len(todo)} tasks", flush=True)
        answers.update(ask(todo))
    tables, search = {}, {}
    for task, configs in need.items():
        a = answers[task]
        f = folder / f"{task.replace('/', '__')}.json"
        if "request_sha256" not in a:
            a = {"task_id": task, "request_sha256": _digest(configs), "n_configs": len(configs), "configs": configs, **a}
            f.write_text(json.dumps(a, indent=1) + "\n")
        if kind(tasks[task]) == "hpo_rl_bench":
            tables[task] = {config_key(r["config"]): r["score"] for r in a["rows"]}
            search[task] = {config_key(r["config"]): r["search"] for r in a["rows"]}
        else:
            if len(a["values"]) != len(configs):
                raise ScoreError(f"{task}: {len(a['values'])} values for {len(configs)} configurations")
            sign = -1.0 if kind(tasks[task]) == "jahs_bench_201" else 1.0  # the server's value is minus the accuracy
            tables[task] = {config_key(c): sign * v for c, v in zip(configs, a["values"])}
            if "search" in a:
                search[task] = {config_key(c): v for c, v in zip(configs, a["search"])}
        if not pd.Series(tables[task], dtype=float).map(lambda v: v == v and abs(v) != float("inf")).all():
            raise ScoreError(f"{task}: a scoring value is not finite")
    return Scores(tables, search)


def search_value_mismatches(runs: pd.DataFrame, tasks: dict[str, dict], scores: Scores, budget: float,
                            rtol: float = 1e-9) -> list[str]:
    """Does each scoring value belong to the right configuration? Where the search value was computed again, it must be the
    value the run stored. BoLT's search value is the noiseless value plus Gaussian noise of known size, so there the two may
    differ by at most BOLT_MAX_SIGMA standard deviations."""
    bad = []
    for r in runs.itertuples():
        k = kind(tasks[r.task_id])
        if k is None or not r.changes:
            continue
        name = f"{r.task_id} {r.method_id} seed {r.seed}"
        if k == "bolt":
            limit = BOLT_MAX_SIGMA * float(tasks[r.task_id]["noise_std"])
            bad += [f"{name}: search value {v}, noiseless value {scores.value(r.task_id, c)}" for _, v, c in r.changes
                    if abs(v - scores.value(r.task_id, c)) > limit]
            continue
        upto = [x for x in r.changes if x[0] <= budget]
        for _, v, cfg in (r.changes if k == "hpo_rl_bench" else upto[-1:]):
            w = scores.search[r.task_id].get(config_key(cfg))
            if w is None or abs(w - v) > rtol * max(1.0, abs(v)):
                bad.append(f"{name}: stored {v}, computed again {w}")
    return bad


def test_metric_table(runs: pd.DataFrame, tasks: dict[str, dict], scores: Scores, budget: float) -> pd.DataFrame:
    """Per task and method: the test metric of the incumbent at B, as the median over the runs that have an incumbent,
    and the number of those runs."""
    rows = []
    for (task, method), g in runs.groupby(["task_id", "method_id"], sort=False):
        k = kind(tasks[task])
        if k is None:
            continue
        cfgs = [incumbent_config(ch, budget) for ch, s in zip(g["changes"], g["status"]) if s != "failed"]
        vals = [scores.value(task, c) for c in cfgs if c is not None]
        rows.append({"task_id": task, "metric": TEST_METRICS[k][0], "better": TEST_METRICS[k][1], "method_id": method,
                     "median": float(pd.Series(vals, dtype=float).median()), "runs_with_incumbent": len(vals), "runs": len(g)})
    return pd.DataFrame(rows)


test_metric_table.__test__ = False  # not a pytest function
