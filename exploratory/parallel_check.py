"""Parallel simulation (EXPLORATORY): how much faster BSES would run with several workers, simulated from the GPT result files.

Added **after the results of the GPT case study had been read**, so everything here is exploratory. It is a
trace-driven simulation: nothing is trained, and the results are an idealized upper bound.
bses/, bses_carps/, benchmarks/, experiments/ and case_study/ are only used as libraries.

Inputs (read only): the GPT tuning runs of BSES and random search, results/o1_volume/o1/<method>/ (evals.jsonl,
meta.json, bses_logs.json); every value in them is a half-A value. Half B is never read: not the T1 results
(results/o1_t1/), not the validation files.

Part 1, replay. The batched BSES (exploratory/bses_batched.py) is built as the runner built each GPT run's BSES (the runner's own
adapter gives the dimension meta, the level indices, the seed, the budget and the settings) and gets the logged values. Every
requested point must decode to the logged configuration and every level to the logged steps, exactly; the first
difference stops the program. It stops at the evaluation that crossed B, as the run did. This gives the run's rungs: the groups
of trainings that BSES asks for without needing any result from within the group.

Part 2, design ceiling, from the constants of bses/schedule.py and cost proportional to steps, without any data. For one
generation started at level 0, 1 or 2: the steps one worker trains, the steps on the waiting chain with unlimited workers (one
training per rung, one rung after the other), and their ratio.

Part 3, wall-clock simulation. Each training takes its logged wall_s on its own worker (one GPU per worker). BSES: the trainings
of a rung go to the workers in row order as workers become free, and the next rung starts when the last training of the rung
ends. Only the trainings the run made are counted, so the last rung may be cut at B. Random search: its 50 trainings go
to the workers in order, without waiting points. The logged optimizer time (optimizer_time_s) is added.

Two versions of BSES:
- strict, the main version: every rung on its own, as the code asks for them. Only this one is implemented and tested
  bit for bit (exploratory/bses_batched.py);
- merged, an untested upper bound: B1's probes run together with the race rung they share a level with (that rung's rows first,
  then the probes). The probes' points are drawn right after the start-level rung, before the next race rung starts, so merging
  changes no decision. Down probes stay their own rung in both.

Scenarios: a start-up cost, paid once by each worker before its first training, and a dispatch delay before every training.

Two speed-ups, per seed:
- vs_sequential, the one the paper quotes and the figure shows: minutes of the run as it was logged (its trainings
  and optimizer time one after the other, without start-up cost and dispatch delay) / minutes with n workers;
- speedup, the second column: minutes with one worker / minutes with n workers, both in the same scenario. Its one worker pays the
  dispatch delay for every training, which the logged run never paid, so it rewards a method for having many trainings. In the ideal
  scenario both are the same.

Outputs in paper_assets/parallel/ (not in this repository; built by this script): tables as CSV and LaTeX, one figure as PNG and PDF,
report_parallel.md, run.json.

Run: python -m exploratory.parallel_check
"""
from __future__ import annotations

import os
import sys

from experiments.cpu_env import CPU_ENV

if "numpy" not in sys.modules:  # the CPU settings of every study run, so the replay computes the same bits on any machine
    os.environ.update(CPU_ENV)

import argparse  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bses.schedule import B1_MAX_START, ETA, NPROBE, NSTART, TOP  # noqa: E402
from case_study import analysis as A  # noqa: E402
from exploratory.bses_batched import BatchedBSES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "results" / "o1_volume" / "o1"
OUT = ROOT / "paper_assets" / "parallel"
STEPS = A.LEVELS  # steps at level index 0, 1, 2, 3: 48, 144, 432, 1296
S_MAX = A.S_MAX
DOWN_PROBES = {1: 4, 2: 2}  # bses/optimizer.py, "down probes": 4 at start level 1, 2 at start level 2 (spec section 5.6)
BSES, RANDOM = "bses", "random_search"
VERSIONS = ("strict", "merged")
MAIN_VERSION = "strict"  # the only version that is implemented and tested bit for bit (exploratory/bses_batched.py)
VERSION_LABELS = {"strict": "strict", "merged": "merged, not tested", "-": "-"}  # in the tables and the figure
WORKERS = (1, 2, 4, 8, 16, 27, 32, 64)
MANY = 64  # more workers than the largest rung (27)
SCENARIOS = {"realistic": (30, 1), "ideal": (0, 0)}  # (start-up seconds per worker, dispatch seconds per training)
HEADLINE_WORKERS = (4, 8, 27, 64)
GRID_STARTUP, GRID_DISPATCH, GRID_WORKERS = (0, 30, 60), (0, 1, 5), (4, 27)
LABEL = "Exploratory (added after the results of the GPT case study were read)."


class ReplayError(RuntimeError):
    """The batched BSES asks for something else than the logged run did, or the log does not fit the rules."""


# ---- the rungs of one generation -----------------------------------------------------------------------------------

def generation_rungs(start: int, L0: int = 0) -> list[tuple[str, int, int]]:
    """(kind, level index, size) of every rung of a generation started at `start`, in the order of BSES's loop."""
    n = NSTART[start]
    out = [("race", start, n)]
    if start > L0:
        out.append(("down probes", start - 1, min(DOWN_PROBES[start], n)))
    level, alive = start, n
    while level < TOP:
        rejected = alive - max(1, alive // ETA)
        alive, level = max(1, alive // ETA), level + 1
        out.append(("race", level, alive))
        if level == start + 1 and min(NPROBE[start], rejected) > 0:
            out.append(("probes", level, min(NPROBE[start], rejected)))
    return out


def merge(rungs: list, kind=lambda r: r[0]) -> list[list]:
    """Groups of rungs that run together in the merged version: the probes join the race rung just before them."""
    groups: list[list] = []
    for r in rungs:
        if kind(r) == "probes":
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def grouped(rungs: list, version: str, kind=lambda r: r[0]) -> list[list]:
    if version not in VERSIONS:
        raise ValueError(version)
    return merge(rungs, kind) if version == "merged" else [[r] for r in rungs]


def design_ceiling(steps=STEPS) -> pd.DataFrame:
    """Per start level and version: trainings, steps on one worker, steps on the waiting chain, and their ratio."""
    out = []
    for start in range(B1_MAX_START + 1):
        rungs = generation_rungs(start)
        one = sum(n * steps[lv] for _, lv, n in rungs)
        for v in VERSIONS:
            chain = sum(steps[g[0][1]] for g in grouped(rungs, v))
            out.append({"start_level": start, "version": v, "trainings": sum(n for _, _, n in rungs),
                        "rungs": len(grouped(rungs, v)), "steps_one_worker": one, "steps_waiting_chain": chain,
                        "design_ceiling": one / chain})
    return pd.DataFrame(out)


def figure_ceiling() -> float:
    """The figure's horizontal line: the design ceiling of the strict version for a generation started at level 0, where BSES starts
    unless B1 moves the start level up."""
    t = design_ceiling()
    return float(t[(t["start_level"] == 0) & (t["version"] == MAIN_VERSION)]["design_ceiling"].iloc[0])


# ---- part 1: the replay --------------------------------------------------------------------------------------------

@dataclass
class Rung:
    generation: int
    start: int  # the generation's start level
    kind: str  # race, probes or down probes
    level: int
    size: int  # rows asked for
    first: int  # evaluation index of its first training
    run: int  # trainings the run made (smaller than size only in the last rung, cut at B)


def build_as_runner(run: dict, workdir: str):
    """(batched BSES, the runner's adapter, search space, fidelity spec) for one GPT run of BSES. The adapter comes from
    experiments/runner.py::build_optimizer on the GPT task entry, and the batched BSES gets exactly the arguments that
    bses_carps/adapter.py::_setup_optimizer gives the frozen one. The objective is never called."""
    from benchmarks.cost import FidelitySpec
    from benchmarks.fidelity_map import OptimizerFidelity
    from case_study.task import lookup
    from experiments import runner

    def no_objective(config, fidelity, i):
        raise ReplayError("the replay trains nothing")

    meta = run["meta"]
    entry = lookup(meta["task_id"])
    seed, budget = int(meta["seed"]), float(meta["budget"])
    spec = FidelitySpec.from_task(entry)
    cs = runner.search_space(entry)
    cs.seed(seed)
    st = runner.StudyTask(entry, spec, OptimizerFidelity(spec), cs, no_objective)
    ad = runner.build_optimizer(meta["method_id"], runner.carps_task(st, seed, budget), st, seed, budget, Path(workdir))
    if ad.inner_name != BSES:
        raise ReplayError(f"{meta['method_id']} is not BSES")
    return BatchedBSES(ad.encoder.meta, sorted(ad.levels), ad.budget, ad.seed, ad.settings), ad, cs, spec


def replay(run: dict) -> dict:
    """Feeds one GPT run's logged values to the batched BSES. Raises ReplayError at the first request that is not the logged
    evaluation. Returns the rungs, the number of evaluations checked, and whether BSES's logs of the finished generations
    equal the run's bses_logs.json."""
    from ConfigSpace.util import deactivate_inactive_hyperparameters

    from bses.defaults import resolve
    from bses_carps.adapter import json_safe
    from experiments.runner import _jsonable

    rows, name = run["rows"], f"{run['method']} seed {run['seed']}"
    logged = json.loads((Path(run["dir"]) / "bses_logs.json").read_text())
    with tempfile.TemporaryDirectory(prefix="p1_") as wd:
        opt, ad, cs, spec = build_as_runner(run, wd)
    built = json_safe({"settings": resolve(ad.settings), "level_fidelity": ad.levels, "n_dimensions": ad.encoder.d,
                       "budget": ad.budget, "seed": ad.seed})
    for k, v in built.items():
        if logged[k] != v:
            raise ReplayError(f"{name}: BSES would be built with {k} = {v}, the run had {logged[k]}")
    B = ad.budget
    if [r["eval_index"] for r in rows] != list(range(len(rows))):
        raise ReplayError(f"{name}: the evaluations are not numbered 0 to {len(rows) - 1}")
    if not rows[-1]["cum_cost"] >= B > rows[-2]["cum_cost"]:
        raise ReplayError(f"{name}: the last evaluation is not the one that crossed B = {B:g}")

    rungs: list[Rung] = []
    template: list = []
    generation, start, i = -1, None, 0
    while i < len(rows):
        X, level = opt.ask_batch()
        if not template:  # the first rung of a generation shows its start level
            generation, start = generation + 1, level
            template = generation_rungs(start, opt.L0)
        kind, want_level, want_size = template.pop(0)
        if (level, len(X)) != (want_level, want_size):
            raise ReplayError(f"{name}: rung {len(rungs)} is {len(X)} rows at level {level}, not {kind}, {want_size} rows at "
                              f"level {want_level}")
        here = rows[i:i + len(X)]
        for x, r in zip(X, here):
            ti = ad.convert_to_trial(x, level)  # the runner's path: decode, drop inactive, JSON values
            config = {k: _jsonable(v) for k, v in
                      dict(deactivate_inactive_hyperparameters(dict(ti.config), cs)).items()}
            asked = {"config": config, "fidelity_requested": float(ti.budget), "fidelity": float(spec.evaluated(ti.budget))}
            for k, v in asked.items():
                if r[k] != v:
                    raise ReplayError(f"{name}: first difference at evaluation {r['eval_index']}, {k}: "
                                      f"asked {v}, logged {r[k]}")
        rungs.append(Rung(generation, start, kind, level, len(X), i, len(here)))
        i += len(here)
        if len(here) == len(X):
            opt.tell_batch([r["value"] for r in here], [r["cost"] for r in here])
    replayed = json_safe(opt.logs)
    keys = ("gen_log", "tau_log", "start_log", "h2_log", "diversity_log", "source_log", "nonfinite_log")
    return {"method": run["method"], "seed": run["seed"], "rungs": rungs, "n_checked": i,
            "logs_equal": all(replayed[k] == logged[k] for k in keys)}


def rung_table(replays: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"seed": p["seed"], "rung": k, "generation": r.generation, "start_level": r.start, "kind": r.kind,
                          "level": r.level, "steps": STEPS[r.level], "size": r.size, "trainings_run": r.run,
                          "first_eval_index": r.first} for p in replays for k, r in enumerate(p["rungs"])])


def runs_table(replays: list[dict]) -> pd.DataFrame:
    """One row per run: what the replay checked, rungs in both versions, generations started at each level."""
    out = []
    for p in replays:
        starts = pd.Series({r.generation: r.start for r in p["rungs"]})
        last = p["rungs"][-1]
        row = {"seed": p["seed"], "evaluations_checked": p["n_checked"], "differences": 0, "logs_equal": p["logs_equal"],
               "rungs_strict": len(p["rungs"]), "rungs_merged": len(merge(p["rungs"], lambda r: r.kind)),
               "generations": len(starts)}
        row.update({f"started_at_level_{s}": int((starts == s).sum()) for s in range(B1_MAX_START + 1)})
        row["start_levels"] = " ".join(map(str, starts))
        row["last_rung"] = f"{last.run} of {last.size} ({last.kind}, {STEPS[last.level]} steps)"
        out.append(row)
    return pd.DataFrame(out)


def sizes_table(replays: list[dict]) -> pd.DataFrame:
    """The rung sizes of a generation per start level, and how many such rungs each run made (the one cut at B included)."""
    out = []
    for s in sorted({r.start for p in replays for r in p["rungs"]}):
        for kind, level, size in generation_rungs(s):
            row = {"start_level": s, "kind": kind, "steps": STEPS[level], "size": size}
            for p in replays:
                row[f"rungs_seed_{p['seed']}"] = sum((r.start, r.kind, r.level) == (s, kind, level) for r in p["rungs"])
            out.append(row)
    return pd.DataFrame(out)


# ---- part 3: the simulation ----------------------------------------------------------------------------------------

def training_times(run: dict) -> list[float]:
    """The logged wall_s of every training, in evaluation order, checked against the run's rows."""
    evals = run["meta"]["task_info"]["evals"]
    a = [(e["eval_index"], float(e["steps"]), e["loss"]) for e in evals]
    b = [(r["eval_index"], float(r["fidelity"]), r["value"]) for r in run["rows"]]
    if a != b:
        raise ReplayError(f"{run['method']} seed {run['seed']}: the training log does not fit the evaluations")
    return [float(e["wall_s"]) for e in evals]


def wall_clock(rungs: list[list[float]], workers: int, startup: float = 0.0, dispatch: float = 0.0) -> float:
    """Seconds until the last training ends. rungs: training times per rung, in row order. Each training goes to the worker
    that is free first and keeps it for dispatch + its time; a rung starts when the one before has ended. Every worker is
    ready `startup` seconds after the beginning."""
    free = [float(startup)] * workers
    heapq.heapify(free)
    now = 0.0
    for rung in rungs:
        end = now
        for t in rung:
            done = max(heapq.heappop(free), now) + dispatch + t
            heapq.heappush(free, done)
            end = max(end, done)
        now = end
    return now


def bses_times(run: dict, rungs: list[Rung], version: str) -> list[list[float]]:
    t = training_times(run)
    return [[x for r in g for x in t[r.first:r.first + r.run]] for g in grouped(rungs, version, lambda r: r.kind)]


def cases(runs: list[dict], replays: list[dict]) -> list[dict]:
    """What is simulated: BSES strict, BSES merged, random search, per seed: the training times per rung and the logged
    optimizer time."""
    by_seed = {p["seed"]: p for p in replays}
    out = []
    for method, version in ((BSES, "strict"), (BSES, "merged"), (RANDOM, "-")):
        for r in (r for r in runs if r["method"] == method):
            rungs = bses_times(r, by_seed[r["seed"]]["rungs"], version) if method == BSES else [training_times(r)]
            out.append({"method": method, "version": version, "seed": r["seed"], "rungs": rungs,
                        "optimizer_s": float(r["meta"]["optimizer_time_s"])})
    return out


def simulate(case: dict, workers: int, startup: float, dispatch: float) -> dict:
    """Minutes with `workers` workers, the speed-up against the sequential run as it was logged, and the speed-up over one worker in
    the same scenario."""
    one = wall_clock(case["rungs"], 1, startup, dispatch) + case["optimizer_s"]
    many = wall_clock(case["rungs"], workers, startup, dispatch) + case["optimizer_s"]
    sequential = wall_clock(case["rungs"], 1) + case["optimizer_s"]
    return {"method": case["method"], "version": case["version"], "seed": case["seed"], "startup_s": startup,
            "dispatch_s": dispatch, "workers": workers, "minutes": many / 60, "vs_sequential": sequential / many,
            "speedup": one / many}


def summary(per_run: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median, min and max over the seeds of the minutes and the two speed-ups."""
    out = []
    for k, g in per_run.groupby(keys, sort=False):
        row = dict(zip(keys, k)) | {"n": len(g)}
        for c in ("minutes", "vs_sequential", "speedup"):
            row |= {f"{c}_median": float(np.median(g[c])), f"{c}_min": float(g[c].min()), f"{c}_max": float(g[c].max())}
        out.append(row)
    return pd.DataFrame(out)


def ceiling_against_simulation(runs: list[dict], replays: list[dict], per_run: pd.DataFrame) -> pd.DataFrame:
    """The design ceiling next to the simulated speed-up with 64 workers (ideal). Rows 0, 1, 2: over the finished generations that
    started at that level (n of them, all runs together), each with its own logged times and optimizer time. Rows "whole run": over the
    runs; there the step ratio is the one of the run's own rungs (median over the runs)."""
    speed: dict = {}
    ratios: dict = {v: [] for v in VERSIONS}
    by_run = {r["seed"]: r for r in runs if r["method"] == BSES}
    for p in replays:
        run = by_run[p["seed"]]
        t, o = training_times(run), [float(r["optimizer_time_s"]) for r in run["rows"]]
        for v in VERSIONS:
            chain = sum(STEPS[g[0].level] for g in grouped(p["rungs"], v, lambda r: r.kind))
            ratios[v].append(sum(r.run * STEPS[r.level] for r in p["rungs"]) / chain)
        for gen in sorted({r.generation for r in p["rungs"]}):
            rungs = [r for r in p["rungs"] if r.generation == gen]
            if [(r.kind, r.level, r.run) for r in rungs] != generation_rungs(rungs[0].start):
                continue  # the last generation, cut at B
            idx = range(rungs[0].first, rungs[-1].first + rungs[-1].run)
            opt = sum(o[i] for i in idx)
            for v in VERSIONS:
                groups = [[t[i] for r in g for i in range(r.first, r.first + r.run)]
                          for g in grouped(rungs, v, lambda r: r.kind)]
                speed.setdefault((rungs[0].start, v), []).append(
                    (sum(map(sum, groups)) + opt) / (wall_clock(groups, MANY) + opt))
    rows = []
    for r in design_ceiling().to_dict("records"):
        s = speed.get((r["start_level"], r["version"]), [])
        rows.append({**r, "simulated_over": "generations", "n": len(s), **_spread(s)})
    for v in VERSIONS:
        s = per_run[(per_run["method"] == BSES) & (per_run["version"] == v) & (per_run["scenario"] == "ideal")
                    & (per_run["workers"] == MANY)]["speedup"].tolist()
        rows.append({"start_level": "whole run", "version": v, "trainings": None, "rungs": None, "steps_one_worker": None,
                     "steps_waiting_chain": None, "design_ceiling": float(np.median(ratios[v])), "simulated_over": "runs",
                     "n": len(s), **_spread(s)})
    df = pd.DataFrame(rows)
    for c in ("trainings", "rungs", "steps_one_worker", "steps_waiting_chain"):
        df[c] = df[c].astype("Int64").astype(object).where(df[c].notna(), None)
    return df


def _spread(s: list[float]) -> dict:
    f = [float(np.median(s)), min(s), max(s)] if s else [float("nan")] * 3
    return dict(zip(("simulated_64_median", "simulated_64_min", "simulated_64_max"), f))


def times_per_level(runs: list[dict]) -> pd.DataFrame:
    """The logged training times per level, next to the time proportional to steps (from the 1,296-step median)."""
    t: dict = {}
    for r in runs:
        for e in r["meta"]["task_info"]["evals"]:
            t.setdefault((r["method"], int(e["steps"])), []).append(float(e["wall_s"]))
    return pd.DataFrame([{"method": m, "steps": s, "trainings": len(v), "wall_s_median": float(np.median(v)),
                          "wall_s_min": min(v), "wall_s_max": max(v),
                          "proportional_to_steps_s": float(np.median(t[m, S_MAX])) * s / S_MAX}
                         for (m, s), v in sorted(t.items())])


# ---- figure --------------------------------------------------------------------------------------------------------

def figure_speedup(table: pd.DataFrame, ceiling: float, out: Path) -> list[Path]:
    """Speed-up against the logged run, by number of workers, in the realistic scenario: median over the seeds (line) and range (band).
    BSES strict is the main line; merged is thin and dashed, because it is not tested."""
    import matplotlib.pyplot as plt

    from analysis import figures as F

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    F._clean(ax)
    x = np.array(WORKERS, dtype=float)
    ax.plot(x, x, color=F.NEUTRAL, linewidth=1, zorder=2, label="perfect speed-up")
    ax.axhline(ceiling, color=F.NEUTRAL, linewidth=1, linestyle=(0, (7, 2, 1, 2)), zorder=2, label="design ceiling")
    t = table[table["scenario"] == "realistic"]
    black = F.style(BSES)
    lines = [(BSES, "strict", "BSES strict", black, dict(linewidth=2.6, markersize=5, zorder=5)),
             (BSES, "merged", f"BSES {VERSION_LABELS['merged']}", {**black, "linestyle": (0, (4, 2))},
              dict(linewidth=1, markersize=3, zorder=4)),
             (RANDOM, "-", "random search", F.style(RANDOM), dict(linewidth=1.6, markersize=4.5, zorder=3))]
    handles = []
    for m, v, label, s, size in lines:
        g = t[(t["method"] == m) & (t["version"] == v)].set_index("workers").loc[list(WORKERS)]
        ax.fill_between(x, g["vs_sequential_min"], g["vs_sequential_max"], color=s["color"], alpha=0.12, linewidth=0)
        handles += ax.plot(x, g["vs_sequential_median"], marker="o", markeredgecolor="white", markeredgewidth=0.7, label=label, **s,
                           **size)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 64]
    ax.set_xticks(list(WORKERS), [str(w) for w in WORKERS])
    ax.set_yticks(ticks, [str(w) for w in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.95, 68)
    ax.set_ylim(0.78, 70)
    ax.text(10.4, 11.4, "perfect speed-up", fontsize=8, color=F.TEXT, ha="right")
    ax.text(1.02, ceiling * 1.06, f"BSES strict,\ndesign ceiling {ceiling:.3f}", fontsize=8, color=F.TEXT, linespacing=1.15)
    ax.set_xlabel("workers (one GPU each, log axis)", fontsize=9, color=F.TEXT)
    ax.set_ylabel("speed-up against the logged run (log axis)", fontsize=9, color=F.TEXT)
    ax.set_title("Simulated speed-up on the GPT case study, realistic scenario", fontsize=10, loc="left", color=F.TEXT)
    ax.legend(handles=handles, fontsize=8.5, frameon=False, loc="upper left", handlelength=3.4, labelcolor=F.TEXT)
    su, di = SCENARIOS["realistic"]
    fig.text(0.01, -0.115, f"Trace-driven simulation, an idealized upper bound: logged training times, start-up {su:g} s per worker, "
             f"dispatch delay {di:g} s per training.\nSpeed-up: time of the run as logged, without these two costs, over the simulated time; "
             f"so one simulated worker is below 1.\nMedian over {A.N_SEEDS} seeds (line) and range (band). Design ceiling: strict, "
             f"start level 0. It counts steps only; simulated speed-ups can lie\nabove it, because the logged run also pays the fixed time of "
             f"every training.\n{LABEL}", fontsize=7.5, color=F.NEUTRAL)
    fig.tight_layout()
    return F.save(fig, out)


# ---- run -----------------------------------------------------------------------------------------------------------

def _git(*a: str) -> str:
    from experiments import history

    if history.commit_or_none(ROOT) is None:
        return "no Git repository" if a[0] == "rev-parse" else ""
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def run(runs_root: str | Path = RUNS_ROOT, out_dir: str | Path = OUT) -> dict:
    from analysis import tables as T

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = A.load_tuning_runs(runs_root, methods=(BSES, RANDOM))
    bad = [(r["method"], r["seed"], r["status"]) for r in runs if r["status"] != "ok"]
    if bad:
        raise ReplayError(f"runs that did not end ok: {bad}")
    replays = [replay(r) for r in runs if r["method"] == BSES]
    todo = cases(runs, replays)
    labels = {BSES: "BSES", RANDOM: "Random search"}
    tabs: dict[str, pd.DataFrame] = {}

    per_run = pd.DataFrame([{"scenario": s, **simulate(c, w, *SCENARIOS[s])}
                            for c in todo for s in SCENARIOS for w in WORKERS])
    table = summary(per_run, ["method", "version", "scenario", "workers"])
    grid = pd.DataFrame([simulate(c, w, su, di) for c in todo
                         for w in GRID_WORKERS for su in GRID_STARTUP for di in GRID_DISPATCH])
    named = lambda df: df.assign(method=df["method"].map(labels), version=df["version"].map(VERSION_LABELS))  # noqa: E731
    tabs["replay"] = T.write(runs_table(replays), out, "bses_replay_per_run")
    tabs["sizes"] = T.write(sizes_table(replays), out, "bses_rung_sizes")
    tabs["rungs"] = T.write(rung_table(replays), out, "bses_rungs")
    tabs["speedup"] = T.write(named(table), out, "speedup")
    tabs["speedup_runs"] = T.write(named(per_run), out, "speedup_per_run")
    ceil = ceiling_against_simulation(runs, replays, per_run)
    tabs["ceiling"] = T.write(ceil.assign(version=ceil["version"].map(VERSION_LABELS)), out, "design_ceiling")
    tabs["sensitivity"] = T.write(named(summary(grid, ["method", "version", "workers", "startup_s", "dispatch_s"])), out,
                                  "sensitivity")
    times = times_per_level(runs)
    tabs["times"] = T.write(times.assign(method=times["method"].map(labels)), out, "training_times_per_level")
    figs = figure_speedup(table, figure_ceiling(), out / "f_speedup")

    facts = logged_facts(runs)
    commit, dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain", "--untracked-files=no"))
    (out / "report_parallel.md").write_text(report(tabs, figs, runs_root, commit, dirty, facts))
    (out / "run.json").write_text(json.dumps({"label": LABEL, "commit": commit, "uncommitted_changes": dirty,
                                              "runs": str(runs_root)}, indent=1) + "\n")
    return {"tables": tabs, "figures": figs, "replays": replays}


def logged_facts(runs: list[dict]) -> dict:
    """Numbers of the logs that the report quotes, as (min, max): seconds of the job's process outside trainings and optimizer;
    BSES's number of trainings and optimizer time; how much longer BSES's first training was than the median of its level."""
    inside = [r["meta"]["process_wall_time_s"] - sum(training_times(r)) - r["meta"]["optimizer_time_s"] for r in runs]
    n, opt, warm = [], [], []
    for r in (r for r in runs if r["method"] == BSES):
        t = training_times(r)
        n.append(len(t))
        opt.append(r["meta"]["optimizer_time_s"])
        warm.append(t[0] - float(np.median([x for x, e in zip(t, r["rows"]) if e["fidelity"] == r["rows"][0]["fidelity"]])))
    return {k: (min(v), max(v)) for k, v in (("inside", inside), ("trainings", n), ("optimizer", opt), ("warm_up", warm))}


def headline(speedup: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The rows of the speed-up table that the report leads with (realistic scenario, HEADLINE_WORKERS), and one sentence on BSES strict
    and random search with 4 and 27 workers."""
    t = speedup[(speedup["scenario"] == "realistic") & speedup["workers"].isin(HEADLINE_WORKERS)]

    def say(method: str, version: str) -> str:
        g = t[(t["method"] == method) & (t["version"] == version)].set_index("workers")
        return " and ".join(f"{g.loc[w, 'vs_sequential_median']:.2f} with {w} workers (range {g.loc[w, 'vs_sequential_min']:.2f} to "
                            f"{g.loc[w, 'vs_sequential_max']:.2f})" for w in GRID_WORKERS)
    text = f"BSES strict: {say('BSES', VERSION_LABELS[MAIN_VERSION])}. Random search: {say('Random search', '-')}."
    return t.drop(columns=["scenario", "n"]), text


def report(tabs: dict, figs: list[Path], runs_root, commit: str, dirty: bool, facts: dict) -> str:
    from analysis import tables as T

    su, di = SCENARIOS["realistic"]
    rep, sp = tabs["replay"], tabs["speedup"]
    ints = rep["evaluations_checked"]
    lead, sentence = headline(sp)
    ceil = tabs["ceiling"]
    gens = ceil[(ceil["simulated_over"] == "generations") & (ceil["version"] == VERSION_LABELS[MAIN_VERSION])].set_index("start_level")
    one = sp[(sp["scenario"] == "realistic") & (sp["workers"] == 1) & (sp["version"] != VERSION_LABELS["merged"])].set_index("method")
    md = [
        "# How much faster BSES would run with several workers (exploratory)", "",
        f"**{LABEL}** Made by `python -m exploratory.parallel_check` at commit `{commit}`"
        + (" (with uncommitted changes)" if dirty else "") + f" from `{runs_root}`. Descriptive only, no statistical test.", "",
        "**This is a trace-driven simulation and an idealized upper bound, not a measurement.** No training was run in parallel. The "
        "trainings, their order and their times come from the GPT runs, which used one GPU each and trained one configuration at a time.",
        "", "## Speed-up against the run as logged, realistic scenario", "",
        f"**{sentence}** Medians over the 4 seeds.", "",
        "- `vs_sequential`, the speed-up the paper quotes: minutes of the run as it was logged (its trainings and optimizer time one after "
        "the other, without start-up cost and dispatch delay) / minutes with n workers, for the same seed.",
        "- `speedup`, the second column: minutes with one worker / minutes with n workers in the same scenario; its one worker pays the "
        f"dispatch delay for every training (BSES: {facts['trainings'][0]} to {facts['trainings'][1]}, random search: 50), which the logged "
        "run never paid, so this ratio rewards a method for having many trainings.",
        "- **BSES strict** is the main version: the only one that is implemented and tested bit for bit. **BSES merged** is an untested upper "
        "bound.", "", T.markdown(lead), "",
        f"![speed-up]({figs[0].name})", "",
        "Figure: `vs_sequential` in the realistic scenario, median (line) and range (band) over the 4 seeds, both axes logarithmic. With one "
        f"simulated worker it is below 1 (BSES {one.loc['BSES', 'vs_sequential_median']:.2f}, random search "
        f"{one.loc['Random search', 'vs_sequential_median']:.2f}), because the logged run did not pay the start-up cost and the dispatch "
        f"delay. Horizontal line: the design ceiling of the strict version at start level 0, {figure_ceiling():.3f}; "
        f"{int(gens.loc[0, 'n'])} of the {int(gens['n'].sum())} finished generations started there. It counts steps only, so simulated "
        "speed-ups can lie above it (section \"Design ceiling\").", "",
        "## Assumptions", "",
        "- **One GPU per worker**, all of the same kind (A10G), and a training is as fast next to others as alone.",
        "- **Logged training times:** each training takes its logged `wall_s` (model build, training and half-A evaluation).",
        "- **Ideal scenario:** no start-up cost and no dispatch delay.",
        f"- **Realistic scenario:** each worker pays a start-up cost of {su:g} s once, and each training a dispatch delay of {di:g} s. Both "
        f"values are assumptions. The {su:g} s are about the 20 s of container start assumed before the launch plus the in-process set-up; in these "
        f"runs, the logged process time outside trainings and optimizer is {facts['inside'][0]:.1f} to {facts['inside'][1]:.1f} s.",
        "- **One task with 4 seeds** (the small-GPT case study); nothing is said about other tasks.",
        "- All workers are requested at the beginning, none fails and none is waited for beyond the start-up cost. Moving data to and "
        "from workers costs nothing beyond the dispatch delay.",
        f"- The first training of a BSES run is {facts['warm_up'][0]:.1f} to {facts['warm_up'][1]:.1f} s longer in the log than the median "
        "of its level (GPU warm-up). In the simulation only that training is longer; the warm-up of further workers is not added.",
        f"- The logged optimizer time (`optimizer_time_s`: ask and tell, {facts['optimizer'][0]:.2f} to {facts['optimizer'][1]:.2f} s per BSES "
        "run) is added at every worker count.", "",
        "## What is simulated", "",
        "- **BSES:** the trainings of one rung go to the workers in row order as workers become free; the next rung starts when the "
        "rung's last training ends. Only the trainings of the sequential run are counted, so the last generation is cut at B.",
        "  - *strict* (main version): every rung on its own, the probes too, as `exploratory/bses_batched.py` asks for them.",
        "  - *merged, not tested*: B1's probes run together with the race rung they share a level with (its rows first). It is only "
        "simulated here, no code runs BSES this way, so its numbers are an untested upper bound. Merging is possible because the "
        "probes' points are fixed before that rung starts: BSES draws them right after the start-level rung. Down probes stay "
        "their own rung in both versions.",
        "- **Random search:** its 50 configurations do not depend on results, so a parallel random search makes the same choices. The 50 "
        "trainings go to the workers in order.",
        "- **DEHB and SMAC with Hyperband are not simulated**, because their parallel versions make other decisions than the "
        "sequential runs did; their logged runs do not say what they would have trained.", "",
        "## Replay check", "",
        f"The batched BSES (`exploratory/bses_batched.py`) got the logged values of the 4 GPT runs of BSES. All {int(ints.sum())} requests "
        "(configuration and level) equal the logged evaluations exactly, up to the evaluation that crossed B. `logs_equal`: BSES's behaviour "
        "logs of the finished generations equal the run's `bses_logs.json`.", "", T.markdown(rep), "",
        "## Rung sizes and start levels", "", "Size of each rung of a generation by start level, and how many such rungs each run made. The last "
        "generation of every run is cut at B. Every rung in order: `bses_rungs.csv`.", "", T.markdown(tabs["sizes"]), "",
        "## Design ceiling", "",
        "From the code's constants (NSTART, NPROBE, ETA, down probes) and cost proportional to steps, without data: steps of one "
        "generation on one worker, steps on the waiting chain with unlimited workers, and their ratio. Next to it the simulated speed-up with "
        f"{MANY} workers in the ideal scenario (where both speed-ups are the same): over the finished generations with that start level, "
        "and over the whole runs. In the whole-run rows, the ceiling column is the same step ratio for the rungs the run really made "
        "(median over the runs); the last generation is cut at B, so it lacks part of its waiting chain.", "",
        T.markdown(tabs["ceiling"]), "",
        "The ceiling counts steps only. The logged times are not proportional to steps: every training also has a fixed part (model build "
        "and half-A evaluation), which weighs more in short trainings, and one worker does many of those. The simulated speed-up can "
        "therefore lie above the ceiling. Differences between the trainings of a rung work the other way, because a rung lasts as long as "
        "its longest training.", "", T.markdown(tabs["times"]), "",
        "## Wall-clock time and speed-up, all worker counts and both scenarios", "", "Median, min and max over the 4 seeds. In the ideal "
        "scenario the two speed-ups are the same.", "", T.markdown(sp), "",
        "## Sensitivity to the start-up cost and the dispatch delay", "", T.markdown(tabs["sensitivity"]), ""]
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(RUNS_ROOT))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    r = run(a.runs, a.out)
    print(f"replay: {sum(p['n_checked'] for p in r['replays'])} evaluations of {len(r['replays'])} runs equal; "
          f"wrote {len(r['tables'])} tables and {len(r['figures'])} figure files to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
