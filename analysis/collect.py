"""Reads the result files of a phase.

Layout written by experiments/runner.py: <results_root>/<phase>/<method>/<task slug>/seed<n>/{meta.json,
evals.jsonl, bses_logs.json, log.txt, DONE}. Folders named seed<n>.failed_attempt<k> are earlier failed attempts of a
relaunched job (study rule 4): they are listed separately, never mixed into the results.

`load_runs` is what analysis/run.py uses. A phase holds up to 13,160 runs of a few hundred evaluations, so each run
is reduced while it is read, to what the analysis needs:
- `changes`: every change of the incumbent, as (cumulative cost, search value, configuration). An incumbent is the
  configuration with the lowest full-fidelity search value so far; of two equal values the earlier one stays, as in
  benchmarks/cost.py. Every incumbent curve follows from this list, whatever value it is drawn with;
- the lowest and highest full-fidelity search value, the evaluation that crosses B included;
- `problems`: whatever does not add up inside the run (checks of protocol section 3).
`load_phase` returns the evaluations themselves.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import pandas as pd

from analysis import guard, parallel

RUN_FIELDS = ("job_id", "run_id", "phase", "task_id", "method_id", "seed", "budget", "benchmark", "group",
              "status", "error", "stop_reason", "n_evals", "n_full_fidelity_evals", "total_cost", "incumbent_value",
              "optimizer_setup_s", "optimizer_time_s", "eval_time_s", "task_build_s", "wall_time_s",
              "process_wall_time_s", "peak_rss_mb", "code_commit", "modal_container_id", "start_time", "end_time")
MORE_FIELDS = ("code_dirty", "standin", "max_evals", "python_hash_seed", "process_cpu_time_s", "bses_cpu_time_s")


def config_key(config: dict) -> str:
    """One string per configuration, the same whatever the order of its entries."""
    return json.dumps(config, sort_keys=True)


# ---- one run --------------------------------------------------------------------------------------

def reduce_run(meta: dict, rows: list[dict], fidelity_max: float) -> dict:
    """The incumbent changes, the full-fidelity extremes and the problems of one run (see the module docstring)."""
    problems: list[str] = []
    budget, status = float(meta["budget"]), meta["status"]
    changes: list[tuple[float, float, dict]] = []
    best, prev_stored, spent, prev_cum = None, None, 0.0, 0.0
    lo, hi = math.inf, -math.inf
    for i, r in enumerate(rows):
        if r["eval_index"] != i:
            problems.append(f"row {i} has eval_index {r['eval_index']}")
        spent += r["cost"]
        if not (r["cost"] > 0 and r["cum_cost"] > prev_cum and abs(r["cum_cost"] - spent) < 1e-6):
            problems.append(f"row {i}: cumulative cost {r['cum_cost']} does not follow from the costs")
        # The ledger adds exact fractions, the file stores floats: a total 1e-15 below B is stored as B, and the ledger
        # rightly allowed one more evaluation (Hyperband levels like 0.3333333333333333). So a stored B is summed exactly.
        if prev_cum > budget or (prev_cum == budget and sum(Fraction(x["cost"]) for x in rows[:i]) >= Fraction(budget)):
            problems.append(f"row {i} was evaluated after B was reached")
        prev_cum = r["cum_cost"]
        full = r["fidelity"] == fidelity_max
        if full != r["is_full_fidelity"]:
            problems.append(f"row {i}: is_full_fidelity {r['is_full_fidelity']} at fidelity {r['fidelity']}")
        if full:
            v = r["value"]
            lo, hi = min(lo, v), max(hi, v)
            if best is None or v < best:
                best = v
                changes.append((r["cum_cost"], v, r["config"]))
        stored = r["incumbent_value"]
        if stored != best:
            problems.append(f"row {i}: stored incumbent {stored}, recomputed {best}")
        if prev_stored is not None and (stored is None or stored > prev_stored):
            problems.append(f"row {i}: the stored incumbent gets worse, {prev_stored} to {stored}")
        prev_stored = stored
    if meta.get("n_evals") != len(rows):
        problems.append(f"{len(rows)} rows, meta.json says {meta.get('n_evals')}")
    if status == "ok" and prev_cum < budget:
        problems.append(f"status ok, but the run ended at cost {prev_cum} < B = {budget:g}")
    if status == "exhausted" and prev_cum >= budget:
        problems.append("status exhausted, but the run reached B")
    if status in ("ok", "exhausted"):  # a failed run has no stored summary
        if meta["incumbent_value"] != best:
            problems.append(f"meta.json incumbent {meta['incumbent_value']}, recomputed {best}")
        if meta["incumbent_config"] != (changes[-1][2] if changes else None):
            problems.append("meta.json incumbent_config is not the recomputed incumbent")
        if abs(meta["total_cost"] - prev_cum) > 1e-9:
            problems.append(f"meta.json total_cost {meta['total_cost']}, last row {prev_cum}")
    return {"changes": changes, "full_min": lo if changes else None, "full_max": hi if changes else None,
            "problems": problems}


def _read(d: Path, job: dict, fidelity_max: float, keep_full: bool, keep_behaviour: bool) -> dict:
    """One job of the list: its metadata fields and reduced evaluations; status "missing" without a DONE file."""
    base = {k: job[k] for k in ("job_id", "task_id", "method_id", "seed", "budget", "benchmark")}
    if not (d / "DONE").exists():
        return {**base, "status": "missing", "changes": [], "full_min": None, "full_max": None, "problems": [],
                "found": base}
    meta = json.loads((d / "meta.json").read_text())
    rows = [json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()]
    out = {**{k: meta.get(k) for k in RUN_FIELDS + MORE_FIELDS}, **base,
           "found": {k: meta.get(k) for k in base}, **reduce_run(meta, rows, fidelity_max)}
    server = (meta.get("task_info") or {}).get("server") or {}
    out["server_metrics"] = server.get("metrics")
    if keep_full:  # BoLT: every configuration evaluated at full fidelity (bounds of the scoring value)
        full = {config_key(r["config"]): r["config"] for r in rows if r["is_full_fidelity"]}
        out["full_configs"] = list(full.values())
    if keep_behaviour:
        logs = json.loads((d / "bses_logs.json").read_text())
        out["behaviour"] = {"level_fidelity": logs["level_fidelity"], "diversity_log": logs["diversity_log"],
                            "h2_log": logs["h2_log"],
                            "spent": [(r["cum_cost"], r["fidelity"], r["cost"]) for r in rows]}
    return out


# ---- a phase --------------------------------------------------------------------------------------

def load_runs(results_root: str | Path, phase: str, jobs: list[dict], tasks: dict[str, dict],
              behaviour: tuple[str, tuple[str, ...]] | None = None) -> pd.DataFrame:
    """One row per job of the list, in the list's order. behaviour: (method id, tasks) whose behavior logs are kept."""
    from experiments.runner import job_dir

    guard.check(phase)
    args = []
    for j in jobs:
        keep_b = behaviour is not None and j["method_id"] == behaviour[0] and j["task_id"] in behaviour[1]
        args.append((job_dir(results_root, j), j, float(tasks[j["task_id"]]["fidelity_max"]),
                     j["benchmark"] == "bolt", keep_b))
    return pd.DataFrame(parallel.starmap(_read, args, chunksize=50))


def unlisted_folders(results_root: str | Path, phase: str, jobs: list[dict]) -> tuple[list[str], list[dict]]:
    """(result folders that belong to no job of the list, earlier failed attempts of relaunched jobs)."""
    from experiments.runner import job_dir

    guard.check(phase)
    root = Path(results_root) / phase
    known = {job_dir(results_root, j) for j in jobs}
    extra, attempts = [], []
    for d in sorted(root.glob("*/*/seed*")):
        if ".failed_attempt" in d.name:
            meta = json.loads((d / "meta.json").read_text())
            attempts.append({k: meta.get(k) for k in ("task_id", "method_id", "seed", "status", "error")})
        elif d not in known:
            extra.append(str(d.relative_to(root)))
    return extra, attempts


def load_phase(results_root: str | Path, phase: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """(runs, evals, failed_attempts). runs: one row per finished job (DONE present); evals: one row
    per evaluation with the run's identity columns."""
    guard.check(phase)
    root = Path(results_root) / phase
    runs, evals, attempts = [], [], []
    for meta_path in sorted(root.glob("*/*/seed*/meta.json")):
        d = meta_path.parent
        meta = json.loads(meta_path.read_text())
        if ".failed_attempt" in d.name:
            attempts.append({k: meta.get(k) for k in RUN_FIELDS} | {"folder": str(d)})
            continue
        if not (d / "DONE").exists():
            continue
        runs.append({k: meta.get(k) for k in RUN_FIELDS})
        lines = (d / "evals.jsonl").read_text().splitlines()
        for line in lines:
            r = json.loads(line)
            r.pop("config", None)
            evals.append({"task_id": meta["task_id"], "method_id": meta["method_id"], "seed": meta["seed"], **r})
    return pd.DataFrame(runs), pd.DataFrame(evals), attempts
