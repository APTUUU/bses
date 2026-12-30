"""Pipeline check for the test-only families PD1, JAHS-Bench-201 and BoLT.

These families have no development task, so the pilot cannot exercise them, and before the freeze no
method may query them (study rule 2; the first load check was the only exception). This check runs
every method through the full runner path (experiments/runner.py: carps task, optimizer from
methods.yaml, fidelity mapping, ledger, result files) for a few evaluations, with a stand-in objective
that returns random numbers. The real search space, fidelity range and mapping are used; the benchmark
itself is never built, started or queried.

For each run it checks: status ok; every evaluated fidelity is allowed and charged by benchmarks/cost.py;
the cost-scale conversion for BoLT (benchmarks/fidelity_map.py); BoLT model size only at 0 or 1; every
recorded configuration valid in the task's space.

Usage: python -m experiments.pipeline_check [--max-evals 30] [--out results/pipeline_check] [--methods ...]
BSES: python -m experiments.pipeline_check --methods bses --max-evals 0 --out results/pipeline_check_bses
(to B, so every level, B1 move and the H2 endgame are exercised; still no real query).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.cost import FidelitySpec
from benchmarks.fidelity_map import OptimizerFidelity
from experiments.runner import (ROOT, STANDIN_BENCHMARKS, job_dir, load_methods, load_tasks, method_spec,
                                run_job_inprocess, search_space)

PHASE = "pipeline_check"


def check_run(entry: dict, meta: dict, rows: list[dict]) -> list[str]:
    problems = []
    if meta["status"] != "ok":
        return [f"status {meta['status']}: {meta.get('error')}"]
    spec = FidelitySpec.from_task(entry)
    opt = OptimizerFidelity(spec)
    cs = search_space(entry)
    for r in rows:
        if r["fidelity"] != spec.evaluated(r["fidelity_requested"]):
            problems.append(f"eval {r['eval_index']}: evaluated {r['fidelity']} != snap of {r['fidelity_requested']}")
        if abs(r["cost"] - float(spec.cost(r["fidelity"]))) > 1e-12:
            problems.append(f"eval {r['eval_index']}: cost {r['cost']} != cost model {float(spec.cost(r['fidelity']))}")
        bses_path = method_spec(meta["method_id"])["kind"] == "bses_adapter"  # asks in benchmark units
        if bses_path and r["fidelity_optimizer"] != r["fidelity_requested"]:
            problems.append(f"eval {r['eval_index']}: BSES path asked {r['fidelity_optimizer']}, requested {r['fidelity_requested']}")
        if not bses_path and r["fidelity_requested"] != opt.to_benchmark(r["fidelity_optimizer"]):
            problems.append(f"eval {r['eval_index']}: conversion of {r['fidelity_optimizer']} gave {r['fidelity_requested']}")
        if entry["benchmark"] == "bolt" and spec.name == "model_size" and r["fidelity"] not in (0, 1):
            problems.append(f"eval {r['eval_index']}: model size {r['fidelity']}")
        try:
            from ConfigSpace import Configuration
            Configuration(cs, values=r["config"]).check_valid_configuration()
        except Exception as e:
            problems.append(f"eval {r['eval_index']}: invalid configuration ({e})")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-evals", type=int, default=30, help="0: no limit, the run goes to B")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / PHASE)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    args = ap.parse_args(argv)

    methods = args.methods or [m for m, s in load_methods()["methods"].items() if "pilot" in s["phases"]]
    tasks = [(tid, e) for tid, (lst, e) in load_tasks().items()
             if e["benchmark"] in STANDIN_BENCHMARKS and e["status"] == "ready" and (args.tasks is None or tid in args.tasks)]
    summary = []
    n_bad = 0
    for tid, entry in tasks:
        for m in methods:
            job = {"phase": PHASE, "task_id": tid, "method_id": m, "seed": 0, "budget": 50}
            meta = run_job_inprocess(job, args.out, None, standin=True, max_evals=args.max_evals or None)
            rows = [json.loads(line) for line in (job_dir(args.out, job) / "evals.jsonl").read_text().splitlines()]
            problems = check_run(entry, meta, rows)
            n_bad += bool(problems)
            fids = Counter((r["fidelity_optimizer"], r["fidelity"]) for r in rows)
            summary.append({"task_id": tid, "method_id": m, "status": meta["status"], "n_evals": len(rows),
                            "total_cost": meta.get("total_cost"), "problems": problems,
                            "optimizer_time_s": meta.get("optimizer_time_s"),
                            "bses_cpu_time_s": meta.get("bses_cpu_time_s"),
                            "levels_evaluated": dict(sorted(Counter(r["fidelity"] for r in rows).items())),
                            "fidelities_optimizer_to_evaluated": {f"{a:g}->{b:g}": n for (a, b), n in sorted(fids.items())}})
            print(f"{tid:36s} {m:14s} {meta['status']:6s} n={len(rows):3d} "
                  f"{'OK' if not problems else problems[:2]}  {summary[-1]['fidelities_optimizer_to_evaluated']}",
                  flush=True)
    out = args.out / "summary.json"
    out.write_text(json.dumps({"max_evals": args.max_evals, "n_runs": len(summary), "n_with_problems": n_bad,
                               "runs": summary}, indent=1))
    print(f"{len(summary)} runs, {n_bad} with problems -> {out}")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
