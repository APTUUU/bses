"""Compare the cross-CPU check of the benchmark servers.

Input: <folder>/{bolt,jahs,yahpo,pd1}_<i>.json from experiments/modal_app.py::cross_cpu_check (each one
container: the first load check again, plus its CPU), and the first load checks themselves (their CPU was
not recorded): results/inputs/load_check/{bolt,jahs}.json, and for YAHPO (dev tasks only) and PD1
(its test tasks, the rule 2 exception) the matching part of results/inputs/load_check/yahpo_pd1_rl.json.

Checks:
1. Every container asked exactly the queries of the first load check: the same configuration per task (CONFIG_SEED 2026),
   the same fidelities and (BoLT) noise seed. Nothing else may have been sent (study rule 2).
2. Every value (lowest, highest, and the five determinism values per fidelity) is compared bit for bit
   (float.hex) across all containers and with the first load check, grouped by CPU type (model name and ISA flags).

Usage: python -m experiments.cross_cpu [results/cross_cpu] [--out results/cross_cpu/summary.json]
(compares every benchmark that has files in the folder)
Only search values are read (no test metric; study rule 5).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST_CHECK = {"bolt": ROOT / "results" / "inputs" / "load_check" / "bolt.json",
               "jahs": ROOT / "results" / "inputs" / "load_check" / "jahs.json",
               "yahpo": ROOT / "results" / "inputs" / "load_check" / "yahpo_pd1_rl.json",
               "pd1": ROOT / "results" / "inputs" / "load_check" / "yahpo_pd1_rl.json"}
# the part of a load check file that belongs to each check: (task id prefix, phase); None = the whole file
FIRST_CHECK_PART = {"bolt": None, "jahs": None, "yahpo": ("yahpo/", "dev"), "pd1": ("pd1/", "test")}


def first_check_reference(name: str) -> dict:
    """The first load check of this benchmark, cut to the tasks the cross-CPU check asks (only ok tasks of
    the current task lists: PD1 UniRef50 failed in it and was removed)."""
    ref = json.loads(FIRST_CHECK[name].read_text())
    part = FIRST_CHECK_PART[name]
    if part:
        prefix, phase = part
        ref["results"] = [r for r in ref["results"] if r["task_id"].startswith(prefix) and r["phase"] == phase
                          and r["status"] == "ok"]
    return ref


def values(result: dict) -> dict[tuple, float]:
    """(task, query) -> value for every value a load check returned."""
    out = {}
    for r in result["results"]:
        if r["status"] != "ok":
            continue
        t = r["task_id"]
        for label in ("lowest", "highest"):
            out[(t, label, str(r[label]["fidelity"]))] = r[label]["value"]
        for fid, d in r.get("determinism", {}).items():  # only the BoLT and JAHS servers have one
            if fid == "identical":
                continue
            for k, v in enumerate(d["same_server"]):
                out[(t, f"determinism_same_server_{k}", fid)] = v
            out[(t, "determinism_fresh_server", fid)] = d["fresh_server"]
    return out


def queries(result: dict) -> dict[str, tuple]:
    return {r["task_id"]: (json.dumps(r["config"], sort_keys=True), r.get("noise_seed"),
                           r["lowest"]["fidelity"], r["highest"]["fidelity"]) for r in result["results"]
            if r["status"] == "ok"}


def cpu_type(result: dict) -> str:
    cpu = result.get("meta", {}).get("cpu")
    if not cpu:
        return "first load check (CPU not recorded)"
    # Modal's sandbox reports the model name as "unknown": vendor, family and model number identify the type
    return (f"{cpu.get('vendor')} family {cpu.get('family')} model {cpu.get('model_number')} "
            f"({cpu.get('model')}) [{' '.join(cpu.get('isa', []))}]")


def compare(name: str, runs: list[dict], first_check: dict) -> dict:
    ref_q = queries(first_check)
    problems = []
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        if "error" in r:
            problems.append(f"container failed: {r['error']}")
            continue
        failed = [x for x in r["results"] if x["status"] != "ok"]
        if failed:
            problems.append(f"{len(failed)} tasks failed: {[x.get('error') for x in failed]}")
        if queries(r) != ref_q:
            problems.append("queries differ from the first load check")
        by_type[cpu_type(r)].append(r)
    all_runs = [first_check] + [r for rs in by_type.values() for r in rs]
    keys = sorted(values(first_check))
    table = {}
    n_diff = 0
    for k in keys:
        hexes = {}
        for label, rs in [("first load check (CPU not recorded)", [first_check])] + sorted(by_type.items()):
            vs = sorted({float(values(r)[k]).hex() for r in rs if k in values(r)})
            hexes[label] = vs
        distinct = sorted({h for vs in hexes.values() for h in vs})
        if len(distinct) > 1:
            n_diff += 1
        table[" | ".join(k)] = {"distinct_values": [float.fromhex(h) for h in distinct],
                                "bit_identical": len(distinct) == 1, "by_cpu_type": hexes}
    return {"benchmark": name, "n_containers": len(runs), "cpu_types": {t: len(rs) for t, rs in by_type.items()},
            "n_cpu_types": len(by_type), "n_values_compared": len(keys), "n_values_not_identical": n_diff,
            "all_bit_identical": n_diff == 0 and not problems and len(all_runs) > 1, "problems": problems,
            "values": table}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT / "results" / "cross_cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    summary = {}
    for name in FIRST_CHECK:
        files = sorted(args.folder.glob(f"{name}_*.json"))
        if not files:
            continue
        runs = [json.loads(p.read_text()) for p in files]
        summary[name] = compare(name, runs, first_check_reference(name))
        s = summary[name]
        print(f"{name}: {s['n_containers']} containers, CPU types {s['cpu_types']}; "
              f"{s['n_values_compared']} values, {s['n_values_not_identical']} not bit-identical; "
              f"problems: {s['problems'] or 'none'}")
    out = args.out or args.folder / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"-> {out}")
    ok = all(not s["problems"] for s in summary.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
