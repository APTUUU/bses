"""Load check.

For every ready task of the chosen benchmark in experiments/tasks/{dev,test}.yaml: sample ONE random
configuration from the carps search space (the space the optimizers see) and evaluate it at the
lowest and the highest fidelity. On test tasks this is the only allowed evaluation before the
freeze (study rule 2), so the script never evaluates a second configuration.

Only the search metric is read (the value an optimizer would see); no test metric (rule 5).

Usage (from the repository root; on Modal through experiments/modal_app.py::load_check):
    CARPS_TASK_DATA_DIR=$PWD/data/carps_task_data \
    python -m experiments.load_check --phase dev test --benchmark yahpo [pd1 hpo_rl_bench] \
        [--data-root DIR] [--scenarios a b] --out FILE.json

--data-root is the folder that holds yahpo_data/, MFPBench/pd1/ and hpo_rl_bench/ (default:
$CARPS_TASK_DATA_DIR). Failures are kept in the output with their error text (rule 4); the exit code
is 1 if any task failed.

- yahpo, and pd1 tasks with a carps override: the carps objective function and carps search space.
- pd1 without a carps override (no task uses this path since UniRef50 was removed): mfpbench queried directly, the way
  carps's MFPBenchObjectiveFunction does (query at int(fidelity), metric from the result).
- hpo_rl_bench: benchmarks/hporlbench.py, search value only (seeds 0-2; scoring seeds never read).
- bolt, jahs_bench_201: the subprocess servers (benchmarks/bolt.py, benchmarks/jahs.py),
  run inside their Modal images. Search values only: BoLT's noisy value (noise seed CONFIG_SEED; the
  noiseless scoring value is not read), JAHS's valid-acc (the server never loads test-acc). Plus a
  determinism check: the same query (same configuration, fidelity and noise seed) is asked twice in one
  server and once more in a freshly started server; all three values must be identical, else the task
  fails. It is still the one configuration of rule 2. BoLT also checks the package's own cost against
  benchmarks/cost.py.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SEED = 2026  # seed for the one random configuration of each task


def carps_task_config(override: str) -> dict:
    import carps

    group, name = override.removeprefix("+").split("=")
    path = Path(carps.__file__).parent / "configs" / group / f"{name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)["task"]


def check_yahpo_task(task: dict, data_root: Path) -> dict:
    from ConfigSpace import ConfigurationSpace
    from carps.objective_functions.yahpo import YahpoObjectiveFunction
    from carps.utils.trials import TrialInfo

    t = carps_task_config(task["carps_override"])
    of = t["objective_function"]
    cs = ConfigurationSpace.from_serialized_dict(t["input_space"]["configuration_space"]["d"])
    cs.seed(CONFIG_SEED)
    config = cs.sample_configuration()
    fn = YahpoObjectiveFunction(
        bench=of["bench"],
        instance=str(of["instance"]),
        metric=list(of["metric"]),
        budget_type=of["budget_type"],
        yahpo_data_path=str(data_root / "yahpo_data"),
        seed=1,
    )
    out = {"config": {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in dict(config).items()}}
    for label, fid in (("lowest", task["fidelity_min"]), ("highest", task["fidelity_max"])):
        t0 = time.perf_counter()
        tv = fn.evaluate(TrialInfo(config=config, budget=fid, seed=1))
        out[label] = {"fidelity": fid, "value": float(tv.cost), "eval_time_s": time.perf_counter() - t0}
    return out


def check_pd1_task(task: dict, data_root: Path) -> dict:
    from ConfigSpace import ConfigurationSpace

    if task.get("carps_override"):
        from carps.objective_functions.mfpbench import MFPBenchObjectiveFunction
        from carps.utils.trials import TrialInfo

        t = carps_task_config(task["carps_override"])
        of = t["objective_function"]
        cs = ConfigurationSpace.from_serialized_dict(t["input_space"]["configuration_space"]["d"])
        fn = MFPBenchObjectiveFunction(
            benchmark_name=of["benchmark_name"], metric=list(of["metric"]), benchmark=of["benchmark"],
            budget_type=of["budget_type"], prior=None, perturb_prior=None,
            benchmark_kwargs={"datadir": str(data_root / "MFPBench")},
        )

        def query(config, fid):
            return float(fn.evaluate(TrialInfo(config=config, budget=fid, seed=1)).cost)
    else:
        import mfpbench

        bench = mfpbench.get(task["mfpbench_name"], datadir=data_root / "MFPBench" / "pd1")
        cs = bench.space

        def query(config, fid):
            return float(bench.query(dict(config), at=int(fid)).as_dict()[task["metric"]])

    cs.seed(CONFIG_SEED)
    config = cs.sample_configuration()
    out = {"config": {k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in dict(config).items()}}
    for label, fid in (("lowest", task["fidelity_min"]), ("highest", task["fidelity_max"])):
        t0 = time.perf_counter()
        out[label] = {"fidelity": fid, "value": query(config, fid), "eval_time_s": time.perf_counter() - t0}
    return out


def check_rl_task(task: dict, data_root: Path) -> dict:
    from benchmarks.hporlbench import HPORLBenchTask

    t0 = time.perf_counter()
    rl = HPORLBenchTask(task["algorithm"], task["environment"], data_root / "hpo_rl_bench")
    load_s = time.perf_counter() - t0
    cs = rl.configspace
    cs.seed(CONFIG_SEED)
    config = dict(cs.sample_configuration())
    out = {"config": {k: (v.item() if hasattr(v, "item") else v) for k, v in config.items()},
           "load_time_s": load_s}
    for label, fid in (("lowest", task["fidelity_min"]), ("highest", task["fidelity_max"])):
        t0 = time.perf_counter()
        out[label] = {"fidelity": fid, "value": rl.evaluate(config, fid), "eval_time_s": time.perf_counter() - t0}
    out["snaps"] = rl.snap_log
    return out


def _determinism(query, config, fidelities, start, stop) -> dict:
    """Ask each (config, fidelity) twice in one server and once in a fresh one; all must be equal."""
    out = {}
    start()
    try:
        first = {f: query(config, f) for f in fidelities}
        second = {f: query(config, f) for f in fidelities}
    finally:
        stop()
    start()
    try:
        fresh = {f: query(config, f) for f in fidelities}
    finally:
        stop()
    for f in fidelities:
        vals = [first[f]["value"], second[f]["value"], fresh[f]["value"]]
        out[str(f)] = {"same_server": vals[:2], "fresh_server": vals[2], "identical": len(set(vals)) == 1}
    out["identical"] = all(v["identical"] for k, v in out.items() if k != "identical")
    if not out["identical"]:
        raise AssertionError(f"same query gave different values: {out}")
    return out


def check_bolt_task(task: dict, data_root: Path) -> dict:
    from benchmarks.bolt import BoLTTask
    from benchmarks.cost import FidelitySpec

    spec = FidelitySpec.from_task(task)
    t = BoLTTask(task["variant"], data_root)
    cs = t.configspace
    cs.seed(CONFIG_SEED)
    config = dict(cs.sample_configuration())
    out = {"config": {k: (v.item() if hasattr(v, "item") else v) for k, v in config.items()},
           "noise_seed": CONFIG_SEED}
    t0 = time.perf_counter()
    out["server_info"] = t.start()
    out["server_start_s"] = time.perf_counter() - t0
    try:
        for label, fid in (("lowest", task["fidelity_min"]), ("highest", task["fidelity_max"])):
            t0 = time.perf_counter()
            r = t.query(config, spec.evaluated(fid), CONFIG_SEED)
            ledger_cost = float(spec.cost(spec.evaluated(fid)))
            out[label] = {"fidelity": fid, "value": r["value"], "eval_time_s": time.perf_counter() - t0,
                          "package_cost": r["cost"], "ledger_cost": ledger_cost}
            if abs(r["cost"] - ledger_cost) > 1e-12:
                raise AssertionError(f"package cost {r['cost']} != ledger cost {ledger_cost} at fidelity {fid}")
    finally:
        t.close()
    fids = [spec.evaluated(task["fidelity_min"]), spec.evaluated(task["fidelity_max"])]
    out["determinism"] = _determinism(lambda c, f: t.query(c, f, CONFIG_SEED), config, fids, t.start, t.close)
    return out


def check_jahs_task(task: dict, data_root: Path) -> dict:
    from benchmarks.jahs import JAHSTask

    t = JAHSTask(task["jahs_task"], data_root)
    cs = t.configspace
    cs.seed(CONFIG_SEED)
    config = dict(cs.sample_configuration())
    out = {"config": {k: (v.item() if hasattr(v, "item") else v) for k, v in config.items()}}
    t0 = time.perf_counter()
    out["server_info"] = t.start()
    out["server_start_s"] = time.perf_counter() - t0
    try:
        for label, fid in (("lowest", task["fidelity_min"]), ("highest", task["fidelity_max"])):
            t0 = time.perf_counter()
            out[label] = {"fidelity": fid, "value": t.evaluate(config, fid), "eval_time_s": time.perf_counter() - t0}
    finally:
        t.close()
    fids = [task["fidelity_min"], task["fidelity_max"]]
    out["determinism"] = _determinism(lambda c, f: {"value": t.evaluate(c, f)}, config, fids, t.start, t.close)
    return out


CHECKS = {"yahpo": check_yahpo_task, "pd1": check_pd1_task, "hpo_rl_bench": check_rl_task,
          "bolt": check_bolt_task, "jahs_bench_201": check_jahs_task}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", choices=["dev", "test"], required=True)
    ap.add_argument("--benchmark", nargs="+", default=["yahpo"], choices=sorted(CHECKS))
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--scenarios", nargs="*", default=None, help="only these YAHPO scenarios")
    ap.add_argument("--exclude-scenarios", nargs="*", default=[], help="skip these YAHPO scenarios")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    data_root = (args.data_root or Path(os.environ["CARPS_TASK_DATA_DIR"])).resolve()
    results = []
    for phase in args.phase:
        tasks = yaml.safe_load((ROOT / "experiments" / "tasks" / f"{phase}.yaml").read_text())["tasks"]
        for task in tasks:
            if task["status"] != "ready" or task["benchmark"] not in args.benchmark:
                continue
            if args.scenarios is not None and task.get("scenario") not in args.scenarios:
                continue
            if task.get("scenario") in args.exclude_scenarios:
                continue
            row = {"phase": phase, "task_id": task["id"]}
            try:
                row.update(CHECKS[task["benchmark"]](task, data_root))
                row["status"] = "ok"
            except Exception as e:  # kept, never hidden (study rule 4)
                row["status"] = "failed"
                row["error"] = f"{type(e).__name__}: {e}"
                row["traceback"] = traceback.format_exc()
            results.append(row)
            msg = row.get("error", "") if row["status"] == "failed" else (
                f"low {row['lowest']['value']:.4f}  high {row['highest']['value']:.4f}")
            print(f"{phase:4s} {task['id']:40s} {row['status']:6s} {msg}", flush=True)

    meta = {
        "data_root": str(data_root),
        "config_seed": CONFIG_SEED,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("carps", "yahpo-gym", "configspace", "onnxruntime", "numpy",
                                             "mf-prior-bench", "xgboost-cpu")},
        "argv": sys.argv[1:] if argv is None else argv,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    n_fail = sum(r["status"] != "ok" for r in results)
    print(f"{len(results)} tasks, {n_fail} failed -> {args.out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
