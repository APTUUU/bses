"""Runs one job (one task, method, seed and budget) and writes its result file.

The runner owns the loop. It builds a carps Task for the study task, builds the optimizer from
experiments/methods.yaml (carps's own optimizer configs), and repeats ask -> evaluate through the
ledger -> tell until the ledger's total cost reaches B (benchmarks/cost.py; study rule 3). So every
method is stopped by the same rule, charged by the same cost model, and has its incumbent computed the
same way (best full-fidelity value so far).

Result files, under <results_root>/<phase>/<method_id>/<task slug>/seed<seed>/:
- evals.jsonl: one row per evaluation, in order: eval_index, config, fidelity
  (evaluated), fidelity_requested (benchmark units, before snapping), fidelity_optimizer (what the
  optimizer asked for, in its units), cost, cum_cost, value, is_full_fidelity, incumbent_value,
  optimizer_time_s, eval_time_s.
- meta.json: run identity (run_id, phase, task_id, method_id, seed, budget), status ok or failed with
  the error and traceback (study rule 4), counts and totals, timing, peak memory, package versions
  from package metadata (not __version__), the lock file hashes, the git commit, the Modal container id,
  start and end time.
- bses_logs.json (BSES adapter path only): BSES's behavior logs (docs/bses_spec.md section 9) and the
  adapter's level map, settings, snaps and repairs (bses_carps/adapter.py::behaviour_logs); written for
  failed runs too, up to the failure.
- log.txt: the job's stdout and stderr (Modal keeps logs for one day only).
- DONE: written last, for ok, exhausted and failed runs alike. A job whose DONE exists is skipped.
Status: ok (the ledger reached B), exhausted (the optimizer's ask() reported that it has no new
configuration before B; the run ends normally, stop_reason says why, and the analysis holds the
incumbent flat up to B), failed (an error; study rule 4).
test_value is not written here: the optimizer never reads test metrics (study rule 5); analysis/
adds it after the run.

Guards:
- Test-list tasks run only when BSES_TEST_PHASE_ALLOWED=1, which the launcher sets only after the tag
  v1.0-freeze exists (study rule 2).
- Stand-in mode (experiments/pipeline_check.py): for the test-only families PD1,
  JAHS-Bench-201 and BoLT, the objective is replaced by random numbers. The real search space,
  fidelity mapping and ledger are used, and the benchmark itself is never built or queried.

Guards for reused containers. Every job runs in its own child process
(execute_job), so it gets a fresh interpreter, a fresh optimizer and task object, its own benchmark server
(BoLT, JAHS-Bench-201) and its own output folder, and a crash ends only that job. All seeds are set
explicitly: the job's seed goes to the search space, the optimizer and the benchmark, to Python's and
numpy's global generators (seed_globals), and to Python's hash seed (child_env; SMAC's local search
iterates over a set of configurations, whose order follows the hash seed, so without it two runs of the
same SMAC job differ). Timing is the child's own wall and CPU time.

Usage (one job; the Modal functions call this in a subprocess):
    python -m experiments.runner --job '{"phase": ..., ...}' --results-root DIR --data-root DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from importlib.metadata import distributions
from pathlib import Path
from typing import Any, Callable

import yaml

from experiments.cpu_env import CPU_ENV, numpy_dispatch

ROOT = Path(__file__).resolve().parents[1]
TASK_FILES = {"dev": ROOT / "experiments" / "tasks" / "dev.yaml", "test": ROOT / "experiments" / "tasks" / "test.yaml"}
METHODS_FILE = ROOT / "experiments" / "methods.yaml"
SETTINGS_FILE = ROOT / "experiments" / "sensitivity.yaml"
LOCK_FILES = {"main": "main.lock", "llm": "llm.lock", "jahs": "jahs.lock",
              "o1": "o1.lock"}  # o1: the GPT case study (case_study/), its own GPU image
SERVER_GROUPS = ("llm", "jahs")  # groups whose benchmark runs in a second environment (a server subprocess)
STANDIN_BENCHMARKS = ("pd1", "jahs_bench_201", "bolt")
TEST_PHASE_ENV = "BSES_TEST_PHASE_ALLOWED"


def exhaustion_exceptions() -> tuple[type[BaseException], ...]:
    """Exceptions with which an optimizer's ask() says it has no new configuration.
    Only SMAC defines one among the packages; the BSES adapter path has its own.
    Only raised by ask() do they count: the same exception from an evaluation is a failure."""
    from smac.main.exceptions import ConfigurationSpaceExhaustedException

    from bses_carps.adapter import SearchSpaceExhausted
    return (ConfigurationSpaceExhaustedException, SearchSpaceExhausted)


# ---------------------------------------------------------------------------------------------
# Tasks, methods, identity
# ---------------------------------------------------------------------------------------------
def load_tasks() -> dict[str, tuple[str, dict]]:
    """task id -> (list name, entry), for the ready tasks of both lists."""
    out = {}
    for name, path in TASK_FILES.items():
        for t in yaml.safe_load(path.read_text())["tasks"]:
            if t["id"] in out:
                raise ValueError(f"task {t['id']} appears twice")
            out[t["id"]] = (name, t)
    return out


def lookup_task(task_id: str) -> tuple[str, dict]:
    """(list name, entry) of a task: the study's task lists, or a task of the GPT case study, whose
    ids start with "o1/" and whose entries are defined in case_study/task.py under the list name "o1"."""
    if task_id.startswith("o1/"):
        from case_study.task import lookup
        return "o1", lookup(task_id)
    return load_tasks()[task_id]


def load_methods() -> dict:
    return yaml.safe_load(METHODS_FILE.read_text())


def load_settings() -> dict:
    """The BSES development settings of experiments/sensitivity.yaml (spec section 7): id -> entry."""
    return (yaml.safe_load(SETTINGS_FILE.read_text()) or {}).get("settings") or {}


def method_spec(method_id: str) -> dict:
    """The full entry of a method: from methods.yaml, or a development setting from sensitivity.yaml.

    A methods.yaml entry with `base: <method id>` takes its base's settings and updates them with its
    own (the ablation variants are written relative to `bses`, spec section 8). A sensitivity.yaml
    setting runs BSES through the adapter with the settings listed (all others at bses/defaults.py)."""
    methods = load_methods()["methods"]
    settings = load_settings()
    if method_id in methods and method_id in settings:
        raise ValueError(f"method id {method_id} is in both methods.yaml and sensitivity.yaml")
    if method_id in settings:
        s = settings[method_id]
        return {"label": s["label"], "kind": "bses_adapter", "inner": "bses", "fidelity": "multi",
                "settings": dict(s.get("settings") or {}), "phases": ["dev"]}
    m = dict(methods[method_id])
    if "base" in m:
        base = method_spec(m["base"])
        if base["kind"] != "bses_adapter" or m.get("kind", base["kind"]) != "bses_adapter":
            raise ValueError(f"{method_id}: `base` is only for BSES variants")
        m = {**base, **m, "settings": {**base.get("settings", {}), **(m.get("settings") or {})}}
    return m


def task_slug(task_id: str) -> str:
    return task_id.replace("/", "__")


def job_dir(results_root: str | Path, job: dict) -> Path:
    return Path(results_root) / job["phase"] / job["method_id"] / task_slug(job["task_id"]) / f"seed{job['seed']}"


def job_id(job: dict) -> str:
    key = json.dumps([job["phase"], job["task_id"], job["method_id"], int(job["seed"]), float(job["budget"])])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def run_id(job: dict, code_commit: str | None) -> str:
    """A hash of the identity plus the code tag (here the git commit)."""
    key = json.dumps([job_id(job), code_commit])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def image_group(benchmark: str) -> str:
    return {"bolt": "llm", "jahs_bench_201": "jahs", "o1_gpt": "o1"}.get(benchmark, "main")


# ---------------------------------------------------------------------------------------------
# The study task: search space, fidelity, objective
# ---------------------------------------------------------------------------------------------
@dataclass
class StudyTask:
    entry: dict
    spec: Any  # benchmarks.cost.FidelitySpec
    opt_fidelity: Any  # benchmarks.fidelity_map.OptimizerFidelity
    configspace: Any
    objective: Callable[[Any, float, int], float]  # (config, evaluated fidelity, eval index) -> value
    close: Callable[[], None] = lambda: None
    info: dict = field(default_factory=dict)
    snap_log: list | None = None


def carps_task_config(override: str) -> dict:
    import carps

    group, name = override.removeprefix("+").split("=")
    path = Path(carps.__file__).parent / "configs" / group / f"{name}.yaml"
    return yaml.safe_load(path.read_text())["task"]


def search_space(entry: dict):
    """The search space the optimizers see, built without touching the benchmark."""
    from ConfigSpace import ConfigurationSpace

    b = entry["benchmark"]
    if entry.get("carps_override"):
        t = carps_task_config(entry["carps_override"])
        return ConfigurationSpace.from_serialized_dict(t["input_space"]["configuration_space"]["d"])
    if b == "bolt":
        from benchmarks.bolt import configspace
        return configspace()
    if b == "jahs_bench_201":
        from benchmarks.jahs import configspace
        return configspace()
    if b == "hpo_rl_bench":
        from benchmarks.hporlbench import GRID, THIRD
        from ConfigSpace import OrdinalHyperparameter

        algo = entry["algorithm"]
        cs = ConfigurationSpace(name=f"hpo_rl_bench/{algo}/{entry['environment']}")
        for name in ("lr", "gamma", THIRD[algo]):
            cs.add(OrdinalHyperparameter(name, list(GRID[algo][name])))
        return cs
    if b == "o1_gpt":  # GPT case study (case_study/task.py)
        from case_study.task import configspace
        return configspace(entry)
    raise ValueError(f"no search space for task {entry['id']}")


def standin_objective(seed: int) -> Callable[[Any, float, int], float]:
    import numpy as np

    def f(config, fidelity, i):
        return float(np.random.default_rng([int(seed), int(i), 7]).random())
    return f


def build_study_task(entry: dict, data_root: str | Path | None, seed: int, *, standin: bool = False) -> StudyTask:
    from benchmarks.cost import FidelitySpec
    from benchmarks.fidelity_map import OptimizerFidelity

    spec = FidelitySpec.from_task(entry)
    opt = OptimizerFidelity(spec)
    b = entry["benchmark"]
    cs = search_space(entry)
    cs.seed(seed)
    if standin:
        if b not in STANDIN_BENCHMARKS:
            raise ValueError(f"stand-in mode is only for {STANDIN_BENCHMARKS}, not {b}")
        obj = standin_objective(seed)
        if b == "bolt":  # exercise the noise-seed rule too; the seed is recorded, nothing is queried
            from benchmarks.bolt import noise_seed
            inner = obj

            def obj(config, fidelity, i):  # noqa: F811
                noise_seed(seed, i)
                return inner(config, fidelity, i)
        return StudyTask(entry, spec, opt, cs, obj, info={"standin": True})

    data_root = Path(data_root) if data_root is not None else Path(os.environ["CARPS_TASK_DATA_DIR"])
    if b == "yahpo":
        from carps.objective_functions.yahpo import YahpoObjectiveFunction
        from carps.utils.trials import TrialInfo

        of = carps_task_config(entry["carps_override"])["objective_function"]
        fn = YahpoObjectiveFunction(bench=of["bench"], instance=str(of["instance"]), metric=list(of["metric"]),
                                    budget_type=of["budget_type"], yahpo_data_path=str(data_root / "yahpo_data"),
                                    seed=seed)
        return StudyTask(entry, spec, opt, cs,
                         lambda c, f, i: float(fn.evaluate(TrialInfo(config=c, budget=f, seed=seed)).cost))
    if b == "pd1":
        from carps.objective_functions.mfpbench import MFPBenchObjectiveFunction
        from carps.utils.trials import TrialInfo

        of = carps_task_config(entry["carps_override"])["objective_function"]
        fn = MFPBenchObjectiveFunction(benchmark_name=of["benchmark_name"], metric=list(of["metric"]),
                                       benchmark=of["benchmark"], budget_type=of["budget_type"], prior=None,
                                       perturb_prior=None,
                                       benchmark_kwargs={"datadir": str(data_root / "MFPBench")})
        return StudyTask(entry, spec, opt, cs,
                         lambda c, f, i: float(fn.evaluate(TrialInfo(config=c, budget=f, seed=seed)).cost))
    if b == "hpo_rl_bench":
        from benchmarks.hporlbench import CACHE_SUBDIR, HPORLBenchTask

        t0 = time.perf_counter()
        rl = HPORLBenchTask(entry["algorithm"], entry["environment"], data_root / "hpo_rl_bench",
                            cache_root=data_root / CACHE_SUBDIR)
        return StudyTask(entry, spec, opt, cs, lambda c, f, i: rl.evaluate(c, f),
                         info={"load_time_s": time.perf_counter() - t0}, snap_log=rl.snap_log)
    if b == "bolt":
        from benchmarks.bolt import BoLTTask, noise_seed

        t = BoLTTask(entry["variant"], data_root)
        info = {"server": t.start()}
        return StudyTask(entry, spec, opt, cs, lambda c, f, i: t.evaluate(c, f, noise_seed(seed, i)),
                         close=t.close, info=info)
    if b == "jahs_bench_201":
        from benchmarks.jahs import JAHSTask

        t = JAHSTask(entry["jahs_task"], data_root)
        info = {"server": t.start()}
        return StudyTask(entry, spec, opt, cs, lambda c, f, i: t.evaluate(c, f), close=t.close, info=info)
    if b == "o1_gpt":  # GPT case study: real training on the device (case_study/task.py); seed from (seed, i)
        from case_study.task import O1Task

        t = O1Task(entry, data_root, seed)
        return StudyTask(entry, spec, opt, cs, lambda c, f, i: t.evaluate(c, f, i), info=t.info)
    raise ValueError(f"unknown benchmark {b}")


# ---------------------------------------------------------------------------------------------
# carps task and optimizer
# ---------------------------------------------------------------------------------------------
def carps_task(st: StudyTask, seed: int, budget: float):
    from carps.objective_functions.objective_function import ObjectiveFunction
    from carps.utils.task import FidelitySpace, InputSpace, OptimizationResources, OutputSpace, Task, TaskMetadata

    class LedgerObjective(ObjectiveFunction):
        """Gives carps optimizers the search space. Evaluations never go through carps: the runner
        sends them through the ledger."""

        def __init__(self, cs):
            super().__init__()
            self._cs = cs

        @property
        def configspace(self):
            return self._cs

        def _evaluate(self, trial_info):
            raise RuntimeError("evaluations go through the ledger in experiments/runner.py")

    fs = FidelitySpace(is_multifidelity=True, fidelity_type=st.spec.name, min_fidelity=st.opt_fidelity.min,
                       max_fidelity=st.opt_fidelity.max)
    return Task(name=st.entry["id"], seed=seed, objective_function=LedgerObjective(st.configspace),
                input_space=InputSpace(configuration_space=st.configspace, fidelity_space=fs),
                output_space=OutputSpace(n_objectives=1, objectives=("value",)),
                optimization_resources=OptimizationResources(n_trials=int(budget), n_workers=1),
                metadata=TaskMetadata())


def _carps_optimizer_cfg(rel: str) -> dict:
    """Load a carps optimizer config, with its `defaults: [base]` merged in (the Hydra rule)."""
    import carps
    from omegaconf import OmegaConf

    base_dir = Path(carps.__file__).parent / "configs" / "optimizer"
    path = base_dir / rel
    raw = OmegaConf.load(path)
    merged = OmegaConf.create({})
    for d in raw.get("defaults", []):
        if d == "_self_":
            continue
        merged = OmegaConf.merge(merged, _carps_optimizer_cfg(str(Path(rel).parent / f"{d}.yaml")))
    body = OmegaConf.create({k: v for k, v in raw.items() if k != "defaults"})
    return OmegaConf.merge(merged, body)


def build_optimizer(method_id: str, task, st: StudyTask, seed: int, budget: float, workdir: Path):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    m = method_spec(method_id)
    if m["kind"] == "bses_adapter":
        from bses_carps.adapter import BSESAdapter
        from bses_carps.encoding import check_no_listed_fidelity
        check_no_listed_fidelity(st.entry)
        return BSESAdapter(task, fidelity=st.spec, inner=m["inner"], seed=seed, budget=budget,
                           settings=m.get("settings"))
    if m["kind"] != "carps":
        raise ValueError(f"unknown method kind {m['kind']}")
    cfg = _carps_optimizer_cfg(m["carps_config"])
    if m.get("overrides"):
        cfg = OmegaConf.merge(cfg, OmegaConf.create(m["overrides"]))
    fs = task.input_space.fidelity_space
    context = OmegaConf.create({
        "seed": seed, "outdir": str(workdir),
        "task": {"optimization_resources": {"n_trials": int(budget)},
                 "output_space": {"objectives": list(task.output_space.objectives)},
                 "input_space": {"fidelity_space": {"min_fidelity": fs.min_fidelity,
                                                    "max_fidelity": fs.max_fidelity}}},
    })
    full = OmegaConf.merge(context, cfg)
    OmegaConf.resolve(full)
    return instantiate(full.optimizer)(task=task, loggers=[])


# ---------------------------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------------------------
def _jsonable(v):
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def run_loop(st: StudyTask, method_id: str, seed: int, budget: float, workdir: Path, rows: list,
             max_evals: int | None = None, progress: Callable[[str], None] | None = None,
             holder: dict | None = None) -> dict:
    """Runs until the ledger stops (or max_evals, pipeline check only). Appends one row per evaluation
    to `rows` as it goes, so a failure keeps the rows before it. Returns a summary. If `holder` is given,
    holder["optimizer"] is set as soon as the optimizer exists (so its logs can be saved after a failure)."""
    from ConfigSpace.util import deactivate_inactive_hyperparameters
    from carps.utils.trials import TrialValue

    from benchmarks.cost import Ledger

    t_setup = time.perf_counter()
    task = carps_task(st, seed, budget)
    opt = build_optimizer(method_id, task, st, seed, budget, workdir)
    if holder is not None:
        holder["optimizer"] = opt
    if opt.solver is None:
        opt.setup_optimizer()
    setup_s = time.perf_counter() - t_setup
    benchmark_units = getattr(opt, "fidelity_units", "optimizer") == "benchmark"
    ledger = Ledger(st.spec, budget)
    opt_max = st.opt_fidelity.max
    opt_time_total = eval_time_total = 0.0
    stop_reason = "budget"
    exhausted_types = exhaustion_exceptions()
    while not ledger.exhausted and (max_evals is None or len(ledger.records) < max_evals):
        t0 = time.perf_counter()
        try:
            ti = opt.ask()
        except exhausted_types as e:
            opt_time_total += time.perf_counter() - t0
            stop_reason = f"search space exhausted: {type(e).__name__}: {e}".rstrip(": ")
            break
        t_ask = time.perf_counter() - t0
        requested_opt = ti.budget if ti.budget is not None else (st.spec.max if benchmark_units else opt_max)
        requested = requested_opt if benchmark_units else st.opt_fidelity.to_benchmark(requested_opt)
        config = deactivate_inactive_hyperparameters(dict(ti.config), st.configspace)
        config.check_valid_configuration()
        i = len(ledger.records)
        t1 = time.perf_counter()
        rec = ledger.evaluate(lambda c, f: st.objective(c, f, i), config, requested)
        t_eval = time.perf_counter() - t1
        tv = TrialValue(cost=rec.value, time=t_eval,
                        additional_info={"cost": rec.cost, "fidelity": rec.fidelity})
        t2 = time.perf_counter()
        opt.tell(ti, tv)
        t_opt = t_ask + time.perf_counter() - t2
        opt_time_total += t_opt
        eval_time_total += t_eval
        rows.append({
            "eval_index": rec.eval_index,
            "config": {k: _jsonable(v) for k, v in dict(config).items()},
            "fidelity": rec.fidelity, "fidelity_requested": rec.fidelity_requested,
            "fidelity_optimizer": float(requested_opt),
            "cost": rec.cost, "cum_cost": rec.cum_cost, "value": rec.value,
            "is_full_fidelity": rec.is_full_fidelity, "incumbent_value": rec.incumbent_value,
            "optimizer_time_s": t_opt, "eval_time_s": t_eval,
        })
        if progress and (i + 1) % 25 == 0:
            progress(f"eval {i + 1}: cum_cost {rec.cum_cost:.3f} incumbent {rec.incumbent_value}")
    if stop_reason == "budget" and not ledger.exhausted:
        stop_reason = f"max_evals {max_evals} (pipeline check)"
    return {"n_evals": len(ledger.records), "total_cost": ledger.total_cost, "budget_reached": ledger.exhausted,
            "search_space_exhausted": stop_reason.startswith("search space exhausted"), "stop_reason": stop_reason,
            "incumbent_value": ledger.incumbent_value,
            "incumbent_config": ({k: _jsonable(v) for k, v in dict(ledger.incumbent_config).items()}
                                 if ledger.incumbent_config is not None else None),
            "optimizer_setup_s": setup_s, "optimizer_time_s": opt_time_total, "eval_time_s": eval_time_total,
            "n_full_fidelity_evals": sum(r["is_full_fidelity"] for r in rows)}


# ---------------------------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------------------------
def package_versions(python: str | None = None) -> dict[str, str]:
    """All installed distributions, from package metadata (not __version__). With `python`, the
    versions of another environment (the llm or jahs group of a benchmark server)."""
    if python is None:
        return {d.metadata["Name"].lower(): d.version for d in distributions()}
    code = ("import json; from importlib.metadata import distributions; "
            "print(json.dumps({d.metadata['Name'].lower(): d.version for d in distributions()}))")
    out = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def hardware_info() -> dict[str, Any]:
    """CPU model, the OpenBLAS kernels in use, numpy's SIMD dispatch and the CPU environment variables
    of experiments/cpu_env.py. OPENBLAS_CORETYPE=Prescott and numpy without AVX-512 are set everywhere, so
    results are bit-identical on any machine.
    Never raises: a problem is recorded instead."""
    info: dict[str, Any] = {"blas_env": {k: os.environ.get(k) for k in CPU_ENV}}
    try:
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        fields = {k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in first.splitlines() if ":" in ln)}
    except OSError:
        fields = {}
    model = fields.get("model name")
    import platform
    info["cpu_model"] = model or platform.processor() or platform.machine()
    # Modal's sandbox reports the model name as "unknown"; vendor, family and model number still identify
    # the CPU type, and the ISA flags decide which kernels a library may pick
    info["cpu_id"] = {k: fields.get(f) for k, f in (("vendor", "vendor_id"), ("family", "cpu family"),
                                                     ("model_number", "model"), ("stepping", "stepping"))}
    flags = set(fields.get("flags", "").split())
    info["cpu_isa"] = [f for f in ("avx2", "fma", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile", "avx_vnni")
                       if f in flags]
    try:
        import numpy  # noqa: F401  (load numpy's and SciPy's OpenBLAS so threadpoolctl sees them)
        import scipy.linalg  # noqa: F401
        from threadpoolctl import threadpool_info
        info["openblas"] = [{k: i.get(k) for k in ("prefix", "version", "architecture", "num_threads")}
                            for i in threadpool_info() if i.get("internal_api") == "openblas"]
    except Exception as e:  # recorded, never fatal
        info["openblas"] = f"unavailable: {type(e).__name__}: {e}"
    # numpy's SIMD dispatch targets in use (no AVX-512 under NPY_DISABLE_CPU_FEATURES)
    info["numpy_dispatch"] = numpy_dispatch()
    return info


def lock_hashes(group: str) -> dict[str, str]:
    req = ROOT / "requirements"
    names = ["main"] + ([group] if group != "main" else [])
    return {LOCK_FILES[n]: hashlib.sha256((req / LOCK_FILES[n]).read_bytes()).hexdigest() for n in names}


def _maxrss_mb(who) -> float:
    return resource.getrusage(who).ru_maxrss / 1024  # Linux: kilobytes


def seed_globals(seed: int) -> None:
    """Python's and numpy's global generators. No method is known to use them; set so that none can
    depend on an unseeded one."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def child_env(job: dict) -> dict[str, str]:
    """The job process's environment: Python's hash seed is the job's seed (it can only be set before
    the interpreter starts)."""
    return {**os.environ, "PYTHONHASHSEED": str(int(job["seed"]))}


# ---------------------------------------------------------------------------------------------
# One job, in this process (writes evals.jsonl and meta.json, not DONE)
# ---------------------------------------------------------------------------------------------
def run_job_inprocess(job: dict, results_root: str | Path, data_root: str | Path | None, *,
                      standin: bool = False, max_evals: int | None = None) -> dict:
    out = job_dir(results_root, job)
    out.mkdir(parents=True, exist_ok=True)
    task_list, entry = lookup_task(job["task_id"])
    seed, budget = int(job["seed"]), float(job["budget"])
    meta: dict[str, Any] = {
        "job_id": job_id(job), "run_id": run_id(job, job.get("code_commit")),
        "phase": job["phase"], "task_id": job["task_id"], "task_list": task_list, "method_id": job["method_id"],
        "seed": seed, "budget": budget, "benchmark": entry["benchmark"], "group": image_group(entry["benchmark"]),
        "standin": standin, "max_evals": max_evals,
        "code_commit": job.get("code_commit"), "code_dirty": job.get("code_dirty"),
        "modal_container_id": os.environ.get("MODAL_TASK_ID"),
        "container_job_index": job.get("container_job_index"),  # 1 = the container's first job
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version,
        **hardware_info(),
    }
    rows: list[dict] = []
    t0 = time.perf_counter()
    st = None
    holder: dict = {}
    try:
        seed_globals(seed)
        if task_list == "test" and not standin and os.environ.get(TEST_PHASE_ENV) != "1":
            raise PermissionError("test tasks run only after the tag v1.0-freeze (study rule 2)")
        if entry["status"] != "ready":
            raise ValueError(f"task {entry['id']} is not ready")
        meta["lock_sha256"] = lock_hashes(meta["group"])
        meta["packages"] = package_versions()
        if meta["group"] in SERVER_GROUPS and not standin:
            env = {"llm": "BSES_LLM_PYTHON", "jahs": "BSES_JAHS_PYTHON"}[meta["group"]]
            meta["packages_server"] = package_versions(os.environ[env])
            meta["numpy_dispatch_server"] = numpy_dispatch(os.environ[env])
        tb = time.perf_counter()
        st = build_study_task(entry, data_root, seed, standin=standin)
        meta["task_build_s"] = time.perf_counter() - tb
        meta["task_info"] = st.info
        with tempfile.TemporaryDirectory(prefix="bses_opt_") as wd:
            meta.update(run_loop(st, job["method_id"], seed, budget, Path(wd), rows, max_evals=max_evals,
                                 progress=lambda s: print(s, flush=True), holder=holder))
        if st.snap_log:
            meta["snaps"] = st.snap_log
        # the optimizer ran out of new configurations before B: a normal end, not a failure
        meta["status"] = "exhausted" if meta["search_space_exhausted"] else "ok"
        meta["error"] = None
    except Exception as e:  # saved, never hidden (study rule 4)
        meta["status"] = "failed"
        meta["error"] = f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()
        meta["n_evals"] = len(rows)
        print(meta["traceback"], file=sys.stderr, flush=True)
    finally:
        if st is not None:
            try:
                st.close()
            except Exception as e:  # recorded; the run's own status stays as it was
                meta["close_error"] = f"{type(e).__name__}: {e}"
    opt = holder.get("optimizer")
    if opt is not None and hasattr(opt, "behaviour_logs"):
        try:  # BSES's behavior logs (spec section 9), for failed runs too
            logs = opt.behaviour_logs(snaps=st.snap_log if st is not None else None)
            (out / "bses_logs.json").write_text(json.dumps(logs, allow_nan=False))
            meta["bses_cpu_time_s"] = logs.get("cpu_time")
        except Exception as e:  # recorded; the run's own status stays as it was
            meta["bses_logs_error"] = f"{type(e).__name__}: {e}"
    meta["wall_time_s"] = time.perf_counter() - t0
    meta["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta["peak_rss_mb_self"] = _maxrss_mb(resource.RUSAGE_SELF)
    meta["peak_rss_mb_children"] = _maxrss_mb(resource.RUSAGE_CHILDREN)
    with open(out / "evals.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ---------------------------------------------------------------------------------------------
# One job, in a child process (what the Modal functions call)
# ---------------------------------------------------------------------------------------------
def execute_job(job: dict, results_root: str | Path, data_root: str | Path | None, *,
                timeout_s: float = 4 * 3600 - 300) -> dict:
    """Skip if DONE exists; else run the job in a child process (fresh interpreter, so peak memory is
    the job's own), add the child's peak memory and wall time to meta.json, and write DONE.
    If the child dies without writing meta.json (crash, out of memory, timeout), a failed meta.json is
    written with the exit code and the log tail."""
    out = job_dir(results_root, job)
    done = out / "DONE"
    if done.exists():
        if not job.get("rerun_failed"):
            return {"skipped": True, **json.loads((out / "meta.json").read_text())}
        prev = json.loads((out / "meta.json").read_text())
        if prev.get("status") != "failed":
            return {"skipped": True, **prev}
        k = 1
        while out.with_name(f"{out.name}.failed_attempt{k}").exists():
            k += 1
        out.rename(out.with_name(f"{out.name}.failed_attempt{k}"))  # kept, never deleted (rule 4)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "evals.jsonl"):
        (out / name).unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "experiments.runner", "--job", json.dumps(job),
           "--results-root", str(results_root)] + (["--data-root", str(data_root)] if data_root else [])
    t0 = time.perf_counter()
    with open(out / "log.txt", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=child_env(job))
        deadline = time.time() + timeout_s
        status = ru = None
        while True:
            pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid:
                break
            if time.time() > deadline:
                proc.kill()
                _, status, ru = os.wait4(proc.pid, 0)
                break
            time.sleep(0.2)
    wall = time.perf_counter() - t0
    code = os.waitstatus_to_exitcode(status)
    meta_path = out / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        tail = (out / "log.txt").read_text(errors="replace")[-4000:]
        meta = {"job_id": job_id(job), "run_id": run_id(job, job.get("code_commit")), "phase": job["phase"],
                "task_id": job["task_id"], "method_id": job["method_id"], "seed": job["seed"],
                "budget": job["budget"], "code_commit": job.get("code_commit"), "status": "failed",
                "error": f"child process ended with exit code {code} before writing meta.json"
                         + (" (timeout)" if time.time() > deadline else ""), "log_tail": tail,
                "modal_container_id": os.environ.get("MODAL_TASK_ID"),
                "container_job_index": job.get("container_job_index")}
        if not (out / "evals.jsonl").exists():
            (out / "evals.jsonl").write_text("")
    meta["exit_code"] = code
    meta["process_wall_time_s"] = wall
    meta["process_cpu_time_s"] = ru.ru_utime + ru.ru_stime  # the child and every process it waited for
    meta["peak_rss_mb"] = ru.ru_maxrss / 1024  # the child and every process it waited for (servers)
    meta_path.write_text(json.dumps(meta, indent=1))
    done.write_text(meta["status"] + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="the job as JSON")
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--standin", action="store_true", help="pipeline check: random objective (PD1, JAHS, BoLT)")
    ap.add_argument("--max-evals", type=int, default=None, help="pipeline check only")
    args = ap.parse_args(argv)
    meta = run_job_inprocess(json.loads(args.job), args.results_root, args.data_root,
                             standin=args.standin, max_evals=args.max_evals)
    print(json.dumps({k: meta.get(k) for k in ("status", "error", "n_evals", "total_cost", "incumbent_value",
                                               "wall_time_s")}))
    return 0 if meta["status"] in ("ok", "exhausted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
