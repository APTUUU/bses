"""The new versions of PSO and DE, given to the study's runner (POST HOC).

experiments/runner.py runs each job in a child process, `python -m experiments.runner`. `execute_job` here is the runner's own function
with one difference: the child is `python -m post_hoc.population_check.child`. The child adds the entries of methods.yaml (this folder) to
the runner's list of methods in memory, runs the job with the runner's own code, and then writes population.json next to the result: what
Nevergrad's optimizer object says about its population. Loop, ledger, seeds and result files are the runner's.
"""
from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path
from unittest import mock

import yaml

from experiments import runner

HERE = Path(__file__).resolve().parent
PHASE, REPRO = "population_check", "population_check_repro"
CHILD = "post_hoc.population_check.child"
POPULATION = {"pso_pop10": 10, "de_pop10": 10, "pso_pop40": 40, "de_pop30": 30}


def own_methods() -> dict[str, dict]:
    return yaml.safe_load((HERE / "methods.yaml").read_text())["methods"]


def defaults(phase: str) -> dict[str, str]:
    """new version -> the test method it is compared with, for one phase of this check."""
    return {m: s["default"] for m, s in own_methods().items() if phase in s["phases"]}


def jobs(phase: str, tasks: list[str] | None = None, seeds: list[int] | None = None) -> list[dict]:
    """The jobs of the test phase of `pso` and `de`, with the new version in place of the default one: same tasks, seeds, budget, image and memory."""
    from experiments import manifest

    out = []
    stored = manifest.read("test")
    for new, old in defaults(phase).items():
        for j in stored:
            if j["method_id"] == old and (tasks is None or j["task_id"] in tasks) and (seeds is None or j["seed"] in seeds):
                k = {**j, "phase": phase, "method_id": new}
                out.append({**k, "job_id": runner.job_id(k)})
    if len({j["job_id"] for j in out}) != len(out):
        raise RuntimeError("two jobs have the same id")
    return out


# ---- in the child process ---------------------------------------------------------------------------------------------

def install() -> list:
    """Adds the versions to the runner's methods and ConfPSO to carps's configurable Nevergrad optimizers, in this process only.
    Returns a list that receives every optimizer the runner builds."""
    import carps.optimizers.nevergrad as wrapper
    import nevergrad as ng

    wrapper.ext_opts["ConfPSO"] = ng.families.ConfPSO
    load, build, built = runner.load_methods, runner.build_optimizer, []

    def load_methods() -> dict:
        d, own = load(), own_methods()
        if both := set(d["methods"]) & set(own):
            raise ValueError(f"already in experiments/methods.yaml: {both}")
        return {**d, "methods": {**d["methods"], **own}}

    def build_optimizer(*args, **kwargs):
        built.append(build(*args, **kwargs))
        return built[-1]

    runner.load_methods, runner.build_optimizer = load_methods, build_optimizer
    return built


def population_report(opt) -> dict:
    """What the optimizer object says after the run. Nevergrad counts a sampled configuration as generation 0; every later one has a parent."""
    s = opt.solver
    asked = [param for param, _ in opt.history.values()]  # in the order they were asked for
    return {"optimizer": type(s).__name__, "population_size": s.llambda, "popsize_setting": s._config.popsize, "population_at_end": len(s.population),
            "configured": repr(s._config), "budget": s.budget, "num_workers": s.num_workers, "generation": [p.generation for p in asked],
            "random_start": [p.generation == 0 and p.heritage["lineage"] == p.uid for p in asked]}


def child(argv: list[str]) -> int:
    built = install()
    code = runner.main(argv)
    job, root = json.loads(argv[argv.index("--job") + 1]), argv[argv.index("--results-root") + 1]
    if len(built) == 1 and built[0].solver is not None:  # else the run failed before its optimizer was ready; meta.json has the error
        (runner.job_dir(root, job) / "population.json").write_text(json.dumps(population_report(built[0])) + "\n")
    return code


# ---- in the parent process --------------------------------------------------------------------------------------------

def _popen(cmd: list[str], **kwargs):
    if cmd[1:3] != ["-m", "experiments.runner"]:
        raise RuntimeError(f"not the runner's child process: {cmd[:4]}")
    return subprocess.Popen([cmd[0], "-m", CHILD, *cmd[3:]], **kwargs)


def execute_job(job: dict, results_root, data_root) -> dict:
    """experiments.runner.execute_job (skip if done, time limit, failure record, DONE marker) with the child of this folder."""
    if job["phase"] not in (PHASE, REPRO) or job["method_id"] not in defaults(job["phase"]):
        raise ValueError(f"not a job of this check: {job['phase']}, {job['method_id']}")
    shim = types.SimpleNamespace(Popen=_popen, STDOUT=subprocess.STDOUT, run=subprocess.run)
    with mock.patch.object(runner, "subprocess", shim):
        return runner.execute_job(job, results_root, data_root)
