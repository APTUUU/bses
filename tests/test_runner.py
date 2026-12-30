"""The runner (experiments/runner.py): the checks that must pass before any launch.

Real-benchmark tests use the YAHPO data on the laptop (data/carps_task_data/yahpo_data, development
tasks only) and are skipped if it is missing. Test-only families run only in stand-in mode.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cost import FidelitySpec
from bses_carps.encoding import Encoder, fidelity_levels
from experiments import runner
from experiments.runner import job_dir, load_methods, load_tasks, run_job_inprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "carps_task_data"
METHODS = [m for m, s in load_methods()["methods"].items() if "pilot" in s["phases"]]
REPL_TASK = "yahpo/rbv2_rpart/1468/repl"
CONDITIONAL_TASK = "yahpo/rbv2_super/29/trainsize"
TIMING = ("optimizer_time_s", "eval_time_s")


def needs_yahpo(task_id):
    """Skip the test if the YAHPO scenario of its task is not in data/carps_task_data/yahpo_data."""
    scenario = task_id.split("/")[1]
    return pytest.mark.skipif(not (DATA / "yahpo_data" / scenario).exists(), reason=f"no local YAHPO data for the scenario {scenario}")


def _run(tmp, task, method, seed=0, budget=8, standin=False, max_evals=None, phase="t"):
    job = {"phase": phase, "task_id": task, "method_id": method, "seed": seed, "budget": budget}
    meta = run_job_inprocess(job, tmp, DATA, standin=standin, max_evals=max_evals)
    rows = [json.loads(line) for line in (job_dir(tmp, job) / "evals.jsonl").read_text().splitlines()]
    return meta, rows


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


@needs_yahpo(REPL_TASK)
@pytest.mark.parametrize("method", METHODS)
def test_same_job_twice_gives_identical_results(tmp_path, method):
    m1, r1 = _run(tmp_path / "a", REPL_TASK, method)
    m2, r2 = _run(tmp_path / "b", REPL_TASK, method)
    assert m1["status"] == m2["status"] == "ok", (m1.get("error"), m2.get("error"))
    assert _strip(r1) == _strip(r2)
    assert m1["incumbent_value"] == m2["incumbent_value"]
    _, r3 = _run(tmp_path / "c", REPL_TASK, method, seed=1)
    assert _strip(r3) != _strip(r1)  # the seed reaches the optimizer


@needs_yahpo(REPL_TASK)
@pytest.mark.parametrize("method", METHODS)
def test_budget_cost_and_incumbent_rules(tmp_path, method):
    budget = 8
    meta, rows = _run(tmp_path, REPL_TASK, method, budget=budget)
    assert meta["status"] == "ok", meta.get("error")
    spec = FidelitySpec.from_task(load_tasks()[REPL_TASK][1])
    total = Fraction(0)
    best = None
    for r in rows:
        assert r["fidelity"] == spec.evaluated(r["fidelity_requested"])
        assert Fraction(r["cost"]) == Fraction(float(spec.cost(r["fidelity"])))
        total += Fraction(spec.cost(r["fidelity"]))
        assert r["cum_cost"] == pytest.approx(float(total), abs=1e-12)
        if r["is_full_fidelity"] and (best is None or r["value"] < best):
            best = r["value"]
        assert r["incumbent_value"] == best  # best full-fidelity value so far
    incs = [r["incumbent_value"] for r in rows if r["incumbent_value"] is not None]
    assert all(b <= a for a, b in zip(incs, incs[1:]))  # never gets worse
    assert rows[-1]["cum_cost"] >= budget  # stops only at B ...
    assert rows[-2]["cum_cost"] < budget  # ... and at the first evaluation that reaches it
    assert rows[-1]["cum_cost"] - rows[-1]["cost"] < budget  # exceeds B by less than one evaluation
    assert meta["n_evals"] == len(rows) and meta["budget_reached"] and meta["stop_reason"] == "budget"
    if load_methods()["methods"][method]["fidelity"] == "full":
        assert all(r["is_full_fidelity"] for r in rows)


@needs_yahpo(CONDITIONAL_TASK)
@pytest.mark.parametrize("method", METHODS)
def test_every_configuration_valid_in_conditional_space(tmp_path, method):
    from ConfigSpace import Configuration

    meta, rows = _run(tmp_path, CONDITIONAL_TASK, method, budget=3)
    assert meta["status"] == "ok", meta.get("error")
    cs = runner.search_space(load_tasks()[CONDITIONAL_TASK][1])
    assert cs.conditions  # the 38-dimensional pipeline space has conditions
    for r in rows:
        Configuration(cs, values=r["config"]).check_valid_configuration()


def test_failed_run_saved_with_its_error(tmp_path, monkeypatch):
    def failing(seed):
        def f(config, fidelity, i):
            if i == 3:
                raise RuntimeError("benchmark exploded")
            return 0.1 * i
        return f

    monkeypatch.setattr(runner, "standin_objective", failing)
    meta, rows = _run(tmp_path, "pd1/translatewmt_xformer_64", "random_search", standin=True)
    assert meta["status"] == "failed"
    assert meta["error"] == "RuntimeError: benchmark exploded" and "Traceback" in meta["traceback"]
    assert len(rows) == 3 and meta["n_evals"] == 3  # the evaluations before the failure are kept


def test_non_finite_value_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "standin_objective", lambda seed: (lambda c, f, i: float("nan") if i == 2 else 0.0))
    meta, rows = _run(tmp_path, "pd1/translatewmt_xformer_64", "tpe", standin=True)
    assert meta["status"] == "failed" and "non-finite" in meta["error"] and len(rows) == 2


def test_test_tasks_refused_before_the_freeze(tmp_path, monkeypatch):
    monkeypatch.delenv(runner.TEST_PHASE_ENV, raising=False)
    built = []
    monkeypatch.setattr(runner, "build_study_task", lambda *a, **k: built.append(1))
    meta, rows = _run(tmp_path, "bolt/qwen3_8b_lora/tokens", "random_search")
    assert meta["status"] == "failed" and meta["error"].startswith("PermissionError")
    assert rows == [] and built == []  # refused before any benchmark is built


def test_standin_only_for_test_only_families(tmp_path):
    meta, _ = _run(tmp_path, REPL_TASK, "random_search", standin=True)
    assert meta["status"] == "failed" and "stand-in" in meta["error"]


@pytest.mark.parametrize("method, allowed", [("dehb", {1.0}), ("smac_mf", {1.0}), ("hyperband", {1.0}),
                                             ("bses_dummy", {0.0, 1.0})])
def test_bolt_model_size_through_runner(tmp_path, method, allowed):
    meta, rows = _run(tmp_path, "bolt/qwen3_8b_lora/model_size", method, standin=True, max_evals=20)
    assert meta["status"] == "ok", meta.get("error")
    assert {r["fidelity"] for r in rows} <= allowed
    for r in rows:
        assert r["cost"] == pytest.approx(0.53 + 0.47 * r["fidelity"])


def test_bolt_tokens_through_runner_charges_the_optimizers_cost(tmp_path):
    meta, rows = _run(tmp_path, "bolt/qwen3_8b_lora/tokens", "dehb", standin=True, max_evals=30)
    assert meta["status"] == "ok", meta.get("error")
    assert {round(r["fidelity_optimizer"], 6) for r in rows} == {0.111111, 0.333333, 1.0}
    for r in rows:
        assert r["cost"] == pytest.approx(r["fidelity_optimizer"], abs=1e-12)


@needs_yahpo(REPL_TASK)
def test_execute_job_writes_done_skips_and_keeps_failed_attempts(tmp_path):
    job = {"phase": "t", "task_id": REPL_TASK, "method_id": "random_search", "seed": 0, "budget": 3,
           "code_commit": "abc"}
    meta = runner.execute_job(job, tmp_path, DATA)
    out = job_dir(tmp_path, job)
    assert meta["status"] == "ok" and (out / "DONE").read_text() == "ok\n"
    assert meta["exit_code"] == 0 and meta["peak_rss_mb"] > 50 and meta["n_evals"] == 3
    assert meta["packages"]["carps"] == "1.1.0" and set(meta["lock_sha256"]) == {"main.lock"}
    assert meta["run_id"] == runner.run_id(job, "abc") and (out / "log.txt").exists()
    again = runner.execute_job(job, tmp_path, DATA)
    assert again["skipped"]
    # a failed run is relaunched only on request, with unchanged settings, and the failed attempt is kept
    m = json.loads((out / "meta.json").read_text())
    m["status"] = "failed"
    (out / "meta.json").write_text(json.dumps(m))
    assert runner.execute_job(job, tmp_path, DATA)["skipped"]
    rerun = runner.execute_job({**job, "rerun_failed": True}, tmp_path, DATA)
    assert rerun["status"] == "ok" and not rerun.get("skipped")
    kept = out.with_name(out.name + ".failed_attempt1")
    assert json.loads((kept / "meta.json").read_text())["status"] == "failed"


# ---------------------------------------------------------------------------------------------
# BSES adapter path: levels and encoding (docs/bses_spec.md sections 2 and 3)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spec, expected", [
    (FidelitySpec("repl", 1, 10, integer=True), {1: 1, 2: 3, 3: 10}),
    (FidelitySpec("epoch", 1, 52, integer=True), {0: 2, 1: 6, 2: 17, 3: 52}),
    (FidelitySpec("eval_index", 1, 100, integer=True), {0: 4, 1: 11, 2: 33, 3: 100}),
    (FidelitySpec("model_size", 0, 1, integer=True, benchmark="bolt"), {2: 0, 3: 1}),
    (FidelitySpec("trainsize", 0.03, 1.0, integer=False), {0: 1 / 27, 1: 1 / 9, 2: 1 / 3, 3: 1.0}),
])
def test_fidelity_levels(spec, expected):
    assert fidelity_levels(spec) == pytest.approx(expected)
    assert list(fidelity_levels(spec)) == list(expected)


def test_encoder_decodes_valid_configurations_in_every_family():
    rng = np.random.default_rng(0)
    for tid, (_, entry) in load_tasks().items():
        if entry["status"] != "ready":
            continue
        cs = runner.search_space(entry)
        enc = Encoder(cs)
        for x in [np.zeros(enc.d), np.ones(enc.d), *rng.random((5, enc.d))]:
            enc.decode(x).check_valid_configuration()


def test_encoder_table_rules():
    from ConfigSpace import (CategoricalHyperparameter, ConfigurationSpace, Constant, OrdinalHyperparameter,
                             UniformFloatHyperparameter, UniformIntegerHyperparameter)

    cs = ConfigurationSpace()
    cs.add([UniformFloatHyperparameter("a", 1e-3, 1, log=True), UniformIntegerHyperparameter("b", 2, 5),
            OrdinalHyperparameter("c", [10, 20, 30]), CategoricalHyperparameter("d", ["x", "y"]),
            Constant("e", 7), UniformIntegerHyperparameter("g", 1, 100, log=True)])
    enc = Encoder(cs)
    assert enc.meta[:4] == [("num", None), ("int", 0.5 / 4), ("int", 0.5 / 3), ("cat", 2)]
    assert enc.meta[4][0] == "int" and enc.meta[4][1] == pytest.approx(0.5 * np.log(2) / np.log(100))
    v = enc.decode_values(np.array([0.5, 0.5, 0.999, 0.5, 0.0]))
    assert v["a"] == pytest.approx(10 ** -1.5) and v["b"] == 4 and v["c"] == 30 and v["d"] == "y"
    assert v["e"] == 7 and v["g"] == 1  # b: 2 + 0.5 x 3 = 3.5 -> round half to even -> 4


# ---------------------------------------------------------------------------------------------
# Exhausted search spaces
# ---------------------------------------------------------------------------------------------
def _rl_standin_task(entry_id="hpo_rl_bench/DQN/Asteroids-v0"):
    from benchmarks.fidelity_map import OptimizerFidelity

    def build(entry, data_root, seed, standin=False):
        spec = FidelitySpec.from_task(entry)
        cs = runner.search_space(entry)
        cs.seed(seed)
        return runner.StudyTask(entry, spec, OptimizerFidelity(spec), cs, runner.standin_objective(seed))
    return build


@pytest.mark.parametrize("method", ["smac_mf", "hyperband"])
def test_smac_on_a_grid_ends_as_exhausted(tmp_path, monkeypatch, method):
    # SMAC never re-proposes a configuration; on the 108-point grid its brackets run out before B
    monkeypatch.setattr(runner, "build_study_task", _rl_standin_task())
    meta, rows = _run(tmp_path, "hpo_rl_bench/DQN/Asteroids-v0", method, budget=50)
    assert meta["status"] == "exhausted" and meta["error"] is None
    assert meta["search_space_exhausted"] and "ConfigurationSpaceExhaustedException" in meta["stop_reason"]
    assert not meta["budget_reached"] and rows[-1]["cum_cost"] < 50 and len(rows) == meta["n_evals"] > 0
    assert (job_dir(tmp_path, {"phase": "t", "task_id": "hpo_rl_bench/DQN/Asteroids-v0", "method_id": method,
                               "seed": 0, "budget": 50}) / "meta.json").exists()


def test_methods_that_repeat_configurations_finish_on_a_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_study_task", _rl_standin_task())
    meta, _ = _run(tmp_path, "hpo_rl_bench/DQN/Asteroids-v0", "dehb", budget=50)
    assert meta["status"] == "ok" and meta["stop_reason"] == "budget"


def test_bses_path_exhaustion_and_evaluation_errors_are_told_apart(tmp_path, monkeypatch):
    from smac.main.exceptions import ConfigurationSpaceExhaustedException

    from bses_carps.adapter import SearchSpaceExhausted
    from bses_carps.dummy import DummyAskTell

    calls = {"n": 0}
    orig = DummyAskTell.ask

    def ask(self):
        calls["n"] += 1
        if calls["n"] > 5:
            raise SearchSpaceExhausted("no new point")
        return orig(self)

    monkeypatch.setattr(DummyAskTell, "ask", ask)
    meta, rows = _run(tmp_path / "a", "pd1/translatewmt_xformer_64", "bses_dummy", standin=True)
    assert meta["status"] == "exhausted" and len(rows) == 5
    assert meta["stop_reason"] == "search space exhausted: SearchSpaceExhausted: no new point"

    def raising(seed):  # the same exception type from an evaluation is a failure, not exhaustion
        def f(c, fid, i):
            raise ConfigurationSpaceExhaustedException("from the benchmark")
        return f
    monkeypatch.setattr(runner, "standin_objective", raising)
    meta, rows = _run(tmp_path / "b", "pd1/translatewmt_xformer_64", "random_search", standin=True)
    assert meta["status"] == "failed" and rows == []


def test_hardware_info_records_cpu_and_forced_openblas_kernel():
    from experiments import cpu_env

    """Each result file records the CPU model and the OpenBLAS kernel."""
    info = runner.hardware_info()
    assert info["cpu_model"]
    assert info["blas_env"] == {"OPENBLAS_CORETYPE": "Prescott", "OPENBLAS_NUM_THREADS": "1",
                                "NPY_DISABLE_CPU_FEATURES": " ".join(cpu_env.NUMPY_AVX512_TARGETS)}
    assert info["numpy_dispatch"]["dispatch_targets"] and not cpu_env.avx512_active(info["numpy_dispatch"])
    numpy_blas = [b for b in info["openblas"] if b["prefix"] == "libopenblas"]
    assert numpy_blas and numpy_blas[0]["architecture"] == "Prescott"
    json.dumps(info)


def test_listed_fidelity_values_raise_and_no_task_has_them():
    """Spec section 3, rule 4: only a check that raises."""
    from bses_carps.encoding import check_no_listed_fidelity
    with pytest.raises(NotImplementedError, match="rule 4"):
        check_no_listed_fidelity({"id": "x", "fidelity_values": [1, 5, 10]})
    for _, (_, entry) in load_tasks().items():
        check_no_listed_fidelity(entry)
