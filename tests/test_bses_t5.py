"""Test T5 of docs/bses_spec.md section 10.2: the study's tests for BSES.

- budget: through the full runner path (carps task, bses_carps adapter, ledger, result files), the run
  stops at the first evaluation that reaches B, every evaluation is charged by benchmarks/cost.py, BSES's
  own cost count equals the ledger's, and only kept levels are evaluated (D1-a: repl never below L0);
- valid configurations in mixed and conditional spaces: every point BSES asks for, on the search space of
  every ready dev and test task, decodes to a valid configuration; and end to end on rbv2_super (38
  dimensions with conditions) and JAHS-Bench-201's mixed space (stand-in objective, never queried);
- determinism: the same job twice gives identical evaluations and identical behavior logs; another
  seed gives other evaluations;
- each ablation switch (spec section 8) and each development setting (spec section 7) changes behavior:
  on the toy tasks of reference/ the asks differ from the default's, and each switch shows in the logs
  the way the spec says (A1 no swarm candidates, A2 no ES candidates and no H2, A3 no B1 checks and a
  fixed start level, A4 no cheap-shape updates, A5 no endgame).
Plus: the method entries are exactly the spec's tables, and the BSES logs land in the run's folder.

Test-only families (PD1, JAHS-Bench-201, BoLT) run only with the stand-in objective (study rule 2).
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cost import FidelitySpec
from bses.defaults import resolve
from bses.optimizer import BSES
from bses_carps.encoding import Encoder, fidelity_levels
from experiments import runner
from experiments.runner import job_dir, load_methods, load_settings, load_tasks, method_spec, run_job_inprocess

from bses_reference import TASK_NAMES, port_asks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "carps_task_data"
REPL_TASK = "yahpo/rbv2_rpart/1468/repl"
LCBENCH_TASK = "yahpo/lcbench/167168/epoch"
CONDITIONAL_TASK = "yahpo/rbv2_super/29/trainsize"
TIMING = ("optimizer_time_s", "eval_time_s")
ABLATIONS = {"bses_A1": {"swarm": "off"}, "bses_A2": {"es": "off"}, "bses_A3": {"b1": "off"},
             "bses_A4": {"b3": "off"}, "bses_A5": {"h2": "off"}}


def needs_yahpo(task_id):
    """Skip the test if the YAHPO scenario of its task is not in data/carps_task_data/yahpo_data."""
    scenario = task_id.split("/")[1]
    return pytest.mark.skipif(not (DATA / "yahpo_data" / scenario).exists(), reason=f"no local YAHPO data for the scenario {scenario}")


def _run(tmp, task, method, seed=0, budget=50, standin=False):
    job = {"phase": "t", "task_id": task, "method_id": method, "seed": seed, "budget": budget}
    meta = run_job_inprocess(job, tmp, DATA, standin=standin)
    folder = job_dir(tmp, job)
    rows = [json.loads(line) for line in (folder / "evals.jsonl").read_text().splitlines()]
    logs = json.loads((folder / "bses_logs.json").read_text()) if (folder / "bses_logs.json").exists() else None
    return meta, rows, logs


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


def _check_budget(entry, meta, rows, logs, budget):
    assert meta["status"] == "ok", meta.get("error")
    spec = FidelitySpec.from_task(entry)
    total = Fraction(0)
    for r in rows:
        assert r["fidelity"] == spec.evaluated(r["fidelity_requested"])
        assert r["fidelity_optimizer"] == r["fidelity_requested"]  # BSES asks in benchmark units
        total += Fraction(spec.cost(r["fidelity"]))
        assert r["cum_cost"] == pytest.approx(float(total), abs=1e-12)
    assert rows[-1]["cum_cost"] >= budget > rows[-2]["cum_cost"]  # stops at the first evaluation reaching B
    assert meta["budget_reached"] and meta["stop_reason"] == "budget" and meta["n_evals"] == len(rows)
    # BSES's own count (tell's cost) equals the ledger's, level by level
    assert sum(logs["cost_per_level"].values()) == pytest.approx(meta["total_cost"], abs=1e-9)
    kept = fidelity_levels(spec)
    assert {float(k) for k in logs["level_fidelity"]} == {float(i) for i in kept}
    assert set(r["fidelity"] for r in rows) <= set(kept.values())  # only kept levels are evaluated
    L0 = min(kept)
    assert all(g[1] >= L0 for g in logs["gen_log"]) and all(s[1] >= L0 for s in logs["start_log"])
    for lvl, c in logs["cost_per_level"].items():
        assert int(lvl) in kept
        assert c == pytest.approx(sum(r["cost"] for r in rows if r["fidelity"] == kept[int(lvl)]), abs=1e-9)


# ---------------------------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", [pytest.param(t, marks=needs_yahpo(t)) for t in (REPL_TASK, LCBENCH_TASK)])
def test_budget_through_the_runner(tmp_path, task):
    meta, rows, logs = _run(tmp_path, task, "bses")
    _check_budget(load_tasks()[task][1], meta, rows, logs, 50)
    if task == REPL_TASK:  # D1-a: repl 1..10 keeps indices 1, 2, 3; the run starts at 1
        assert logs["level_fidelity"] == {"1": 1, "2": 3, "3": 10}
        assert logs["gen_log"][0][1] == 1


@pytest.mark.parametrize("task", ["bolt/qwen3_8b_lora/model_size", "bolt/qwen3_8b_lora/tokens",
                                  "pd1/translatewmt_xformer_64", "jahs_bench_201/cifar10"])
def test_budget_on_test_only_families_with_the_standin(tmp_path, task):
    meta, rows, logs = _run(tmp_path, task, "bses", standin=True)
    _check_budget(load_tasks()[task][1], meta, rows, logs, 50)
    if task.endswith("model_size"):
        assert logs["level_fidelity"] == {"2": 0, "3": 1} and {r["fidelity"] for r in rows} <= {0, 1}


# ---------------------------------------------------------------------------------------------
# Valid configurations in mixed and conditional spaces
# ---------------------------------------------------------------------------------------------
def _distinct_spaces():
    seen, out = set(), []
    for tid, (_, entry) in load_tasks().items():
        if entry["status"] != "ready":
            continue
        cs = runner.search_space(entry)
        key = json.dumps(cs.to_serialized_dict(), sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append((tid, entry, cs))
    return out


def test_every_ask_decodes_to_a_valid_configuration_on_every_task_space():
    from ConfigSpace import Configuration

    spaces = _distinct_spaces()
    assert len(spaces) >= 20
    kinds = set()
    for tid, entry, cs in spaces:
        enc = Encoder(cs)
        kinds |= {m[0] for m in enc.meta}
        spec = FidelitySpec.from_task(entry)
        levels = fidelity_levels(spec)
        for settings in ({}, {"cat_handling": "continuous"}):  # MixedES and PlainES
            opt = BSES(enc.meta, sorted(levels), 50, 0, settings)
            rng = np.random.default_rng([0, 99])
            spent = 0.0
            while spent < 50:
                x, lev = opt.ask()
                assert x.shape == (enc.d,) and np.all((0 <= x) & (x <= 1)), tid
                config = enc.decode(x)  # raises if invalid
                Configuration(cs, values=dict(config)).check_valid_configuration()
                c = float(spec.cost(spec.evaluated(levels[lev])))
                spent += c
                opt.tell(float(rng.random()), c)
    assert kinds == {"num", "int", "cat"}


@needs_yahpo(CONDITIONAL_TASK)
def test_valid_configurations_in_the_conditional_space_end_to_end(tmp_path):
    from ConfigSpace import Configuration

    meta, rows, _ = _run(tmp_path, CONDITIONAL_TASK, "bses", budget=15)
    assert meta["status"] == "ok", meta.get("error")
    cs = runner.search_space(load_tasks()[CONDITIONAL_TASK][1])
    assert cs.conditions
    active = set()
    for r in rows:
        Configuration(cs, values=r["config"]).check_valid_configuration()
        active.add(r["config"]["learner_id"])
    assert len(active) > 1  # several branches of the conditional space were proposed


def test_valid_configurations_in_a_mixed_space_end_to_end(tmp_path):
    from ConfigSpace import Configuration

    task = "jahs_bench_201/cifar10"  # categorical, ordinal, integer and float, log and linear
    meta, rows, _ = _run(tmp_path, task, "bses", standin=True)
    assert meta["status"] == "ok", meta.get("error")
    cs = runner.search_space(load_tasks()[task][1])
    for r in rows:
        Configuration(cs, values=r["config"]).check_valid_configuration()


# ---------------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------------
def _same_run(tmp_path, task, standin):
    m1, r1, l1 = _run(tmp_path / "a", task, "bses", standin=standin)
    m2, r2, l2 = _run(tmp_path / "b", task, "bses", standin=standin)
    assert m1["status"] == m2["status"] == "ok", (m1.get("error"), m2.get("error"))
    assert _strip(r1) == _strip(r2) and m1["incumbent_value"] == m2["incumbent_value"]
    l1.pop("cpu_time"), l2.pop("cpu_time")
    assert l1 == l2  # the behavior logs too
    _, r3, _ = _run(tmp_path / "c", task, "bses", seed=1, standin=standin)
    assert _strip(r3) != _strip(r1)


@needs_yahpo(REPL_TASK)
def test_same_job_twice_gives_identical_results(tmp_path):
    _same_run(tmp_path, REPL_TASK, standin=False)


def test_same_job_twice_gives_identical_results_standin(tmp_path):
    _same_run(tmp_path, "pd1/translatewmt_xformer_64", standin=True)


# ---------------------------------------------------------------------------------------------
# Each ablation switch and each development setting changes behavior
# ---------------------------------------------------------------------------------------------
def _asks(settings, task, seed=0):
    out, opt = port_asks(resolve(settings), task, seed, return_opt=True)
    return out, opt.logs


def _differs(a, b):
    return len(a) != len(b) or any(la != lb or not np.array_equal(xa, xb) for (la, xa), (lb, xb) in zip(a, b))


@pytest.mark.parametrize("method", list(ABLATIONS))
def test_each_ablation_switch_changes_behaviour(method):
    settings = method_spec(method)["settings"]
    assert settings == ABLATIONS[method]
    for task in TASK_NAMES:
        base, blogs = _asks({}, task)
        var, vlogs = _asks(settings, task)
        # B3 acts only while B1's gate is open; on mixed_toy it is open in every generation (spec 10.3),
        # on the MFH tasks it may stay shut, and then A4 asks the same points as the default
        if method != "bses_A4" or task == "mixed_toy":
            assert _differs(base, var), (method, task)
        gen = vlogs["gen_log"]  # (cost, start, swarm count, ES count, random count, step, gate, best, share_es)
        if method == "bses_A1":
            assert all(g[2] == 0 for g in gen) and all(g[3] > 0 for g in gen)
        elif method == "bses_A2":
            assert all(g[3] == 0 for g in gen) and all(g[2] > 0 for g in gen)
            assert vlogs["h2_log"] == [] and all(np.isnan(g[5]) for g in gen)
        elif method == "bses_A3":
            assert vlogs["tau_log"] == [] and vlogs["start_log"] == [] and all(g[1] == 0 for g in gen)
            assert all(sum(g[2:5]) == 27 for g in gen)  # 27 start candidates (26 + 1 random)
        elif method == "bses_A5":
            assert vlogs["h2_log"] == [] and blogs["h2_log"] != []


def test_b3_off_changes_the_es_update_when_the_gate_is_open(monkeypatch):
    """A4: on mixed_toy the gate is open in every generation (spec 10.3), so B3 acts with the default and
    never without it: count the ES updates that receive cheap points."""
    from bses.components import es as es_mod

    calls = {}

    def spy(orig):
        def update(self, X, cheap, rate):
            calls.setdefault("cheap", []).append(cheap is not None and rate > 0)
            return orig(self, X, cheap, rate)
        return update

    monkeypatch.setattr(es_mod.MixedES, "update", spy(es_mod.MixedES.update))
    _asks({}, "mixed_toy")
    with_b3, calls["cheap"] = calls["cheap"], []
    _asks({"b3": "off"}, "mixed_toy")
    assert any(with_b3) and not any(calls["cheap"])


@pytest.mark.parametrize("sid", [f"bses_S{i:02d}" for i in range(2, 18)])
def test_each_development_setting_changes_behaviour(sid):
    settings = method_spec(sid)["settings"]
    assert any(_differs(_asks({}, t)[0], _asks(settings, t)[0]) for t in TASK_NAMES), sid


@pytest.mark.parametrize("method", list(ABLATIONS))
def test_ablations_through_the_runner(tmp_path, method):
    """The switch reaches BSES through methods.yaml, the runner and the adapter (stand-in, no query)."""
    task = "pd1/translatewmt_xformer_64"
    meta, rows, logs = _run(tmp_path / method, task, method, standin=True)
    assert meta["status"] == "ok", meta.get("error")
    assert logs["settings"] == resolve(ABLATIONS[method])
    gen = logs["gen_log"]
    if method == "bses_A1":
        assert all(g[2] == 0 for g in gen)
    elif method == "bses_A2":
        assert all(g[3] == 0 for g in gen) and logs["h2_log"] == [] and all(g[5] is None for g in gen)
    elif method == "bses_A3":
        assert logs["tau_log"] == [] and logs["start_log"] == []
    elif method == "bses_A5":
        assert logs["h2_log"] == []
    if method != "bses_A4":  # the stand-in's random values keep B1's gate shut, so B3 never acts anyway
        _, base_rows, _ = _run(tmp_path / "bses", task, "bses", standin=True)
        assert _strip(rows) != _strip(base_rows)


# ---------------------------------------------------------------------------------------------
# Method entries = the spec's tables; logs in the result folder
# ---------------------------------------------------------------------------------------------
def test_methods_and_settings_are_the_spec_tables():
    methods = load_methods()["methods"]
    assert method_spec("bses")["settings"] == {} and methods["bses"]["phases"] == ["test"]
    assert {m: method_spec(m)["settings"] for m in methods if m.startswith("bses_A")} == ABLATIONS
    assert all(methods[m]["phases"] == ["test"] for m in ABLATIONS)
    grid = [(r, h) for r in (0.20, 0.30, 0.40) for h in (0.60, 0.75, 0.90) if (r, h) != (0.30, 0.75)]
    expected = [{}, {"cat_handling": "continuous"}, {"b1": "old"}, {"b1": "off"}, {"b3": "off"},
                {"b3": "always"}, {"split": "fixed"}, {"h2": "off"},
                {"cat_handling": "continuous", "b1": "old", "b3": "always", "split": "fixed", "h2": "off"}]
    expected += [{"b1_raise": r, "h2_at": h} for r, h in grid]
    settings = load_settings()
    assert list(settings) == [f"bses_S{i:02d}" for i in range(1, 18)]
    assert [method_spec(s)["settings"] for s in settings] == expected
    resolved = [json.dumps(resolve(method_spec(s)["settings"]), sort_keys=True) for s in settings]
    assert len(set(resolved)) == 17  # 17 distinct settings, S01 = the default
    assert resolve(method_spec("bses_S01")["settings"]) == resolve(method_spec("bses")["settings"])
    assert not set(settings) & set(methods)


def test_bses_logs_are_written_for_failed_runs_too(tmp_path, monkeypatch):
    def failing(seed):
        def f(config, fidelity, i):
            if i == 30:
                raise RuntimeError("benchmark exploded")
            return float(np.random.default_rng([seed, i]).random())
        return f

    monkeypatch.setattr(runner, "standin_objective", failing)
    meta, rows, logs = _run(tmp_path, "pd1/translatewmt_xformer_64", "bses", standin=True)
    assert meta["status"] == "failed" and "benchmark exploded" in meta["error"] and len(rows) == 30
    assert logs is not None and logs["n_asked"] == 31 and logs["repairs"] == [] and logs["snaps"] == []
    assert sum(logs["cost_per_level"].values()) == pytest.approx(rows[-1]["cum_cost"])


def test_grid_task_needs_no_snap(tmp_path, monkeypatch):
    """Spec section 2, rule 6: HPO-RL-Bench grid hyperparameters are Ordinal, so every BSES point decodes
    onto the grid (stand-in objective on the real grid space)."""
    from benchmarks.hporlbench import GRID

    task = "hpo_rl_bench/DQN/Asteroids-v0"
    entry = load_tasks()[task][1]

    def build(entry, data_root, seed, standin=False):
        from benchmarks.fidelity_map import OptimizerFidelity
        spec = FidelitySpec.from_task(entry)
        cs = runner.search_space(entry)
        return runner.StudyTask(entry, spec, OptimizerFidelity(spec), cs, runner.standin_objective(seed),
                                snap_log=[])

    monkeypatch.setattr(runner, "build_study_task", build)
    meta, rows, logs = _run(tmp_path, task, "bses")
    assert meta["status"] == "ok" and logs["snaps"] == []
    grid = GRID[entry["algorithm"]]
    for r in rows:
        assert all(v in list(grid[k]) for k, v in r["config"].items())
