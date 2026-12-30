"""Tests of the population check (POST HOC). Development tasks only."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from analysis import stats
from experiments import history, manifest, runner
from post_hoc.population_check import analyse, launch, recheck, versions

DEV_TASK = "yahpo/lcbench/167168/epoch"
DATA = runner.ROOT / "data" / "carps_task_data"


def needs_yahpo(task_id):
    """Skip the test if the YAHPO scenario of its task is not in data/carps_task_data/yahpo_data."""
    scenario = task_id.split("/")[1]
    return pytest.mark.skipif(not (DATA / "yahpo_data" / scenario).exists(), reason=f"no local YAHPO data for the scenario {scenario}")


@pytest.fixture
def installed(monkeypatch):
    """versions.install() for one test only."""
    import carps.optimizers.nevergrad as wrapper

    monkeypatch.setattr(wrapper, "ext_opts", dict(wrapper.ext_opts))
    for name in ("load_methods", "build_optimizer"):
        monkeypatch.setattr(runner, name, getattr(runner, name))
    return versions.install()


# ---- only the population differs ------------------------------------------------------------------------------------------

def solver(method):
    entry = runner.load_tasks()[DEV_TASK][1]
    st = runner.StudyTask(entry, None, None, runner.search_space(entry), None)
    from benchmarks.cost import FidelitySpec
    from benchmarks.fidelity_map import OptimizerFidelity

    st.spec = FidelitySpec.from_task(entry)
    st.opt_fidelity = OptimizerFidelity(st.spec)
    opt = runner.build_optimizer(method, runner.carps_task(st, 3, 50.0), st, 3, 50.0, None)
    if opt.solver is None:
        opt.setup_optimizer()
    return opt.solver


@pytest.mark.parametrize("default, new, control", [("pso", "pso_pop10", "pso_pop40"), ("de", "de_pop10", "de_pop30")])
def test_versions_differ_only_in_the_population(installed, default, new, control):
    s = {m: solver(m) for m in (default, new, control)}
    config = {m: {k: v for k, v in vars(x._config).items() if k not in ("name", "_config", "popsize")} for m, x in s.items()}
    assert config[default] == config[new] == config[control]
    assert {m: x._config.config().get("popsize") for m, x in s.items()}[new] == 10
    assert (s[new].llambda, s[control].llambda) == (10, versions.POPULATION[control]) and s[default].llambda == s[control].llambda
    assert len({type(x) for x in s.values()}) == len({(x.budget, x.num_workers) for x in s.values()}) == 1


def test_study_files_are_not_touched():
    assert not set(versions.own_methods()) & set(runner.load_methods()["methods"])
    if not history.available():
        pytest.skip(history.MESSAGE)
    assert not launch.git("diff", "--name-only", launch.FREEZE_TAG, "--", *launch.FROZEN)


def test_job_list():
    jobs = launch.read_jobs()
    test = {(j["method_id"], j["task_id"], j["seed"]): j for j in manifest.read("test")}
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 1880
    for j in jobs:
        old = test[versions.defaults(versions.PHASE)[j["method_id"]], j["task_id"], j["seed"]]
        assert {k for k in j if j[k] != old[k]} == {"job_id", "phase", "method_id"} and j["budget"] == 50.0
    assert len(versions.jobs(versions.REPRO, list(launch.REPRO_TASKS), list(launch.REPRO_SEEDS))) == 20


# ---- whole runs through the runner -----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Default, control and new version of both methods on one development task: 6 jobs, each in its own process as on Modal."""
    root = tmp_path_factory.mktemp("runs")
    jobs = [{"phase": p, "task_id": DEV_TASK, "method_id": m, "seed": 1, "budget": 50.0} for p, m in (
        ("dev", "pso"), ("dev", "de"), (versions.REPRO, "pso_pop40"), (versions.REPRO, "de_pop30"), (versions.PHASE, "pso_pop10"), (versions.PHASE, "de_pop10"))]
    for j in jobs[2:]:  # versions.execute_job swaps a name of the runner module, so these start one after the other
        assert versions.execute_job(j, root, DATA)["status"] == "ok"
    with ThreadPoolExecutor(2) as ex:
        assert [m["status"] for m in ex.map(lambda j: runner.execute_job(j, root, DATA), jobs[:2])] == ["ok", "ok"]
    return {j["method_id"]: runner.job_dir(root, j) for j in jobs}


@needs_yahpo(DEV_TASK)
@pytest.mark.parametrize("default, new, control", [("pso", "pso_pop10", "pso_pop40"), ("de", "de_pop10", "de_pop30")])
def test_runs(runs, default, new, control):
    c = launch.compare(runs[control], runs[default])
    assert c["equal"] and c["same_summary"] and c["same_packages"] and c["same_locks"]
    d = launch.compare(runs[new], runs[default])
    assert not d["equal"]
    a, b = ([json.loads(x)["config"] for x in (runs[m] / "evals.jsonl").read_text().splitlines()] for m in (new, default))
    assert a[:10] == b[:10] and a[10] != b[10]
    p = json.loads((runs[new] / "population.json").read_text())
    assert p["population_size"] == p["popsize_setting"] == p["population_at_end"] == 10
    assert p["random_start"] == [True] * 10 + [False] * 40 and min(p["generation"][10:]) >= 1
    assert (runs[new] / "DONE").read_text() == "ok\n"


def test_a_failed_run_is_kept(tmp_path):
    job = {"phase": versions.PHASE, "task_id": DEV_TASK, "method_id": "de_pop10", "seed": 0, "budget": 50.0}
    meta = versions.execute_job(job, tmp_path, tmp_path / "no_data")
    d = runner.job_dir(tmp_path, job)
    assert meta["status"] == "failed" and meta["error"] and (d / "DONE").read_text() == "failed\n" and not (d / "population.json").exists()


def test_only_jobs_of_this_check(tmp_path):
    for phase, method in (("test", "pso"), (versions.PHASE, "pso"), (versions.PHASE, "pso_pop40")):
        with pytest.raises(ValueError):
            versions.execute_job({"phase": phase, "method_id": method, "task_id": DEV_TASK, "seed": 0, "budget": 50.0}, tmp_path, DATA)


# ---- the analysis -------------------------------------------------------------------------------------------------------------

def test_regrets_are_not_cut_off():
    bounds = pd.DataFrame({"best": [0.0], "worst": [2.0]}, index=["t"])
    row = {"method_id": "m", "task_id": "t", "benchmark": "yahpo", "status": "ok"}
    runs = pd.DataFrame([{**row, "seed": 0, "changes": [(1.0, 3.0, {}), (10.0, 1.0, {}), (11.0, -1.0, {})]},  # above 1 first, below 0 at the end
                         {**row, "seed": 1, "changes": [(12.0, 1.0, {})]},  # no value yet at budget 10
                         {**row, "seed": 2, "changes": [(1.0, 0.0, {})], "status": "failed"},
                         {**row, "seed": 3, "changes": [(2.0, 5.0, {})]}])
    r = analyse.run_regrets(runs, bounds, None)
    assert r["regret_budget_10"].tolist() == [0.5, 1.0, 1.0, 2.5] and r["regret_budget_50"].tolist() == [-0.5, 0.5, 1.0, 2.5]
    o = analyse.outside(r).set_index("budget")
    assert o["below_0"].to_dict() == {10: 0, 50: 1} and o["above_1"].to_dict() == {10: 1, 50: 1}


@pytest.fixture
def medians():
    rng = np.random.default_rng(5)
    x = pd.DataFrame(rng.random((47, 3)).round(2), columns=["bses", "pso_pop10", "de_pop10"], index=[f"t{i}" for i in range(47)])
    x.iloc[:6, 1] = x.iloc[:6, 0] + 1e-15  # ties up to float noise
    return x


def test_describe_and_ranks_are_those_of_the_main_analysis(medians):
    a, d = stats.paired_test(medians["bses"], medians["pso_pop10"]), analyse.describe(medians["bses"], medians["pso_pop10"])
    assert {k: a[k] for k in ("n_tasks", "median_difference", "tasks_better", "tasks_worse", "tasks_equal")} == {
        k: d[k] for k in ("n_tasks", "median_difference", "tasks_better", "tasks_worse", "tasks_equal")}
    assert (a["median_regret_bses"], a["median_regret_other"]) == (d["median_regret_first"], d["median_regret_second"]) and d["tasks_equal"] >= 6
    r = stats.rank_test(medians).mean_ranks
    assert np.allclose(analyse.mean_ranks(medians)[r.index], r, rtol=1e-12)


def test_recheck_gives_the_tests_of_the_main_analysis(medians):
    fam = stats.paired_family(medians, ["pso_pop10", "de_pop10"])
    for m in fam.index:
        own = recheck.compare(medians["bses"].to_dict(), medians[m].to_dict())
        assert all(own[k] == pytest.approx(fam.loc[m, k], rel=1e-12, abs=1e-15) for k in own)
    exact = pd.DataFrame(np.random.default_rng(6).random((47, 2)), columns=["bses", "x"])  # no ties: scipy's exact p value
    assert recheck.compare(exact["bses"].to_dict(), exact["x"].to_dict())["p_raw"] == pytest.approx(stats.paired_test(exact["bses"], exact["x"])["p_raw"], rel=1e-9)
