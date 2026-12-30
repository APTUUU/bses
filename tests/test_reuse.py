"""Container reuse guards and the protocol check of the launcher for the development phase."""
from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from experiments import manifest, reuse_check, runner
from experiments.runner import job_dir, load_tasks

DATA = Path(__file__).resolve().parents[1] / "data" / "carps_task_data"
REPL_TASK = "yahpo/rbv2_rpart/1468/repl"


def needs_yahpo(task_id):
    """Skip the test if the YAHPO scenario of its task is not in data/carps_task_data/yahpo_data."""
    scenario = task_id.split("/")[1]
    return pytest.mark.skipif(not (DATA / "yahpo_data" / scenario).exists(), reason=f"no local YAHPO data for the scenario {scenario}")


def _job(method, **kw):
    return {"phase": "t", "task_id": REPL_TASK, "method_id": method, "seed": 0, "budget": 6, **kw}


@needs_yahpo(REPL_TASK)
def test_smac_job_is_identical_in_two_processes(tmp_path, monkeypatch):
    """SMAC's local search iterates over a set, so its proposals follow Python's hash seed: without
    child_env two processes part after about 11 evaluations (cost 3)."""
    monkeypatch.setenv("PYTHONHASHSEED", "random")  # the parent's value must not reach the job
    with ThreadPoolExecutor(2) as ex:
        metas = list(ex.map(lambda d: runner.execute_job(_job("smac_mf"), tmp_path / d, DATA), "ab"))
    assert [m["status"] for m in metas] == ["ok", "ok"]
    assert [m["python_hash_seed"] for m in metas] == ["0", "0"]
    a, b = ([json.loads(x) for x in (job_dir(tmp_path / d, _job("smac_mf")) / "evals.jsonl").read_text().splitlines()]
            for d in "ab")
    assert len(a) > 17 and reuse_check.strip(a) == reuse_check.strip(b)


@needs_yahpo(REPL_TASK)
def test_a_failed_job_is_saved_and_the_next_one_runs(tmp_path):
    bad = runner.execute_job(_job(reuse_check.FAILING_METHOD, container_job_index=1), tmp_path, DATA)
    good = runner.execute_job(_job("random_search", container_job_index=2), tmp_path, DATA)
    assert bad["status"] == "failed" and reuse_check.FAILING_METHOD in bad["error"]
    assert (job_dir(tmp_path, _job(reuse_check.FAILING_METHOD)) / "DONE").read_text() == "failed\n"
    assert good["status"] == "ok" and good["container_job_index"] == 2 and good["process_cpu_time_s"] > 0


def test_global_generators_are_seeded():
    draws = []
    for seed in (3, 3, 4):
        runner.seed_globals(seed)
        draws.append((random.random(), np.random.random()))
    assert draws[0] == draws[1] != draws[2]


def test_check_batch_covers_every_dev_method_on_dev_tasks():
    jobs = reuse_check.check_jobs()
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 27  # both ways 54, the size of the pilot
    n = Counter(j["method_id"] for j in jobs)
    assert set(n) == set(manifest.phase_methods("dev")) | {reuse_check.FAILING_METHOD} and n["smac_mf"] == 2
    tasks = load_tasks()
    assert {j["task_id"] for j in jobs} == set(reuse_check.TASKS)
    assert all(tasks[t][0] == "dev" for t in reuse_check.TASKS)


def test_compare_sees_a_changed_value_and_ignores_timing(tmp_path, monkeypatch):
    monkeypatch.setattr(reuse_check, "check_jobs", lambda: [{}])
    for way, t in (("single", 1.0), ("reused", 2.0)):
        d = tmp_path / way / "m" / "seed0"
        d.mkdir(parents=True)
        (d / "evals.jsonl").write_text(json.dumps({"value": 0.5, "eval_time_s": t}) + "\n")
        (d / "meta.json").write_text(json.dumps({"status": "ok", "modal_container_id": way, "container_job_index": 1,
                                                 "task_info": {"load_time_s": t}, "n_evals": 1}))
        (d / "DONE").write_text("ok\n")
    assert reuse_check.compare(tmp_path)["identical"]
    (d / "evals.jsonl").write_text(json.dumps({"value": 0.5000000000000001, "eval_time_s": 1.0}) + "\n")
    out = reuse_check.compare(tmp_path)
    assert not out["identical"] and len(out["problems"]) == 1 and "[0].value" in out["problems"][0]


def test_protocol_commit_is_read_only_when_filled_in():
    line = "**Commit hash of the code of the development phase:** "
    assert manifest.protocol_commit(line + "_to be filled in before the first run_") is None
    assert manifest.protocol_commit("x\n" + line + f"`{'a1' * 20}` (note)\n") == "a1" * 20
