"""The comparison of tests/server_reuse_check.py (the check itself runs on Modal)."""
from __future__ import annotations

import copy
from collections import Counter

import server_reuse_check as s


def _row(task, value, vendor="AMD", t=1.0):
    fid = {"value": value, "eval_time_s": t}
    return {"task_id": task, "status": "ok", "config": {"a": 1}, "noise_seed": 2026, "server_start_s": t,
            "lowest": {"fidelity": 0, **fid}, "highest": {"fidelity": 1, **fid}, "cpu_id": {"vendor": vendor},
            "modal_container_id": "c", "container_job_index": 1, "leftover_servers": []}


def _jobs():
    return [{**j, "way": w, "row": _row(j["task_id"], 0.5, t=i)}
            for w in ("single", "reused") for i, j in enumerate(s.check_jobs())]


def _first_check():
    return {b: {"results": [_row(j["task_id"], 0.5) for j in s.check_jobs() if j["benchmark"] == b and j["repeat"] == 0]}
            for b in s.GROUPS}


def test_jobs_are_the_bolt_and_jahs_tasks():
    n = Counter(j["task_id"] for j in s.check_jobs())
    assert len(n) == 5 and set(n.values()) == {s.REPEATS}
    assert {t.split("/")[0] for t in n} == {"bolt", "jahs_bench_201"}


def test_compare_ignores_timing_and_sees_every_other_change():
    jobs = _jobs()
    out = s.compare(jobs, _first_check())
    assert out["identical_within_each_cpu_vendor"] and not out["jobs_differing_from_wp3"]
    changed = copy.deepcopy(jobs)
    changed[-1]["row"]["highest"]["value"] = 0.5000000000000001
    out = s.compare(changed, _first_check())
    assert len(out["problems"]) == 1 and "highest.value" in out["problems"][0] and len(out["jobs_differing_from_wp3"]) == 1
    other_query = copy.deepcopy(jobs)
    other_query[0]["row"]["config"]["a"] = 2
    assert any("not that of the first load check" in p for p in s.compare(other_query, _first_check())["problems"])
    left = copy.deepcopy(jobs)
    left[3]["row"]["leftover_servers"] = ["jahs_server.py"]
    assert len(s.compare(left, _first_check())["problems"]) == 1
    assert s.compare(jobs[1:], _first_check())["problems"]


def test_a_vendor_difference_is_reported_apart():
    jobs = _jobs()
    for j in jobs:
        if j["way"] == "single" and j["benchmark"] == "bolt":
            j["row"] = _row(j["task_id"], 0.50000001, vendor="Intel")
    out = s.compare(jobs, _first_check())
    assert out["identical_within_each_cpu_vendor"] and len(out["tasks_differing_between_vendors"]) == 2
