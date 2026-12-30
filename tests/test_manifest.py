"""Job lists (experiments/manifest.py): exactly the expected number of jobs."""
from __future__ import annotations

from collections import Counter

import pytest

from experiments import manifest
from experiments.runner import load_methods, load_tasks

BASELINES = ["random_search", "hyperband", "dehb", "smac_mf", "tpe", "cmaes", "pso", "de"]


def test_pilot_job_list():
    jobs = manifest.build("pilot")
    assert len(jobs) == 3 * 9 * 2 == 54
    assert len({j["job_id"] for j in jobs}) == 54
    assert Counter(j["method_id"] for j in jobs) == {m: 6 for m in BASELINES + ["bses_dummy"]}
    assert {j["task_id"] for j in jobs} == set(manifest.PILOT_TASKS)
    assert {j["seed"] for j in jobs} == {0, 1} and {j["budget"] for j in jobs} == {50}
    assert {j["group"] for j in jobs} == {"main"} and {j["memory_mb"] for j in jobs} == {2048}


def test_pilot_tasks_are_the_three_asked_for():
    tasks = load_tasks()
    kinds = [(tasks[t][0], tasks[t][1]["benchmark"], tasks[t][1].get("scenario"), tasks[t][1]["fidelity"])
             for t in manifest.PILOT_TASKS]
    assert kinds[0][0] == kinds[1][0] == kinds[2][0] == "dev"
    assert kinds[0][1] == "yahpo" and kinds[0][2] != "lcbench" and kinds[0][3] == "repl"
    assert kinds[1][2] == "lcbench"
    assert kinds[2][1] == "hpo_rl_bench"


BSES_TEST = ["bses", "bses_A1", "bses_A2", "bses_A3", "bses_A4", "bses_A5"]


def test_baselines_are_the_eight_of_the_plan():
    methods = load_methods()["methods"]
    assert [m for m, s in methods.items() if "dev" in s["phases"]] == BASELINES
    assert [m for m, s in methods.items() if "test" in s["phases"]] == BASELINES + BSES_TEST
    assert methods["bses_dummy"]["phases"] == ["pilot"]


def test_test_phase_has_the_14_methods_and_waits_for_the_freeze(monkeypatch):
    assert manifest.phase_methods("test") == BASELINES + BSES_TEST  # 8 baselines + BSES + 5 ablations
    monkeypatch.setattr(manifest, "freeze_tag_exists", lambda: False)
    with pytest.raises(SystemExit, match="v1.0-freeze"):
        manifest.build("test")


def test_dev_phase_has_the_17_settings_of_spec_section_7():
    assert manifest.bses_settings() == [f"bses_S{i:02d}" for i in range(1, 18)]
    assert manifest.phase_methods("dev") == BASELINES + [f"bses_S{i:02d}" for i in range(1, 18)]
    jobs = manifest.build("dev")
    assert len(jobs) == 31 * (8 + 17) * 10 == 7750


def test_dev_job_count_with_17_settings(monkeypatch):
    monkeypatch.setattr(manifest, "bses_settings", lambda: [f"S{i:02d}" for i in range(1, 18)])
    jobs = manifest.build("dev")
    assert len(jobs) == 31 * (8 + 17) * 10 == 7750
    assert Counter(j["benchmark"] for j in jobs) == {"yahpo": 28 * 250, "hpo_rl_bench": 3 * 250}


def test_test_groups_and_memory(monkeypatch):
    # the test list is never built before the freeze; here only the group rule is checked on the entries
    from experiments.runner import image_group
    groups = Counter(image_group(e["benchmark"]) for lst, e in load_tasks().values() if lst == "test")
    assert groups == {"main": 42, "llm": 2, "jahs": 3}
