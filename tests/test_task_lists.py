"""Checks on the frozen task lists."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "experiments" / "tasks"
PENDING = "pending"

# dev PD1 UniRef50 was removed
# (no published surrogate), so dev has 31 tasks and no language_proteins domain.
EXPECTED_DOMAINS = {
    "dev": {
        "classical_tabular_ml": 23,
        "tabular_deep_learning": 5,
        "reinforcement_learning": 3,
    },
    "test": {
        "classical_tabular_ml": 24,
        "tabular_deep_learning": 8,
        "vision": 5,  # PD1 vision 2 + JAHS-Bench-201 3
        "language": 2,
        "llm_finetuning": 2,
        "reinforcement_learning": 6,
    },
}
EXPECTED_BENCHMARKS = {
    "dev": {"yahpo": 28, "hpo_rl_bench": 3},
    "test": {"yahpo": 32, "pd1": 4, "jahs_bench_201": 3, "bolt": 2, "hpo_rl_bench": 6},
}
EXPECTED_TOTALS = {"dev": 31, "test": 47}
EXPECTED_HPOBENCH_EXCLUDED = {"dev": 4, "test": 5}


def load(phase: str) -> dict:
    with open(TASKS / f"{phase}.yaml") as f:
        return yaml.safe_load(f)


def learner_dataset(entry: dict) -> tuple:
    """Same learner and dataset, any fidelity. HPO-RL-Bench: the environment alone (no environment
    twice, any algorithm). Placeholders have no instance yet: use their id."""
    if "scenario" in entry:
        return (entry["benchmark"], entry["scenario"], str(entry["instance"]))
    if entry["benchmark"] == "hpo_rl_bench" and "environment" in entry:
        return (entry["benchmark"], entry["environment"])
    if entry["benchmark"] == "pd1" and "mfpbench_name" in entry:
        return (entry["benchmark"], entry["mfpbench_name"])
    return (entry["benchmark"], entry["id"])


COMMON_KEYS = ("benchmark", "fidelity", "fidelity_min", "fidelity_max", "fidelity_integer", "metric",
               "carps_override")
BENCHMARK_KEYS = {
    "yahpo": ("scenario", "instance"),
    "pd1": ("mfpbench_name",),
    "hpo_rl_bench": ("algorithm", "environment", "env_type", "search_seeds", "score_seeds", "hf_revision"),
    "jahs_bench_201": ("jahs_task",),
    "bolt": ("variant", "bolt_class", "hf_revision"),
}


def prototype_tasks() -> set[tuple[str, str, str]]:
    out = set()
    for line in (ROOT / "reference" / "prototype_tasks.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        family, scenario, instance, _ = line.split("\t", 3)
        out.add((family, scenario, instance))
    return out


def decisions_yahpo_lists() -> dict[str, set[str]]:
    """The dev and test YAHPO task lists as written in docs/task_selection.md."""
    text = (ROOT / "docs" / "task_selection.md").read_text()
    block = text.split("Resulting YAHPO tasks from carps", 1)[1].split("- Noted, not a rule", 1)[0]
    dev_text, test_text = block.split("- Test:", 1)
    pattern = r"(?:iaml|rbv2|lcbench)\w*/\d+/(?:repl|trainsize|epoch)"
    return {"dev": set(re.findall(pattern, dev_text)), "test": set(re.findall(pattern, test_text))}


def decisions_lcbench_draw() -> dict[str, list[int]]:
    text = (ROOT / "docs" / "task_selection.md").read_text()
    m = re.search(r"Result: test ([\d, ]+);\s*dev ([\d, ]+)\(", text)
    assert m, "LCBench draw result not found in docs/task_selection.md"
    return {k: [int(x) for x in v.replace(",", " ").split()] for k, v in zip(("test", "dev"), m.groups())}


@pytest.mark.parametrize("phase", ["dev", "test"])
def test_ids_unique_and_fields_present(phase):
    d = load(phase)
    ids = [t["id"] for t in d["tasks"]]
    assert len(ids) == len(set(ids))
    for t in d["tasks"]:
        assert t["status"] in ("ready", PENDING)
        if t["status"] == "ready":
            for key in COMMON_KEYS + BENCHMARK_KEYS[t["benchmark"]]:
                assert key in t, (t["id"], key)
            assert t["fidelity_min"] < t["fidelity_max"]
            if t["benchmark"] == "bolt":  # the package's own units
                assert (t["fidelity_min"], t["fidelity_max"]) == (0, 1)
            if t["benchmark"] == "yahpo":
                assert t["carps_override"]
    for e in d["excluded"]:
        assert e["reason"].strip()
        assert e["id"] not in ids


def test_no_task_in_both_lists():
    dev = {learner_dataset(t) for t in load("dev")["tasks"]}
    test = {learner_dataset(t) for t in load("test")["tasks"]}
    assert dev.isdisjoint(test), sorted(dev & test)
    dev_ids = {t["id"] for t in load("dev")["tasks"]}
    test_ids = {t["id"] for t in load("test")["tasks"]}
    assert dev_ids.isdisjoint(test_ids)


def test_no_test_task_is_a_prototype_task():
    proto = prototype_tasks()
    assert len(proto) == 31
    for t in load("test")["tasks"]:
        if "scenario" in t:
            assert (t["benchmark"], t["scenario"], str(t["instance"])) not in proto, t["id"]


@pytest.mark.parametrize("phase", ["dev", "test"])
def test_counts_match_decisions(phase):
    tasks = load(phase)["tasks"]
    assert len(tasks) == EXPECTED_TOTALS[phase]
    assert Counter(t["domain"] for t in tasks) == EXPECTED_DOMAINS[phase]
    assert Counter(t["benchmark"] for t in tasks) == EXPECTED_BENCHMARKS[phase]
    hpobench = [e for e in load(phase)["excluded"] if e["id"].startswith("hpobench/")]
    assert len(hpobench) == EXPECTED_HPOBENCH_EXCLUDED[phase]


@pytest.mark.parametrize("phase", ["dev", "test"])
def test_yahpo_tasks_match_decisions(phase):
    expected = decisions_yahpo_lists()[phase]
    assert len(expected) == 24
    lcb = decisions_lcbench_draw()[phase]
    expected = expected | {f"lcbench/{i}/epoch" for i in lcb}
    got = {t["id"].removeprefix("yahpo/") for t in load(phase)["tasks"] if t["benchmark"] == "yahpo"}
    assert got == expected


def test_dc_sensitivity_tasks_flagged():
    flagged = {t["id"] for t in load("test")["tasks"] if "sensitivity_check" in t}
    assert flagged == {"yahpo/rbv2_ranger/40923/trainsize", "yahpo/rbv2_svm/40981/repl"}


def test_lcbench_draw_reproduces():
    carps = pytest.importorskip("carps")
    cfg_dir = Path(carps.__file__).parent / "configs/task/YAHPO/multifidelity/all"
    ids = sorted(int(m.group(1)) for p in cfg_dir.glob("cfg_lcbench_*_epoch.yaml")
                 if (m := re.match(r"cfg_lcbench_(\d+)_epoch\.yaml", p.name)))
    assert len(ids) == 34
    remaining = sorted(set(ids) - {3945, 7593, 34539, 126025, 126026, 126029})
    assert len(remaining) == 28
    perm = [int(x) for x in np.random.default_rng(2026).permutation(remaining)]
    assert decisions_lcbench_draw() == {"test": perm[:8], "dev": perm[8:12]}


@pytest.mark.parametrize("phase", ["dev", "test"])
def test_carps_overrides_exist(phase):
    carps = pytest.importorskip("carps")
    cfg_root = Path(carps.__file__).parent / "configs"
    for t in load(phase)["tasks"]:
        if t["status"] != "ready" or not t["carps_override"]:
            continue
        group, name = t["carps_override"].removeprefix("+").split("=")
        assert (cfg_root / group / f"{name}.yaml").exists(), t["id"]


@pytest.mark.parametrize("phase", ["dev", "test"])
def test_pd1_entries_match_carps_and_mfpbench(phase):
    mfpbench = pytest.importorskip("mfpbench")
    carps = pytest.importorskip("carps")
    from mfpbench.get import _mapping

    for t in load(phase)["tasks"]:
        if t["benchmark"] != "pd1":
            continue
        cls = _mapping[t["mfpbench_name"]]
        assert (t["fidelity_min"], t["fidelity_max"]) == cls.pd1_fidelity_range[:2], t["id"]
        assert t["metric"] == cls.pd1_result_type.default_value_metric
        if t["carps_override"]:
            group, name = t["carps_override"].removeprefix("+").split("=")
            cfg = yaml.safe_load((Path(carps.__file__).parent / "configs" / group / f"{name}.yaml").read_text())
            of = cfg["task"]["objective_function"]
            fs = cfg["task"]["input_space"]["fidelity_space"]
            assert of["benchmark"] == t["mfpbench_name"] and of["metric"] == [t["metric"]]
            assert (fs["min_fidelity"], fs["max_fidelity"]) == (t["fidelity_min"], t["fidelity_max"])


def test_pd1_test_tasks_are_the_four_carps_tasks():
    got = {t["mfpbench_name"] for t in load("test")["tasks"] if t["benchmark"] == "pd1"}
    assert got == {"cifar100_wideresnet_2048", "imagenet_resnet_512", "lm1b_transformer_2048",
                   "translatewmt_xformer_64"}
    dev = {t["mfpbench_name"] for t in load("dev")["tasks"] if t["benchmark"] == "pd1"}
    assert dev == set()  # UniRef50 removed: no published surrogate


def test_rl_entries_follow_the_pick_rule():
    """The 9 HPO-RL-Bench tasks are the picks of benchmarks.hporlbench.select on the recorded
    eligibility snapshot (no degenerate environment was found, docs/task_selection.md)."""
    import json

    from benchmarks import hporlbench as h

    snap = json.loads((ROOT / "tests" / "data" / "hporlbench_eligible.json").read_text())
    eligible = {tuple(k.split("/")): v for k, v in snap["grid_bytes_seeds_0-2_6-9"].items()}
    picks = h.select(eligible, lambda a, e: (False, 0.0))
    for phase in ("dev", "test"):
        got = [(t["algorithm"], t["environment"]) for t in load(phase)["tasks"] if t["benchmark"] == "hpo_rl_bench"]
        assert got == [(p.algo, p.env) for p in picks if p.split == phase]
        for t in load(phase)["tasks"]:
            if t["benchmark"] == "hpo_rl_bench":
                assert t["env_type"] == h.env_type(t["environment"])
                assert t["search_seeds"] == [0, 1, 2] and t["score_seeds"] == [6, 7, 8, 9]
                assert t["hf_revision"] == h.HF_REVISION
    envs = [t["environment"] for ph in ("dev", "test") for t in load(ph)["tasks"] if t["benchmark"] == "hpo_rl_bench"]
    assert len(envs) == len(set(envs)) == 9


def test_jahs_and_bolt_entries_match_adapters():
    from benchmarks import bolt, jahs

    tasks = [t for t in load("test")["tasks"] if t["benchmark"] in ("jahs_bench_201", "bolt")]
    j = {t["jahs_task"]: t for t in tasks if t["benchmark"] == "jahs_bench_201" and t["status"] == "ready"}
    b = {t["variant"]: t for t in tasks if t["benchmark"] == "bolt" and t["status"] == "ready"}
    for t in j.values():  # all three JAHS-Bench-201 tasks, as the evaluation protocol asks
        assert t["id"] == f"jahs_bench_201/{t['jahs_task']}"
        assert (t["fidelity"], t["fidelity_min"], t["fidelity_max"]) == jahs.FIDELITY and t["fidelity_integer"]
    assert set(j) <= set(jahs.TASKS)
    for v, t in b.items():
        assert t["id"] == f"bolt/qwen3_8b_lora/{v}" and t["fidelity"] == v
        assert t["bolt_class"] == bolt.VARIANTS[v]["class"]
        assert t["fidelity_integer"] == bolt.VARIANTS[v]["fidelity_integer"]
        assert t["noise_std"] == bolt.VARIANTS[v]["noise_std"]
    assert set(b) <= set(bolt.VARIANTS)
    # a task dropped under the fallback stays listed with status dropped
    assert len(j) + len(b) + sum(t["status"] == "dropped" for t in tasks) == 5


def test_uniref50_listed_as_excluded_from_dev():
    # every removal is listed in the excluded section
    d = load("dev")
    excluded = {e["id"]: e for e in d["excluded"]}
    assert "pd1/uniref50_transformer_128" in excluded
    assert "surrogate" in excluded["pd1/uniref50_transformer_128"]["reason"]
    assert all(t["benchmark"] != "pd1" for t in d["tasks"])
