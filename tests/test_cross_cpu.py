"""The cross-CPU comparison (experiments/cross_cpu.py) on the first load check files themselves."""
from __future__ import annotations

import copy
import json
import math

import pytest

from experiments import cross_cpu

pytestmark = pytest.mark.skipif(not cross_cpu.FIRST_CHECK["jahs"].exists(), reason="no files of the first load check")


def _container(first_check, model):
    r = copy.deepcopy(first_check)
    r["meta"]["cpu"] = {"model": model, "isa": ["avx2"]}
    return r


def test_identical_values_pass_and_a_last_bit_change_is_found():
    first_check = json.loads(cross_cpu.FIRST_CHECK["jahs"].read_text())
    s = cross_cpu.compare("jahs", [_container(first_check, "A"), _container(first_check, "B")], first_check)
    assert s["all_bit_identical"] and s["n_cpu_types"] == 2 and s["n_values_compared"] == 3 * (2 + 2 * 3)
    other = _container(first_check, "B")
    v = other["results"][0]["highest"]["value"]
    other["results"][0]["highest"]["value"] = math.nextafter(v, math.inf)  # one unit in the last place
    s = cross_cpu.compare("jahs", [_container(first_check, "A"), other], first_check)
    assert not s["all_bit_identical"] and s["n_values_not_identical"] == 1 and not s["problems"]


def test_other_queries_are_reported():
    first_check = json.loads(cross_cpu.FIRST_CHECK["bolt"].read_text())
    other = _container(first_check, "A")
    other["results"][0]["config"]["batch_size"] += 1
    s = cross_cpu.compare("bolt", [other], first_check)
    assert s["problems"] == ["queries differ from the first load check"]


def test_yahpo_and_pd1_compare_their_part_of_the_first_load_check():
    """YAHPO: dev tasks only; PD1: its test tasks (the rule 2 exception), without UniRef50 (failed in the first load check,
    removed). These load checks have no determinism block: only lowest and highest are compared."""
    for name, prefix, phase in (("yahpo", "yahpo/", "dev"), ("pd1", "pd1/", "test")):
        ref = cross_cpu.first_check_reference(name)
        assert ref["results"] and all(r["task_id"].startswith(prefix) and r["phase"] == phase
                                      and r["status"] == "ok" for r in ref["results"])
        s = cross_cpu.compare(name, [_container(ref, "A"), _container(ref, "B")], ref)
        assert s["all_bit_identical"] and s["n_values_compared"] == 2 * len(ref["results"])
    assert all("uniref50" not in r["task_id"] for r in cross_cpu.first_check_reference("pd1")["results"])


def test_cpu_info_runs_outside_the_llm_image(monkeypatch):
    """The CPU record each cross-CPU container adds (its first version failed on Modal with a NameError)."""
    modal_app = pytest.importorskip("experiments.modal_app")
    monkeypatch.delenv("BSES_LLM_PYTHON", raising=False)
    info = modal_app._cpu_info()
    assert info["vendor"] and info["torch_cpu_capability"] is None
    assert set(info["blas_env"]) >= {"OPENBLAS_CORETYPE", "ATEN_CPU_CAPABILITY", "MKL_CBWR", "NPY_DISABLE_CPU_FEATURES"}
    assert info["numpy_dispatch"]["dispatch_targets"] and info["numpy_dispatch_server"] == {}
    assert modal_app.CPU_ENV["NPY_DISABLE_CPU_FEATURES"] == info["blas_env"]["NPY_DISABLE_CPU_FEATURES"]
