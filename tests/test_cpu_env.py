"""numpy without AVX-512 dispatch (experiments/cpu_env.py)."""
from __future__ import annotations

import json
import os
import sys

import pytest

from experiments import cpu_env


def test_the_tests_run_with_the_modal_settings():
    for k, v in cpu_env.CPU_ENV.items():
        assert os.environ[k] == v
    info = cpu_env.numpy_dispatch()
    assert info["numpy"] == "1.26.4" and "AVX2" in info["dispatch_targets"]
    assert cpu_env.avx512_active(info) == []


def test_the_list_covers_both_numpy_versions():
    """numpy 1.26.4's AVX-512 dispatch targets (main, jahs) and numpy 2.5.5's (llm)."""
    v126 = {"AVX512F", "AVX512CD", "AVX512_KNL", "AVX512_KNM", "AVX512_SKX", "AVX512_CLX", "AVX512_CNL", "AVX512_ICL"}
    v255 = {"X86_V4", "AVX512_ICL", "AVX512_SPR"}
    assert set(cpu_env.NUMPY_AVX512_TARGETS) == v126 | v255
    assert v126 == {t for t in cpu_env.numpy_dispatch()["dispatch_targets"] if t.startswith("AVX512")}


def test_numpy_dispatch_of_another_python_and_of_a_failure():
    info = cpu_env.numpy_dispatch(sys.executable)
    assert info["numpy"] == "1.26.4"
    assert "error" in cpu_env.numpy_dispatch("/nonexistent/python")


def test_a_log_scale_sample_equals_the_avx2_value_of_the_first_load_check():
    """With AVX-512 dispatch, the local computer sampled s = 818.1886670286476 for this task; the AVX2
    Modal hosts of the first load check sampled ...477. With the setting every machine samples ...477."""
    from ConfigSpace import ConfigurationSpace

    from experiments.load_check import CONFIG_SEED, ROOT, carps_task_config

    first_check = ROOT / "results" / "inputs" / "load_check" / "yahpo_pd1_rl.json"
    if not first_check.exists():
        pytest.skip("no file of the first load check")
    ref = {r["task_id"]: r for r in json.loads(first_check.read_text())["results"]}["yahpo/iaml_glmnet/41146/trainsize"]
    t = carps_task_config("+task/subselection/multifidelity/dev=subset_yahpo_iaml_glmnet_41146_trainsize")
    cs = ConfigurationSpace.from_serialized_dict(t["input_space"]["configuration_space"]["d"])
    cs.seed(CONFIG_SEED)
    s = dict(cs.sample_configuration())["s"]
    assert float(s).hex() == float(ref["config"]["s"]).hex()
