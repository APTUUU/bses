"""T2, golden files (docs/bses_spec.md section 10.2).

The reference run_a1z, run live in the study environment, must reproduce reference/golden/*.json (made
with Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1). A failure here is an environment difference, not a
port bug: T1 decides about the port.

The golden files reproduce bit for bit only with OpenBLAS's generic kernel. With the AVX512 kernel
OpenBLAS picks on the laptop, the ES update's dot products (w @ Y) differ in the last bit, and the toy
tasks' noise, seeded from the exact bits of each point, then makes the traces part. Hence
OPENBLAS_CORETYPE=Prescott and OPENBLAS_NUM_THREADS=1 everywhere
(Modal images and tests/conftest.py).

The golden files were also made with numpy's AVX-512
code, which the study now switches off (NPY_DISABLE_CPU_FEATURES, experiments/cpu_env.py); with it all 42
traces differ in the last bit from the first toy value on. So the golden comparison runs in a subprocess
in the golden files' own numpy environment (tests/golden_env.py: without NPY_DISABLE_CPU_FEATURES, same
OpenBLAS kernel), and is skipped, with the reason, on a machine where numpy has no AVX-512 code. T1 (port
against the live reference, in the study setting) is unaffected.
"""
import json
import math
import os
import platform

import numpy as np
import pytest
import scipy
from threadpoolctl import threadpool_info

from bses_reference import REF_DIR, mg

GOLDEN = os.path.join(REF_DIR, "golden")
INDEX = json.load(open(os.path.join(GOLDEN, "index.json")))
FILES = [t["file"] for t in INDEX["traces"]]
KEYS = ("evals", "start_log", "h2_log", "tau_log", "gen_log", "first_index_at_or_over_B")
TASKS = mg.make_tasks()


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def compare(gold, live) -> str | None:
    """First difference between a golden trace and a live one (both JSON-normalized), or None."""
    for k in KEYS:
        g, v = gold[k], live[k]
        if not isinstance(g, list):
            if g != v:
                return f"{k}: golden {g}, live {v}"
            continue
        for i, (a, b) in enumerate(zip(g, v)):
            if not _same(a, b):
                return f"{k} entry {i}: golden {a}, live {b}"
        if len(g) != len(v):
            return f"{k}: golden length {len(g)}, live length {len(v)}"
    return None


def test_t2_numpy_openblas_kernel_is_prescott():
    kernels = [i.get("architecture") for i in threadpool_info() if i.get("prefix") == "libopenblas"]
    assert kernels == ["Prescott"], kernels


@pytest.fixture(scope="module")
def golden_run():
    from golden_env import golden_env

    result = golden_env("t2")
    if not result["avx512_active"]:
        pytest.skip("T2 needs numpy's AVX-512 code (the golden files' environment); this CPU has none "
                    f"(numpy dispatch: {result['numpy_dispatch']})")
    return result


@pytest.mark.parametrize("fname", FILES)
def test_t2_golden(fname, golden_run):
    diff = golden_run["diffs"][fname]
    env = (f"here: Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, "
           f"numpy AVX-512 targets {golden_run['avx512_active']}; "
           f"golden: Python {INDEX['python']}, NumPy {INDEX['numpy']}, SciPy {INDEX['scipy']}")
    assert diff is None, f"{fname}: first difference {diff} ({env})"


def test_t2_needs_the_golden_numpy_environment():
    """In the study setting (numpy without AVX-512) the golden traces do not reproduce: the reason T2 runs
    in tests/golden_env.py. Skipped where numpy has no AVX-512 code anyway."""
    from experiments.cpu_env import NUMPY_AVX512_TARGETS

    assert os.environ["NPY_DISABLE_CPU_FEATURES"] == " ".join(NUMPY_AVX512_TARGETS)
    gold = json.load(open(os.path.join(GOLDEN, "default__mfh3_good__s0.json")))
    live = json.loads(json.dumps(mg.trace(gold["setting"], TASKS[gold["task"]], gold["seed"])))
    from golden_env import golden_env

    if not golden_env("t2")["avx512_active"]:
        pytest.skip("no AVX-512 code in numpy on this CPU")
    assert compare(gold, live) is not None
