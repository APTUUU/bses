"""Run checks in the numpy environment the golden files were made in.

reference/golden and the numbers in spec section 10.3 were computed with numpy's AVX-512 code. The study
(Modal images and tests/conftest.py) switches that code off with NPY_DISABLE_CPU_FEATURES, so that every
host computes the same bits. With it, all 42 golden traces differ in the last bit from the first toy value
on. So T2 and the spec's pinned example run here, in a subprocess without NPY_DISABLE_CPU_FEATURES (the
OpenBLAS setting stays), and are skipped, with the reason, on a machine where numpy has no AVX-512 code.

Usage from a test: result = golden_env("t2") ; as a script: python tests/golden_env.py t2|t3d
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def golden_env(job: str) -> dict:
    """Run `job` in the golden numpy environment; returns its JSON result (with "avx512_active")."""
    env = {k: v for k, v in os.environ.items() if k != "NPY_DISABLE_CPU_FEATURES"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(HERE)])
    r = subprocess.run([sys.executable, str(Path(__file__)), job], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"golden-environment job {job} failed:\n{r.stderr[-3000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _job_t2() -> dict:
    from bses_reference import REF_DIR, mg
    from test_bses_t2_golden import FILES, compare, TASKS

    golden = os.path.join(REF_DIR, "golden")
    diffs = {}
    for fname in FILES:
        gold = json.load(open(os.path.join(golden, fname)))
        live = json.loads(json.dumps(mg.trace(gold["setting"], TASKS[gold["task"]], gold["seed"])))
        diffs[fname] = compare(gold, live)
    return {"diffs": diffs}


def _job_t3d() -> dict:
    from bses_reference import SETTINGS, port_asks, to_settings

    default = to_settings(SETTINGS["default"])  # as in tests/test_bses_t3_new.py
    return {"start_log": {str(r): port_asks({**default, "b1_raise": r}, "mfh6_terrible", 0,
                                            return_opt=True)[1].logs["start_log"] for r in (0.20, 0.30, 0.40)}}


def main(job: str) -> None:
    assert "NPY_DISABLE_CPU_FEATURES" not in os.environ
    os.environ.setdefault("OPENBLAS_CORETYPE", "Prescott")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from experiments.cpu_env import NUMPY_AVX512_TARGETS, numpy_dispatch

    info = numpy_dispatch()
    out = {"numpy_dispatch": info,
           "avx512_active": [t for t in info.get("active_targets", []) if t in NUMPY_AVX512_TARGETS]}
    out.update({"t2": _job_t2, "t3d": _job_t3d}[job]())
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])
