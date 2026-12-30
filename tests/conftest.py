"""Local test configuration: the same OpenBLAS setting as every Modal image.

OPENBLAS_CORETYPE=Prescott (OpenBLAS's generic kernel) and OPENBLAS_NUM_THREADS=1 make floating-point
results bit-identical on any x86 machine; with them the reference reproduces reference/golden (test T2).
OpenBLAS reads these variables only when it is loaded, so they are set here, before any test module
imports numpy, and checked at session start.

NumPy's OpenBLAS (0.3.23) reports the forced kernel as "Prescott". SciPy's own OpenBLAS (0.3.30) reports
the same setting as "Katmai". Either way the kernel follows the setting, not the CPU (without the
setting both report SkylakeX on the laptop; with OPENBLAS_CORETYPE=Haswell both report Haswell).
"""
import os
import sys

from experiments.cpu_env import CPU_ENV, avx512_active, numpy_dispatch

# also numpy's own SIMD dispatch without AVX-512 (NPY_DISABLE_CPU_FEATURES)
os.environ.update(CPU_ENV)

if "numpy" in sys.modules:
    raise RuntimeError("numpy was imported before tests/conftest.py set OPENBLAS_CORETYPE and "
                       "NPY_DISABLE_CPU_FEATURES; "
                       "run the tests with python -m pytest from the repository root")


def pytest_sessionstart(session):
    import numpy  # noqa: F401  (loads numpy's OpenBLAS)
    import scipy.linalg  # noqa: F401  (loads SciPy's OpenBLAS)
    from threadpoolctl import threadpool_info

    forced = {"libopenblas": "prescott", "libscipy_openblas": "katmai"}
    bad = [(i["filepath"], i.get("architecture")) for i in threadpool_info()
           if i.get("internal_api") == "openblas" and str(i.get("architecture")).lower() != forced.get(i["prefix"])]
    if bad:
        raise RuntimeError(f"OpenBLAS is not using the kernel OPENBLAS_CORETYPE=Prescott forces: {bad}")
    active = avx512_active(numpy_dispatch())
    if active:
        raise RuntimeError(f"numpy still dispatches AVX-512 code despite NPY_DISABLE_CPU_FEATURES: {active}")
