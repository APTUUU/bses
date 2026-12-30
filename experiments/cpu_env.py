"""CPU-independent numerics: the environment settings every Modal image and the local tests share.

No numpy import at module level: tests/conftest.py reads these values before numpy is loaded.

- OpenBLAS: OPENBLAS_CORETYPE=Prescott, one thread.
- NumPy's own SIMD dispatch: numpy picks AVX-512 code
  for exp, log and other loops where the CPU has it, and that code can round differently from the AVX2
  code (a log-scale hyperparameter sampled with the same seed differed in the last bit between an
  AVX-512 and an AVX2 host). NPY_DISABLE_CPU_FEATURES switches the AVX-512 dispatch targets
  off, so every host runs the AVX2 code. The value names the targets of both numpy versions in use:
  numpy 1.26.4 (main and jahs environments) dispatches AVX512F AVX512CD AVX512_KNL AVX512_KNM
  AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL; numpy 2.5.5 (llm environment) dispatches X86_V4
  AVX512_ICL AVX512_SPR. Each version issues an ImportWarning (ignored by Python by default) for the
  names it does not dispatch; both read the same variable because the BoLT server inherits the
  environment of the runner.
"""
from __future__ import annotations

import json
import subprocess

NUMPY_AVX512_TARGETS = ("AVX512F", "AVX512CD", "AVX512_KNL", "AVX512_KNM", "AVX512_SKX", "AVX512_CLX",
                        "AVX512_CNL", "AVX512_ICL", "AVX512_SPR", "X86_V4")
CPU_ENV = {
    "OPENBLAS_CORETYPE": "Prescott",
    "OPENBLAS_NUM_THREADS": "1",
    "NPY_DISABLE_CPU_FEATURES": " ".join(NUMPY_AVX512_TARGETS),
}

_PROBE = """
import json, warnings
warnings.simplefilter("ignore", ImportWarning)
import numpy
try:
    from numpy._core._multiarray_umath import __cpu_dispatch__ as d, __cpu_features__ as f
except ImportError:
    from numpy.core._multiarray_umath import __cpu_dispatch__ as d, __cpu_features__ as f
print(json.dumps({"numpy": numpy.__version__, "dispatch_targets": list(d),
                  "active_targets": [t for t in d if f.get(t)]}))
"""


def numpy_dispatch(python: str | None = None) -> dict:
    """numpy's version, its dispatch targets and those active on this CPU under the current environment,
    in this process or (python given) in another environment. Never raises: a problem is recorded."""
    try:
        if python is None:
            scope: dict = {}
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(_PROBE, scope)
            return json.loads(buf.getvalue())
        r = subprocess.run([python, "-I", "-c", _PROBE], capture_output=True, text=True, timeout=300)
        return json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr.strip()[-300:]}
    except Exception as e:  # recorded, never fatal
        return {"error": f"{type(e).__name__}: {e}"}


def avx512_active(info: dict) -> list[str]:
    """The AVX-512 dispatch targets numpy still uses (should be empty everywhere)."""
    return [t for t in info.get("active_targets", []) if t in NUMPY_AVX512_TARGETS]
