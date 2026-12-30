"""The Modal functions of the short-trainings measurement (POST HOC).

Images, processor settings, memory and data Volume are those of the test runs (experiments/modal_app.py); only this folder's code is
added. No optimizer runs here: a job is a list of [configuration, fidelity, running index], and the answer is the search loss of each.
A query that fails is returned with its error and is not repeated. Called by ask.py.
"""
from __future__ import annotations

from pathlib import Path

import modal

from experiments.modal_app import DATA, PROJ, TASK_DATA, data_volume, image, jahs_image, llm_image

HERE = Path(__file__).resolve().parent
SEED = 2027
MAX_CONTAINERS = 40
_CODE = dict(remote_path=f"{PROJ}/post_hoc/short_trainings", ignore=["work", "out", "tests", "**/__pycache__"])

app = modal.App("bses-ch8-short-trainings")
_COMMON = dict(volumes={DATA: data_volume}, cpu=1, timeout=3600, retries=0, max_containers=MAX_CONTAINERS, scaledown_window=2)


def answer(job: dict, data_root: str = TASK_DATA) -> dict:
    """The search losses of one job, as an optimizer would see them (experiments.runner.build_study_task, seed 2027)."""
    import math
    import os
    import time

    from ConfigSpace.util import deactivate_inactive_hyperparameters

    from experiments.runner import build_study_task, hardware_info, image_group, load_tasks, lock_hashes, package_versions

    t0 = time.perf_counter()
    entry = load_tasks()[job["task_id"]][1]
    st = build_study_task(entry, data_root, seed=SEED)
    t1 = time.perf_counter()
    values, errors = [], {}
    try:
        for config, fidelity, i in job["items"]:
            try:
                # the configuration object the runner builds from an optimizer's proposal
                c = deactivate_inactive_hyperparameters(dict(config), st.configspace)
                c.check_valid_configuration()
                v = float(st.objective(c, st.spec.evaluated(fidelity), i))
                if not math.isfinite(v):
                    raise ValueError(f"objective returned a non-finite value ({v})")
            except Exception as e:  # reported with the answer, never hidden and never repeated
                v, errors[str(i)] = None, f"{type(e).__name__}: {e}"
            values.append(v)
    finally:
        st.close()
    t2 = time.perf_counter()
    group = image_group(entry["benchmark"])
    env = {"llm": "BSES_LLM_PYTHON", "jahs": "BSES_JAHS_PYTHON"}.get(group)
    hw = hardware_info()
    return {"values": values, "errors": errors, "build_s": t1 - t0, "query_s": t2 - t1, "container": os.environ.get("MODAL_TASK_ID"),
            "host": {k: hw.get(k) for k in ("cpu_id", "cpu_isa", "blas_env", "numpy_dispatch")}, "lock_sha256": lock_hashes(group),
            "packages": package_versions(), "packages_server": package_versions(os.environ[env]) if env else None,
            "total_s": time.perf_counter() - t0}


@app.function(image=image.add_local_dir(HERE, **_CODE), memory=2048, **_COMMON)
def ask_main(job: dict) -> dict:
    return answer(job)


@app.function(image=image.add_local_dir(HERE, **_CODE), memory=4096, **_COMMON)
def ask_main_4g(job: dict) -> dict:
    return answer(job)


@app.function(image=llm_image.add_local_dir(HERE, **_CODE), memory=4096, **_COMMON)
def ask_llm(job: dict) -> dict:
    return answer(job)


@app.function(image=jahs_image.add_local_dir(HERE, **_CODE), memory=4096, **_COMMON)
def ask_jahs(job: dict) -> dict:
    return answer(job)


FUNCTIONS = {"yahpo": (ask_main, 2.0), "hpo_rl_bench": (ask_main, 2.0), "pd1": (ask_main_4g, 4.0), "jahs_bench_201": (ask_jahs, 4.0),
             "bolt": (ask_llm, 4.0)}  # benchmark -> (function, GiB), as in experiments/manifest.py
