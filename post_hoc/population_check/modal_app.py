"""The Modal functions of the population check (POST HOC).

Images, CPU, memory, time limit, retries, containers and Volumes are those of the test runs (experiments/modal_app.py); only this folder's code
is added. Called by launch.py.
"""
from __future__ import annotations

from pathlib import Path

import modal

from experiments.modal_app import _RUN, PROJ, RESULTS, TASK_DATA, image, jahs_image, llm_image, results_volume

HERE = Path(__file__).resolve().parent
_CODE = dict(remote_path=f"{PROJ}/post_hoc/population_check", ignore=["work", "out", "tests", "**/__pycache__"])
KEEP = ("job_id", "method_id", "task_id", "seed", "status", "error", "stop_reason", "n_evals", "total_cost", "process_wall_time_s", "peak_rss_mb", "cpu_id",
        "skipped")

app = modal.App("your-app-population-check")  # placeholder
_jobs_in_container = 0  # recorded in each result, as in the test phase


def _run_job(job: dict) -> dict:
    """As experiments/modal_app.py::_run_job, with this folder's execute_job."""
    global _jobs_in_container
    import os

    from experiments.runner import TEST_PHASE_ENV
    from post_hoc.population_check.versions import execute_job

    if job.get("freeze_tag_ok"):
        os.environ[TEST_PHASE_ENV] = "1"  # the launcher checked the tag v1.0-freeze (study rule 2)
    _jobs_in_container += 1
    results_volume.reload()
    meta = execute_job({**job, "container_job_index": _jobs_in_container}, RESULTS, TASK_DATA)
    results_volume.commit()
    return {k: meta.get(k) for k in KEEP}


@app.function(image=image.add_local_dir(HERE, **_CODE), memory=2048, **_RUN)
def run_main(job: dict) -> dict:
    return _run_job(job)


@app.function(image=image.add_local_dir(HERE, **_CODE), memory=4096, **_RUN)
def run_main_4g(job: dict) -> dict:
    return _run_job(job)


@app.function(image=llm_image.add_local_dir(HERE, **_CODE), memory=4096, **_RUN)
def run_llm(job: dict) -> dict:
    return _run_job(job)


@app.function(image=jahs_image.add_local_dir(HERE, **_CODE), memory=4096, **_RUN)
def run_jahs(job: dict) -> dict:
    return _run_job(job)


def function_name(job: dict) -> str:
    """The choice of experiments/modal_app.py::_run_function."""
    return {"llm": "run_llm", "jahs": "run_jahs"}.get(job["group"]) or ("run_main_4g" if job["memory_mb"] > 2048 else "run_main")
