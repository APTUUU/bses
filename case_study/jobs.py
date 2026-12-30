"""GPT tuning jobs: the four methods, the job format of experiments/runner.py, and the frozen-code check.

A job is one tuning run (one method, one seed, one budget) on the GPT task. It runs through
experiments.runner.execute_job like every study job, in phase "o1", so its result folder is
<results root>/o1/<method>/o1__tinystories_gpt/seed<seed>/ (on Modal: results/o1/ on the results Volume,
never results/test/). One GPU container per tuning run (case_study/modal_gpt.py::run_o1).

The methods are the entries of experiments/methods.yaml as they are (BSES = the frozen `bses`).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from case_study.task import TASK_ID
from experiments import history

ROOT = Path(__file__).resolve().parents[1]
PHASE = "o1"
METHODS = ("random_search", "dehb", "smac_mf", "bses")
FREEZE_TAG = "v1.0-freeze"
FROZEN_PATHS = ("bses", "bses_carps", "benchmarks", "reference", "prototype_rounds", "experiments/methods.yaml",
                "experiments/sensitivity.yaml", "experiments/tasks", "requirements/main.lock", "requirements/llm.lock",
                "requirements/jahs.lock")


def make_job(method_id: str, seed: int, budget: float, task_id: str = TASK_ID) -> dict:
    from experiments.runner import job_id

    if method_id not in METHODS:
        raise ValueError(f"the GPT case study runs only {METHODS}, not {method_id}")
    job = {"phase": PHASE, "task_id": task_id, "method_id": method_id, "seed": int(seed), "budget": float(budget),
           "group": "o1"}
    job["job_id"] = job_id(job)
    return job


def frozen_code_changes(root: Path = ROOT) -> list[str]:
    """Files under the frozen paths that differ from the tag v1.0-freeze (committed or not, or untracked).
    Empty without the history of the study: the check is then skipped."""
    if history.skipped(root):
        return []

    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.split()
    changed = git("diff", "--name-only", FREEZE_TAG, "--", *FROZEN_PATHS)
    changed += git("ls-files", "--others", "--exclude-standard", "--", *FROZEN_PATHS)
    return sorted(set(changed))
