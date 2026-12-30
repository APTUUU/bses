"""Builds the job list for a phase (pilot, dev or test): experiments/jobs/<phase>.jsonl.

Usage: python -m experiments.manifest --phase pilot|dev|test
The job list must have exactly the expected number of jobs (tasks x methods x seeds).

- pilot: 3 development tasks (one YAHPO task with fidelity repl,
  one LCBench task, one HPO-RL-Bench task), the 8 baselines plus the dummy method through the BSES
  adapter path, 2 seeds, B from benchmarks/cost.py.
- dev: the 31 ready development tasks, the 8 baselines plus the BSES settings of
  experiments/sensitivity.yaml (17, written before the development phase), 10 seeds.
- test: only after the tag v1.0-freeze exists (study rule 2); the 47 test tasks and the 14 methods
  of the freeze, 20 seeds.
Seeds are 0..n-1 for each phase.

Each job: job_id, phase, task_id, task_list, benchmark, method_id, seed, budget, group (Modal image:
main, llm for BoLT, jahs for JAHS-Bench-201) and memory_mb (Modal memory request).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from benchmarks.cost import DEFAULT_BUDGET
from experiments import history
from experiments.runner import ROOT, image_group, job_id, load_methods, load_tasks

PILOT_TASKS = ("yahpo/rbv2_rpart/1468/repl", "yahpo/lcbench/167168/epoch", "hpo_rl_bench/DQN/Asteroids-v0")
SEEDS = {"pilot": 2, "dev": 10, "test": 20}
EXPECTED_TASKS = {"pilot": 3, "dev": 31, "test": 47}
MEMORY_MB = {"main": 2048, "llm": 4096, "jahs": 4096}
MEMORY_MB_PD1 = 4096  # 4 GiB for PD1 and JAHS
FREEZE_TAG = "v1.0-freeze"
JOBS_DIR = ROOT / "experiments" / "jobs"
PROTOCOL_DEVELOPMENT = ROOT / "docs" / "protocols" / "development_phase.md"
CODE_PATHS = ("bses", "bses_carps", "benchmarks", "experiments", "requirements")  # everything a run uses


def freeze_tag_exists() -> bool:
    """True if the tag exists. Without the history of the study there is nothing to ask, and the check is skipped."""
    if history.skipped(ROOT):
        return True
    r = subprocess.run(["git", "tag", "--list", FREEZE_TAG], cwd=ROOT, capture_output=True, text=True, check=True)
    return r.stdout.strip() == FREEZE_TAG


def protocol_commit(text: str) -> str | None:
    """The commit hash filled in docs/protocols/development_phase.md, or None while it is empty."""
    m = re.search(r"^\*\*Commit hash of the code of the development phase:\*\* `([0-9a-f]{40})`", text, re.M)
    return m.group(1) if m else None


def check_protocol() -> str:
    """The dev phase runs the code named in docs/protocols/development_phase.md: the hash must be filled in, and nothing
    a run uses may differ between that commit and HEAD (commits after it change only documents). Without the history of the study the second part is skipped."""
    commit = protocol_commit(PROTOCOL_DEVELOPMENT.read_text())
    if commit is None:
        raise SystemExit("docs/protocols/development_phase.md has no commit hash: fill it in and commit it first")
    if history.skipped(ROOT):
        return commit
    r = subprocess.run(["git", "diff", "--name-only", commit, "HEAD", "--", *CODE_PATHS], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    if r.stdout.strip():
        raise SystemExit(f"code changed since the protocol's commit {commit[:12]}: {r.stdout.split()}")
    return commit


def bses_settings() -> list[str]:
    data = yaml.safe_load((ROOT / "experiments" / "sensitivity.yaml").read_text()) or {}
    return list((data.get("settings") or {}).keys())


def phase_methods(phase: str) -> list[str]:
    methods = load_methods()["methods"]
    ids = [m for m, spec in methods.items() if phase in spec.get("phases", [])]
    if phase == "dev":
        settings = bses_settings()
        if len(settings) != 17:
            raise SystemExit(f"dev needs the 17 BSES settings in experiments/sensitivity.yaml (found "
                             f"{len(settings)}); they are written before the development phase")
        ids += settings
    if phase == "test" and len(ids) != 14:
        raise SystemExit(f"test needs the 14 methods of the freeze in methods.yaml (found {len(ids)})")
    return ids


def phase_tasks(phase: str) -> list[tuple[str, dict]]:
    tasks = load_tasks()
    if phase == "pilot":
        out = [(tid, tasks[tid][1]) for tid in PILOT_TASKS]
        if any(tasks[tid][0] != "dev" for tid in PILOT_TASKS):
            raise SystemExit("pilot tasks must be development tasks")
    else:
        out = [(tid, e) for tid, (lst, e) in tasks.items() if lst == phase and e["status"] == "ready"]
    if len(out) != EXPECTED_TASKS[phase]:
        raise SystemExit(f"{phase}: {len(out)} tasks, expected {EXPECTED_TASKS[phase]}")
    return out


def build(phase: str, budget: float = DEFAULT_BUDGET) -> list[dict]:
    if phase == "test" and not freeze_tag_exists():
        raise SystemExit(f"the test job list is built only after the tag {FREEZE_TAG} exists (study rule 2)")
    tasks = phase_tasks(phase)
    methods = phase_methods(phase)
    jobs = []
    for tid, entry in tasks:
        group = image_group(entry["benchmark"])
        mem = MEMORY_MB_PD1 if entry["benchmark"] == "pd1" else MEMORY_MB[group]
        for m in methods:
            for seed in range(SEEDS[phase]):
                job = {"phase": phase, "task_id": tid, "task_list": "dev" if phase == "pilot" else phase,
                       "benchmark": entry["benchmark"], "method_id": m, "seed": seed, "budget": budget,
                       "group": group, "memory_mb": mem}
                job["job_id"] = job_id(job)
                jobs.append(job)
    expected = len(tasks) * len(methods) * SEEDS[phase]
    if len(jobs) != expected or len({j["job_id"] for j in jobs}) != expected:
        raise SystemExit(f"{phase}: {len(jobs)} jobs, expected {expected} distinct")
    return jobs


def write(phase: str, jobs: list[dict]) -> Path:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = JOBS_DIR / f"{phase}.jsonl"
    path.write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    return path


def read(phase: str) -> list[dict]:
    return [json.loads(line) for line in (JOBS_DIR / f"{phase}.jsonl").read_text().splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pilot", "dev", "test"])
    args = ap.parse_args(argv)
    jobs = build(args.phase)
    path = write(args.phase, jobs)
    print(f"{len(jobs)} jobs -> {path.relative_to(ROOT)}")
    print("per method:", dict(Counter(j["method_id"] for j in jobs)))
    print("per group:", dict(Counter(j["group"] for j in jobs)))
    print("per task:", dict(Counter(j["task_id"] for j in jobs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
