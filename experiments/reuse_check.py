"""Container reuse check: the same small batch run with one container
per job and on reused containers must give identical result files, apart from timing and container fields.

    python -m experiments.reuse_check results/reuse_check     # compares single/ with reused/

The batch (27 jobs, so 54 runs both ways, the size of the pilot): each of the 25 dev methods once, over
four development tasks (one per family) and seeds 0-9 in turn; SMAC-MF a second time (its first task is a
grid, where it ends as exhausted); and one job that must fail (an unknown method id), to show that a
failure is saved as failed and the container goes on with the next job. It checks the machinery; the
results are not used for the selection rule.

Everything in evals.jsonl, meta.json, bses_logs.json and DONE is compared, except the fields listed below.
log.txt is compared line by line with times masked.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from benchmarks.cost import DEFAULT_BUDGET
from experiments import manifest
from experiments.runner import job_id

PHASE = "reuse_check"
TASKS = ("yahpo/rbv2_rpart/1468/repl", "yahpo/rbv2_super/29/trainsize", "yahpo/lcbench/167168/epoch",
         "hpo_rl_bench/DQN/Asteroids-v0")
FAILING_METHOD = "bses_S99_does_not_exist"

TIMING = {"start_time", "end_time", "wall_time_s", "process_wall_time_s", "process_cpu_time_s", "task_build_s",
          "optimizer_setup_s", "optimizer_time_s", "eval_time_s", "bses_cpu_time_s",
          "load_time_s",  # task_info: HPO-RL-Bench cache loading
          "cpu_time"}     # bses_logs.json: BSES's own CPU time
CONTAINER = {"modal_container_id", "container_job_index", "cpu_model", "cpu_id", "cpu_isa"}  # and its host
MEMORY = {"peak_rss_mb", "peak_rss_mb_self", "peak_rss_mb_children"}  # measured, like the times
IGNORED = TIMING | CONTAINER | MEMORY


def check_jobs() -> list[dict]:
    picks = [(m, TASKS[i % len(TASKS)], i % 10) for i, m in enumerate(manifest.phase_methods("dev"))]
    picks.insert(0, ("smac_mf", TASKS[0], 0))
    picks.insert(9, (FAILING_METHOD, TASKS[0], 0))  # early, so that every container has jobs after it
    jobs = []
    for m, t, seed in picks:
        job = {"phase": PHASE, "task_id": t, "method_id": m, "seed": seed, "budget": DEFAULT_BUDGET,
               "group": "main", "memory_mb": 2048}
        jobs.append({**job, "job_id": job_id(job)})
    return jobs


def strip(v):
    """Without the ignored fields, at any depth."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in IGNORED}
    return [strip(x) for x in v] if isinstance(v, list) else v


def _load(p: Path):
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in p.read_text().splitlines()]
    return json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()


def _mask_log(text: str) -> list[str]:
    text = re.sub(r'"wall_time_s": [0-9.e+-]+', '"wall_time_s": T', text)
    lines = [re.sub(r"^\[\d\d:\d\d:\d\d\]", "[T]", ln) for ln in text.splitlines()]
    # matplotlib writes its font cache once per container: the first job's log says so
    return [ln for ln in lines if "generated new fontManager" not in ln]


def differences(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(a.keys() | b.keys())
                for d in (differences(a[k], b[k], f"{path}.{k}") if k in a and k in b else [f"{path}.{k} missing"])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b and type(a) is type(b) else [f"{path}: {a!r} != {b!r}"[:300]]


def compare(root: Path) -> dict:
    """Every job of check_jobs() in root/single against root/reused."""
    problems, logs, seen, containers, statuses = [], [], Counter(), {}, {}
    folders = {w: {str(p.parent.relative_to(root / w)) for p in (root / w).rglob("DONE")} for w in ("single", "reused")}
    if folders["single"] != folders["reused"] or len(folders["single"]) != len(check_jobs()):
        problems.append(f"finished jobs: {len(folders['single'])} single, {len(folders['reused'])} reused, "
                        f"{len(check_jobs())} expected")
    for rel in sorted(folders["single"] & folders["reused"]):
        a, b = root / "single" / rel, root / "reused" / rel
        names = {w: {p.name for p in d.iterdir()} for w, d in (("a", a), ("b", b))}
        if names["a"] != names["b"]:
            problems.append(f"{rel}: files {names}")
        for name in sorted(names["a"] & names["b"]):
            if name == "log.txt":
                if _mask_log((a / name).read_text()) != _mask_log((b / name).read_text()):
                    logs.append(rel)
                continue
            seen[name] += 1
            problems += [f"{rel}/{name}{d}" for d in differences(strip(_load(a / name)), strip(_load(b / name)))]
        for w, d in (("single", a), ("reused", b)):
            m = _load(d / "meta.json")
            containers.setdefault(w, []).append((m["modal_container_id"], m["container_job_index"], m["status"]))
            statuses.setdefault(w, Counter())[m["status"]] += 1
    return {"identical": not problems, "files_compared": dict(seen), "problems": problems, "logs_differing": logs,
            "ignored_fields": {"timing": sorted(TIMING), "container": sorted(CONTAINER), "memory": sorted(MEMORY)},
            "status": {w: dict(c) for w, c in statuses.items()},
            "jobs_per_container": {w: sorted(Counter(c for c, _, _ in v).values(), reverse=True)
                                   for w, v in containers.items()},
            "jobs_after_a_failure_in_the_same_container": sum(
                any(c2 == c and i2 < i and s2 == "failed" for c2, i2, s2 in containers.get("reused", []))
                for c, i, s in containers.get("reused", []) if s != "failed")}


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    out = compare(root)
    (root / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
