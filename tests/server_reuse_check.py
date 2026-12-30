"""Container reuse check on the BoLT and JAHS-Bench-201 servers.

The dev-phase check (experiments/reuse_check.py) used development tasks only, so it never started these two
servers. This one runs the first load check of each of their 5 test tasks (experiments/load_check.py: the one
configuration of CONFIG_SEED 2026, lowest and highest fidelity, noise seed 2026) and nothing else: no
optimizer, no other configuration, search values only (study rules 2 and 5).

Each task's check is one job, repeated REPEATS times, both ways: one container per job, and REUSED_CONTAINERS
containers that take the jobs one after another. As in the test phase, each job runs in its own child process
with the environment of experiments.runner.child_env and starts and closes its own server, in the image and
with the memory of run_llm or run_jahs. After each job the container looks for server processes left behind.

Everything a job returns must be identical apart from the timing, host and memory fields (IGNORED). BoLT is
known to differ between CPU vendors in the far decimals, so jobs are compared within
each vendor, and the values are also compared with those of the first load check.

This file is in tests/ because experiments/ stays as it is at the tag v1.0-freeze.

    modal run tests/server_reuse_check.py                       # writes results/server_reuse_check/jobs.json
    python tests/server_reuse_check.py                          # compares; writes summary.json next to it
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import modal

try:  # in the container through PYTHONPATH; locally from the repository root
    from experiments.modal_app import DATA, TASK_DATA, data_volume, jahs_image, llm_image
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.modal_app import DATA, TASK_DATA, data_volume, jahs_image, llm_image
from experiments import cross_cpu, reuse_check
from experiments.load_check import CONFIG_SEED

REPEATS = 3
REUSED_CONTAINERS = 2  # per server
GROUPS = {"bolt": "llm", "jahs_bench_201": "jahs"}
IGNORED = reuse_check.IGNORED | {"server_start_s", "leftover_servers"}  # leftovers are checked on their own
OUT = Path("results/server_reuse_check")

app = modal.App("your-app-server-reuse-check")  # placeholder
_jobs_in_container = 0


def check_jobs() -> list[dict]:
    """Every BoLT and JAHS-Bench-201 task REPEATS times; the tasks alternate, so a reused container serves
    different tasks in turn."""
    from experiments.runner import load_tasks

    ids = [(t, e["benchmark"]) for t, (_, e) in load_tasks().items() if e["benchmark"] in GROUPS]
    return [{"task_id": t, "benchmark": b, "repeat": r} for r in range(REPEATS) for t, b in ids]


def child(task_id: str, out: str) -> None:
    """One job, in its own process: the first load check of one task, and the environment it ran in."""
    from experiments import load_check
    from experiments.runner import hardware_info, load_tasks, lock_hashes, package_versions

    entry = load_tasks()[task_id][1]
    group = GROUPS[entry["benchmark"]]
    row = {"phase": "test", "task_id": task_id, **hardware_info(), "lock_sha256": lock_hashes(group),
           "packages": package_versions(), "packages_server": package_versions(os.environ[f"BSES_{group.upper()}_PYTHON"]),
           "python_hash_seed": os.environ.get("PYTHONHASHSEED")}
    row.update(load_check.CHECKS[entry["benchmark"]](entry, Path(TASK_DATA)))
    row["status"] = "ok"
    Path(out).write_text(json.dumps(row))


def _leftover_servers() -> list[str]:
    out = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "_server.py" in cmd:
            out.append(cmd)
    return out


def _run(job: dict) -> dict:
    global _jobs_in_container
    from experiments.runner import ROOT, child_env

    _jobs_in_container += 1
    out = Path(f"/tmp/server_reuse_{_jobs_in_container}.json")
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, __file__, "--child", job["task_id"], str(out)], cwd=ROOT,
                       env=child_env({"seed": CONFIG_SEED}), capture_output=True, text=True)
    row = json.loads(out.read_text()) if p.returncode == 0 else {
        "phase": "test", "task_id": job["task_id"], "status": "failed", "error": p.stderr[-4000:]}
    return {**job, "row": {**row, "process_wall_time_s": time.perf_counter() - t0,
                           "peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
                           "modal_container_id": os.environ.get("MODAL_TASK_ID"),
                           "container_job_index": _jobs_in_container, "leftover_servers": _leftover_servers()}}


_BASE = dict(volumes={DATA: data_volume}, cpu=1, memory=4096, timeout=1800)
_REUSED = dict(**_BASE, max_containers=REUSED_CONTAINERS, scaledown_window=10)


@app.function(image=llm_image, single_use_containers=True, **_BASE)
def llm_single(job: dict) -> dict:
    return _run(job)


@app.function(image=llm_image, **_REUSED)
def llm_reused(job: dict) -> dict:
    return _run(job)


@app.function(image=jahs_image, single_use_containers=True, **_BASE)
def jahs_single(job: dict) -> dict:
    return _run(job)


@app.function(image=jahs_image, **_REUSED)
def jahs_reused(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main():
    fns = {("llm", "single"): llm_single, ("llm", "reused"): llm_reused,
           ("jahs", "single"): jahs_single, ("jahs", "reused"): jahs_reused}
    calls = [({**j, "way": way}, fns[(GROUPS[j["benchmark"]], way)].spawn(j))
             for way in ("single", "reused") for j in check_jobs()]
    res = []
    for j, c in calls:
        try:
            res.append({**j, **c.get()})
        except Exception as e:  # kept (study rule 4)
            res.append({**j, "row": {"task_id": j["task_id"], "status": "failed", "error": f"{type(e).__name__}: {e}"}})
        r = res[-1]["row"]
        print(j["way"], j["task_id"], j["repeat"], r["status"], r.get("modal_container_id"), r.get("container_job_index"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "jobs.json").write_text(json.dumps(res, indent=1))
    print(f"{len(res)} jobs -> {OUT / 'jobs.json'}")


def strip(v):
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in IGNORED}
    return [strip(x) for x in v] if isinstance(v, list) else v


def compare(jobs: list[dict], first_check: dict[str, dict]) -> dict:
    """first_check: benchmark -> its first load check. Raises nothing: every problem is listed."""
    problems = [f"{j['way']} {j['task_id']} {j['repeat']}: {j['row'].get('error')}" for j in jobs if j["row"]["status"] != "ok"]
    ok = [j for j in jobs if j["row"]["status"] == "ok"]
    expected = Counter((w, j["task_id"], j["repeat"]) for w in ("single", "reused") for j in check_jobs())
    if Counter((j["way"], j["task_id"], j["repeat"]) for j in jobs) != expected:
        problems.append("the jobs are not check_jobs() both ways")
    first: dict = {}
    across, vs_first_check = [], []
    for j in ok:
        r = j["row"]
        where = f"{j['way']} {j['task_id']} repeat {j['repeat']}"
        ref = first_check[j["benchmark"]]
        if {r["task_id"]: cross_cpu.queries({"results": [r]})[r["task_id"]]}.items() - cross_cpu.queries(ref).items():
            problems.append(f"{where}: the query is not that of the first load check")
        ref_v = {k: v for k, v in cross_cpu.values(ref).items() if k[0] == r["task_id"]}
        if cross_cpu.values({"results": [r]}) != ref_v:
            vs_first_check.append(f"{where} ({r['cpu_id']['vendor']})")
        if r["leftover_servers"]:
            problems.append(f"{where}: servers left behind {r['leftover_servers']}")
        a = first.setdefault((r["task_id"], r["cpu_id"]["vendor"]), j)
        problems += [f"{where}: {d}" for d in reuse_check.differences(strip(a["row"]), strip(r))]
    for t in sorted({k[0] for k in first}):
        rows = [strip(j["row"]) for (tid, _), j in first.items() if tid == t]
        across += [t] if any(x != rows[0] for x in rows) else []
    vendors = {w: dict(Counter(f"{j['benchmark']} {j['row']['cpu_id']['vendor']}" for j in ok if j["way"] == w))
               for w in ("single", "reused")}
    both = {f"{t} {v}": sorted({j["way"] for j in ok if (j["row"]["task_id"], j["row"]["cpu_id"]["vendor"]) == (t, v)})
            for t, v in first}
    return {"identical_within_each_cpu_vendor": not problems, "problems": problems, "n_jobs": len(jobs),
            "compared_both_ways": both, "tasks_differing_between_vendors": across, "jobs_differing_from_wp3": vs_first_check,
            "jobs_per_cpu_vendor": vendors,
            "jobs_per_container": {f"{w} {b}": sorted(Counter(j["row"]["modal_container_id"] for j in ok if j["way"] == w
                                                              and j["benchmark"] == b).values(), reverse=True)
                                   for w in ("single", "reused") for b in GROUPS},
            "ignored_fields": sorted(IGNORED)}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(sys.argv[2], sys.argv[3])
    else:
        summary = compare(json.loads((OUT / "jobs.json").read_text()),
                          {"bolt": cross_cpu.first_check_reference("bolt"), "jahs_bench_201": cross_cpu.first_check_reference("jahs")})
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
