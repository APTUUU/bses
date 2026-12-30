"""Launches the runs of the population check on Modal (POST HOC).

Usage (from the repository root, `.venv-main/bin/python -m post_hoc.population_check.launch ...`):
    --repro        the 20 runs with the default populations (5 tasks, 2 seeds), compared with the stored test runs
    --projection   job count, time and cost; starts nothing
    --launch       every job that has no result yet, --rerun-failed: the failed ones once more, same settings
    --status       finished, failed and missing jobs
    --fetch DIR    the two run archives (experiments/copy_results.py, as for the test runs), unpacked into results/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import threading
import time
from collections import Counter
from pathlib import Path

from experiments import history
from post_hoc.population_check import versions
from post_hoc.population_check.versions import PHASE, REPRO

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent / "work"
RESULTS = ROOT / "results"
FREEZE_TAG = "v1.0-freeze"
FROZEN = ("bses", "bses_carps", "benchmarks", "experiments/methods.yaml", "experiments/sensitivity.yaml", "experiments/tasks", "experiments/modal_app.py",
          "experiments/cpu_env.py", "requirements/main.lock", "requirements/llm.lock", "requirements/jahs.lock")
REPRO_TASKS = ("yahpo/rbv2_aknn/24/repl", "pd1/cifar100_wideresnet_2048", "jahs_bench_201/cifar10", "bolt/qwen3_8b_lora/tokens",
               "hpo_rl_bench/DQN/Breakout-v0")  # the first test task of each benchmark
REPRO_SEEDS = (0, 1)
COST_LIMIT_USD = 1.0  # the launch stops by itself above this
ROW_FIELDS = ("eval_index", "config", "fidelity", "fidelity_requested", "fidelity_optimizer", "cost", "cum_cost", "value", "is_full_fidelity", "incumbent_value")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def clean_commit() -> str:
    """HEAD. Stops if something is not committed, or if a file of the study that a run uses differs from the tag v1.0-freeze.
    Without the history of the study the second check is skipped; without Git there is no commit to record."""
    if history.commit_or_none(ROOT) is None:
        history.skipped(ROOT)
        return "no Git repository"
    if dirty := git("status", "--porcelain", "--", ".", ":!paper_assets"):
        raise SystemExit(f"commit first:\n{dirty}")
    if not history.skipped(ROOT) and (changed := git("diff", "--name-only", FREEZE_TAG, "HEAD", "--", *FROZEN)):
        raise SystemExit(f"different from {FREEZE_TAG}: {changed}")
    return git("rev-parse", "HEAD")


def scan(phase: str) -> dict:
    """job_id -> status and times of every finished job, with the function of the test phase."""
    from experiments import modal_app as study

    with study.app.run():
        return study.scan_results.remote(phase)


def run(jobs: list[dict]) -> tuple[list[dict], float]:
    """Runs the jobs and waits for them. Results are on the Volume as soon as a job ends. Stops above COST_LIMIT_USD."""
    from analysis.job_cost import job_cost_usd
    from post_hoc.population_check import modal_app

    groups: dict[str, list[dict]] = {}
    for j in jobs:
        groups.setdefault(modal_app.function_name(j), []).append(j)
    memory = {j["job_id"]: j["memory_mb"] / 1024 for j in jobs}
    back: list[dict] = []
    errors: list[str] = []
    t0 = time.time()

    def collect(name: str) -> None:
        try:
            for r in getattr(modal_app, name).map(groups[name], order_outputs=False, return_exceptions=True):
                if isinstance(r, BaseException):
                    errors.append(f"{name}: {type(r).__name__}: {r}")
                else:
                    back.append(r)
        except Exception as e:  # the job counts as missing; --status shows it
            errors.append(f"{name}: {type(e).__name__}: {e}")

    with modal_app.app.run():
        print("app", modal_app.app.app_id, {k: len(v) for k, v in groups.items()}, flush=True)
        threads = [threading.Thread(target=collect, args=(name,), daemon=True) for name in groups]
        for t in threads:
            t.start()
        shown = 0.0
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            if time.time() - t0 - shown >= 20:
                shown = time.time() - t0
                usd = sum(job_cost_usd(r["process_wall_time_s"] or 0.0, memory[r["job_id"]]) for r in list(back))
                print(f"{shown:4.0f} s: {len(back)} of {len(jobs)} jobs back, ${usd:.3f} of job time, {len(errors)} errors", flush=True)
                if usd > COST_LIMIT_USD:
                    print("STOPPED: above the cost limit", flush=True)
                    break
    for e in errors:
        print("ERROR", e[:400], flush=True)
    return back, time.time() - t0


def prepare(jobs: list[dict], commit: str, rerun_failed: bool = False) -> list[dict]:
    from experiments import manifest

    ok = manifest.freeze_tag_exists()
    return [{**j, "code_commit": commit, "code_dirty": False, "rerun_failed": rerun_failed, "freeze_tag_ok": ok} for j in jobs]


def note(kind: str, **what) -> None:
    WORK.mkdir(exist_ok=True)
    with open(WORK / "launches.jsonl", "a") as f:
        f.write(json.dumps({"kind": kind, "end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **what}) + "\n")


# ---- the reproduction test ---------------------------------------------------------------------------------------------

def compare(new: Path, old: Path) -> dict:
    """Every evaluation of two run folders, field by field, without the measured times."""
    a, b = ([json.loads(x) for x in (d / "evals.jsonl").read_text().splitlines()] for d in (new, old))
    ma, mb = (json.loads((d / "meta.json").read_text()) for d in (new, old))
    differ = Counter(f for x, y in zip(a, b) for f in ROW_FIELDS if x[f] != y[f])
    return {"n_new": len(a), "n_stored": len(b), "status": [ma["status"], mb["status"]], "different_fields": dict(differ),
            "largest_value_difference": max((abs(x["value"] - y["value"]) for x, y in zip(a, b)), default=None),
            "same_vendor": ma["cpu_id"]["vendor"] == mb["cpu_id"]["vendor"], "cpu": [ma["cpu_id"], mb["cpu_id"]],
            "same_summary": all(ma[k] == mb[k] for k in ("n_evals", "total_cost", "incumbent_value", "incumbent_config", "stop_reason")),
            "same_packages": ma["packages"] == mb["packages"] and ma.get("packages_server") == mb.get("packages_server"),
            "same_locks": ma["lock_sha256"] == mb["lock_sha256"], "population_size": json.loads((new / "population.json").read_text())["population_size"],
            "equal": len(a) == len(b) == 50 and not differ}


def download(folder: str, names: list[str], target: Path) -> None:
    """Files of the results Volume, several at a time."""
    import modal
    from concurrent.futures import ThreadPoolExecutor

    from experiments.modal_app import RESULTS_VOLUME

    vol = modal.Volume.from_name(RESULTS_VOLUME, version=2)

    def one(name: str) -> None:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(vol.read_file(f"{folder}/{name}")))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, names))


def repro() -> int:
    from experiments.runner import job_dir

    commit = clean_commit()
    jobs = prepare(versions.jobs(REPRO, list(REPRO_TASKS), list(REPRO_SEEDS)), commit)
    if len(jobs) != 20:
        raise SystemExit(f"{len(jobs)} jobs, expected 20")
    back, seconds = run(jobs)
    dirs = {j["job_id"]: job_dir(".", j) for j in jobs}
    download("", [f"{dirs[r['job_id']]}/{n}" for r in back for n in ("meta.json", "evals.jsonl", "population.json", "log.txt", "DONE")], RESULTS)
    rows = []
    old = versions.defaults(REPRO)
    for j in jobs:
        stored = job_dir(RESULTS, {**j, "phase": "test", "method_id": old[j["method_id"]]})
        c = compare(RESULTS / dirs[j["job_id"]], stored) if any(r["job_id"] == j["job_id"] for r in back) else {"equal": False, "missing": True}
        rows.append({k: j[k] for k in ("method_id", "task_id", "seed")} | c)
        print("EQUAL " if c["equal"] else "DIFFERS", j["method_id"], j["task_id"], j["seed"], {k: c.get(k) for k in (
            "different_fields", "largest_value_difference", "same_vendor", "same_summary", "same_packages", "same_locks", "population_size")}, flush=True)
    WORK.mkdir(exist_ok=True)
    (WORK / "reproduction.json").write_text(json.dumps({"commit": commit, "round_trip_s": seconds, "jobs": back, "comparison": rows}, indent=1) + "\n")
    note("repro", commit=commit, seconds=seconds, jobs=len(jobs), back=len(back))
    print(f"{sum(r['equal'] for r in rows)} of {len(rows)} runs equal; {seconds:.0f} s")
    return 0 if all(r["equal"] for r in rows) else 1


# ---- the 1,880 runs ------------------------------------------------------------------------------------------------------

def read_jobs() -> list[dict]:
    """jobs.jsonl of this folder (committed), checked against a fresh build."""
    jobs = [json.loads(x) for x in (Path(__file__).parent / "jobs.jsonl").read_text().splitlines()]
    if jobs != versions.jobs(PHASE) or len(jobs) != 1880:
        raise SystemExit("jobs.jsonl differs from a fresh build")
    return jobs


def write_jobs() -> None:
    jobs = versions.jobs(PHASE)
    (Path(__file__).parent / "jobs.jsonl").write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    print(len(jobs), "jobs", dict(Counter(j["method_id"] for j in jobs)), dict(Counter(j["group"] for j in jobs)))


def projection() -> dict:
    """From the stored test runs of pso and de: the same tasks, seeds and number of trainings. Job time at Modal's list price, and the same with the
    share for container starts and idle time that the test launch had (billed cost of that app against its job time)."""
    from analysis.job_cost import job_cost_usd
    from experiments.runner import job_dir

    old, usd, seconds = versions.defaults(PHASE), 0.0, Counter()
    jobs = read_jobs()
    for j in jobs:
        m = json.loads((job_dir(RESULTS, {**j, "phase": "test", "method_id": old[j["method_id"]]}) / "meta.json").read_text())
        usd += job_cost_usd(m["process_wall_time_s"], j["memory_mb"] / 1024)
        seconds[j["group"] if j["memory_mb"] == 2048 or j["group"] != "main" else "main_4g"] += m["process_wall_time_s"]
    out = {"jobs": len(jobs), "job_hours": sum(seconds.values()) / 3600, "seconds_per_function": dict(seconds), "usd_job_time": usd}
    print(json.dumps(out, indent=1))
    return out


def launch(rerun_failed: bool) -> int:
    commit = clean_commit()
    jobs = read_jobs()
    done = scan(PHASE)
    failed = {k for k, d in done.items() if d["status"] == "failed"}
    todo = [j for j in jobs if j["job_id"] not in done or (rerun_failed and j["job_id"] in failed)]
    print(f"{len(jobs)} jobs, {len(done)} finished ({len(failed)} failed), {len(todo)} to launch at commit {commit[:12]}", flush=True)
    if not todo:
        return 0
    start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    back, seconds = run(prepare(todo, commit, rerun_failed))
    print(f"{len(back)} of {len(todo)} jobs back in {seconds:.0f} s:", dict(Counter(r["status"] for r in back)))
    note("launch", commit=commit, start=start, seconds=seconds, jobs=len(todo), back=len(back), rerun_failed=rerun_failed,
         status=dict(Counter(r["status"] for r in back)), job_seconds=sum(r["process_wall_time_s"] or 0.0 for r in back))
    return 0


def status() -> int:
    done = scan(PHASE)
    count = Counter((j["method_id"], done[j["job_id"]]["status"] if j["job_id"] in done else "missing") for j in read_jobs())
    print({f"{m}: {s}": n for (m, s), n in sorted(count.items())}, "total", sum(count.values()))
    for d in done.values():
        if d["status"] != "ok":
            print(d["status"].upper(), d["method_id"], d["task_id"], d["seed"], d["error"] or d["stop_reason"])
    return 0


def fetch(target: Path) -> int:
    """One archive per method, packed on Modal and checked file by file against the Volume, then unpacked into results/population_check/."""
    import modal

    from experiments.modal_app import RESULTS_VOLUME

    vol = modal.Volume.from_name(RESULTS_VOLUME, version=2)
    listing = [[e.path, e.size] for e in vol.listdir(PHASE, recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    WORK.mkdir(exist_ok=True)
    (WORK / "listing.json").write_text(json.dumps(listing))
    subprocess.run(["modal", "run", str(ROOT / "experiments" / "copy_results.py"), "--listing", str(WORK / "listing.json"), "--target",
                    str(target)], cwd=ROOT, check=True)
    for m in versions.defaults(PHASE):
        with tarfile.open(target / f"{PHASE}__{m}.tar.gz") as tar:
            tar.extractall(RESULTS, filter="data")
    print(f"{len(listing)} files on the Volume, unpacked into {RESULTS / PHASE}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    for name in ("repro", "projection", "launch", "status", "write-jobs"):
        g.add_argument(f"--{name}", action="store_true")
    g.add_argument("--fetch", type=Path, metavar="DIR")
    ap.add_argument("--rerun-failed", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        raise SystemExit(fetch(a.fetch.resolve()))
    raise SystemExit(repro() if a.repro else launch(a.rerun_failed) if a.launch else status() if a.status else write_jobs() if a.write_jobs
                     else 0 * len(projection()))
