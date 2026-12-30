"""Asks Modal for the values of the plan. POST HOC.

Usage (from the repository root):
    .venv-main/bin/python -m post_hoc.short_trainings.ask --timing      # about 100 queries per benchmark; the values are not kept
    .venv-main/bin/python -m post_hoc.short_trainings.ask --projection  # queries, jobs, time and cost; starts nothing
    .venv-main/bin/python -m post_hoc.short_trainings.ask --launch      # every job without an answer yet

Every answer is written to work/answers/ as soon as it arrives. A job that fails is written to work/failed_jobs.jsonl and reported.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import threading
import time
from pathlib import Path

from experiments import history
from post_hoc.short_trainings.plan import ROOT, WORK, entries, items_of, noiseless_configs, read_plan, slug

ANSWERS = WORK / "answers"
TIMING_TASKS = ("yahpo/rbv2_super/32/trainsize", "yahpo/rbv2_aknn/4541/trainsize", "pd1/imagenet_resnet_512",
                "jahs_bench_201/fashion_mnist", "hpo_rl_bench/SAC/Ant-v2", "bolt/qwen3_8b_lora/tokens")
COST_LIMIT_USD = 1.0  # the launch stops by itself above this
CONTAINER_S = 15.0  # container start, and idle time before it closes, per job
FIRST_QUERY_S = {"pd1": 14.8}  # PD1 loads its surrogate at the first query: median over the 20 BSES test runs on imagenet_resnet_512
TARGET_S = 60.0  # query time of one job; BoLT tasks are one job each (one container per task)


def digest(items: list) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def git_commit() -> str:
    """HEAD; stops if a tracked file changed or a file of this folder is not committed. Without Git there is no commit to record."""
    if history.commit_or_none(ROOT) is None:
        history.skipped(ROOT)
        return "no Git repository"
    dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!paper_assets"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit first:\n{dirty}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def jobs(seconds_per_query: dict[str, float] | None = None) -> list[dict]:
    """Every job of the measurement, without its items: search jobs of one task are parts [start, stop) of items_of(plan)."""
    out = []
    for task, e in entries().items():
        p = read_plan(task)
        items = items_of(p)
        per_query = (seconds_per_query or {}).get(task, p["eval_time_median_s"] + 0.001)
        n = 1 if e["benchmark"] in ("bolt", "hpo_rl_bench") else max(1, math.ceil(len(items) * per_query / TARGET_S))
        size = math.ceil(len(items) / n)
        for k in range(n):
            part = items[k * size:(k + 1) * size]
            out.append({"kind": "search", "task_id": task, "benchmark": e["benchmark"], "start": k * size, "stop": k * size + len(part),
                        "sha256": digest(part), "seconds": len(part) * per_query})
        if configs := noiseless_configs(p):
            out.append({"kind": "noiseless", "task_id": task, "benchmark": "bolt", "variant": e["variant"], "start": 0, "stop": len(configs),
                        "sha256": digest(configs), "seconds": len(configs) * per_query})
    return out


def answer_file(job: dict) -> Path:
    return ANSWERS / f"{job['kind']}__{slug(job['task_id'])}__{job['start']:06d}.json.gz"


def content(job: dict) -> list:
    p = read_plan(job["task_id"])
    part = (items_of(p) if job["kind"] == "search" else noiseless_configs(p))[job["start"]:job["stop"]]
    if digest(part) != job["sha256"]:
        raise SystemExit(f"{job['task_id']}: the plan changed")
    return part


def cost_so_far(states: list[dict], elapsed: float, max_containers: int) -> float:
    """Estimated dollars spent. states: one per job in the order they were started, with function, gib, arrived_s (None while open) and total_s.
    A function runs at most max_containers jobs at once, so its job number k began when k - max_containers + 1 others had ended."""
    from analysis.job_cost import job_cost_usd

    usd = 0.0
    for fn in {x["function"] for x in states}:
        mine = [x for x in states if x["function"] == fn]
        ends = sorted(x["arrived_s"] for x in mine if x["arrived_s"] is not None)
        for k, x in enumerate(mine):
            wait = k - max_containers + 1
            if x["arrived_s"] is not None:
                usd += job_cost_usd((x["total_s"] if x["total_s"] is not None else x["arrived_s"]) + CONTAINER_S, x["gib"])
            elif wait <= len(ends):  # running (or about to start) since then
                usd += job_cost_usd(elapsed - (ends[wait - 1] if wait > 0 else 0.0), x["gib"])
    return usd


def run(todo: list[dict], store: bool) -> list[dict]:
    """Runs the jobs, writes each answer as it arrives, and returns the jobs with their times (and errors). Stops everything if the estimated
    cost goes above COST_LIMIT_USD; the answers that arrived are kept."""
    from analysis import modal_scores
    from post_hoc.short_trainings import modal_app

    done: list[dict | None] = [None] * len(todo)
    parts = [content(j) for j in todo]
    with modal_scores.app.run(), modal_app.app.run():
        t0 = time.time()
        states, calls = [], []
        for j, part in zip(todo, parts):
            fn, gib = modal_app.FUNCTIONS[j["benchmark"]]
            if j["kind"] == "noiseless":  # the function of the main analysis, one container per task
                calls.append(modal_scores.bolt_noiseless.spawn(j["variant"], part))
            else:
                calls.append(fn.spawn({"task_id": j["task_id"], "items": part}))
            states.append({"function": (j["kind"], fn.tag if hasattr(fn, "tag") else id(fn)), "gib": gib, "arrived_s": None, "total_s": None})

        def wait(k: int) -> None:
            j = todo[k]
            try:
                a = calls[k].get()
                if store:
                    ANSWERS.mkdir(parents=True, exist_ok=True)
                    answer_file(j).write_bytes(gzip.compress(json.dumps({"job": j, **a}).encode(), 3, mtime=0))
                r = {**j, "status": "ok", "query_errors": len(a.get("errors") or {}), "arrived_s": time.time() - t0,
                     **{x: a.get(x) for x in ("build_s", "query_s", "total_s", "container")}}
            except BaseException as e:  # the whole job failed: reported, not repeated
                r = {**j, "status": "failed", "error": f"{type(e).__name__}: {e}", "query_errors": 0, "arrived_s": time.time() - t0, "total_s": None}
            states[k].update(arrived_s=r["arrived_s"], total_s=r["total_s"])
            done[k] = r

        threads = [threading.Thread(target=wait, args=(k,), daemon=True) for k in range(len(todo))]
        for t in threads:
            t.start()
        shown, usd = 0.0, 0.0
        while any(d is None for d in done):
            time.sleep(1)
            elapsed = time.time() - t0
            usd = cost_so_far([dict(x) for x in states], elapsed, modal_app.MAX_CONTAINERS)
            if elapsed - shown >= 20:
                shown = elapsed
                print(f"{elapsed:5.0f} s: {sum(d is not None for d in done)} of {len(todo)} jobs back, about ${usd:.3f}", flush=True)
            if usd > COST_LIMIT_USD:
                print(f"STOPPED: the estimated cost ${usd:.2f} is above ${COST_LIMIT_USD:.2f}", flush=True)
                break
    out = [d or {**j, "status": "failed", "error": "stopped at the cost limit", "query_errors": 0, "total_s": None} for d, j in zip(done, todo)]
    for r in out:
        if r["status"] != "ok":
            print("FAILED", r["task_id"], r["start"], r["error"][:300], flush=True)
            with open(WORK / "failed_jobs.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
    print(f"estimated cost: ${cost_so_far(states, time.time() - t0, modal_app.MAX_CONTAINERS):.3f}")
    return out


def timing() -> None:
    commit, todo = git_commit(), []
    for task in TIMING_TASKS:
        p = read_plan(task)
        for kind, rows in (("search", items_of(p)[:100]), ("noiseless", noiseless_configs(p)[:100])):
            if rows:
                todo.append({"kind": kind, "task_id": task, "benchmark": p["benchmark"], "variant": entries()[task].get("variant"), "start": 0,
                             "stop": len(rows), "sha256": digest(rows)})
    t0 = time.time()
    done = run(todo, store=False)
    for d, p in ((d, read_plan(d["task_id"])) for d in done):
        d["logged_eval_time_s"] = p["eval_time_median_s"]
        print(d["kind"], d["task_id"], d["status"], d.get("error", ""), {k: round(d[k], 3) for k in ("build_s", "query_s", "total_s", "arrived_s")
                                                                         if d.get(k) is not None}, "logged s/query", p["eval_time_median_s"])
    (WORK / "timing.json").write_text(json.dumps({"commit": commit, "round_trip_s": time.time() - t0, "jobs": done}, indent=1))


def projection() -> dict:
    """Time and cost from the timing run: seconds per query = the test runs' median time of the task + the extra time per query that the timing
    run measured for the benchmark; per job also the time to build the task, PD1's first query, and 15 s for the container."""
    from analysis.job_cost import job_cost_usd
    from post_hoc.short_trainings.modal_app import FUNCTIONS, MAX_CONTAINERS

    timed = {(d["kind"], d["task_id"]): d for d in json.loads((WORK / "timing.json").read_text())["jobs"]}
    extra, build = {}, {}
    for (kind, task), d in timed.items():
        if kind == "search":
            b = d["benchmark"]
            extra[b] = max(extra.get(b, 0.0), (d["query_s"] - FIRST_QUERY_S.get(b, 0.0)) / (d["stop"] - d["start"])
                           - d["logged_eval_time_s"])
            build[b] = max(build.get(b, 0.0), d["total_s"] - d["query_s"])
    per_query = {t: read_plan(t)["eval_time_median_s"] + max(0.0, extra[e["benchmark"]]) for t, e in entries().items()}
    js = jobs(per_query)
    rows = {}
    for j in js:
        gib = FUNCTIONS[j["benchmark"]][1]
        s = j["seconds"] + build[j["benchmark"]] + FIRST_QUERY_S.get(j["benchmark"], 0.0) + CONTAINER_S
        r = rows.setdefault(j["benchmark"], {"queries": 0, "jobs": 0, "container_s": 0.0, "usd": 0.0, "longest_job_s": 0.0})
        r["queries"] += j["stop"] - j["start"]
        r["jobs"] += 1
        r["container_s"] += s
        r["usd"] += job_cost_usd(s, gib)
        r["longest_job_s"] = max(r["longest_job_s"], s)
    total = {k: sum(r[k] for r in rows.values()) for k in ("queries", "jobs", "container_s", "usd")}
    out = {"per_benchmark": rows, "total": total, "at_least_s": max(max(r["longest_job_s"] for r in rows.values()), total["container_s"] / MAX_CONTAINERS)}
    print(json.dumps(out, indent=1))
    (WORK / "projection.json").write_text(json.dumps({**out, "per_query_s": per_query}, indent=1))
    return out


def launch() -> None:
    commit = git_commit()
    per_query = json.loads((WORK / "projection.json").read_text())["per_query_s"]
    todo = [j for j in jobs(per_query) if not answer_file(j).exists()]
    print(f"{len(todo)} jobs, {sum(j['stop'] - j['start'] for j in todo)} queries, commit {commit[:12]}", flush=True)
    start, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    done = run(todo, store=True)
    log = WORK / "launches.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps({"commit": commit, "start": start, "end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wall_s": time.time() - t0,
                            "jobs": done}) + "\n")
    bad = [d for d in done if d["status"] != "ok" or d["query_errors"]]
    print(f"{len(done)} jobs back in {time.time() - t0:.0f} s; {len(bad)} with a failure")
    for d in bad:
        print("  ", d["task_id"], d["start"], d.get("error", ""), d.get("query_errors"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    for name in ("timing", "projection", "launch"):
        g.add_argument(f"--{name}", action="store_true")
    a = ap.parse_args()
    timing() if a.timing else projection() if a.projection else launch()
