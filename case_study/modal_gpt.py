"""The Modal app of the GPT case study ("o1" in names): its own GPU image, data preparation, GPU smoke test, tuning-run function.

The main app (experiments/modal_app.py) and its images are not touched. This app builds its image from
requirements/o1.lock (main.lock's packages at the same versions, plus CUDA 12.8 torch, tokenizers and
huggingface-hub), with the same CPU environment variables as the main images (experiments/cpu_env.py).

Volumes: the data Volume (data of the GPT case study under /carps_task_data/o1_tinystories) and the results Volume
(results of the GPT case study only under /o1: phase "o1" for tuning runs, /o1/smoke for the GPU smoke test).

APP, DATA_VOLUME and RESULTS_VOLUME below are placeholders: set them to your own names first.

Usage (from the repository root, with .venv-main or .venv-o1 active):
    modal run case_study/modal_gpt.py::prepare_data     # once: download, halves, tokenizer, token files, manifest
    modal run case_study/modal_gpt.py::prepare_v2       # once: version 2 (duplicates and empty stories removed)
    modal run case_study/modal_gpt.py::verify_data      # every Volume file against case_study/frozen_data.json
    modal run case_study/modal_gpt.py::gpu_smoke        # one 50-step training on one GPU (not the timing pilot)
Tuning runs (each job from case_study/jobs.py::make_job) go to run_o1, one GPU container each.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PROJ = "/root/proj"
DATA = "/data"
TASK_DATA = f"{DATA}/carps_task_data"
RESULTS = "/results"
GPU = "A10G"  # chosen by the timing pilot (L4 got no GPU in 45 minutes); Modal names it "NVIDIA A10"
# The smoke test takes the first free type of this list (when it ran, no L4 was free for 20 minutes);
# it only shows that the image works on a GPU, and records the GPU it got. Tuning runs use GPU only (A10G).
SMOKE_GPUS = ["L4", "A10G", "L40S"]
UV_VERSION = "0.14.0"  # the uv version of the study, as in experiments/modal_app.py
RUN_TIMEOUT_S = 4 * 3600  # a projected run takes about 0.9 h
STOP_FLAG = "o1/STOP"  # on the results Volume: while it exists, a job that has not started yet does not start
N_SEEDS = 4  # docs/protocols/gpt_case_study.md, section 3
BUDGET = 50.0

try:  # in the container through PYTHONPATH; locally from the repository root
    from experiments.cpu_env import CPU_ENV
except ImportError:
    import sys

    sys.path.insert(0, str(ROOT))
    from experiments.cpu_env import CPU_ENV

_ignore = ["**/__pycache__", "**/*.pyc", "jobs"]
o1_base = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(requirements=[str(ROOT / "requirements" / "o1.lock")], extra_options="--torch-backend cu128",
                    uv_version=UV_VERSION)
    .env({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **CPU_ENV, "NUMEXPR_NUM_THREADS": "1",
        "PYTHONPATH": PROJ, "CARPS_TASK_DATA_DIR": TASK_DATA, "HF_HUB_DISABLE_TELEMETRY": "1",
    })
)
o1_image = (
    o1_base.workdir(PROJ)
    .add_local_dir(ROOT / "benchmarks", f"{PROJ}/benchmarks", ignore=_ignore)
    .add_local_dir(ROOT / "experiments", f"{PROJ}/experiments", ignore=_ignore)
    .add_local_dir(ROOT / "bses", f"{PROJ}/bses", ignore=_ignore)
    .add_local_dir(ROOT / "bses_carps", f"{PROJ}/bses_carps", ignore=_ignore)
    .add_local_dir(ROOT / "requirements", f"{PROJ}/requirements", ignore=_ignore)
    .add_local_dir(ROOT / "case_study", f"{PROJ}/case_study", ignore=_ignore)
)

APP, DATA_VOLUME, RESULTS_VOLUME = "your-app-gpt", "your-data-volume", "your-results-volume"  # placeholders: use your own names
app = modal.App(APP, image=o1_image)
data_volume = modal.Volume.from_name(DATA_VOLUME)
results_volume = modal.Volume.from_name(RESULTS_VOLUME, version=2)


def _git_state() -> tuple[str, bool]:
    """(commit, uncommitted changes). A copy without Git has no commit to record."""
    import subprocess

    from experiments import history

    if history.commit_or_none(ROOT) is None:
        history.skipped(ROOT)
        return "no Git repository", False

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    # dirty = a tracked file changed, or an untracked file in a folder the image uploads (untracked folders elsewhere,
    # such as paper_assets/, never reach the container)
    shipped = ["benchmarks", "experiments", "bses", "bses_carps", "requirements", "case_study"]
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()) or \
        bool(subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--", *shipped], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip())
    return commit, dirty


# -- data --------------------------------------------------------------------------------------------------
@app.function(volumes={DATA: data_volume}, cpu=8, memory=32768, timeout=3 * 3600)
def prepare_data_remote() -> dict:
    from case_study import data as d
    from case_study.task import DATA_SUBDIR

    data_volume.reload()
    manifest = d.prepare(Path(TASK_DATA) / DATA_SUBDIR, log=lambda s: print(s, flush=True))
    data_volume.commit()
    return manifest


@app.local_entrypoint()
def prepare_data(out_dir: str = "results/o1/setup"):
    """Prepare the data of the GPT case study once; writes the manifest locally and case_study/frozen_data.json (review, then commit)."""
    from case_study import data as d

    if d.FROZEN_FILE.exists():
        raise SystemExit(f"{d.FROZEN_FILE} exists: the data of the GPT case study are already frozen")
    t0 = time.time()
    m = prepare_data_remote.remote()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "MANIFEST.json").write_text(json.dumps(m, indent=1))
    d.FROZEN_FILE.write_text(json.dumps(d.frozen_from_manifest(m), indent=1) + "\n")
    print(f"prepared in {time.time() - t0:.0f} s; manifest -> {out_dir}/MANIFEST.json, frozen -> {d.FROZEN_FILE}")


@app.function(volumes={DATA: data_volume}, cpu=8, memory=32768, timeout=3 * 3600)
def prepare_v2_remote(frozen_v1: dict) -> dict:
    from case_study import data as d
    from case_study.task import DATA_SUBDIR

    data_volume.reload()
    manifest = d.prepare_v2(Path(TASK_DATA) / DATA_SUBDIR, frozen_v1, log=lambda s: print(s, flush=True))
    data_volume.commit()
    return manifest


@app.local_entrypoint()
def prepare_v2(out_dir: str = "results/o1/setup"):
    """Version 2 of the data; rewrites case_study/frozen_data.json from its manifest (review, commit)."""
    from case_study import data as d

    frozen_v1 = d.load_frozen()
    if frozen_v1.get("version") == 2:
        raise SystemExit("case_study/frozen_data.json already holds version 2")
    t0 = time.time()
    m = prepare_v2_remote.remote(frozen_v1)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "MANIFEST_v2.json").write_text(json.dumps(m, indent=1))
    d.FROZEN_FILE.write_text(json.dumps(d.frozen_from_manifest(m), indent=1) + "\n")
    print(f"version 2 in {time.time() - t0:.0f} s; manifest -> {out_dir}/MANIFEST_v2.json, frozen -> {d.FROZEN_FILE}")


@app.function(volumes={DATA: data_volume}, cpu=2, memory=4096, timeout=1800)
def verify_data_remote(frozen: dict) -> dict:
    from case_study import data as d
    from case_study.task import DATA_SUBDIR

    data_volume.reload()
    root = Path(TASK_DATA) / DATA_SUBDIR
    t0 = time.time()
    hashes = d.verify(root, frozen)
    manifest = json.loads((root / (d.V2_MANIFEST if frozen.get("version") == 2 else d.MANIFEST)).read_text())
    return {"n_files": len(hashes), "all_match": True, "seconds": round(time.time() - t0, 1),
            "manifest_equals_frozen": d.frozen_from_manifest(manifest) == frozen}


@app.local_entrypoint()
def verify_data(out: str = "results/o1/setup/verify_data.json"):
    from case_study import data as d

    r = verify_data_remote.remote(d.load_frozen())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


# -- GPU smoke test ------------------------------------------------------------------------------------------
@app.function(gpu=SMOKE_GPUS, volumes={DATA: data_volume, RESULTS: results_volume}, cpu=4, memory=16384, timeout=1800)
def gpu_smoke_remote(steps: int, code_commit: str, code_dirty: bool) -> dict:
    """One training of `steps` steps with the search space's default configuration on half A, seed 0, through
    O1Task (the hashes are checked, the tokens go to the GPU). Shows that the image works; not the timing pilot."""
    import subprocess

    from case_study.task import O1Task, configspace, task_entry

    t0 = time.time()
    data_volume.reload()
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    task = O1Task(task_entry(expected_gpu=None), TASK_DATA, run_seed=0)  # the smoke test runs on any GPU
    config = dict(configspace().get_default_configuration())
    t1 = time.time()
    loss = task.evaluate(config, steps, 0)
    import torch
    out = {"steps": steps, "config": config, "loss": loss, "eval": task.info["evals"][0],
           "environment": task.info["environment"], "nvidia_smi": smi,
           "data_check_s": task.info["data_check_s"], "device_load_s": task.info["device_load_s"],
           "training_call_s": time.time() - t1, "function_s": time.time() - t0,
           "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20),
           "code_commit": code_commit, "code_dirty": code_dirty, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    results_volume.reload()
    dest = Path(RESULTS) / "o1" / "smoke"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"gpu_smoke_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(out, indent=1))
    results_volume.commit()
    return out


@app.local_entrypoint()
def gpu_smoke(steps: int = 50, out: str = "results/o1/smoke/gpu_smoke.json"):
    commit, dirty = _git_state()
    t0 = time.time()
    r = gpu_smoke_remote.remote(steps, commit, dirty)
    r["round_trip_s"] = time.time() - t0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


# -- tuning runs (one GPU container per run) -------------------------------------------------------------------
@app.function(gpu=GPU, volumes={DATA: data_volume, RESULTS: results_volume}, cpu=4, memory=16384,
              timeout=RUN_TIMEOUT_S, retries=2, single_use_containers=True)
def run_o1(job: dict) -> dict:
    """One GPT tuning run through experiments.runner.execute_job (a child process), results under /results/o1/."""
    from experiments.runner import execute_job

    if job["phase"] != "o1" or not job["task_id"].startswith("o1/"):
        raise ValueError("run_o1 runs only jobs of the GPT case study (phase o1, task o1/...)")
    results_volume.reload()
    if (Path(RESULTS) / STOP_FLAG).exists():  # no new job starts once the stop flag is set
        return {"job_id": job["job_id"], "not_started": f"{STOP_FLAG} exists"}
    meta = execute_job({**job, "container_job_index": 1}, RESULTS, TASK_DATA, timeout_s=RUN_TIMEOUT_S - 600)
    results_volume.commit()
    return {k: meta.get(k) for k in ("job_id", "status", "error", "stop_reason", "n_evals", "total_cost",
                                     "process_wall_time_s", "peak_rss_mb", "skipped")}


# -- timing pilot (design numbers only, half A only) ------------------------------------------------
CPU_CORES, MEMORY_MB = 4, 16384  # every GPU container of the case study (pilot and tuning runs)
PRICE_PER_HOUR = {"L4": 0.74, "A10G": 0.99}  # Modal's list prices at the time of the study
CONTAINER_PER_HOUR = {g: p + CPU_CORES * 0.0473 + MEMORY_MB / 1024 * 0.008 for g, p in PRICE_PER_HOUR.items()}


def _save(name: str, out: dict) -> None:
    results_volume.reload()
    dest = Path(RESULTS) / "o1" / "pilot"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{name}_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(out, indent=1))
    results_volume.commit()


def _pilot1(gpu: str) -> dict:
    t0 = time.time()
    import torch

    from case_study import data as d
    from case_study import pilot
    from case_study.task import DATA_SUBDIR, environment_info
    from case_study.train import TokenData, TrainSettings

    t_import = time.time() - t0
    t1 = time.time()
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    t_cuda = time.time() - t1
    data_volume.reload()
    root = Path(TASK_DATA) / DATA_SUBDIR
    frozen = d.load_frozen()
    t2 = time.time()
    train_tokens = d.load_tokens(root, "train", frozen=frozen)
    a_tokens = d.load_tokens(root, "A", frozen=frozen)
    t_check = time.time() - t2
    td = TokenData(train_tokens, a_tokens, TrainSettings())
    load_s = td.load_s
    del td
    setup = {"imports_s": t_import, "cuda_init_s": t_cuda, "hash_check_and_read_s": t_check, "copy_to_gpu_s": load_s}
    print(f"setup: {setup}", flush=True)
    m = pilot.measure(train_tokens, a_tokens, log=lambda s: print(s, flush=True))
    import resource
    out = pilot.round_floats({"gpu_requested": gpu, "environment": environment_info(), "setup": setup, **m,
                              "peak_host_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                              "function_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _save(f"phase1_{gpu}", out)
    return out


def _pilot2(gpu: str, batch_size: int, s_max: int) -> dict:
    t0 = time.time()
    from dataclasses import replace

    from case_study import data as d
    from case_study import pilot
    from case_study.task import DATA_SUBDIR, environment_info
    from case_study.train import TrainSettings

    data_volume.reload()
    root = Path(TASK_DATA) / DATA_SUBDIR
    frozen = d.load_frozen()
    train_tokens = d.load_tokens(root, "train", frozen=frozen)
    a_tokens = d.load_tokens(root, "A", frozen=frozen)
    z = pilot.at_size(train_tokens, a_tokens, replace(TrainSettings(), batch_size=batch_size), s_max,
                      log=lambda s: print(s, flush=True))
    out = pilot.round_floats({"gpu_requested": gpu, "environment": environment_info(), **z,
                              "function_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _save(f"phase2_{gpu}", out)
    return out


_PILOT = dict(volumes={DATA: data_volume, RESULTS: results_volume}, cpu=CPU_CORES, memory=MEMORY_MB, timeout=3600)


@app.function(gpu="L4", **_PILOT)
def pilot1_l4() -> dict:
    return _pilot1("L4")


@app.function(gpu="A10G", **_PILOT)
def pilot1_a10g() -> dict:
    return _pilot1("A10G")


@app.function(gpu="L4", **_PILOT)
def pilot2_l4(batch_size: int, s_max: int) -> dict:
    return _pilot2("L4", batch_size, s_max)


@app.function(gpu="A10G", **_PILOT)
def pilot2_a10g(batch_size: int, s_max: int) -> dict:
    return _pilot2("A10G", batch_size, s_max)


@app.local_entrypoint()
def pilot_phase1(wait_s: int = 2700, out_dir: str = "results/o1/pilot"):
    """Phase 1 on L4 and A10G at the same time; a type that gets no GPU within wait_s is recorded as unavailable."""
    from case_study import pilot

    t0 = time.time()
    calls = {"L4": pilot1_l4.spawn(), "A10G": pilot1_a10g.spawn()}
    res, unavailable = {}, {}
    for gpu, fc in calls.items():
        try:
            r = fc.get(timeout=max(1, wait_s - (time.time() - t0)))
            r["round_trip_s"] = time.time() - t0
            r["container_start_s_estimate"] = r["round_trip_s"] - r["function_s"]
            res[gpu] = r
        except TimeoutError:
            fc.cancel()
            unavailable[gpu] = f"no result within {wait_s} s (no GPU free, or still running); cancelled"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "phase1.json").write_text(json.dumps({"results": res, "unavailable": unavailable}, indent=1))
    if res:
        c = pilot.choose(res, CONTAINER_PER_HOUR)
        c["container_per_hour_usd"] = CONTAINER_PER_HOUR
        (Path(out_dir) / "choice.json").write_text(json.dumps(pilot.round_floats(c), indent=1))
        print(json.dumps(pilot.round_floats(c["chosen"]), indent=1))
    print("unavailable:", unavailable)


@app.local_entrypoint()
def pilot_phase2(gpu: str, batch_size: int, s_max: int, out_dir: str = "results/o1/pilot"):
    fn = {"L4": pilot2_l4, "A10G": pilot2_a10g}[gpu]
    t0 = time.time()
    r = fn.remote(batch_size, s_max)
    r["round_trip_s"] = time.time() - t0
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "phase2.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("s_max", "batch_size", "same_seed_abs_diff", "other_seed_abs_diff",
                                        "full_training_wall_median_s")}, indent=1))
    for x in r["learning_rates"]:
        print(x["learning_rate"], x["loss"], x["diverged"])



# -- code check and learning-rate range check (A10G, half A, design numbers) -----------------------
@app.function(gpu=GPU, **_PILOT)
def range_check_remote(code_commit: str, code_dirty: bool) -> dict:
    t0 = time.time()
    from dataclasses import replace

    from case_study import data as d
    from case_study import pilot
    from case_study.task import DATA_SUBDIR, environment_info
    from case_study.train import TrainSettings

    data_volume.reload()
    root = Path(TASK_DATA) / DATA_SUBDIR
    frozen = d.load_frozen()
    tr = d.load_tokens(root, "train", frozen=frozen)
    a = d.load_tokens(root, "A", frozen=frozen)
    r = pilot.range_check(tr, a, replace(TrainSettings(), batch_size=128), 1296, log=lambda s: print(s, flush=True))
    out = pilot.round_floats({"environment": environment_info(), **r, "code_commit": code_commit, "code_dirty": code_dirty,
                              "function_s": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, 8)
    out["code_check"]["loss_repr"] = repr(r["code_check"]["loss"])
    _save("range_check", out)
    return out


@app.local_entrypoint()
def range_check(out: str = "results/o1/pilot/range_check.json"):
    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("commit first: the code check runs from the committed code")
    r = range_check_remote.remote(commit, dirty)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r.get(k) for k in ("code_check", "stopped", "extra_tested", "rule")}, indent=1))
    for x in r.get("rates", []):
        print(x["learning_rate"], x["loss"], x["diverged"], x["diverged_reason"], x["raw_loss"])



# -- the reliability set, the launch and the status -------------------------------------------------
@app.function(gpu=GPU, volumes={DATA: data_volume, RESULTS: results_volume}, cpu=CPU_CORES, memory=MEMORY_MB,
              timeout=2 * 3600, retries=2, single_use_containers=True)
def reliability_o1(part: int, code_commit: str, code_dirty: bool) -> dict:
    """One part (10 configurations x 4 levels) of the reliability set, results under /results/o1/reliability/."""
    import os

    from case_study import data as d
    from case_study import reliability as rel
    from case_study.task import DATA_SUBDIR, EXPECTED_GPU, environment_info
    from case_study.train import TokenData, TrainSettings

    results_volume.reload()
    if (Path(RESULTS) / STOP_FLAG).exists():
        return {"part": part, "not_started": f"{STOP_FLAG} exists"}
    out = Path(RESULTS) / "o1" / "reliability" / f"part{part}"
    settings = TrainSettings()
    env = environment_info()
    extra = {"code_commit": code_commit, "code_dirty": code_dirty, "modal_container_id": os.environ.get("MODAL_TASK_ID"),
             "train_settings": settings.to_dict()}
    try:
        data_volume.reload()
        root = Path(TASK_DATA) / DATA_SUBDIR
        frozen = d.load_frozen()
        data = TokenData(d.load_tokens(root, "train", frozen=frozen), d.load_tokens(root, "A", frozen=frozen), settings)
    except Exception as e:  # the data could not be loaded: saved as a failed part (study rule 4)
        import traceback
        out.mkdir(parents=True, exist_ok=True)
        meta = {"kind": "o1_reliability", "part": part, "status": "failed", "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(), "environment": env, "n_trainings": 0, "n_diverged": 0, **extra}
        (out / "rows.jsonl").write_text("")
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        (out / "DONE").write_text("failed\n")
        results_volume.commit()
        return {k: meta.get(k) for k in STATUS_KEYS_REL}
    meta = rel.run_part(part, data, settings, out, environment=env, expected_gpu=EXPECTED_GPU, extra_meta=extra,
                        log=lambda s: print(s, flush=True))
    results_volume.commit()
    return {k: meta.get(k) for k in STATUS_KEYS_REL}


STATUS_KEYS_REL = ("part", "status", "error", "n_trainings", "n_trainings_expected", "n_diverged", "wall_time_s",
                   "training_s", "start_time", "end_time", "skipped")


def tuning_jobs() -> list[dict]:
    """The 16 tuning runs, longest first (BSES, SMAC, DEHB, random search; by the times of the pilot)."""
    from case_study.jobs import make_job

    order = ("bses", "smac_mf", "dehb", "random_search")
    return [make_job(m, s, BUDGET) for m in order for s in range(N_SEEDS)]


def _status_fields(meta: dict) -> dict:
    """Status and failure fields only: never a loss, an incumbent value or a half-B value."""
    ti = meta.get("task_info") or {}
    env = ti.get("environment") or meta.get("environment") or {}
    keep = ("job_id", "method_id", "seed", "part", "status", "error", "stop_reason", "n_evals", "total_cost",
            "n_trainings", "n_trainings_expected", "process_wall_time_s", "wall_time_s", "training_s", "start_time",
            "end_time", "code_commit", "modal_container_id", "exit_code")
    out = {k: meta[k] for k in keep if k in meta}
    out["gpu"] = env.get("gpu")
    out["n_diverged"] = ti.get("n_diverged", meta.get("n_diverged"))
    return out


@app.function(volumes={RESULTS: results_volume}, cpu=1, memory=1024, timeout=600)
def scan_o1() -> dict:
    """Every GPT tuning run and reliability part on the Volume: done (with its status fields) or started (no DONE)."""
    from experiments.runner import job_dir

    results_volume.reload()
    res: dict = {"runs": {}, "reliability": {}, "stop_flag": (Path(RESULTS) / STOP_FLAG).exists()}
    for j in tuning_jobs():
        p = job_dir(RESULTS, j)
        if (p / "DONE").exists():
            res["runs"][j["job_id"]] = {"state": "done", **_status_fields(json.loads((p / "meta.json").read_text()))}
        elif p.exists():
            res["runs"][j["job_id"]] = {"state": "started", "method_id": j["method_id"], "seed": j["seed"]}
    for k in range(4):
        p = Path(RESULTS) / "o1" / "reliability" / f"part{k}"
        if (p / "DONE").exists():
            res["reliability"][k] = {"state": "done", **_status_fields(json.loads((p / "meta.json").read_text()))}
        elif p.exists():
            res["reliability"][k] = {"state": "started", "part": k}
    return res


def launch_checks() -> dict:
    """The checks before the launch; raises SystemExit if one fails. Those against the history of the study are skipped if
    that history is not here (experiments/history.py)."""
    import hashlib
    import re
    import subprocess

    from case_study import task
    from case_study.jobs import frozen_code_changes
    from experiments import history

    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("the working tree has uncommitted changes in shipped code: commit first")
    changed = frozen_code_changes()
    if changed:
        raise SystemExit(f"frozen files differ from v1.0-freeze: {changed}")
    text = (ROOT / "docs" / "protocols" / "gpt_case_study.md").read_text()
    m = re.search(r"\*\*Commit of this protocol:\*\* `([0-9a-f]{40})`.*?SHA-256 of this file as committed there: `([0-9a-f]{64})`",
                  text)
    if not m:
        raise SystemExit("docs/protocols/gpt_case_study.md holds no commit hash")
    pcommit, psha = m.groups()
    if not history.skipped(ROOT):
        committed = subprocess.run(["git", "show", f"{pcommit}:docs/protocols/gpt_case_study.md"], cwd=ROOT, capture_output=True,
                                   check=True).stdout
        if hashlib.sha256(committed).hexdigest() != psha:
            raise SystemExit("the protocol's recorded SHA-256 does not match the file at its commit")
        header = text[text.index("**Commit of this protocol:**"):text.index("Written before any tuning run")]
        if text.replace(header, "", 1) != committed.decode():
            raise SystemExit("docs/protocols/gpt_case_study.md changed after its commit (beyond the hash line)")
    want = {"GPU": (GPU, "A10G"), "EXPECTED_GPU": (task.EXPECTED_GPU, "NVIDIA A10"), "S_MAX": (task.S_MAX, 1296),
            "learning_rate": (task.SPACE["learning_rate"], (1e-4, 0.03, True)), "seeds": (N_SEEDS, 4),
            "budget": (BUDGET, 50.0), "tokens_per_step": (task.TrainSettings().batch_size * task.TrainSettings().block_size,
                                                          32768)}
    bad = {k: v for k, v in want.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"settings differ from docs/protocols/gpt_case_study.md: {bad}")
    return {"commit": commit, "protocol_commit": pcommit, "protocol_sha256": psha}


@app.local_entrypoint()
def launch(dry_run: bool = False, out: str = "results/o1/launch.json"):
    """Spawn the 16 tuning runs and the 4 reliability parts that have no result yet (for `modal run --detach`)."""
    chk = launch_checks()
    scan = scan_o1.remote()
    if scan["stop_flag"]:
        raise SystemExit(f"{STOP_FLAG} exists on the Volume: remove it first")
    jobs = [j for j in tuning_jobs() if j["job_id"] not in scan["runs"]]
    parts = [k for k in range(4) if k not in scan["reliability"]]
    for j in jobs:
        j.update(code_commit=chk["commit"], code_dirty=False)
    print(f"checks passed: commit {chk['commit'][:12]}, protocol {chk['protocol_commit'][:12]}")
    print(f"to launch: {len(jobs)} tuning runs, {len(parts)} reliability parts (already on the Volume: "
          f"{len(scan['runs'])} runs, {len(scan['reliability'])} parts)")
    if dry_run:
        return
    t = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    calls = {j["job_id"]: run_o1.spawn(j).object_id for j in jobs}
    calls.update({f"reliability/part{k}": reliability_o1.spawn(k, chk["commit"], False).object_id for k in parts})
    rec = {**chk, "launch_time": t, "gpu": GPU, "jobs": [j["job_id"] for j in jobs], "reliability_parts": parts,
           "function_calls": calls}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    print(f"spawned at {t}: {len(calls)} calls; record -> {out}")


@app.local_entrypoint()
def status(out: str = "results/o1/status.json"):
    """Counts and status fields of every run and part (no loss is read)."""
    from collections import Counter

    scan = scan_o1.remote()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(scan, indent=1))
    runs = {j["job_id"]: scan["runs"].get(j["job_id"]) for j in tuning_jobs()}
    count = Counter("missing" if r is None else r["state"] if r["state"] == "started" else r["status"]
                    for r in runs.values())
    rcount = Counter("missing" if scan["reliability"].get(k) is None else scan["reliability"][k]["state"]
                     if scan["reliability"][k]["state"] == "started" else scan["reliability"][k]["status"]
                     for k in range(4))
    print(f"tuning runs: {dict(count)}; reliability parts: {dict(rcount)}; stop flag: {scan['stop_flag']}")
    for jid, r in runs.items():
        if r and r["state"] == "done":
            print(f"{r['method_id']:14s} seed {r['seed']} {r['status']:9s} evals {r.get('n_evals')} cost "
                  f"{r.get('total_cost')} diverged {r.get('n_diverged')} gpu {r.get('gpu')} "
                  f"wall {r.get('process_wall_time_s', 0) or 0:.0f} s {r.get('error') or ''}")
    for k, r in sorted(scan["reliability"].items()):
        if r["state"] == "done":
            print(f"reliability part {k} {r['status']} trainings {r.get('n_trainings')}/{r.get('n_trainings_expected')}"
                  f" diverged {r.get('n_diverged')} gpu {r.get('gpu')} wall {r.get('wall_time_s', 0) or 0:.0f} s "
                  f"{r.get('error') or ''}")


# -- the T1 retraining and the S1 sample stories (one A10G container; reads half B) --------------------
T1_DIR = "o1/t1"
T1_TIMEOUT_S = 2 * 3600  # 16 trainings of about 60 s, the half-B evaluations and 3 x 4 stories


def analysis_commit() -> str:
    """The commit of the analysis code of the GPT case study recorded in docs/protocols/gpt_case_study.md."""
    import re

    m = re.search(r"\*\*Commit of the analysis code of the case study:\*\* `([0-9a-f]{40})`",
                  (ROOT / "docs" / "protocols" / "gpt_case_study.md").read_text())
    if not m:
        raise SystemExit("docs/protocols/gpt_case_study.md records no commit of the analysis code")
    return m.group(1)


def t1_checks() -> dict:
    """Before the T1 container: committed code, frozen files as v1.0-freeze, case_study/ as at the recorded
    analysis commit. Raises SystemExit if one fails. Without the history of the study the comparisons are skipped."""
    import subprocess

    from case_study.jobs import frozen_code_changes
    from experiments import history

    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("the working tree has uncommitted changes in shipped code: commit first")
    changed = frozen_code_changes()
    if changed:
        raise SystemExit(f"frozen files differ from v1.0-freeze: {changed}")
    ac = analysis_commit()
    diff = [] if history.skipped(ROOT) else subprocess.run(
        ["git", "diff", "--name-only", ac, "HEAD", "--", "case_study"], cwd=ROOT, capture_output=True, text=True,
        check=True).stdout.split()
    if diff:
        raise SystemExit(f"case_study/ changed after the analysis commit {ac[:12]}: {diff}")
    return {"commit": commit, "analysis_commit": ac}


@app.function(gpu=GPU, volumes={DATA: data_volume, RESULTS: results_volume}, cpu=CPU_CORES, memory=MEMORY_MB,
              timeout=T1_TIMEOUT_S, retries=2, single_use_containers=True)
def t1_o1(the_plan: dict, code_commit: str, analysis_commit_: str) -> dict:
    """The T1 retraining of every tuning run's final recipe and the S1 stories, results under /results/o1/t1/."""
    import os

    from case_study import data as d
    from case_study import t1
    from case_study.task import DATA_SUBDIR, EXPECTED_GPU, environment_info
    from case_study.train import TokenData, TrainSettings

    results_volume.reload()
    if (Path(RESULTS) / STOP_FLAG).exists():
        return {"not_started": f"{STOP_FLAG} exists"}
    out = Path(RESULTS) / T1_DIR
    settings = TrainSettings()
    env = environment_info()
    extra = {"code_commit": code_commit, "analysis_commit": analysis_commit_, "code_dirty": False,
             "modal_container_id": os.environ.get("MODAL_TASK_ID"), "train_settings": settings.to_dict()}
    try:
        data_volume.reload()
        root = Path(TASK_DATA) / DATA_SUBDIR
        frozen = d.load_frozen()
        d.verify(root, frozen, [d.TOKENIZER_FILE])
        tok = d.load_tokenizer(root)
        data = TokenData(d.load_tokens(root, "train", frozen=frozen), d.load_tokens(root, "A", frozen=frozen), settings)
        b_tokens = d.load_tokens(root, "B", allow_test=True, frozen=frozen)  # the T1 test value (protocol section 3)
    except Exception as e:  # the data could not be loaded: saved as failed (study rule 4)
        import traceback
        out.mkdir(parents=True, exist_ok=True)
        meta = {"kind": "o1_t1", "status": "failed", "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(), "environment": env, "n_trainings": 0, **extra}
        for name in ("rows.jsonl", "s1.jsonl"):
            (out / name).write_text("")
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        (out / "DONE").write_text("failed\n")
        results_volume.commit()
        return {k: meta.get(k) for k in ("status", "error", "n_trainings")}
    meta = t1.run(the_plan, data, b_tokens, settings, tok, out, environment=env, expected_gpu=EXPECTED_GPU,
                  extra_meta=extra, log=lambda s: print(s, flush=True))
    results_volume.commit()
    return {k: meta.get(k) for k in ("status", "error", "n_trainings", "n_diverged", "n_half_a_equal", "n_stories",
                                     "wall_time_s", "start_time", "end_time", "skipped")}


@app.local_entrypoint()
def t1(runs: str = "results/o1_volume/o1", out: str = "results/o1/t1_launch.json"):
    """Plan the T1 retraining from the downloaded tuning results and run it in one A10G container."""
    from case_study import t1 as t1mod

    chk = t1_checks()
    the_plan = t1mod.plan(runs)
    if len(the_plan["items"]) != 4 * N_SEEDS:
        print(f"note: {len(the_plan['items'])} final recipes (failed runs: {the_plan['failed_runs']})")
    rec = {**chk, "runs": runs, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_items": len(the_plan["items"]),
           "s1_runs": the_plan["s1_runs"]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    print(f"checks passed: commit {chk['commit'][:12]}, analysis commit {chk['analysis_commit'][:12]}; "
          f"{len(the_plan['items'])} retrainings, S1 from {the_plan['s1_runs']}")
    r = t1_o1.remote(the_plan, chk["commit"], chk["analysis_commit"])
    rec.update(result=r, end=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    Path(out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(r, indent=1))
