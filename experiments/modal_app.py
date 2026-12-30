"""Modal app: image, volumes, data setup and the load check.

Usage (from the repository root, with .venv-main active):
    modal run experiments/modal_app.py::setup_data          # fill the data Volume (once)
    modal run experiments/modal_app.py::data_report [--yahpo-manifest FILE]  # sizes, YAHPO check
    modal run experiments/modal_app.py::load_check --phases dev,test --benchmarks yahpo,pd1,hpo_rl_bench
    modal run experiments/modal_app.py::setup_bolt          # BoLT emulator weights into the data Volume
    modal run experiments/modal_app.py::setup_jahs          # JAHS-Bench-201 surrogates into the data Volume
    modal run experiments/modal_app.py::load_check --phases test --benchmarks bolt --out FILE
    modal run experiments/modal_app.py::load_check --phases test --benchmarks jahs_bench_201 --out FILE

Images: `image` (main, requirements/main.lock); `llm_image` and `jahs_image` add the llm group
(Python 3.12, requirements/llm.lock, CPU torch) or the jahs group (Python 3.10, requirements/jahs.lock)
as a second environment at /opt/llm or /opt/jahs, so the main environment can start the benchmark
server (benchmarks/servers/) as a subprocess in the same container.

The names of the app and of the two Volumes are placeholders. Set APP, DATA_VOLUME and RESULTS_VOLUME below first.

The YAHPO data are uploaded from the local computer (the checked copy, docs/environments.md):
    modal volume put <data volume> data/carps_task_data/yahpo_data /carps_task_data/yahpo_data

Job lists, runs and results:
    modal run experiments/modal_app.py::build_rl_cache       # HPO-RL-Bench search-seed cache, checked against the JSON
    python -m experiments.manifest --phase pilot              # writes experiments/jobs/pilot.jsonl (commit it)
    modal run --detach experiments/modal_app.py::launch --phase pilot
    modal run experiments/modal_app.py::status --phase pilot
    modal volume get <results volume> /pilot results/pilot

Run functions: run_main (main image, 1 CPU, 2 GiB), run_main_4g (the same with 4 GiB, for
PD1), run_llm (llm image, 4 GiB, BoLT), run_jahs (jahs image, 4 GiB, JAHS-Bench-201); each 4 h timeout and
2 retries. Each runs one job through experiments.runner.execute_job (a child process, so peak memory is the
job's own), writes the result folder to the results Volume and commits it. A job whose DONE marker
exists is skipped, so relaunching a phase runs only the missing jobs.

Container reuse: at most MAX_CONTAINERS containers per function
take the jobs one after another, instead of about one container per job. The guards are in
experiments/runner.py; the check that both ways give the same results:
    modal run experiments/modal_app.py::reuse_check
    modal volume get <results volume> /reuse_check results/reuse_check
    python -m experiments.reuse_check results/reuse_check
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
MAX_DOWNLOAD_BYTES = 3 * 10**9  # limit for the downloads of setup_data: 3 GB

try:  # in the container through PYTHONPATH; locally from the repository root
    from experiments.cpu_env import CPU_ENV, numpy_dispatch
except ImportError:
    import sys

    sys.path.insert(0, str(ROOT))
    from experiments.cpu_env import CPU_ENV, numpy_dispatch

_ignore = ["**/__pycache__", "**/*.pyc", "jobs"]
UV_VERSION = "0.14.0"  # the uv that builds the group environments (same as on the local computer)
base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(requirements=[str(ROOT / "requirements" / "main.lock")])
    .env({
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        # bit-identical results on any machine: OpenBLAS's generic kernel
        # and numpy without AVX-512 dispatch; experiments/cpu_env.py. The llm and jahs images
        # are built from this one and inherit it, and the benchmark servers inherit the environment
        **CPU_ENV,
        "NUMEXPR_NUM_THREADS": "1", "PYTHONPATH": PROJ, "CARPS_TASK_DATA_DIR": TASK_DATA,
    })
)


def _group(img: modal.Image, name: str, python: str, extra: str = "", checks: tuple[str, ...] = ()) -> modal.Image:
    """Add a group environment at /opt/<name>, built from requirements/<name>.lock with uv.
    checks: build commands that must pass (default: `uv pip check`)."""
    lock = f"/opt/locks/{name}.lock"
    return (
        img.add_local_file(ROOT / "requirements" / f"{name}.lock", lock, copy=True)
        .run_commands(
            f"pip install uv=={UV_VERSION}",
            f"UV_PYTHON_INSTALL_DIR=/opt/uv-python uv venv /opt/{name} --python {python}",
            f"UV_PYTHON_INSTALL_DIR=/opt/uv-python uv pip sync {lock} --python /opt/{name}/bin/python {extra}",
            *(checks or (f"uv pip check --python /opt/{name}/bin/python",)),
        )
    )


# jahs: `uv pip check` reports one finding, "xgboost was built for a different platform". The
# installed file is xgboost 1.5.2's manylinux2014_x86_64 wheel; its WHEEL metadata (printed in the
# build log) says cp39-cp39-manylinux2014_x86_64 although the file is named py3-none; xgboost loads its
# C library through ctypes, so the tag's Python version does not matter. The check output is kept in
# the log and the gate is the actual import (which needs setuptools<82 for pkg_resources, jahs.in).
_JAHS_SITE = "/opt/jahs/lib/python3.10/site-packages"
JAHS_CHECKS = (
    "uv pip check --python /opt/jahs/bin/python || true",
    f"cat {_JAHS_SITE}/xgboost-1.5.2.dist-info/WHEEL",
    "/opt/jahs/bin/python -I -c 'import jahs_bench, xgboost, ConfigSpace, pandas, sklearn, numpy; "
    "print(xgboost.__version__, ConfigSpace.__version__, pandas.__version__, sklearn.__version__, numpy.__version__)'",
)


def _with_project(img: modal.Image) -> modal.Image:
    return (
        img.workdir(PROJ)
        .add_local_dir(ROOT / "benchmarks", f"{PROJ}/benchmarks", ignore=_ignore)
        .add_local_dir(ROOT / "experiments", f"{PROJ}/experiments", ignore=_ignore)
        .add_local_dir(ROOT / "bses", f"{PROJ}/bses", ignore=_ignore)
        .add_local_dir(ROOT / "bses_carps", f"{PROJ}/bses_carps", ignore=_ignore)
        .add_local_dir(ROOT / "requirements", f"{PROJ}/requirements", ignore=_ignore)
    )


image = _with_project(base_image)
# torch kernel pinning for BoLT (ATEN_CPU_CAPABILITY=avx2, MKL_CBWR=AVX2) was tried once
# and removed: BoLT's values still differed between AMD and Intel AVX-512
# hosts
llm_image = _with_project(
    _group(base_image, "llm", "3.12", "--torch-backend cpu").env({"BSES_LLM_PYTHON": "/opt/llm/bin/python"}))
jahs_image = _with_project(
    _group(base_image, "jahs", "3.10", checks=JAHS_CHECKS).env({"BSES_JAHS_PYTHON": "/opt/jahs/bin/python"}))

APP, DATA_VOLUME, RESULTS_VOLUME = "your-app", "your-data-volume", "your-results-volume"  # placeholders: use your own names
app = modal.App(APP, image=image)
data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)


def _du(path: Path) -> int:
    """Bytes stored under path: symlinks skipped, hard links counted once (the Hugging Face cache
    links each file into several places)."""
    seen, total = set(), 0
    for p in path.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        st = p.stat()
        if (st.st_dev, st.st_ino) not in seen:
            seen.add((st.st_dev, st.st_ino))
            total += st.st_size
    return total


def _download_pd1(report: dict) -> int:
    """PD1 surrogates exactly as mfpbench's PD1Source does (same URL, extracted to
    <datadir>/surrogates), plus a sha256 of the zip. Returns the bytes downloaded (0 if present)."""
    import hashlib
    import urllib.request
    import zipfile

    from mfpbench.setup_benchmark import PD1Source

    pd1_dir = Path(TASK_DATA) / "MFPBench" / "pd1"
    marker = pd1_dir / "DONE.json"
    if marker.exists():
        report["pd1"] = {**json.loads(marker.read_text()), "already_present": True}
        return 0
    surrogate_dir = pd1_dir / "surrogates"
    surrogate_dir.mkdir(parents=True, exist_ok=True)
    url = f"{PD1Source.surrogate_url}/{PD1Source.surrogate_version}/surrogates.zip"
    zip_path = surrogate_dir / "surrogates.zip"
    sha = hashlib.sha256()
    n = 0
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "bses-study-data-setup"})
    with urllib.request.urlopen(req, timeout=600) as r, open(zip_path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            sha.update(chunk)
            n += len(chunk)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(surrogate_dir)
    zip_path.unlink()  # extracted files are kept; the zip's hash is recorded
    info = {"url": url, "zip_bytes": n, "zip_sha256": sha.hexdigest(), "n_files": len(names),
            "extracted_bytes": _du(surrogate_dir), "seconds": round(time.time() - t0, 1),
            "mfpbench_surrogate_version": PD1Source.surrogate_version}
    marker.write_text(json.dumps(info, indent=1))
    report["pd1"] = info
    return n


@app.function(volumes={DATA: data_volume}, cpu=2, memory=8192, timeout=7200)
def setup_data() -> dict:
    """Download the PD1 surrogates and the picked HPO-RL-Bench grid files into the data Volume.

    HPO-RL-Bench: the pick rule of benchmarks/hporlbench.py. For each candidate in pick order,
    only the search-seed (0-2) files are downloaded first and the degeneracy rule is applied to them;
    the scoring-seed (6-9) files are downloaded only for the 9 accepted tasks. Only the share of the
    largest tie group is recorded, never per-configuration values.
    """
    from concurrent.futures import ThreadPoolExecutor

    from benchmarks import hporlbench as h

    report: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    downloaded = _download_pd1(report)
    data_volume.commit()

    rl_root = Path(TASK_DATA) / "hpo_rl_bench"
    rl_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    index = h.list_dataset()
    (rl_root / f"listing_{h.HF_REVISION}.json").write_text(json.dumps(index))
    eligible = h.eligible_pairs(index)
    report["hpo_rl_bench"] = {"revision": h.HF_REVISION, "n_files_listed": len(index),
                              "listing_seconds": round(time.time() - t0, 1),
                              "eligible": {f"{a}/{e}": b for (a, e), b in sorted(eligible.items())}}

    def fetch(algo: str, env: str, seeds) -> int:
        nonlocal downloaded
        entries = [index[f"{fold}/{name}"] for _, _, fold, name in h.grid_files(algo, env, seeds)]
        projected = downloaded + sum(e["size"] for e in entries)
        if projected > MAX_DOWNLOAD_BYTES:
            raise RuntimeError(f"download would reach {projected} bytes > {MAX_DOWNLOAD_BYTES}: stop and ask")
        with ThreadPoolExecutor(4) as ex:
            got = sum(ex.map(lambda e: h.download_file(e, rl_root), entries))
        downloaded += got
        return got

    checks = {}

    def is_degenerate(algo: str, env: str):
        fetch(algo, env, h.SEARCH_SEEDS)
        curves = h.read_curves(rl_root, algo, env, h.SEARCH_SEEDS)
        deg, share = h.degeneracy(h.final_means(curves))
        checks[f"{algo}/{env}"] = {"degenerate": deg, "largest_tie_share": round(share, 4),
                                   "n_configs": len(curves)}
        print(f"degeneracy check {algo}/{env}: degenerate={deg} largest tie share={share:.4f}", flush=True)
        return deg, share

    picks = h.select(eligible, is_degenerate)
    data_volume.commit()
    for p in picks:
        fetch(p.algo, p.env, h.SCORE_SEEDS)
    report["hpo_rl_bench"]["degeneracy_checks"] = checks
    report["hpo_rl_bench"]["picks"] = [p.__dict__ for p in picks]
    report["downloaded_bytes"] = downloaded
    report["volume_bytes"] = {str(p.relative_to(DATA)): _du(p) for p in sorted(Path(TASK_DATA).iterdir())
                              if p.is_dir()}
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (Path(DATA) / "setup_report.json").write_text(json.dumps(report, indent=1))
    data_volume.commit()
    print(json.dumps({k: v for k, v in report.items() if k != "hpo_rl_bench"}, indent=1))
    print(json.dumps({k: v for k, v in report["hpo_rl_bench"].items() if k != "eligible"}, indent=1))
    return report


@app.function(volumes={DATA: data_volume}, cpu=1, memory=2048, timeout=1800)
def volume_report(yahpo_manifest: dict | None = None) -> dict:
    """Sizes per folder on the data Volume; with a manifest {relative path: sha256}, checks the YAHPO copy."""
    import hashlib

    out = {"folders": {}, "total_bytes": _du(Path(DATA))}
    for p in sorted(Path(TASK_DATA).iterdir()):
        if p.is_dir():
            out["folders"][str(p.relative_to(DATA))] = _du(p)
    if yahpo_manifest:
        base = Path(TASK_DATA) / "yahpo_data"
        bad = [rel for rel, sha in yahpo_manifest.items()
               if not (base / rel).exists() or hashlib.sha256((base / rel).read_bytes()).hexdigest() != sha]
        extra = sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()
                       and str(p.relative_to(base)) not in yahpo_manifest)
        out["yahpo_check"] = {"n_files": len(yahpo_manifest), "mismatched_or_missing": bad, "extra": extra}
    print(json.dumps(out, indent=1))
    return out


@app.local_entrypoint()
def data_report(yahpo_manifest: str = "", out: str = "results/setup_data/volume_report.json"):
    """Volume sizes; with --yahpo-manifest FILE.json ({relative path: sha256}), checks the YAHPO copy."""
    manifest = json.loads(Path(yahpo_manifest).read_text()) if yahpo_manifest else None
    result = volume_report.remote(manifest)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1))


# -- BoLT and JAHS-Bench-201 data ---------------------------------------------------

BOLT_DIR = f"{TASK_DATA}/bolt"
JAHS_DIR = f"{TASK_DATA}/jahs_bench_201"
# jahs-bench 1.1.0, jahs_bench/download.py: surrogate_url (size checked by HEAD)
JAHS_SURROGATE_URL = "https://ml.informatik.uni-freiburg.de/research-artifacts/jahs_bench_201/v1.1.0/assembled_surrogates.tar"
JAHS_SURROGATE_BYTES = 1_773_977_600


@app.function(image=llm_image, volumes={DATA: data_volume}, cpu=1, memory=4096, timeout=1800)
def setup_bolt() -> dict:
    """Download the BoLT emulator weights through bolt-bench itself (its pinned revisions) into
    the data Volume, by starting each server once online, then check them against the pinned LFS hashes and
    start each again offline. About 17 MB (two 8,475,716-byte safetensors files plus small files)."""
    from benchmarks.bolt import WEIGHTS_SHA256, BoLTTask

    marker = Path(BOLT_DIR) / "DONE.json"
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "variants": {}}
    for variant in ("tokens", "model_size"):
        with BoLTTask(variant, TASK_DATA, offline=False) as t:  # start() checks the hashes
            report["variants"][variant] = {"online": t.server.info}
        data_volume.commit()
        with BoLTTask(variant, TASK_DATA, offline=True) as t:
            report["variants"][variant]["offline_ok"] = True
    report["hf_cache_bytes"] = _du(Path(BOLT_DIR))
    report["pinned_sha256"] = WEIGHTS_SHA256
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    marker.write_text(json.dumps(report, indent=1))
    data_volume.commit()
    print(json.dumps(report, indent=1))
    return report


@app.function(volumes={DATA: data_volume}, cpu=2, memory=4096, timeout=7200)
def setup_jahs() -> dict:
    """Stream jahs-bench 1.1.0's surrogate archive (the package's own URL) and extract it into
    carps_task_data/jahs_bench_201 on the data Volume, the layout jahs_bench.Benchmark(save_dir=...) reads
    (assembled_surrogates/<task>/<metric>/). The tar is never stored; its sha256 is recorded. Stops
    if the server announces a size other than the one reported before the download."""
    import hashlib
    import tarfile
    import urllib.request

    root = Path(JAHS_DIR)
    marker = root / "DONE.json"
    if marker.exists():
        info = {**json.loads(marker.read_text()), "already_present": True}
        print(json.dumps(info, indent=1))
        return info
    root.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(JAHS_SURROGATE_URL, headers={"User-Agent": "bses-study-data-setup"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        size = int(r.headers.get("Content-Length", -1))
        if size != JAHS_SURROGATE_BYTES or size > MAX_DOWNLOAD_BYTES:
            raise RuntimeError(f"announced size {size} != reported {JAHS_SURROGATE_BYTES}: stop and ask")

        class Hashing:
            def __init__(self, f):
                self.f, self.sha, self.n = f, hashlib.sha256(), 0

            def read(self, k=-1):
                b = self.f.read(k)
                self.sha.update(b)
                self.n += len(b)
                return b

        src = Hashing(r)
        names = []
        with tarfile.open(fileobj=src, mode="r|") as tar:
            for member in tar:
                tar.extract(member, root, filter="data")
                names.append(member.name)
        while src.read(1 << 20):  # hash any padding after the last member
            pass
    info = {"url": JAHS_SURROGATE_URL, "tar_bytes": src.n, "tar_sha256": src.sha.hexdigest(),
            "n_members": len(names), "extracted_bytes": _du(root / "assembled_surrogates"),
            "tasks": sorted(p.name for p in (root / "assembled_surrogates").iterdir() if p.is_dir()),
            "metrics_per_task": {p.name: sorted(q.name for q in p.iterdir() if q.is_dir())
                                 for p in (root / "assembled_surrogates").iterdir() if p.is_dir()},
            "seconds": round(time.time() - t0, 1)}
    if src.n != JAHS_SURROGATE_BYTES:
        raise RuntimeError(f"read {src.n} bytes, expected {JAHS_SURROGATE_BYTES}")
    marker.write_text(json.dumps(info, indent=1))
    data_volume.commit()
    print(json.dumps(info, indent=1))
    return info


def _load_check_body(argv: list[str]) -> dict:
    import os
    import sys
    from importlib.metadata import version

    from experiments import load_check

    out = "/tmp/load_check.json"
    code = load_check.main(argv + ["--out", out])
    result = json.loads(Path(out).read_text())
    result["meta"]["modal_container_id"] = os.environ.get("MODAL_TASK_ID")
    result["meta"]["exit_code"] = code
    result["meta"]["python_full"] = sys.version
    result["meta"]["modal"] = version("modal")
    return result


@app.function(volumes={DATA: data_volume}, cpu=1, memory=8192, timeout=3600)
def load_check_remote(argv: list[str]) -> dict:
    return _load_check_body(argv)


@app.function(image=llm_image, volumes={DATA: data_volume}, cpu=1, memory=4096, timeout=3600)
def load_check_llm(argv: list[str]) -> dict:
    return _load_check_body(argv)


@app.function(image=jahs_image, volumes={DATA: data_volume}, cpu=1, memory=8192, timeout=3600)
def load_check_jahs(argv: list[str]) -> dict:
    return _load_check_body(argv)


@app.local_entrypoint()
def load_check(phases: str = "dev,test", benchmarks: str = "yahpo,pd1,hpo_rl_bench",
               out: str = "results/load_check/load_check.json"):
    names = benchmarks.split(",")
    groups = {"bolt": load_check_llm, "jahs_bench_201": load_check_jahs}
    if len(names) > 1 and any(n in groups for n in names):
        raise SystemExit("bolt and jahs_bench_201 run in their own images: check them one at a time")
    fn = groups.get(names[0], load_check_remote)
    argv = ["--phase", *phases.split(","), "--benchmark", *names, "--data-root", TASK_DATA]
    result = fn.remote(argv)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1))
    n = len(result["results"])
    n_fail = sum(r["status"] != "ok" for r in result["results"])
    print(f"{n} tasks, {n_fail} failed -> {out}")


# -- HPO-RL-Bench cache, run functions, launch, status ------------------------------------

RESULTS = "/results"
results_volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True, version=2)
RL_TASKS = (("DQN", "Asteroids-v0"), ("PPO", "Acrobot-v1"), ("SAC", "Humanoid-v2"),  # dev
            ("DQN", "Breakout-v0"), ("DQN", "CartPole-v1"), ("PPO", "Seaquest-v0"),  # test
            ("PPO", "Hopper-v2"), ("SAC", "Ant-v2"), ("SAC", "Pendulum-v0"))


@app.function(volumes={DATA: data_volume}, cpu=1, memory=4096, timeout=3600)
def build_rl_cache_remote() -> dict:
    """Build the search-seed cache of the 9 HPO-RL-Bench tasks from their JSON files on the data Volume and
    check every cache against the JSON files (all numbers identical, source hash recorded). Reads only
    the search-seed (0-2) files."""
    from benchmarks import hporlbench as h

    json_root = Path(TASK_DATA) / "hpo_rl_bench"
    cache_root = Path(TASK_DATA) / h.CACHE_SUBDIR
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tasks": []}
    for algo, env in RL_TASKS:
        t0 = time.time()
        path = h.build_cache(json_root, cache_root, algo, env)
        built_s = time.time() - t0
        t1 = time.time()
        h.load_cache(cache_root, algo, env)
        load_s = time.time() - t1
        check = h.verify_cache(json_root, cache_root, algo, env)
        check.update({"file": str(path.relative_to(DATA)), "bytes": path.stat().st_size,
                      "build_s": round(built_s, 1), "load_s": round(load_s, 3)})
        report["tasks"].append(check)
        print(json.dumps(check), flush=True)
    report["all_identical"] = all(t["values_identical"] and t["sources_sha256_match"] for t in report["tasks"])
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (cache_root / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    data_volume.commit()
    return report


@app.local_entrypoint()
def build_rl_cache(out: str = "results/setup_data/rl_cache_report.json"):
    report = build_rl_cache_remote.remote()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print(f"all identical: {report['all_identical']} -> {out}")


MAX_CONTAINERS = 100
_jobs_in_container = 0  # counts the jobs this container has taken (recorded in each result)


def _run_job(job: dict, results_root: str = RESULTS) -> dict:
    global _jobs_in_container
    import os

    from experiments.runner import TEST_PHASE_ENV, execute_job

    if job["phase"] == "test" and job.get("freeze_tag_ok"):
        os.environ[TEST_PHASE_ENV] = "1"  # the launcher checked the tag v1.0-freeze (study rule 2)
    _jobs_in_container += 1
    job = {**job, "container_job_index": _jobs_in_container}
    results_volume.reload()
    meta = execute_job(job, results_root, TASK_DATA)
    results_volume.commit()
    return {k: meta.get(k) for k in ("job_id", "status", "error", "stop_reason", "n_evals", "total_cost", "process_wall_time_s",
                                     "peak_rss_mb", "skipped")}


_RUN_BASE = dict(volumes={DATA: data_volume, RESULTS: results_volume}, cpu=1, timeout=4 * 3600, retries=2)
# a container waits at most 10 s for its next job, so little idle time is billed at the end of a phase
_RUN = dict(**_RUN_BASE, max_containers=MAX_CONTAINERS, scaledown_window=10)


@app.function(memory=2048, **_RUN)
def run_main(job: dict) -> dict:
    return _run_job(job)


@app.function(memory=4096, **_RUN)
def run_main_4g(job: dict) -> dict:
    return _run_job(job)


@app.function(image=llm_image, memory=4096, **_RUN)
def run_llm(job: dict) -> dict:
    return _run_job(job)


@app.function(image=jahs_image, memory=4096, **_RUN)
def run_jahs(job: dict) -> dict:
    return _run_job(job)


@app.function(memory=2048, single_use_containers=True, **_RUN_BASE)
def run_check_single(job: dict) -> dict:
    """Reuse check: one container per job."""
    return _run_job(job, f"{RESULTS}/reuse_check/single")


@app.function(memory=2048, max_containers=3, scaledown_window=10, **_RUN_BASE)
def run_check_reused(job: dict) -> dict:
    """Reuse check: the same jobs on 3 reused containers."""
    return _run_job(job, f"{RESULTS}/reuse_check/reused")


@app.local_entrypoint()
def reuse_check():
    """The jobs of experiments/reuse_check.py both ways. Same phase name, so the job
    and run ids are the same; only the results root differs. Not a study phase; development tasks only."""
    from experiments.reuse_check import check_jobs

    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("the working tree has uncommitted changes: commit first")
    jobs = [{**j, "code_commit": commit, "code_dirty": False} for j in check_jobs()]
    print(f"{len(jobs)} jobs, each run both ways, at commit {commit[:12]}")
    t0 = time.time()
    calls = {w: [fn.spawn(j) for j in jobs] for w, fn in (("single", run_check_single), ("reused", run_check_reused))}
    for way, cs in calls.items():
        for j, c in zip(jobs, cs):
            r = c.get()
            print(way, j["method_id"], j["task_id"], f"seed {j['seed']}:", r["status"], r["error"] or "",
                  f"{r['process_wall_time_s']:.1f} s", "SKIPPED" if r.get("skipped") else "")
    print(f"round trip {time.time() - t0:.1f} s")


def _run_function(job: dict):
    if job["group"] == "llm":
        return run_llm
    if job["group"] == "jahs":
        return run_jahs
    return run_main_4g if job["memory_mb"] > 2048 else run_main


@app.function(volumes={RESULTS: results_volume}, cpu=1, memory=2048, timeout=1800)
def scan_results(phase: str) -> dict:
    """job_id -> {status, method_id, task_id, seed, ...} for every finished job (DONE marker) of a phase."""
    from concurrent.futures import ThreadPoolExecutor

    results_volume.reload()
    out = {}
    root = Path(RESULTS) / phase
    if not root.exists():
        return out
    done = [p for p in root.glob("*/*/seed*/DONE") if p.parent.name.removeprefix("seed").isdigit()]
    with ThreadPoolExecutor(32) as ex:  # thousands of small files on the Volume
        metas = list(ex.map(lambda p: json.loads((p.parent / "meta.json").read_text()), done))
    for meta in metas:
        out[meta["job_id"]] = {k: meta.get(k) for k in ("status", "error", "stop_reason", "method_id", "task_id", "seed",
                                                         "process_wall_time_s", "peak_rss_mb", "n_evals")}
    return out


def _git_state() -> tuple[str, bool]:
    """(commit, uncommitted changes). A copy without Git has no commit to record."""
    import subprocess

    from experiments import history

    if history.commit_or_none(ROOT) is None:
        history.skipped(ROOT)
        return "no Git repository", False

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip())
    return commit, dirty


@app.local_entrypoint()
def launch(phase: str, rerun_failed: bool = False, dry_run: bool = False):
    """Spawn every job of experiments/jobs/<phase>.jsonl that has no result yet (spawn_map, for
    `modal run --detach`). Refuses to launch from a working tree with uncommitted changes, so the
    commit recorded in each result is the code that ran. With --rerun-failed, failed jobs run again
    with unchanged settings; the failed attempt is kept next to the new one (study rule 4)."""
    from collections import Counter

    from experiments import manifest

    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("the working tree has uncommitted changes: commit first")
    jobs = manifest.read(phase)
    fresh = manifest.build(phase)
    if sorted(j["job_id"] for j in jobs) != sorted(j["job_id"] for j in fresh):
        raise SystemExit(f"experiments/jobs/{phase}.jsonl differs from a fresh build: rebuild and commit it")
    if phase == "dev":
        print(f"code as in docs/protocols/development_phase.md, commit {manifest.check_protocol()[:12]}")
    tag_ok = phase == "test" and manifest.freeze_tag_exists()
    done = scan_results.remote(phase)
    todo = [j for j in jobs if j["job_id"] not in done
            or (rerun_failed and done[j["job_id"]]["status"] == "failed")]
    for j in todo:
        j.update(code_commit=commit, code_dirty=False, rerun_failed=rerun_failed, freeze_tag_ok=tag_ok)
    print(f"{phase}: {len(jobs)} jobs, {len(done)} finished, {len(todo)} to launch at commit {commit[:12]}")
    print("to launch per method:", dict(Counter(j["method_id"] for j in todo)))
    if dry_run or not todo:
        return
    by_fn: dict = {}
    for j in todo:
        by_fn.setdefault(_run_function(j), []).append(j)
    for fn, js in by_fn.items():
        fn.spawn_map(js)
        print(f"spawned {len(js)} jobs on {fn.tag if hasattr(fn, 'tag') else fn}")


@app.local_entrypoint()
def status(phase: str):
    """Finished (ok or exhausted), failed and missing jobs per method (missing = not finished: queued,
    running or not launched)."""
    from experiments import manifest

    jobs = manifest.read(phase)
    done = scan_results.remote(phase)
    rows: dict = {}
    for j in jobs:
        r = rows.setdefault(j["method_id"], {"ok": 0, "exhausted": 0, "failed": 0, "missing": 0})
        d = done.get(j["job_id"])
        r["missing" if d is None else d["status"]] += 1
    keys = ("ok", "exhausted", "failed", "missing")
    print(f"{'method':16s} " + " ".join(f"{k:>9s}" for k in keys))
    for m, r in rows.items():
        print(f"{m:16s} " + " ".join(f"{r[k]:9d}" for k in keys))
    print(f"{'total':16s} " + " ".join(f"{sum(r[k] for r in rows.values()):9d}" for k in keys))
    for jid, d in done.items():
        if d["status"] == "failed":
            print(f"FAILED {d['method_id']} {d['task_id']} seed {d['seed']}: {d['error']}")
        elif d["status"] == "exhausted":
            print(f"EXHAUSTED {d['method_id']} {d['task_id']} seed {d['seed']}: {d.get('stop_reason')}")


@app.local_entrypoint()
def smoke_job(task_id: str, method_id: str, seed: int = 0, budget: float = 50.0):
    """Run one job synchronously in phase "smoke" (checks the run path in the image; not a study phase)."""
    from experiments.runner import image_group, job_id, load_tasks

    entry = load_tasks()[task_id][1]
    if load_tasks()[task_id][0] != "dev":
        raise SystemExit("smoke jobs run on development tasks only")
    job = {"phase": "smoke", "task_id": task_id, "method_id": method_id, "seed": seed, "budget": budget,
           "group": image_group(entry["benchmark"]), "memory_mb": 2048}
    job["job_id"] = job_id(job)
    commit, dirty = _git_state()
    job.update(code_commit=commit, code_dirty=dirty)
    t0 = time.time()
    print(json.dumps(_run_function(job).remote(job), indent=1))
    print(f"round trip {time.time() - t0:.1f} s")


@app.function(volumes={DATA: data_volume}, cpu=1, memory=2048, timeout=600)
def rl_grid_optima_remote() -> dict:
    """Best full-fidelity search value of each development HPO-RL-Bench grid (search seeds 0-2, from the
    cache), the known optimum that replaces the best value in normalized regret.
    Development tasks only: before the freeze no test grid is evaluated (study rule 2); the test
    optima are computed by the analysis after the test phase."""
    from benchmarks import hporlbench as h

    out = {}
    for algo, env in RL_TASKS[:3]:  # the 3 development tasks
        t = h.HPORLBenchTask(algo, env, Path(TASK_DATA) / "hpo_rl_bench", cache_root=Path(TASK_DATA) / h.CACHE_SUBDIR)
        out[f"hpo_rl_bench/{algo}/{env}"] = t.best_search_value()
    return out


@app.local_entrypoint()
def rl_grid_optima(out: str = "results/setup_data/rl_grid_optima.json"):
    res = rl_grid_optima_remote.remote()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# -- BSES on every dev task family; cross-CPU check of the benchmark servers ---------

BSES_CHECK_TASKS = ("yahpo/rbv2_rpart/1468/repl",       # YAHPO repl (the pilot's; levels 1-3 under decision D1-a)
                    "yahpo/rbv2_super/29/trainsize",    # YAHPO trainsize (38 dimensions, conditional)
                    "yahpo/lcbench/167168/epoch",       # LCBench (the pilot's)
                    "hpo_rl_bench/DQN/Asteroids-v0")    # HPO-RL-Bench (the pilot's)


@app.local_entrypoint()
def bses_family_check(method_id: str = "bses", seed: int = 0, budget: float = 50.0,
                      out: str = "results/bses_check/summary.json"):
    """One BSES job on one development task of each family, in phase "bses_check"
    (not a study phase), in parallel on run_main. Development tasks only. Result folders on the results Volume
    under /bses_check; the summary (status, time, memory, BSES's own CPU time) is written locally."""
    from experiments.runner import image_group, job_id, load_tasks

    tasks = load_tasks()
    commit, dirty = _git_state()
    if dirty:
        raise SystemExit("the working tree has uncommitted changes: commit first")
    jobs = []
    for tid in BSES_CHECK_TASKS:
        lst, entry = tasks[tid]
        if lst != "dev":
            raise SystemExit(f"{tid} is not a development task")
        job = {"phase": "bses_check", "task_id": tid, "method_id": method_id, "seed": seed, "budget": budget,
               "group": image_group(entry["benchmark"]), "memory_mb": 2048}
        job["job_id"] = job_id(job)
        job.update(code_commit=commit, code_dirty=False)
        jobs.append(job)
    t0 = time.time()
    res = list(run_main.map(jobs))
    for j, r in zip(jobs, res):
        r["task_id"] = j["task_id"]
        print(json.dumps(r))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"commit": commit, "jobs": res, "round_trip_s": time.time() - t0}, indent=1))
    print(f"{len(res)} jobs, round trip {time.time() - t0:.1f} s -> {out}")


def _cpu_info() -> dict:
    """CPU model, vendor, and the instruction-set flags that decide which kernels torch, xgboost and
    OpenBLAS pick."""
    import os
    import platform

    txt = Path("/proc/cpuinfo").read_text()
    first = txt.split("\n\n")[0]
    fields = dict(ln.split(":", 1) for ln in first.splitlines() if ":" in ln)
    fields = {k.strip(): v.strip() for k, v in fields.items()}
    flags = set(fields.get("flags", "").split())
    keep = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw", "avx512_vnni", "avx512_bf16", "amx_tile",
            "amx_bf16", "avx_vnni")
    return {"model": fields.get("model name"), "vendor": fields.get("vendor_id"), "family": fields.get("cpu family"),
            "model_number": fields.get("model"), "isa": [f for f in keep if f in flags],
            "machine": platform.machine(), "n_cpus_visible": os.cpu_count(),
            "blas_env": {k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS",
                                                         "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                         "ATEN_CPU_CAPABILITY", "MKL_CBWR",
                                                         "NPY_DISABLE_CPU_FEATURES")},
            "torch_cpu_capability": _torch_capability(),
            # numpy's dispatch targets in use, here and in the server environment
            "numpy_dispatch": numpy_dispatch(),
            "numpy_dispatch_server": {k: numpy_dispatch(os.environ[k]) for k in ("BSES_LLM_PYTHON", "BSES_JAHS_PYTHON")
                                      if os.environ.get(k)}}


def _torch_capability() -> str | None:
    """The ATen kernel level torch actually uses in the BoLT environment (llm image only)."""
    import os
    import subprocess

    python = os.environ.get("BSES_LLM_PYTHON")
    if not python:
        return None
    r = subprocess.run([python, "-I", "-c", "import torch; print(torch.backends.cpu.get_cpu_capability())"],
                       capture_output=True, text=True, timeout=300)
    return r.stdout.strip() or f"error: {r.stderr.strip()[-300:]}"


def _cross_cpu_body(benchmark: str) -> dict:
    """The first load check again (experiments/load_check.py, CONFIG_SEED 2026: the same one configuration
    per test task, the same fidelities and noise seed; the only queries rule 2 allows), plus the CPU."""
    result = _load_check_body(["--phase", "test", "--benchmark", benchmark, "--data-root", TASK_DATA])
    result["meta"]["cpu"] = _cpu_info()
    return result


_CROSS = dict(volumes={DATA: data_volume}, cpu=1, timeout=1800, single_use_containers=True)


@app.function(image=llm_image, memory=4096, **_CROSS)
def cross_cpu_llm(i: int) -> dict:
    return _cross_cpu_body("bolt")


@app.function(image=jahs_image, memory=8192, **_CROSS)
def cross_cpu_jahs(i: int) -> dict:
    return _cross_cpu_body("jahs_bench_201")


@app.function(memory=8192, **_CROSS)
def cross_cpu_main(i: int, benchmark: str) -> dict:
    """YAHPO (onnxruntime) on the dev tasks only, PD1 (mfpbench) with the first load check configurations
    only (its tasks are all test tasks; study rule 2)."""
    phase = {"yahpo": "dev", "pd1": "test"}[benchmark]
    result = _load_check_body(["--phase", phase, "--benchmark", benchmark, "--data-root", TASK_DATA])
    result["meta"]["cpu"] = _cpu_info()
    return result


@app.local_entrypoint()
def cross_cpu_check(n: int = 6, out_dir: str = "results/cross_cpu", benchmarks: str = "bolt,jahs"):
    """Cross-CPU check of the BoLT and JAHS-Bench-201 servers.
    Modal has no CPU-type option, so n single-use containers per server run in parallel and each records
    its CPU; the values are compared bit for bit across the CPU types that came up, and with the values of
    the first load check. Only the first load check queries are sent (study rule 2). The comparison is
    analysis-free: python -m experiments.cross_cpu results/cross_cpu."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    import functools

    fns = {"bolt": cross_cpu_llm.map, "jahs": cross_cpu_jahs.map,
           "yahpo": functools.partial(cross_cpu_main.map, kwargs={"benchmark": "yahpo"}),
           "pd1": functools.partial(cross_cpu_main.map, kwargs={"benchmark": "pd1"})}
    for name in benchmarks.split(","):
        for i, r in enumerate(fns[name](range(n), return_exceptions=True)):
            if isinstance(r, Exception):
                r = {"error": f"{type(r).__name__}: {r}"}
            (out / f"{name}_{i}.json").write_text(json.dumps(r, indent=1))
            cpu = r.get("meta", {}).get("cpu", {})
            print(name, i, cpu.get("model"), cpu.get("isa"), r.get("error") or
                  [x["status"] for x in r.get("results", [])])
