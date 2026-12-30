"""HPO-RL-Bench: data selection, the degeneracy rule and the task wrapper.

Data: the Hugging Face dataset gresashala/HPO-RL-Bench-data, pinned to one revision, read with the
standard library only (no huggingface_hub; study rule 6). Each JSON file holds the evaluation
curve of one (algorithm, environment, configuration, seed) run: ``returns_eval`` has up to 100
points, one per evaluation (about every 10k environment steps, 18k on Atari).

Decisions:

- Grid: the benchmark's "static" set, 6 learning rates x 6 gammas x 3 values of the algorithm's third
  hyperparameter, restricted to the values stored for both the search seeds 0-2 and the scoring
  seeds 6-9: PPO clip {0.1, 0.2, 0.3}; SAC lr 1e-6..1e-2 (no 1e-1) and tau {0.001, 0.005, 0.01}.
  Atari files are ``*_random_*_eval.json``; classic control and MuJoCo use the extended files at
  layers=2, units=64 (SAC: units=256), as the official loader does.
- Fidelity: the evaluation index 1..100. Short curves (runs that stopped early) are filled with
  their last value, as the official loader does. An empty curve is an error.
- Search value: minus the mean return over the search seeds 0-2 at the evaluated index.
  Test value: minus the mean return over the scoring seeds 6-9 at index 100. Only analysis/ may
  read it (study rule 5): the task raises TestMetricAccessError unless built with
  allow_test=True, and in search mode it never opens a scoring-seed file.
- Grid hyperparameters are Ordinal (spec section 2, rule 6). A numeric value that misses the grid
  is snapped to the nearest grid value (ties: the smaller value) and the snap is logged.
- Pick rule: fixed cells and order; within a cell, environments in the order of
  numpy.random.default_rng(2026).permutation of their sorted names; the first environment not yet
  used whose grid files are at most 1 GB and that is not degenerate is taken.
- Degenerate: from the search seeds 0-2 only, each configuration's mean return at index 100; if more
  than half of the configurations share the same mean after rounding to 4 significant digits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from benchmarks.cost import FidelitySpec

# ---------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------
HF_REPO = "gresashala/HPO-RL-Bench-data"
HF_REVISION = "82be25c97b2fe7f4af4557cb13f7cceee4b96413"  # the head of the dataset when the tasks were chosen
DATA_PREFIX = "data_hpo_rl_bench"

ALGORITHMS = ("DQN", "PPO", "SAC")
THIRD = {"DQN": "epsilon", "PPO": "clip", "SAC": "tau"}
GAMMAS = (0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
GRID: dict[str, dict[str, tuple]] = {
    "DQN": {"lr": (-6, -5, -4, -3, -2, -1), "gamma": GAMMAS, "epsilon": (0.1, 0.2, 0.3)},
    "PPO": {"lr": (-6, -5, -4, -3, -2, -1), "gamma": GAMMAS, "clip": (0.1, 0.2, 0.3)},
    "SAC": {"lr": (-6, -5, -4, -3, -2), "gamma": GAMMAS, "tau": (0.001, 0.005, 0.01)},
}
ENV_TYPES = {  # as in the official benchmark_handler.py
    "Atari": ("Pong-v0", "Alien-v0", "BankHeist-v0", "BeamRider-v0", "Breakout-v0", "Enduro-v0",
              "Phoenix-v0", "Seaquest-v0", "SpaceInvaders-v0", "Riverraid-v0", "Tennis-v0",
              "Skiing-v0", "Boxing-v0", "Bowling-v0", "Asteroids-v0"),
    "MuJoCo": ("Ant-v2", "Hopper-v2", "Humanoid-v2"),
    "classic": ("CartPole-v1", "MountainCar-v0", "Acrobot-v1", "Pendulum-v0"),
}
SEARCH_SEEDS = (0, 1, 2)
SCORE_SEEDS = (6, 7, 8, 9)
N_EVAL = 100
FIDELITY = FidelitySpec(name="eval_index", min=1, max=N_EVAL, integer=True, benchmark="hpo_rl_bench")

# Pick rule: test cells first, then dev, in this order.
TEST_CELLS = (("DQN", "Atari"), ("DQN", "classic"), ("PPO", "Atari"), ("PPO", "MuJoCo"),
              ("SAC", "MuJoCo"), ("SAC", "classic"))
DEV_CELLS = (("DQN", "Atari"), ("PPO", "classic"), ("SAC", "MuJoCo"))
DRAW_SEED = 2026
MAX_GRID_BYTES = 10**9  # "skip any environment whose grid files exceed 1 GB"


class TestMetricAccessError(RuntimeError):
    """A test metric (scoring seeds 6-9) was asked for outside analysis (study rule 5)."""


# ---------------------------------------------------------------------------------------------
# Names and files
# ---------------------------------------------------------------------------------------------
def env_type(env: str) -> str:
    for t, envs in ENV_TYPES.items():
        if env in envs:
            return t
    raise KeyError(env)


def fmt(x: Any) -> str:
    """Number format of the file names (same as the official loader)."""
    if isinstance(x, float):
        s = f"{x:.6f}".rstrip("0").rstrip(".")
        return s if "." in s else s + ".0"
    return str(x)


def seed_group(seed: int) -> int:
    """Folder suffix: _0 holds seeds 0-2, _1 seeds 3-5, _2 seeds 6-9."""
    if 0 <= seed <= 2:
        return 0
    if 3 <= seed <= 5:
        return 1
    if 6 <= seed <= 9:
        return 2
    raise ValueError(f"seed {seed} outside 0..9")


def folder(algo: str, env: str, seed: int) -> str:
    return f"{DATA_PREFIX}/{algo}/{env}_{seed_group(seed)}"


def grid_configs(algo: str) -> list[tuple]:
    """All grid points as (lr, gamma, third) tuples, in a fixed order."""
    g = GRID[algo]
    return [(lr, gm, t) for lr in g["lr"] for gm in g["gamma"] for t in g[THIRD[algo]]]


def file_name(algo: str, env: str, cfg: tuple, seed: int) -> str:
    lr, gamma, third = cfg
    key = THIRD[algo]
    if env_type(env) == "Atari":
        return f"{env}_{algo}_random_lr_{lr}_gamma_{fmt(float(gamma))}_{key}_{fmt(float(third))}_seed{seed}_eval.json"
    units = 256 if algo == "SAC" else 64
    return (f"{env}_{algo}_lr_{lr}_gamma_{fmt(float(gamma))}_{key}_{fmt(float(third))}"
            f"_layers_2_units_{units}_seed{seed}.json")


def grid_files(algo: str, env: str, seeds: Iterable[int]) -> list[tuple[tuple, int, str, str]]:
    """(cfg, seed, folder, file name) for every grid point and seed."""
    return [(cfg, s, folder(algo, env, s), file_name(algo, env, cfg, s))
            for s in seeds for cfg in grid_configs(algo)]


def pad_curve(curve: list, n: int = N_EVAL) -> list:
    """First n points; a short curve is filled with its last value (official loader)."""
    if len(curve) == 0:
        raise ValueError("empty evaluation curve")
    curve = list(curve[:n])
    return curve + [curve[-1]] * (n - len(curve))


# ---------------------------------------------------------------------------------------------
# Listing the dataset (Hugging Face HTTP API, standard library only)
# ---------------------------------------------------------------------------------------------
def _get(url: str, tries: int = 12) -> tuple[bytes, Any]:
    """GET with retries. On 429 (Hugging Face rate limit) waits as long as Retry-After asks, else
    backs off exponentially up to 5 minutes. Errors are re-raised as RuntimeError (picklable)."""
    last = ""
    for i in range(tries):
        wait = min(300, 2 ** (i + 1))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bses-study-data-setup"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} {e.reason}"
            if e.code not in (429, 500, 502, 503, 504):
                break
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.strip().isdigit():
                wait = min(600, int(ra) + 1)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
        if i < tries - 1:
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after retries: {last}")


def list_dir(path: str, revision: str = HF_REVISION) -> list[dict]:
    """All entries of one dataset folder, following pagination and shard sub-folders."""
    base = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{revision}/"
    url: str | None = base + urllib.parse.quote(path, safe="") + "?limit=1000"
    out: list[dict] = []
    while url:
        body, headers = _get(url)
        for e in json.loads(body):
            if e["type"] == "directory":
                out += list_dir(e["path"], revision)
            else:
                out.append({"path": e["path"], "size": e["size"],
                            "sha256": (e.get("lfs") or {}).get("oid"), "oid": e["oid"]})
        m = re.search(r'<([^>]+)>;\s*rel="next"', headers.get("Link", "") or "")
        url = m.group(1) if m else None
    return out


def list_dataset(revision: str = HF_REVISION) -> dict[str, dict]:
    """Index of all files of the three algorithms: name -> entry. The name is the file name inside
    its seed-group folder (shard sub-folders removed), keyed as '<algo>/<env>_<g>/<file>'."""
    from concurrent.futures import ThreadPoolExecutor

    dirs = []
    for algo in ALGORITHMS:
        body, _ = _get(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{revision}/"
                       + urllib.parse.quote(f"{DATA_PREFIX}/{algo}", safe=""))
        dirs += [d["path"] for d in json.loads(body) if d["type"] == "directory"]
    index: dict[str, dict] = {}
    with ThreadPoolExecutor(8) as ex:
        for entries in ex.map(lambda p: list_dir(p, revision), sorted(dirs)):
            for e in entries:
                parts = e["path"].split("/")
                index[f"{parts[0]}/{parts[1]}/{parts[2]}/{parts[-1]}"] = e
    return index


# ---------------------------------------------------------------------------------------------
# Eligibility, draw, degeneracy, selection
# ---------------------------------------------------------------------------------------------
def pair_grid_bytes(index: Mapping[str, dict], algo: str, env: str) -> int | None:
    """Size of the grid files for seeds 0-2 and 6-9, or None if any file is missing."""
    total = 0
    for _, _, fold, name in grid_files(algo, env, SEARCH_SEEDS + SCORE_SEEDS):
        e = index.get(f"{fold}/{name}")
        if e is None:
            return None
        total += e["size"]
    return total


def eligible_pairs(index: Mapping[str, dict]) -> dict[tuple[str, str], int]:
    """(algo, env) -> grid bytes, for pairs whose grid is complete for seeds 0-2 and 6-9."""
    out = {}
    for algo in ALGORITHMS:
        for envs in ENV_TYPES.values():
            for env in envs:
                b = pair_grid_bytes(index, algo, env)
                if b is not None:
                    out[(algo, env)] = b
    return out


def cell_order(envs: Iterable[str], seed: int = DRAW_SEED) -> list[str]:
    """numpy default_rng(seed).permutation of the alphabetically sorted names (fresh generator)."""
    names = np.array(sorted(envs))
    return [str(x) for x in np.random.default_rng(seed).permutation(names)]


def round_sig(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


def degeneracy(final_means: Iterable[float]) -> tuple[bool, float]:
    """(degenerate?, share of configurations in the largest group of equal rounded means)."""
    vals = [round_sig(float(v)) for v in final_means]
    if not vals:
        raise ValueError("no configurations")
    share = Counter(vals).most_common(1)[0][1] / len(vals)
    return share > 0.5, share


@dataclass
class Pick:
    split: str
    algo: str
    env_type: str
    env: str
    grid_bytes: int
    order: list[str]
    skipped: list[dict] = field(default_factory=list)


def select(eligible: Mapping[tuple[str, str], int],
           is_degenerate: Callable[[str, str], tuple[bool, float]]) -> list[Pick]:
    """Apply the pick rule. is_degenerate(algo, env) is called only for candidates that pass the
    other conditions, in pick order, so its downloads follow the rule (seeds 0-2 only)."""
    used: set[str] = set()
    checked: dict[tuple[str, str], tuple[bool, float]] = {}
    picks = []
    for split, cells in (("test", TEST_CELLS), ("dev", DEV_CELLS)):
        for algo, etype in cells:
            envs = [e for (a, e) in eligible if a == algo and env_type(e) == etype]
            order = cell_order(envs)
            skipped = []
            chosen = None
            for env in order:
                if env in used:
                    skipped.append({"env": env, "reason": "already used"})
                    continue
                if eligible[(algo, env)] > MAX_GRID_BYTES:
                    skipped.append({"env": env, "reason": f"grid files {eligible[(algo, env)]} bytes > 1 GB"})
                    continue
                if (algo, env) not in checked:
                    checked[(algo, env)] = is_degenerate(algo, env)
                deg, share = checked[(algo, env)]
                if deg:
                    skipped.append({"env": env, "reason": f"degenerate (largest tie share {share:.3f})"})
                    continue
                chosen = env
                break
            if chosen is None:
                raise RuntimeError(f"no environment left for {split} cell {algo}/{etype}: {skipped}")
            used.add(chosen)
            picks.append(Pick(split, algo, etype, chosen, eligible[(algo, chosen)], order, skipped))
    return picks


# ---------------------------------------------------------------------------------------------
# Download (used inside Modal by experiments/modal_app.py::setup_data)
# ---------------------------------------------------------------------------------------------
def download_file(entry: Mapping[str, Any], dest_root: Path, revision: str = HF_REVISION) -> int:
    """Download one file to dest_root/<algo>/<env>_<g>/<file>, check size and sha256. Skips a file
    that is already there and correct. Returns the bytes on disk."""
    parts = entry["path"].split("/")
    dest = dest_root / parts[1] / parts[2] / parts[-1]
    if dest.exists() and dest.stat().st_size == entry["size"] and (
            entry.get("sha256") is None or hashlib.sha256(dest.read_bytes()).hexdigest() == entry["sha256"]):
        return entry["size"]
    url = (f"https://huggingface.co/datasets/{HF_REPO}/resolve/{revision}/"
           + urllib.parse.quote(entry["path"]))
    data, _ = _get(url)
    if len(data) != entry["size"]:
        raise IOError(f"{entry['path']}: {len(data)} bytes, expected {entry['size']}")
    if entry.get("sha256") and hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise IOError(f"{entry['path']}: sha256 mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return len(data)


def read_curves(root: Path, algo: str, env: str, seeds: Iterable[int]) -> dict[tuple, np.ndarray]:
    """cfg -> array (n_seeds, 100) of padded returns_eval, from files under root."""
    seeds = tuple(seeds)
    out: dict[tuple, list] = {cfg: [None] * len(seeds) for cfg in grid_configs(algo)}
    for cfg, s, fold, name in grid_files(algo, env, seeds):
        p = root / fold.removeprefix(DATA_PREFIX + "/") / name
        with open(p) as f:
            curve = json.load(f)["returns_eval"]
        try:
            out[cfg][seeds.index(s)] = pad_curve(curve)
        except ValueError as e:
            raise ValueError(f"{p}: {e}") from None
    return {cfg: np.asarray(v, dtype=float) for cfg, v in out.items()}


# ---------------------------------------------------------------------------------------------
# Compact cache of the search seeds
# ---------------------------------------------------------------------------------------------
# Reading one task's 324 (SAC: 270) JSON files from the Volume takes 60-85 s, longer than a whole run
# of most methods. The cache holds the same numbers in one .npz per task: values[i, s, k] = the padded
# returns_eval of grid configuration i (grid_configs order), search seed SEARCH_SEEDS[s], evaluation
# index k + 1. Only the search seeds are cached, so a run never opens anything with scoring-seed data;
# analysis/ reads the scoring seeds from the JSON files (HPORLBenchTask.test_value).
CACHE_SUBDIR = "hpo_rl_bench_cache"  # under the data root, next to hpo_rl_bench/
CACHE_VERSION = 1


def cache_path(cache_root: str | Path, algo: str, env: str, seeds: Iterable[int] = SEARCH_SEEDS) -> Path:
    seeds = tuple(seeds)
    return Path(cache_root) / algo / env / f"seeds_{'-'.join(map(str, seeds))}.npz"


def sources_sha256(json_root: Path, algo: str, env: str, seeds: Iterable[int]) -> str:
    """One sha256 over the grid files' bytes, in grid_files order (records what the cache was built from)."""
    h = hashlib.sha256()
    for _, _, fold, name in grid_files(algo, env, seeds):
        h.update((json_root / fold.removeprefix(DATA_PREFIX + "/") / name).read_bytes())
    return h.hexdigest()


def build_cache(json_root: str | Path, cache_root: str | Path, algo: str, env: str,
                seeds: Iterable[int] = SEARCH_SEEDS) -> Path:
    """Build the cache file of one task from its grid JSON files. Search seeds only."""
    seeds = tuple(seeds)
    if seeds != SEARCH_SEEDS:
        raise ValueError(f"only the search seeds {SEARCH_SEEDS} are cached, got {seeds}")
    json_root = Path(json_root)
    curves = read_curves(json_root, algo, env, seeds)
    configs = grid_configs(algo)
    values = np.stack([curves[c] for c in configs])
    out = cache_path(cache_root, algo, env, seeds)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez(tmp, values=values, configs=np.asarray(configs, dtype=float), seeds=np.asarray(seeds),
             version=np.asarray(CACHE_VERSION), algo=np.asarray(algo), env=np.asarray(env),
             sources_sha256=np.asarray(sources_sha256(json_root, algo, env, seeds)))
    os.replace(tmp, out)
    return out


def load_cache(cache_root: str | Path, algo: str, env: str,
               seeds: Iterable[int] = SEARCH_SEEDS) -> dict[tuple, np.ndarray]:
    """cfg -> array (n_seeds, 100), the same mapping read_curves returns, from the cache file."""
    seeds = tuple(seeds)
    path = cache_path(cache_root, algo, env, seeds)
    with np.load(path, allow_pickle=False) as z:
        if int(z["version"]) != CACHE_VERSION or str(z["algo"]) != algo or str(z["env"]) != env:
            raise ValueError(f"{path}: cache built for another version or task")
        if tuple(int(s) for s in z["seeds"]) != seeds:
            raise ValueError(f"{path}: cache holds seeds {z['seeds'].tolist()}, expected {seeds}")
        configs = grid_configs(algo)
        if z["configs"].tolist() != [list(map(float, c)) for c in configs]:
            raise ValueError(f"{path}: grid configurations differ from grid_configs({algo!r})")
        values = z["values"]
        if values.shape != (len(configs), len(seeds), N_EVAL):
            raise ValueError(f"{path}: values have shape {values.shape}")
        return {cfg: values[i].copy() for i, cfg in enumerate(configs)}


def verify_cache(json_root: str | Path, cache_root: str | Path, algo: str, env: str) -> dict:
    """Compare the cache with the JSON files: every number identical, and the recorded source hash."""
    json_root = Path(json_root)
    cached = load_cache(cache_root, algo, env)
    direct = read_curves(json_root, algo, env, SEARCH_SEEDS)
    same_values = cached.keys() == direct.keys() and all(np.array_equal(cached[k], direct[k]) for k in direct)
    with np.load(cache_path(cache_root, algo, env), allow_pickle=False) as z:
        recorded = str(z["sources_sha256"])
    same_sources = recorded == sources_sha256(json_root, algo, env, SEARCH_SEEDS)
    return {"task": f"{algo}/{env}", "values_identical": bool(same_values),
            "sources_sha256_match": bool(same_sources), "n_configs": len(direct)}


def final_means(curves: Mapping[tuple, np.ndarray]) -> list[float]:
    """Mean over seeds of the return at evaluation index 100, per configuration."""
    return [float(np.mean(c[:, N_EVAL - 1])) for c in curves.values()]


# ---------------------------------------------------------------------------------------------
# Task wrapper
# ---------------------------------------------------------------------------------------------
class HPORLBenchTask:
    """One (algorithm, environment) task. Values are minimized: value = -mean return."""

    def __init__(self, algo: str, env: str, data_root: str | Path, allow_test: bool = False,
                 cache_root: str | Path | None = None):
        """data_root: the folder with the grid JSON files (<data>/hpo_rl_bench). cache_root: if given,
        the search values come from the cache there (<data>/hpo_rl_bench_cache), which must exist."""
        if algo not in GRID:
            raise ValueError(f"unknown algorithm {algo}")
        env_type(env)
        self.algo, self.env = algo, env
        self.root = Path(data_root)
        self.allow_test = allow_test
        self.fidelity = FIDELITY
        self.snap_log: list[dict] = []
        if cache_root is not None:
            self._search = load_cache(cache_root, algo, env, SEARCH_SEEDS)
        else:
            self._search = read_curves(self.root, algo, env, SEARCH_SEEDS)
        self._score: dict[tuple, np.ndarray] | None = None

    @property
    def hyperparameter_names(self) -> tuple[str, str, str]:
        return ("lr", "gamma", THIRD[self.algo])

    @property
    def configspace(self):
        from ConfigSpace import ConfigurationSpace, OrdinalHyperparameter

        cs = ConfigurationSpace(name=f"hpo_rl_bench/{self.algo}/{self.env}")
        for name in self.hyperparameter_names:
            cs.add(OrdinalHyperparameter(name, list(GRID[self.algo][name])))
        return cs

    def snap(self, config: Mapping[str, Any]) -> tuple:
        """Grid point of a configuration; a value not on the grid goes to the nearest grid value
        (ties: the smaller one) and the snap is logged."""
        out = []
        for name in self.hyperparameter_names:
            v = config[name]
            values = GRID[self.algo][name]
            if v in values:
                out.append(values[values.index(v)])
                continue
            fv = float(v)
            best = min(values, key=lambda g: (abs(float(g) - fv), float(g)))
            self.snap_log.append({"hyperparameter": name, "proposed": v, "snapped": best})
            out.append(best)
        return tuple(out)

    def evaluate(self, config: Mapping[str, Any], fidelity: float) -> float:
        """Search value: -mean return over seeds 0-2 at the evaluated index."""
        idx = self.fidelity.evaluated(fidelity)
        return -float(np.mean(self._search[self.snap(config)][:, idx - 1]))

    def best_search_value(self) -> float:
        """The grid's optimum of the search value at full fidelity.
        Search seeds only."""
        return min(-float(np.mean(c[:, N_EVAL - 1])) for c in self._search.values())

    def test_value(self, config: Mapping[str, Any]) -> float:
        """Test value: -mean return over seeds 6-9 at index 100. analysis/ only."""
        if not self.allow_test:
            raise TestMetricAccessError("HPO-RL-Bench scoring seeds 6-9 are read only in analysis/")
        if self._score is None:
            self._score = read_curves(self.root, self.algo, self.env, SCORE_SEEDS)
        return -float(np.mean(self._score[self.snap(config)][:, N_EVAL - 1]))
