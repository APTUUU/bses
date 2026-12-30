"""HPO-RL-Bench loader, pick rule and degeneracy rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks import hporlbench as h

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = json.loads((ROOT / "tests" / "data" / "hporlbench_eligible.json").read_text())
ELIGIBLE = {tuple(k.split("/")): v for k, v in SNAPSHOT["grid_bytes_seeds_0-2_6-9"].items()}

# The draw recorded in docs/task_selection.md (numpy 1.26.4, default_rng(2026) per cell).
EXPECTED_ORDERS = {
    ("DQN", "Atari"): ["Breakout-v0", "Asteroids-v0", "Phoenix-v0", "Pong-v0", "Seaquest-v0", "Alien-v0",
                       "BankHeist-v0", "SpaceInvaders-v0", "BeamRider-v0", "Boxing-v0", "Enduro-v0",
                       "Bowling-v0", "Riverraid-v0"],
    ("DQN", "classic"): ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"],
    ("PPO", "Atari"): ["Seaquest-v0", "Asteroids-v0", "BankHeist-v0", "Pong-v0", "Phoenix-v0", "Breakout-v0",
                       "SpaceInvaders-v0", "Alien-v0", "Skiing-v0", "BeamRider-v0", "Boxing-v0", "Tennis-v0",
                       "Enduro-v0", "Bowling-v0", "Riverraid-v0"],
    ("PPO", "MuJoCo"): ["Hopper-v2", "Ant-v2", "Humanoid-v2"],
    ("PPO", "classic"): ["Pendulum-v0", "CartPole-v1", "Acrobot-v1", "MountainCar-v0"],
    ("SAC", "MuJoCo"): ["Hopper-v2", "Ant-v2", "Humanoid-v2"],
    ("SAC", "classic"): ["Pendulum-v0"],
}
EXPECTED_PICKS_NO_DEGENERATE = [
    ("test", "DQN", "Breakout-v0"), ("test", "DQN", "CartPole-v1"), ("test", "PPO", "Seaquest-v0"),
    ("test", "PPO", "Hopper-v2"), ("test", "SAC", "Ant-v2"), ("test", "SAC", "Pendulum-v0"),
    ("dev", "DQN", "Asteroids-v0"), ("dev", "PPO", "Acrobot-v1"), ("dev", "SAC", "Humanoid-v2"),
]


def test_seed_groups_and_names():
    assert [h.seed_group(s) for s in range(10)] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    with pytest.raises(ValueError):
        h.seed_group(10)
    # Real file names seen in the dataset listing.
    assert h.file_name("DQN", "Pong-v0", (-3, 0.99, 0.1), 0) == \
        "Pong-v0_DQN_random_lr_-3_gamma_0.99_epsilon_0.1_seed0_eval.json"
    assert h.file_name("PPO", "Hopper-v2", (-3, 0.99, 0.2), 0) == \
        "Hopper-v2_PPO_lr_-3_gamma_0.99_clip_0.2_layers_2_units_64_seed0.json"
    assert h.file_name("SAC", "Pendulum-v0", (-2, 1.0, 0.005), 6) == \
        "Pendulum-v0_SAC_lr_-2_gamma_1.0_tau_0.005_layers_2_units_256_seed6.json"
    assert h.folder("SAC", "Ant-v2", 7) == "data_hpo_rl_bench/SAC/Ant-v2_2"


def test_grid_sizes():
    assert len(h.grid_configs("DQN")) == 108
    assert len(h.grid_configs("PPO")) == 108
    assert len(h.grid_configs("SAC")) == 90


def test_pad_curve():
    assert h.pad_curve([1.0, 2.0], 4) == [1.0, 2.0, 2.0, 2.0]
    assert h.pad_curve(list(range(120)), 100) == list(range(100))
    with pytest.raises(ValueError):
        h.pad_curve([])


def test_degeneracy_rule():
    # exactly half equal: not degenerate; more than half: degenerate
    assert h.degeneracy([1, 1, 2, 3]) == (False, 0.5)
    assert h.degeneracy([1, 1, 1, 3])[0] is True
    # equal after rounding to 4 significant digits
    assert h.degeneracy([-21.0, -21.00004, -20.99996, 5.0])[0] is True
    assert h.degeneracy([-21.0, -21.01, -20.99, 5.0])[0] is False
    assert h.round_sig(123456.0) == 123500.0


def test_draw_reproduces_recorded_orders():
    assert np.__version__ == "1.26.4"
    for (algo, etype), expected in EXPECTED_ORDERS.items():
        envs = [e for (a, e) in ELIGIBLE if a == algo and h.env_type(e) == etype]
        assert h.cell_order(envs) == expected
        # same as permuting indices of the sorted names
        s = sorted(envs)
        assert [s[i] for i in np.random.default_rng(2026).permutation(len(s))] == expected


def test_eligibility_snapshot():
    assert len(ELIGIBLE) == 42
    assert ("DQN", "Skiing-v0") not in ELIGIBLE and ("DQN", "Tennis-v0") not in ELIGIBLE
    assert ELIGIBLE[("PPO", "Breakout-v0")] > h.MAX_GRID_BYTES
    assert sum(v > h.MAX_GRID_BYTES for v in ELIGIBLE.values()) == 1


def test_select_without_degenerate_tasks():
    calls = []

    def never(algo, env):
        calls.append((algo, env))
        return False, 0.1

    picks = h.select(ELIGIBLE, never)
    assert [(p.split, p.algo, p.env) for p in picks] == EXPECTED_PICKS_NO_DEGENERATE
    envs = [p.env for p in picks]
    assert len(envs) == len(set(envs)) == 9
    assert len(calls) == len(set(calls)) == 9  # checked once each, only the candidates taken


def test_select_replaces_degenerate_and_skips_large():
    def deg(algo, env):
        return (algo, env) in {("DQN", "Breakout-v0"), ("PPO", "Seaquest-v0")}, 0.9

    picks = {(p.split, p.algo, p.env_type): p for p in h.select(ELIGIBLE, deg)}
    assert picks[("test", "DQN", "Atari")].env == "Asteroids-v0"
    # PPO Atari: Seaquest degenerate, Asteroids used by DQN, BankHeist next
    assert picks[("test", "PPO", "Atari")].env == "BankHeist-v0"
    # dev DQN Atari: Breakout degenerate, Asteroids used -> Phoenix
    assert picks[("dev", "DQN", "Atari")].env == "Phoenix-v0"

    big = dict(ELIGIBLE)
    big[("PPO", "Seaquest-v0")] = h.MAX_GRID_BYTES + 1
    p = {(x.split, x.algo, x.env_type): x for x in h.select(big, lambda a, e: (False, 0.0))}
    assert p[("test", "PPO", "Atari")].env == "Asteroids-v0"
    assert "1 GB" in p[("test", "PPO", "Atari")].skipped[0]["reason"]


# ---------------------------------------------------------------------------------------------
# Task wrapper on a small synthetic data folder
# ---------------------------------------------------------------------------------------------
def _write_pair(root: Path, algo: str, env: str, seeds, value_of):
    for cfg, s, fold, name in h.grid_files(algo, env, seeds):
        p = root / fold.removeprefix(h.DATA_PREFIX + "/") / name
        p.parent.mkdir(parents=True, exist_ok=True)
        n = 1 if cfg[0] == -1 else 100  # lr 1e-1 runs stop after one evaluation
        p.write_text(json.dumps({"returns_eval": [value_of(cfg, s, i) for i in range(n)]}))


def _value(cfg, s, i):
    lr, gamma, eps = cfg
    return float(-lr * 10 + gamma + eps + s + i / 100)


@pytest.fixture
def rl_root(tmp_path):
    _write_pair(tmp_path, "DQN", "Acrobot-v1", h.SEARCH_SEEDS, _value)
    return tmp_path


def test_task_values_and_fidelity(rl_root):
    task = h.HPORLBenchTask("DQN", "Acrobot-v1", rl_root)
    cfg = {"lr": -3, "gamma": 0.99, "epsilon": 0.2}
    mean_seed = np.mean(h.SEARCH_SEEDS)
    assert task.evaluate(cfg, 1) == pytest.approx(-(30 + 0.99 + 0.2 + mean_seed + 0.0))
    assert task.evaluate(cfg, 100) == pytest.approx(-(30 + 0.99 + 0.2 + mean_seed + 0.99))
    assert task.evaluate(cfg, 2.5) == task.evaluate(cfg, 2)  # half to even, as the ledger charges
    # a short curve is filled with its last value
    short = {"lr": -1, "gamma": 0.8, "epsilon": 0.1}
    assert task.evaluate(short, 100) == task.evaluate(short, 1)
    assert task.snap_log == []
    with pytest.raises(ValueError):
        task.evaluate(cfg, 101)


def test_task_never_reads_scoring_seeds_in_search(rl_root):
    # no seed 6-9 files exist: search works, the test metric is refused
    task = h.HPORLBenchTask("DQN", "Acrobot-v1", rl_root)
    with pytest.raises(h.TestMetricAccessError):
        task.test_value({"lr": -3, "gamma": 0.99, "epsilon": 0.2})
    assert not (rl_root / "DQN" / "Acrobot-v1_2").exists()


def test_task_test_value_in_analysis_mode(rl_root):
    _write_pair(rl_root, "DQN", "Acrobot-v1", h.SCORE_SEEDS, _value)
    task = h.HPORLBenchTask("DQN", "Acrobot-v1", rl_root, allow_test=True)
    cfg = {"lr": -4, "gamma": 0.9, "epsilon": 0.3}
    assert task.test_value(cfg) == pytest.approx(-(40 + 0.9 + 0.3 + np.mean(h.SCORE_SEEDS) + 0.99))


def test_configspace_and_snap(rl_root):
    task = h.HPORLBenchTask("DQN", "Acrobot-v1", rl_root)
    cs = task.configspace
    cs.seed(1)
    for c in cs.sample_configuration(20):
        task.evaluate(dict(c), 100)
    assert task.snap_log == []
    v = task.evaluate({"lr": -3.4, "gamma": 0.97, "epsilon": 0.15}, 100)
    assert v == task.evaluate({"lr": -3, "gamma": 0.98, "epsilon": 0.1}, 100)
    assert [s["snapped"] for s in task.snap_log] == [-3, 0.98, 0.1]


# ---------------------------------------------------------------------------------------------
# Search-seed cache
# ---------------------------------------------------------------------------------------------
def _messy(cfg, s, i):
    # values with full float precision, so the check is on exact equality, not on rounding
    rng = np.random.default_rng([int(cfg[0] + 10), int(cfg[1] * 100), int(cfg[2] * 1000), s, i])
    return float(rng.normal(-200, 50))


@pytest.fixture
def messy_root(tmp_path):
    root = tmp_path / "hpo_rl_bench"
    _write_pair(root, "SAC", "Pendulum-v0", h.SEARCH_SEEDS, _messy)
    return root


def test_cache_matches_json_files(messy_root, tmp_path):
    cache_root = tmp_path / "cache"
    path = h.build_cache(messy_root, cache_root, "SAC", "Pendulum-v0")
    assert path == h.cache_path(cache_root, "SAC", "Pendulum-v0")
    direct = h.read_curves(messy_root, "SAC", "Pendulum-v0", h.SEARCH_SEEDS)
    cached = h.load_cache(cache_root, "SAC", "Pendulum-v0")
    assert list(cached) == list(direct) == h.grid_configs("SAC")
    for cfg in direct:
        assert cached[cfg].dtype == direct[cfg].dtype
        assert np.array_equal(cached[cfg], direct[cfg])
    # one value per grid file and evaluation, read straight from the JSON text
    for cfg, s, fold, name in h.grid_files("SAC", "Pendulum-v0", h.SEARCH_SEEDS):
        curve = json.loads((messy_root / fold.removeprefix(h.DATA_PREFIX + "/") / name).read_text())["returns_eval"]
        row = cached[cfg][h.SEARCH_SEEDS.index(s)]
        assert row[: len(curve)].tolist() == curve[:100]
        assert all(v == curve[-1] for v in row[len(curve):])  # short curves filled with the last value
    assert h.verify_cache(messy_root, cache_root, "SAC", "Pendulum-v0") == {
        "task": "SAC/Pendulum-v0", "values_identical": True, "sources_sha256_match": True, "n_configs": 90}


def test_task_from_cache_equals_task_from_json(messy_root, tmp_path):
    cache_root = tmp_path / "cache"
    h.build_cache(messy_root, cache_root, "SAC", "Pendulum-v0")
    a = h.HPORLBenchTask("SAC", "Pendulum-v0", messy_root)
    b = h.HPORLBenchTask("SAC", "Pendulum-v0", messy_root, cache_root=cache_root)
    for cfg in h.grid_configs("SAC"):
        c = dict(zip(a.hyperparameter_names, cfg))
        for fid in (1, 2, 37, 100):
            assert a.evaluate(c, fid) == b.evaluate(c, fid)
    assert a.best_search_value() == b.best_search_value()


def test_cache_detects_changed_source_and_holds_search_seeds_only(messy_root, tmp_path):
    cache_root = tmp_path / "cache"
    h.build_cache(messy_root, cache_root, "SAC", "Pendulum-v0")
    with pytest.raises(ValueError):
        h.build_cache(messy_root, cache_root, "SAC", "Pendulum-v0", seeds=h.SCORE_SEEDS)
    with pytest.raises(FileNotFoundError):
        h.load_cache(cache_root, "SAC", "Pendulum-v0", seeds=h.SCORE_SEEDS)
    cfg, s, fold, name = h.grid_files("SAC", "Pendulum-v0", h.SEARCH_SEEDS)[5]
    p = messy_root / fold.removeprefix(h.DATA_PREFIX + "/") / name
    curve = json.loads(p.read_text())["returns_eval"]
    curve[3] += 1e-9
    p.write_text(json.dumps({"returns_eval": curve}))
    check = h.verify_cache(messy_root, cache_root, "SAC", "Pendulum-v0")
    assert not check["values_identical"] and not check["sources_sha256_match"]
    with pytest.raises(FileNotFoundError):  # a task built with a cache root needs the cache
        h.HPORLBenchTask("DQN", "Acrobot-v1", messy_root, cache_root=cache_root)
