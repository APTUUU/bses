"""analysis/metrics.py: incumbent curves cut at B, normalized regret."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import metrics


def _evals(rows):
    return pd.DataFrame([{"task_id": "t", "method_id": "m", "seed": 0, "eval_index": i, **r} for i, r in enumerate(rows)])


def test_incumbent_cut_at_b_and_undefined_before_first_full():
    e = _evals([
        {"cum_cost": 0.5, "incumbent_value": None, "value": 0.1, "is_full_fidelity": False},
        {"cum_cost": 1.5, "incumbent_value": -1.0, "value": -1.0, "is_full_fidelity": True},
        {"cum_cost": 49.5, "incumbent_value": -2.0, "value": -2.0, "is_full_fidelity": True},
        {"cum_cost": 50.5, "incumbent_value": -3.0, "value": -3.0, "is_full_fidelity": True},  # crosses B
    ])
    grid = np.array([0.0, 1.0, 1.5, 10.0, 49.5, 50.0])
    inc = metrics.incumbent_on_grid(e, grid)
    assert np.isnan(inc[0]) and np.isnan(inc[1])
    assert inc[2:].tolist() == [-1.0, -1.0, -2.0, -2.0]  # the crossing evaluation is not counted at B


def test_regret_uses_known_optimum_and_seen_worst():
    e = _evals([
        {"cum_cost": 1.0, "incumbent_value": -1.0, "value": -1.0, "is_full_fidelity": True},
        {"cum_cost": 2.0, "incumbent_value": -2.0, "value": -2.0, "is_full_fidelity": True},
    ])
    b = metrics.task_bounds(e, {"t": -4.0})
    assert (b.loc["t", "best"], b.loc["t", "worst"]) == (-4.0, -1.0)
    curves, grid = metrics.regret_curves(e, b, 2.0, n=3)
    reg = curves["t"]["m"][0]
    assert grid.tolist() == [0.0, 1.0, 2.0] and np.isnan(reg[0]) and np.allclose(reg[1:], [1.0, 2 / 3])


def test_exhausted_run_held_flat_up_to_b():
    e = _evals([
        {"cum_cost": 3.0, "incumbent_value": -1.0, "value": -1.0, "is_full_fidelity": True},
        {"cum_cost": 14.0, "incumbent_value": -1.5, "value": -1.5, "is_full_fidelity": True},
    ])  # the optimizer ran out of configurations at cost 14 < B = 50
    inc = metrics.incumbent_on_grid(e, np.array([14.0, 20.0, 50.0]))
    assert inc.tolist() == [-1.5, -1.5, -1.5]


def test_bses_family_proxy_for_every_task():
    """Every ready task maps to one of the four measured runs."""
    from analysis import job_cost
    from experiments.runner import load_tasks

    fam = {tid: job_cost.bses_family(e) for tid, (_, e) in load_tasks().items() if e["status"] == "ready"}
    assert set(fam.values()) <= set(job_cost.BSES_PROXY_BY_FAMILY)
    assert fam["yahpo/rbv2_rpart/1468/repl"] == "repl" and fam["yahpo/rbv2_super/29/trainsize"] == "trainsize"
    assert fam["yahpo/lcbench/167168/epoch"] == "lcbench" and fam["hpo_rl_bench/DQN/Asteroids-v0"] == "hpo_rl_bench"
    assert fam["bolt/qwen3_8b_lora/model_size"] == fam["pd1/translatewmt_xformer_64"] == "lcbench"
    for proxy in job_cost.BSES_PROXY_BY_FAMILY.values():
        assert fam[proxy] in job_cost.BSES_PROXY_BY_FAMILY  # the proxies are development tasks of their family
