"""exploratory/bayes_and_targets.py, on constructed data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis import metrics
from analysis.phases import ABLATIONS, ALL, BASELINES, BSES, MAIN
from exploratory import bayes_and_targets as bt

LABELS = {m: f"label {m}" for m in ALL}


def test_direction_bses_clearly_better():
    good, bad = bt.check_direction()
    assert good[0] > 0.99 and good[2] < 0.01
    assert bad[2] > 0.99 and bad[0] < 0.01


def test_differences_inside_the_rope_are_equivalent_and_the_three_add_up():
    d = np.random.default_rng(0).uniform(-0.001, 0.001, 47)
    p = bt.probabilities(d, 0.005, 2000)
    assert p[1] > 0.99 and sum(p) == pytest.approx(1)
    assert bt.probabilities(d, 0.005, 2000) == p  # seeded


def test_rope_zero_has_no_middle():
    p = bt.probabilities(np.array([0.0] * 10 + [0.01] * 20 + [-0.01] * 5), 0.0, 2000)
    assert p[1] == 0 and p[0] > 0.9 and sum(p) == pytest.approx(1)


def test_same_numbers_as_baycomp_with_negated_regrets():
    """The call with differences equals the usual one, in which each method's score is minus its regret."""
    from baycomp import SignedRankTest

    rng = np.random.default_rng(1)
    a, b = pd.Series(rng.uniform(0, 0.1, 30)), pd.Series(rng.uniform(0, 0.1, 30))
    usual = SignedRankTest(-a.to_numpy(), -b.to_numpy(), 0.01, nsamples=2000, random_state=2026).probs()
    assert bt.probabilities(bt.differences(a, b), 0.01, 2000) == pytest.approx(usual)


def test_matrix_form_gives_baycomps_numbers():
    d = np.round(np.random.default_rng(4).normal(0.001, 0.005, 47), 3)  # many ties, zeros and sums exactly on a limit
    ropes = [0.0, 0.00025, 0.001, 0.005, 0.01]
    for r, p in zip(ropes, bt.probabilities_fast(d, ropes, 3000)):
        assert p == pytest.approx(bt.probabilities(d, r, 3000), abs=1e-12)


def test_all_ties_have_no_answer_at_rope_zero_and_are_equivalent_above():
    z = np.zeros(47)
    assert np.isnan(bt.probabilities(z, 0.0, 500)).all()
    fast = bt.probabilities_fast(z, [0.0, 0.001], 500)
    assert np.isnan(fast[0]).all() and fast[1] == bt.probabilities(z, 0.001, 500) == (0, 1, 0)


def test_float_noise_is_a_tie():
    a = pd.Series([0.1, 0.2, 0.3])
    assert bt.differences(a, a + 2e-16).tolist() == [0, 0, 0]
    assert (bt.differences(a, a + 1e-9) > 0).all()
    with pytest.raises(ValueError):
        bt.differences(a, pd.Series([0.1, np.nan, 0.3]))


def test_rope_grid_holds_the_marked_widths():
    assert len(bt.ROPES) >= 41 and bt.ROPES[0] == 0 and bt.ROPES[-1] == 0.01
    assert set(bt.MARKED) <= set(bt.ROPES.tolist())


def test_medians_are_read_exactly(tmp_path):
    t = pd.DataFrame(np.random.default_rng(2).uniform(0, 1, (5, len(ALL))), columns=list(LABELS.values()),
                     index=pd.Index(list("abcde"), name="task_id"))
    t.to_csv(tmp_path / "m.csv")
    got = bt.read_medians("m", LABELS, tmp_path)
    assert list(got.columns) == list(ALL) and (got.to_numpy() == t.to_numpy()).all()


def fake_curves():
    rows = [{"data": "budget_50", "family": f, "method": m, "rope": float(r), bt.PROBS[0]: 0.6 - 10 * r, bt.PROBS[1]: 30 * r,
             bt.PROBS[2]: 0.4 - 20 * r} for f, ms in (("baselines", BASELINES), ("ablations", ABLATIONS)) for m in ms for r in bt.ROPES]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("family", ["baselines", "ablations"])
def test_marked_table_and_figure(tmp_path, family):
    c = fake_curves()
    t = bt.marked_table(c, "budget_50", family, LABELS)
    assert t.shape == (len(bt.FAMILIES[family]), 9)
    assert t["ROPE 0.0025: P(BSES better)"].iloc[0] == pytest.approx(0.575)
    files = bt.plot_rope(c, "budget_50", family, LABELS, 47, tmp_path / "f")
    assert [f.suffix for f in files] == [".png", ".pdf"] and all(f.stat().st_size for f in files)


# ---- fixed targets -------------------------------------------------------------------------------------------------

def test_first_cost():
    ch = [(2.0, 10.0, {}), (5.0, 1.0, {}), (9.0, 0.5, {}), (50.0, 0.1, {}), (50.5, 0.0, {})]  # bounds 0 to 10
    assert bt.first_cost(ch, 0, 10, 0.1) == 5  # exactly at the target counts
    assert bt.first_cost(ch, 0, 10, 0.05) == 9
    assert bt.first_cost(ch, 0, 10, 0.01) == 50  # reached exactly at B counts
    assert np.isnan(bt.first_cost(ch, 0, 10, 0.001))  # only by the evaluation that crosses B
    assert np.isnan(bt.first_cost([], 0, 10, 0.1))


def fake_runs():
    """2 tasks x 9 methods x 4 seeds with random incumbent changes; the first run has no value at all."""
    rng, rows = np.random.default_rng(3), []
    for task in ("t1", "t2"):
        for m in MAIN:
            for seed in range(4):
                costs = np.sort(rng.uniform(0.5, 51, 12))
                vals = np.minimum.accumulate(rng.uniform(0, 1, 12) ** 3)
                ch = [(float(c), float(v), {}) for c, v in zip(costs, vals)]
                rows.append({"task_id": task, "method_id": m, "seed": seed, "status": "ok", "benchmark": "yahpo",
                             "changes": [] if (task, m, seed) == ("t1", BSES, 0) else ch, "full_min": 0.0, "full_max": 1.0})
    return pd.DataFrame(rows)


def test_first_costs_fit_the_regret_curves(tmp_path):
    runs = fake_runs()
    bounds = metrics.bounds_table(runs, None, "primary")
    reg = metrics.Regrets(runs, bounds, None, "primary", 50.0)
    costs = bt.first_costs(runs, bounds)
    bt.check_first_costs(costs, reg)
    bt.check_medians(reg, reg.medians(50.0))
    t = bt.target_table(costs, LABELS)
    c = costs[(costs["method"] == "tpe") & (costs["target"] == 0.05)]["cost"]
    assert t.loc["label tpe", "regret 0.05: reached by 50"] == c.notna().sum() / 8
    assert t.loc["label tpe", "regret 0.05: median cost"] == np.median(c.dropna())
    assert len(bt.plot_targets(costs, LABELS, tmp_path / "f")) == 2
    with pytest.raises(RuntimeError):
        bt.check_first_costs(costs.assign(cost=costs["cost"] + 5), reg)
    with pytest.raises(RuntimeError):
        bt.check_medians(reg, reg.medians(50.0) + 1e-15)


def test_no_share_is_rounded_to_0_or_1():
    assert [bt.fmt_share(v) for v in (0, 0.0001, 0.5, 0.9999, 1)] == ["0.000", "<0.001", "0.500", ">0.999", "1.000"]
