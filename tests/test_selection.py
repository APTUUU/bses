"""analysis/selection.py: the selection rule of docs/protocols/development_phase.md on made-up medians (no dev results)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis import selection as sel
from analysis.stats import TIE_DECIMALS, tie_round
from experiments.runner import load_settings

SETTINGS = {s: e["settings"] for s, e in load_settings().items()}
TASKS = [f"t{i}" for i in range(31)]


def _med(**shift):
    """S01 = distinct values; every other setting = S01 plus its shift (0 by default)."""
    base = np.linspace(0.1, 0.4, 31)
    return pd.DataFrame({s: base + np.asarray(shift.get(s.removeprefix("bses_"), 0.0)) for s in SETTINGS}, index=TASKS)


def test_default_stays_without_a_passing_challenger():
    chosen, table, ranks, passing = sel.choose(_med(), SETTINGS)
    assert chosen == "bses_S01" and passing == [] and len(table) == 16
    assert (table["p_raw"] == 1).all() and (table["direction"] == "equal").all()  # zeros are split
    assert (ranks == 9).all()  # 17 tied settings


def test_significant_but_worse_does_not_pass():
    chosen, table, _, passing = sel.choose(_med(S04=np.linspace(0.01, 0.02, 31)), SETTINGS)
    assert table.loc["bses_S04", "p_holm"] < 0.05 and table.loc["bses_S04", "direction"] == "higher"
    assert chosen == "bses_S01" and passing == []


def test_lower_median_without_significance_does_not_pass():
    shift = np.where(np.arange(31) % 2, 0.01, -0.0101)  # the median task improves, the others alternate
    chosen, table, _, _ = sel.choose(_med(S09=shift), SETTINGS)
    assert table.loc["bses_S09", "direction"] == "lower" and table.loc["bses_S09", "p_holm"] > 0.05
    assert chosen == "bses_S01"


def test_holm_and_rank_sums():
    shift = -np.linspace(0.001, 0.002, 31)
    shift[:9] *= -1
    t = sel.compare_with_default(_med(S02=shift))
    assert t.loc["bses_S02", "p_holm"] == pytest.approx(min(1, 16 * t.loc["bses_S02", "p_raw"]))  # smallest of 16
    assert t.loc["bses_S02", ["tasks_better", "tasks_worse", "tasks_equal"]].tolist() == [22, 9, 0]
    assert (t["rank_sum_better"] + t["rank_sum_worse"] == 31 * 32 / 2).all()


def test_best_mean_rank_then_tie_rules():
    a, b = -np.linspace(0.01, 0.02, 31), -np.linspace(0.03, 0.04, 31)
    assert sel.choose(_med(S03=a, S12=b), SETTINGS)[0] == "bses_S12"  # best mean rank
    assert sel.choose(_med(S03=a, S08=a), SETTINGS)[0] == "bses_S08"  # equal rank: fewer active components
    # equal rank and components: fewest changed of b1_raise/h2_at, then lower id
    assert sel.choose(_med(S10=a, S16=a, S11=a), SETTINGS)[3] == ["bses_S11", "bses_S16", "bses_S10"]


def test_active_components():
    n = {s: sel.active_components(v) for s, v in SETTINGS.items()}
    assert n["bses_S01"] == n["bses_S03"] == n["bses_S06"] == 5  # b1 old and b3 always still count
    assert n["bses_S02"] == n["bses_S04"] == n["bses_S05"] == n["bses_S07"] == n["bses_S08"] == 4
    assert n["bses_S09"] == 2 and all(n[f"bses_S{i}"] == 5 for i in range(10, 18))


def test_missing_median_raises():
    m = _med()
    m.iloc[0, 3] = np.nan
    with pytest.raises(ValueError):
        sel.choose(m, SETTINGS)


def test_near_tie_counts_as_a_tie_only_with_the_tolerance():
    """Two medians equal in exact arithmetic but one float step apart (found on yahpo/rbv2_svm/24/trainsize)."""
    shift = np.where(np.arange(31) % 3, 0.01, -0.012)
    shift[5] = 0.0
    results = {}
    for side in (-np.inf, np.inf):
        m = _med(S06=shift)
        m.iloc[5, m.columns.get_loc("bses_S06")] = np.nextafter(m.iloc[5]["bses_S01"], side)
        assert 0 < abs(m.iloc[5]["bses_S06"] - m.iloc[5]["bses_S01"]) < 1e-12
        results[side] = [(t.loc["bses_S06"], sel.mean_ranks(m, dec)) for dec in (None, TIE_DECIMALS)
                         for t in [sel.compare_with_default(m, tie_decimals=dec)]]
    (raw_lo, tol_lo), (raw_hi, tol_hi) = results[-np.inf], results[np.inf]
    assert (raw_lo[0]["tasks_better"], raw_hi[0]["tasks_better"]) == (12, 11)  # the noise decides
    assert raw_lo[0]["p_raw"] != raw_hi[0]["p_raw"] and raw_lo[1]["bses_S06"] != raw_hi[1]["bses_S06"]
    assert tol_lo[0]["tasks_equal"] == tol_hi[0]["tasks_equal"] == 1  # a tie, whatever the noise
    assert tol_lo[0].equals(tol_hi[0]) and tol_lo[1].equals(tol_hi[1])
    exact = _med(S06=shift)
    assert tol_lo[0]["p_raw"] == sel.compare_with_default(exact, tie_decimals=TIE_DECIMALS).loc["bses_S06", "p_raw"]


def test_tolerance_keeps_real_differences_and_is_off_by_default():
    m = _med(S06=1e-9)
    assert sel.compare_with_default(m, tie_decimals=TIE_DECIMALS).loc["bses_S06", "tasks_worse"] == 31
    assert tie_round(m, None) is m and tie_round(m).equals(m.round(12))
    noisy = _med(S06=1e-15)
    pd.testing.assert_frame_equal(sel.choose(noisy, SETTINGS)[1], sel.choose(noisy, SETTINGS, tie_decimals=None)[1])
    assert sel.choose(noisy, SETTINGS)[1].loc["bses_S06", "tasks_worse"] == 31
