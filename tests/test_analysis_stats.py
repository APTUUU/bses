"""analysis/stats.py: the tests of docs/protocols/test_phase.md, sections 4 to 7, against hand-made answers and scipy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import friedmanchisquare, trim_mean, wilcoxon

from analysis import stats


def series(x):
    return pd.Series(np.asarray(x, dtype=float), index=[f"t{i}" for i in range(len(x))])


def test_effect_size_by_hand():
    # other - BSES: 0.1 (rank 1), -0.2 (rank 2), 0.3 (3), 0.4 (4): better 1 + 3 + 4 = 8, worse 2
    r = stats.paired_test(series([0.1, 0.4, 0.1, 0.1]), series([0.2, 0.2, 0.4, 0.5]))
    assert (r["rank_sum_better"], r["rank_sum_worse"]) == (8, 2) and r["effect_size"] == pytest.approx(0.6)
    assert (r["tasks_better"], r["tasks_worse"], r["tasks_equal"]) == (3, 1, 0)
    assert r["median_difference"] == pytest.approx(0.2)  # median of -0.2, 0.1, 0.3, 0.4: positive = BSES better
    assert r["p_raw"] == wilcoxon([0.1, -0.2, 0.3, 0.4], zero_method="zsplit").pvalue


def test_zero_differences_are_split_and_near_ties_are_zero():
    # zeros at ranks 1.5 and 1.5 give 1.5 to each side; -0.1 has rank 3, 0.2 rank 4
    r = stats.paired_test(series([0.5, 0.5, 0.5, 0.5]), series([0.5, 0.5 + 1e-15, 0.4, 0.7]))
    assert r["tasks_equal"] == 2 and (r["rank_sum_better"], r["rank_sum_worse"]) == (5.5, 4.5)
    assert r["effect_size"] == pytest.approx(0.1)


def test_effect_size_limits_and_direction():
    a = series(np.linspace(0.1, 0.2, 12))
    assert stats.paired_test(a, a + 0.1)["effect_size"] == 1 and stats.paired_test(a, a - 0.05)["effect_size"] == -1
    same = stats.paired_test(a, a)
    assert same["effect_size"] == 0 and same["p_raw"] == 1 and same["tasks_equal"] == 12


def test_incomplete_pairs_are_refused():
    with pytest.raises(ValueError):
        stats.paired_test(series([0.1, np.nan]), series([0.1, 0.2]))
    with pytest.raises(ValueError):
        stats.paired_test(series([0.1, 0.2]), series([0.1, 0.2]).iloc[::-1])


def test_holm_by_hand():
    # sorted 0.01, 0.02, 0.03, 0.04 times 4, 3, 2, 1 = 0.04, 0.06, 0.06, 0.04, made non-decreasing
    assert stats.holm([0.03, 0.01, 0.04, 0.02]) == pytest.approx([0.06, 0.04, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_two_families_are_corrected_apart_and_conclusions_need_holm():
    rng = np.random.default_rng(1)
    base = rng.random(47)
    others = [f"o{i}" for i in range(8)]
    ablations = [f"a{i}" for i in range(5)]
    med = pd.DataFrame({"bses": base, **{o: base + rng.normal(0.02 * i, 0.1, 47) for i, o in enumerate(others)},
                        **{a: base + rng.normal(-0.02 * i, 0.1, 47) for i, a in enumerate(ablations)}})
    f8, f5 = stats.paired_family(med, others), stats.paired_family(med, ablations)
    for f, k in ((f8, 8), (f5, 5)):
        assert f["p_holm"].min() == pytest.approx(min(1, k * f["p_raw"].min()))
        for r in f.itertuples():
            want = "no difference shown" if r.p_holm >= 0.05 else "BSES better" if r.effect_size > 0 else "BSES worse"
            assert r.conclusion == want
    assert "BSES better" in set(f8["conclusion"]) and "BSES worse" in set(f5["conclusion"])


@pytest.mark.parametrize("decimals", [12, 1])  # 1 decimal: many ties
def test_friedman_and_mean_ranks_equal_scipy(decimals):
    from autorank import autorank

    rng = np.random.default_rng(3)
    med = pd.DataFrame(rng.random((47, 9)) + np.linspace(0, 0.6, 9), columns=[f"m{i}" for i in range(9)]).round(decimals)
    t = stats.rank_test(med)
    own = med.rank(axis=1).mean()
    direct = autorank(med, order="ascending", force_mode="nonparametric")
    assert t.p_friedman == friedmanchisquare(*med.to_numpy().T).pvalue == pytest.approx(direct.pvalue, rel=1e-9)
    assert t.mean_ranks.reindex(own.index).to_numpy() == pytest.approx(own.to_numpy(), rel=1e-12)
    assert direct.rankdf["meanrank"].reindex(own.index).to_numpy(dtype=float) == pytest.approx(own.to_numpy(), rel=1e-12)
    assert t.mean_ranks.index[0] == own.idxmin()  # rank 1 = lowest regret
    assert t.cd == pytest.approx(3.102 * np.sqrt(9 * 10 / (6 * 47)), rel=5e-3)  # Demsar 2006, table 5a, k = 9
    assert t.rejected
    for a in med:
        for b in med:
            assert t.different.loc[a, b] == (abs(own[a] - own[b]) > t.cd)


def test_no_pair_differs_when_friedman_does_not_reject():
    rng = np.random.default_rng(5)
    t = stats.rank_test(pd.DataFrame(rng.random((47, 9)), columns=list("abcdefghi")))
    assert not t.rejected and not t.different.to_numpy().any()


def test_near_ties_share_a_rank():
    med = pd.DataFrame({"a": np.linspace(0, 1, 8), "b": np.linspace(0, 1, 8) + 1e-15, "c": np.linspace(1, 2, 8)})
    assert stats.rank_test(med).mean_ranks.to_dict() == {"a": 1.5, "b": 1.5, "c": 3.0}


def test_iqm_is_rliables_and_its_interval_follows_the_seed():
    from rliable import metrics as rl

    rng = np.random.default_rng(0)
    for shape in ((20, 6), (10, 3), (2, 1)):
        x = rng.random(shape).round(1)
        assert stats.iqm(x) == rl.aggregate_iqm(x) == trim_mean(x, 0.25, axis=None)
    x = rng.random((20, 6))
    np.random.seed(11)
    want_next = np.random.RandomState(11).random_sample()
    a, b = stats.iqm_interval(x, reps=300), stats.iqm_interval(x, reps=300)
    assert a == b and a[1] < a[0] < a[2]
    assert a != stats.iqm_interval(x, reps=300, seed=1)  # rliable ignores its random_state; the global seed works
    assert np.random.random_sample() == want_next  # the global generator is put back


def test_bootstrap_resamples_within_each_task():
    x = np.tile([0.0, 0.2, 0.4, 0.6], (5, 1))  # every run of a task is the same: nothing to resample
    p, lo, hi = stats.iqm_interval(x, reps=100)
    assert p == lo == hi == pytest.approx(0.3)
