"""Statistical tests and rankings across tasks and methods (docs/protocols/test_phase.md, sections 4 to 7).

Every paired test and every ranking of per-task medians first passes the medians through `tie_round` with its default.

"""
from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

TIE_DECIMALS = 12
ALPHA = 0.05
BOOTSTRAP_REPS = 50_000
BOOTSTRAP_SEED = 2026
MIN_TASKS_FRIEDMAN = 5  # autorank refuses fewer


def tie_round(x, decimals: int | None = TIE_DECIMALS):
    """Round per-task medians (or their differences) so that float noise cannot break a tie.

    x: a pandas or numpy object. decimals=None returns x as it is (only for reproducing the development phase)."""
    return x if decimals is None else x.round(decimals)


# ---- BSES against one other method (sections 4 and 5) ----------------------------------------------------

def paired_test(bses: pd.Series, other: pd.Series) -> dict:
    """Two-sided paired Wilcoxon signed-rank test over the per-task medians, zero differences split between both sides.

    d = other - BSES, so a positive difference means that BSES has the lower regret and is better. effect_size: the
    matched-pairs rank-biserial correlation (R_better - R_worse) / (R_better + R_worse) from the test's own rank sums."""
    from scipy.stats import rankdata, wilcoxon

    if not bses.index.equals(other.index) or bses.isna().any() or other.isna().any():
        raise ValueError("the pairs are not complete")
    a, b = tie_round(bses), tie_round(other)
    d = tie_round(b - a).to_numpy()
    ranks = rankdata(np.abs(d))
    zero = ranks[d == 0].sum() / 2
    better, worse = ranks[d > 0].sum() + zero, ranks[d < 0].sum() + zero
    res = wilcoxon(d, zero_method="zsplit")
    if not np.isclose(res.statistic, min(better, worse)):
        raise RuntimeError("the rank sums are not those of scipy's test")
    return {"n_tasks": len(d), "median_regret_bses": float(a.median()), "median_regret_other": float(b.median()),
            "median_difference": float(np.median(d)), "tasks_better": int((d > 0).sum()),
            "tasks_worse": int((d < 0).sum()), "tasks_equal": int((d == 0).sum()),
            "rank_sum_better": float(better), "rank_sum_worse": float(worse),
            "effect_size": float((better - worse) / (better + worse)), "p_raw": float(res.pvalue)}


def holm(p) -> np.ndarray:
    from statsmodels.stats.multitest import multipletests

    return multipletests(np.asarray(p, dtype=float), alpha=ALPHA, method="holm")[1]


def paired_family(med: pd.DataFrame, others: list[str], bses: str = "bses") -> pd.DataFrame:
    """One Holm family: BSES against each of `others`. med: tasks x methods, per-task median regrets."""
    out = pd.DataFrame({m: paired_test(med[bses], med[m]) for m in others}).T.rename_axis("method")
    out = out.infer_objects()
    for c in ("n_tasks", "tasks_better", "tasks_worse", "tasks_equal"):
        out[c] = out[c].astype(int)
    out["p_holm"] = holm(out["p_raw"])
    out["conclusion"] = [
        "no difference shown" if p >= ALPHA else "BSES better" if e > 0 else "BSES worse"
        for p, e in zip(out["p_holm"], out["effect_size"])]
    return out


# ---- Friedman and Nemenyi (section 6) --------------------------------------------------------------------

@dataclass
class RankTest:
    n_tasks: int
    mean_ranks: pd.Series  # sorted, best first
    p_friedman: float
    cd: float  # critical difference of the mean ranks at ALPHA
    rejected: bool
    different: pd.DataFrame  # method x method, True where the Nemenyi test calls the pair different


def rank_test(med: pd.DataFrame, alpha: float = ALPHA) -> RankTest:
    """Friedman test and Nemenyi post-hoc test with autorank, checked against scipy. If the Friedman test does not
    reject, no pair is called different (Q6)."""
    from autorank import autorank
    from scipy.stats import friedmanchisquare, rankdata, studentized_range

    data = tie_round(med)
    if data.isna().any().any():
        raise ValueError("a per-task median is missing")
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # its normality tests and effect sizes, which are not used here
        res = autorank(data, alpha=alpha, verbose=False, order="ascending", force_mode="nonparametric")
    if res.omnibus != "friedman" or res.posthoc != "nemenyi":
        raise RuntimeError(f"autorank used {res.omnibus} and {res.posthoc}")
    n, k = data.shape
    ranks = res.rankdf["meanrank"].astype(float)
    own = pd.Series(rankdata(data.to_numpy(), axis=1).mean(axis=0), index=data.columns)
    p = float(friedmanchisquare(*data.to_numpy().T).pvalue)
    cd = float(studentized_range.ppf(1 - alpha, k, np.inf) * np.sqrt(k * (k + 1) / (12 * n)))
    if not (np.isclose(res.pvalue, p, rtol=1e-9, atol=1e-300, equal_nan=True)
            and np.allclose(ranks.reindex(own.index), own, rtol=1e-12) and np.isclose(res.cd, cd, rtol=5e-3)):
        raise RuntimeError("autorank and scipy disagree on the Friedman test")
    rejected = bool(p < alpha)
    r = ranks.to_numpy()
    diff = pd.DataFrame(rejected & (np.abs(r[:, None] - r[None, :]) > res.cd), index=ranks.index, columns=ranks.index)
    return RankTest(n, ranks, p, float(res.cd), rejected, diff)


# ---- Interquartile mean (section 7) ----------------------------------------------------------------------

def iqm(x: np.ndarray) -> float:
    """rliable's aggregate_iqm (scipy's 25% trimmed mean over all values), the same number bit for bit but five times as
    fast, which matters for 1.8 million resamples."""
    a = np.asarray(x, dtype=float).ravel()
    cut = int(0.25 * a.size)
    return float(np.partition(a, (cut, a.size - cut - 1))[cut:a.size - cut].mean())


def iqm_interval(values: np.ndarray, reps: int = BOOTSTRAP_REPS, seed: int = BOOTSTRAP_SEED) -> tuple[float, float, float]:
    """(IQM, lower, upper): the interquartile mean over all runs and its 95% percentile interval from rliable's stratified
    bootstrap. values: seeds x tasks; the runs are resampled within each task.

    rliable 1.2.0 takes a random_state but draws its resamples from numpy's global generator, so the seed only has an effect
    there. It is set here for every interval and the generator is put back afterwards."""
    from rliable import library, metrics

    state = np.random.get_state()
    np.random.seed(seed)
    try:
        point, interval = library.get_interval_estimates(
            {"m": np.asarray(values, dtype=float)}, lambda x: np.array([iqm(x)]), reps=reps)
    finally:
        np.random.set_state(state)
    if point["m"][0] != metrics.aggregate_iqm(np.asarray(values, dtype=float)):
        raise RuntimeError("the interquartile mean is not rliable's")
    return float(point["m"][0]), float(interval["m"][0, 0]), float(interval["m"][1, 0])
