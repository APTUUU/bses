"""The definitions of docs/protocols/short_trainings.md, as plain functions.

POST HOC: the test results were already known when this measurement was chosen.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import numpy as np

SEED = 2027
N_RANDOM = 1000
BUDGET = 50.0
METHODS = ("bses", "hyperband", "dehb", "smac_mf")
CHECK_SAMPLE = 200


def config_id(key: str) -> str:
    """The first 16 characters of the SHA-256 of analysis.collect.config_key(config)."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# ---- part A -------------------------------------------------------------------------------------------------------

def at_most_kth_smallest(values: Sequence[float], k: int) -> np.ndarray:
    """Which values are at most the k-th smallest one. Ties with the k-th smallest are all in."""
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("a value is missing or not finite")
    if not 1 <= k <= len(v):
        raise ValueError(f"k = {k} with {len(v)} values")
    return v <= np.sort(v)[k - 1]


def n_good(n: int) -> int:
    """k = ceil(0.05 n), in whole numbers."""
    return -(-n // 20)


def n_pass(n: int) -> int:
    """floor(n / 3)"""
    return n // 3


def pass_share(lowest: Sequence[float], full: Sequence[float]) -> dict:
    """Part A, 5b. lowest: search loss at the lowest level; full: the value at full fidelity that says which are good."""
    n = len(full)
    if len(lowest) != n:
        raise ValueError("two lists of different length")
    good = at_most_kth_smallest(full, n_good(n))
    passes = at_most_kth_smallest(lowest, n_pass(n))
    return {"n_good": int(good.sum()), "n_passing": int(passes.sum()), "pass_share": float((good & passes).sum() / good.sum())}


def tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b (ties corrected); NaN if one side is constant."""
    from scipy.stats import kendalltau

    return float(kendalltau(np.asarray(x, dtype=float), np.asarray(y, dtype=float), variant="b").statistic)


# ---- part B -------------------------------------------------------------------------------------------------------

def candidates(rows: Iterable[tuple[str, float, float]], fidelity_max: float, budget: float = BUDGET) -> dict[str, dict]:
    """Part B, 2. rows: (configuration key, fidelity, cum_cost) of a run's trainings, in order. Every different configuration with at
    least one training whose cum_cost is at most the budget; a training after that does not count for anything."""
    out: dict[str, dict] = {}
    for key, fidelity, cum_cost in rows:
        if cum_cost > budget:
            continue
        c = out.get(key)
        if c is None:
            out[key] = {"first_cost": cum_cost, "highest_fidelity": fidelity, "full_in_run": int(fidelity == fidelity_max)}
        else:
            c["highest_fidelity"] = max(c["highest_fidelity"], fidelity)
            c["full_in_run"] = int(c["full_in_run"] or fidelity == fidelity_max)
    return out


def regret(value, best: float, worst: float):
    """Part B, 4: with the fixed bounds of the main analysis, never cut off."""
    if not worst > best:
        raise ValueError("the bounds are equal")
    return (value - best) / (worst - best)


def split(regrets: Sequence[float], highest_fidelity: Sequence[float], final_regret: float) -> dict:
    """Part B, 5: final regret = search part + selection part. If several candidates share the lowest regret, the highest fidelity
    is the highest that any of them reached."""
    r = np.asarray(regrets, dtype=float)
    if not len(r) or not np.isfinite(r).all() or not math.isfinite(final_regret):
        raise ValueError("a regret is missing or not finite")
    best = r == r.min()
    return {"search_part": float(r.min()), "final_regret": float(final_regret), "selection_part": float(final_regret - r.min()),
            "best_highest_fidelity": float(np.asarray(highest_fidelity, dtype=float)[best].max()), "n_best": int(best.sum())}
