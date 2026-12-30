"""Behavior logs of BSES (docs/bses_spec.md section 9).

Pure functions on arrays the generation already has. They never draw random numbers and never change
the run (test T1 runs with every log on). Details:
- diversity: mean over dimensions of the standard deviation (ddof=0) of all the generation's candidates;
- source success: shares of swarm, ES and random candidates in the same top quarter the adaptive split
  uses (np.lexsort((key, -level reached))[: max(2, n // 4)]);
- budget per level: cost of every evaluation at that level, probes and down probes included.
"""
from __future__ import annotations

import numpy as np


def diversity(C) -> float:
    return float(np.mean(np.std(C, axis=0)))


def top_quarter(key, lev_r):
    n = len(key)
    return np.lexsort((key, -lev_r))[: max(2, n // 4)]


def source_shares(src, top) -> tuple[float, float, float]:
    """(swarm, ES, random) shares of the candidates in `top`. src: >= 0 swarm, -1 ES, -2 random."""
    s = np.asarray(src)[top]
    return float(np.mean(s >= 0)), float(np.mean(s == -1)), float(np.mean(s == -2))
