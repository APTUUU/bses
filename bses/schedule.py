"""Fidelity schedule and the fidelity rule B1 inside BSES (docs/bses_spec.md sections 3, 4.4 and 4.7).

BSES works with level indices only: 0..3, where 3 is full fidelity. The carps adapter maps indices to
fidelity values (bses_carps/encoding.py) and gives BSES the cost of each evaluation through tell();
BSES never computes costs itself.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kendalltau

ETA, NLEV = 3, 4
TOP = NLEV - 1                      # level index of full fidelity
NSTART = {0: 27, 1: 12, 2: 6}       # start-level candidates
NPROBE = {0: 3, 1: 1, 2: 0}         # B1 probes
B1_MAX_START = 2                    # highest start level B1 may reach


def check_level_indices(level_indices) -> list[int]:
    """Kept level indices (spec section 3, rule 3; decision D1-a): consecutive, ending at full fidelity.

    A single kept level, or a gap between kept levels, raises (spec section 3
    does not say how the race would step over a missing level).
    """
    levels = sorted(int(i) for i in level_indices)
    if len(levels) < 2 or levels != list(range(levels[0], NLEV)):
        raise ValueError(f"level_indices must be consecutive, end at {TOP} and hold at least two levels; "
                         f"got {list(level_indices)}")
    return levels


def se_tau(n):
    """Standard error of Kendall's tau under independence."""
    return math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))


def tau(pairs):
    """Kendall's tau of (a, b) pairs, 0 if it is not finite."""
    a, b = zip(*pairs)
    t = kendalltau(a, b).statistic
    return 0.0 if t is None or not np.isfinite(t) else float(t)


def b1_new_step(window, down, start, L0, b1_raise=0.3):
    """One step of B1 "new" (spec section 4.7), in the reference's order.

    window: (start-level value, next-level value) pairs; down: (lower-level value, start-level value)
    pairs. Returns (window, down, start, moved, check), where window and down are truncated to their last
    36 and 24 pairs (down only if the down rule was looked at), and check is (tau, se) of the window if
    there were at least 12 pairs, else None. The caller updates trust and gate from check, and clears the
    lists on a move. Draws no random numbers.
    """
    moved, check = False, None
    window = window[-36:]
    if len(window) >= 12:
        t = tau(window); se = se_tau(len(window))
        check = (t, se)
        if t + se < b1_raise and start < B1_MAX_START:
            start += 1; moved = True
    if not moved and start > L0:
        down = down[-24:]
        if len(down) >= 12 and tau(down) - se_tau(len(down)) > 0.5:
            start -= 1; moved = True
    return window, down, start, moved, check
