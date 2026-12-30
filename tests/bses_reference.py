"""Shared helpers for the BSES port tests (docs/bses_spec.md section 10.2).

Imports the reference prototype read-only from reference/ (never edited, study rule 12), runs it
live on the toy tasks, and drives the port through a minimal ask/tell loop with the same ledger rule:
each evaluation costs task.costs[level], summed in the same order as reference Run.eval does.
"""
from __future__ import annotations

import functools
import os
import sys

import numpy as np

REF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reference")
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

import bses_prototype as bp  # noqa: E402
import bses_round2 as r2  # noqa: E402
import bses_round4 as r4  # noqa: E402
import make_golden as mg  # noqa: E402

from bses.optimizer import BSES  # noqa: E402

B = mg.B
SETTINGS = mg.SETTINGS
TASKS = mg.make_tasks()
TASK_NAMES = list(TASKS)

# run_a1z's own defaults for the switches the study keeps (bses_round4.run_a1z signature)
REF_DEFAULTS = dict(cat=False, b1=None, b3=None, swarm=True, es=True, share="fixed", h2=False,
                    h2_at=0.75, h2_cap=0.05)


def to_settings(switches: dict) -> dict:
    """Reference switches -> BSES settings (spec section 6, column "Reference switch")."""
    unknown = set(switches) - set(REF_DEFAULTS)
    if unknown:
        raise ValueError(f"reference switches without a BSES setting: {sorted(unknown)}")
    s = {**REF_DEFAULTS, **switches}
    return {
        "cat_handling": "mixed" if s["cat"] else "continuous",
        "b1": s["b1"] or "off",
        "b3": s["b3"] or "off",
        "split": s["share"],
        "h2": "on" if s["h2"] else "off",
        "h2_at": s["h2_at"],
        "h2_cap": s["h2_cap"],
        "swarm": "on" if s["swarm"] else "off",
        "es": "on" if s["es"] else "off",
    }


def ref_run(setting: str, task_name: str, seed: int):
    """Run the reference live. Returns the recording run (rows, xs, info)."""
    run = mg.RecRun(TASKS[task_name], B, seed)
    try:
        r4.run_a1z(run, **SETTINGS[setting])
    except bp.Budget:
        pass
    return run


@functools.lru_cache(maxsize=None)
def ref_asks(setting: str, task_name: str, seed: int):
    """Reference (level, point) sequence up to and including the first evaluation that reaches B."""
    run = ref_run(setting, task_name, seed)
    cross = next(i for i, r in enumerate(run.rows) if r[0] >= B)
    return [(int(run.rows[i][1]), np.array(run.xs[i], float)) for i in range(cross + 1)]


def port_asks(settings: dict, task_name: str, seed: int, level_indices=(0, 1, 2, 3), transform=None,
              return_opt=False):
    """Drive the port until the first evaluation that reaches B. Returns the (level, point) sequence."""
    task = TASKS[task_name]
    opt = BSES(r2.task_meta(task), list(level_indices), B, seed, settings)
    cost, out = 0.0, []
    while True:
        x, lev = opt.ask()
        v = float(task.evaluate(x[None, :], lev)[0])
        if transform is not None:
            v = transform(v)
        c = task.costs[lev]
        cost += c
        opt.tell(v, c)
        out.append((lev, x))
        if cost >= B:
            break
    return (out, opt) if return_opt else out


def first_difference(a, b):
    """Index and description of the first difference between two (level, point) sequences, or None."""
    for i, ((la, xa), (lb, xb)) in enumerate(zip(a, b)):
        if la != lb or xa.shape != xb.shape or not np.array_equal(xa, xb):
            return i, f"evaluation {i}: reference level {la} x {xa.tolist()}, port level {lb} x {xb.tolist()}"
    if len(a) != len(b):
        return min(len(a), len(b)), f"lengths differ: reference {len(a)}, port {len(b)}"
    return None
