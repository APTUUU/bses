"""Tests of exploratory/bses_batched.py (exploratory): BatchedBSES equals the frozen BSES bit for bit.

Three synthetic objectives of reference/ (the toy tasks of test T1) and one whose lowest level is misleading in the first
generation only (B1 then moves the start level up and later down again), seeds 0-4, with the study's BSES settings and
B = 50. The values of each rung are computed in a shuffled order and told in row order. The frozen BSES gets one evaluation
at a time, exactly as many as the batched one, so both stop at the end of the rung in which the cost reaches B; the sequence
up to the evaluation that crosses B is the first part of what is compared. Everything is compared exactly: points and
levels, all logs (cpu_time left out, it is a measured time), the incumbent, the cost, the state of the random generator and
the next request.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bses.optimizer import BSES
from experiments.runner import method_spec
from exploratory.bses_batched import BatchedBSES

from bses_reference import B, TASKS, r2

SETTINGS = method_spec("bses")["settings"]  # the study's BSES (experiments/methods.yaml)
SEEDS = range(5)
FIRST_GENERATION = 27 + 9 + 3 + 3 + 1


class Toy:
    """A toy task of reference/: value(x, level, i) does not depend on the evaluation number i."""

    def __init__(self, name):
        self.task = TASKS[name]
        self.meta, self.costs = r2.task_meta(self.task), self.task.costs

    def value(self, x, level, i):
        return float(self.task.evaluate(x[None, :], level)[0])


class Flip:
    """The lowest level is anti-correlated with the others during the first generation, and agrees with them afterwards."""

    meta, costs = [("num", None)] * 3, [0.04, 0.11, 0.33, 1.0]

    def value(self, x, level, i):
        f = float(np.sum((x - 0.3) ** 2) + 0.01 * level)
        return -f if level == 0 and i < FIRST_GENERATION else f


OBJECTIVES = {**{name: Toy(name) for name in TASKS}, "flip": Flip()}


def run_batched(obj, seed, budget=B, value=None):
    """(evaluations as (level, point, value), rung sizes, optimizer), whole rungs until the cost reaches budget."""
    value = value or obj.value
    opt = BatchedBSES(obj.meta, [0, 1, 2, 3], budget, seed, SETTINGS)
    order = np.random.default_rng([seed, 99])
    evals, sizes, cost = [], [], 0.0
    while cost < budget:
        X, level = opt.ask_batch()
        v = [None] * len(X)
        for k in order.permutation(len(X)):  # computed in a shuffled order ...
            v[k] = value(X[k], level, len(evals) + int(k))
        opt.tell_batch(v, [obj.costs[level]] * len(X))  # ... told in row order
        for x, vk in zip(X, v):
            evals.append((level, x, vk))
            cost += obj.costs[level]
        sizes.append(len(X))
    return evals, sizes, opt


def run_frozen(obj, seed, n, budget=B, value=None):
    value = value or obj.value
    opt = BSES(obj.meta, [0, 1, 2, 3], budget, seed, SETTINGS)
    evals = []
    for i in range(n):
        x, level = opt.ask()
        v = value(x, level, i)
        opt.tell(v, obj.costs[level])
        evals.append((level, x, v))
    return evals, opt


def exact(logs) -> str:
    """The logs as text without cpu_time; json writes every float with all its digits."""
    return json.dumps({k: v for k, v in logs.items() if k != "cpu_time"})


def assert_equal(batched, frozen):
    (eb, _, ob), (ef, of) = batched, frozen
    assert len(eb) == len(ef)
    for i, ((lb, xb, vb), (lf, xf, vf)) in enumerate(zip(eb, ef)):
        assert lb == lf and xb.tobytes() == xf.tobytes(), f"first difference at evaluation {i}"
        assert vb == vf or (math.isnan(vb) and math.isnan(vf))
    assert exact(ob.logs) == exact(of.logs)
    ib, if_ = ob.full_fidelity_incumbent(), of.full_fidelity_incumbent()
    assert ib[0].tobytes() == if_[0].tobytes() and ib[1] == if_[1]
    assert ob.cost_spent == of.cost_spent and ob._n_told == of._n_told
    assert ob.rng.bit_generator.state == of.rng.bit_generator.state
    Xb, lb = ob.ask_batch()
    xf, lf = of.ask()
    assert lb == lf and Xb[0].tobytes() == xf.tobytes()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", OBJECTIVES)
def test_batched_equals_the_frozen_bses_bit_for_bit(name, seed):
    batched = run_batched(OBJECTIVES[name], seed)
    assert_equal(batched, run_frozen(OBJECTIVES[name], seed, len(batched[0])))
    assert batched[2].logs["h2_log"]  # the H2 endgame was reached


def test_the_cases_cover_start_level_moves_both_ways_and_down_probes():
    raised, lowered, down_probes = 0, 0, 0
    for name in OBJECTIVES:
        for seed in SEEDS:
            evals, sizes, opt = run_batched(OBJECTIVES[name], seed)
            starts = [0] + [s for _, s in opt.logs["start_log"]]
            raised += sum(b > a for a, b in zip(starts, starts[1:]))
            lowered += sum(b < a for a, b in zip(starts, starts[1:]))
            levels = [evals[i][0] for i in np.cumsum([0] + sizes[:-1])]
            down_probes += sum((lv, n) in ((0, 4), (1, 2)) for lv, n in zip(levels, sizes))  # no other rung has these sizes
    assert raised >= 5 and lowered >= 5 and down_probes >= 20, (raised, lowered, down_probes)


def test_non_finite_values_are_handled_as_by_tell():
    obj, bad = OBJECTIVES["mixed_toy"], [math.nan, math.inf, -math.inf]

    def value(x, level, i):
        return bad[(i // 7) % 3] if i % 7 == 3 else obj.value(x, level, i)

    batched = run_batched(obj, 0, value=value)
    assert_equal(batched, run_frozen(obj, 0, len(batched[0]), value=value))
    assert len(batched[2].logs["nonfinite_log"]) > 50


def test_batch_contract():
    opt = BatchedBSES([("num", None)] * 3, [0, 1, 2, 3], B, 0)
    with pytest.raises(RuntimeError):
        opt.tell_batch([1.0], [0.04])
    X, level = opt.ask_batch()
    assert X.shape == (27, 3) and level == 0
    with pytest.raises(RuntimeError):
        opt.ask_batch()
    for wrong in (([1.0] * 26, [0.04] * 26), ([1.0] * 27, [0.04])):
        with pytest.raises(ValueError):
            opt.tell_batch(*wrong)
    assert opt.cost_spent == 0.0  # a refused rung changes nothing
    first = X.copy()
    X[:] = 5.0  # the caller's copy, not BSES's state
    assert np.array_equal(opt._outstanding[0], first)
    opt.tell_batch([1.0] * 27, [0.04] * 27)
    assert opt.ask_batch()[0].shape == (9, 3)
    for single in (opt.ask, lambda: opt.tell(1.0, 0.04)):
        with pytest.raises(RuntimeError):
            single()
