"""BoLT fidelity mapping for DEHB, SMAC and Hyperband
and the BoLT noise seed (item 2)."""
from __future__ import annotations

from fractions import Fraction

import pytest

from benchmarks.bolt import noise_seed
from benchmarks.cost import FidelitySpec, Ledger
from benchmarks.fidelity_map import OptimizerFidelity

TOKENS = FidelitySpec("tokens", 0, 1, integer=False, benchmark="bolt")
MODEL = FidelitySpec("model_size", 0, 1, integer=True, benchmark="bolt")
REPL = FidelitySpec("repl", 1, 10, integer=True)
EPOCH_PD1 = FidelitySpec("epoch", 1, 199, integer=True, benchmark="pd1")


def test_optimizers_see_the_cost_scale_for_bolt():
    assert (OptimizerFidelity(TOKENS).min, OptimizerFidelity(TOKENS).max) == (0.05, 1.0)
    assert (OptimizerFidelity(MODEL).min, OptimizerFidelity(MODEL).max) == (0.53, 1.0)


@pytest.mark.parametrize("spec", [REPL, EPOCH_PD1])
def test_other_tasks_keep_their_range_and_identity(spec):
    m = OptimizerFidelity(spec)
    assert (m.min, m.max) == (spec.min, spec.max)
    for v in (spec.min, 1.11, 3.33, spec.max):
        assert m.to_benchmark(v) == v


@pytest.mark.parametrize("c, f", [(0.05, 0.0), (1.0, 1.0), (0.525, 0.5), (0.24, 0.2)])
def test_tokens_cost_converted_back(c, f):
    assert OptimizerFidelity(TOKENS).to_benchmark(c) == f
    assert float(TOKENS.cost(f)) == pytest.approx(c, abs=1e-15)  # round trip through the cost model


def test_tokens_clipped_to_package_range():
    m = OptimizerFidelity(TOKENS)
    assert m.to_benchmark(0.0499999999) == 0.0
    assert m.to_benchmark(1.0000000001) == 1.0


def test_model_size_half_snaps_to_0_half_to_even():
    # Tie rule: cost 0.765 is f = 0.5 exactly, and Python's round sends 0.5 to 0 (4B).
    m = OptimizerFidelity(MODEL)
    f = m.to_benchmark(0.765)
    assert Fraction(f) == Fraction(1, 2)
    assert MODEL.evaluated(f) == 0
    assert MODEL.evaluated(0.5) == 0
    ledger = Ledger(MODEL, 50)
    seen = []
    rec = ledger.evaluate(lambda c, fid: seen.append(fid) or -0.2, {"x": 1}, f)
    assert seen == [0] and rec.fidelity == 0 and rec.fidelity_requested == 0.5
    assert rec.cost == pytest.approx(0.53) and not rec.is_full_fidelity


@pytest.mark.parametrize("c, evaluated, cost", [(0.53, 0, 0.53), (0.7, 0, 0.53), (0.77, 1, 1.0), (1.0, 1, 1.0)])
def test_model_size_snapped_and_charged_as_evaluated(c, evaluated, cost):
    f = OptimizerFidelity(MODEL).to_benchmark(c)
    ledger = Ledger(MODEL, 50)
    rec = ledger.evaluate(lambda conf, fid: 0.0, {}, f)
    assert rec.fidelity == evaluated and rec.cost == pytest.approx(cost)
    assert rec.is_full_fidelity == (evaluated == 1)


def test_dehb_style_brackets_on_tokens():
    # Hyperband/DEHB budgets with eta 3 from max 1: 1/9, 1/3, 1 (min 0.05 allows three levels)
    m = OptimizerFidelity(TOKENS)
    got = [m.to_benchmark(b) for b in (1 / 9, 1 / 3, 1.0)]
    assert got == pytest.approx([(1 / 9 - 0.05) / 0.95, (1 / 3 - 0.05) / 0.95, 1.0], abs=1e-15)
    assert all(0 <= g <= 1 for g in got)
    ledger = Ledger(TOKENS, 50)
    rec = ledger.evaluate(lambda c, f: 0.0, {}, got[0])
    assert rec.cost == pytest.approx(1 / 9, abs=1e-15)  # charged = the cost the optimizer asked for


def test_noise_seed_reproducible_and_distinct():
    assert noise_seed(3, 17) == noise_seed(3, 17)
    seeds = {noise_seed(s, i) for s in range(20) for i in range(500)}
    assert len(seeds) == 20 * 500
    assert all(0 <= x < 2**32 for x in seeds)
