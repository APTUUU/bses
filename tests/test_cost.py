"""Tests for benchmarks/cost.py: cost model, fidelity rounding, budget stop rule, incumbent."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from benchmarks.cost import DEFAULT_BUDGET, BudgetExhausted, FidelitySpec, Ledger

REPL = FidelitySpec("repl", 1, 10, integer=True)
EPOCH = FidelitySpec("epoch", 1, 52, integer=True)
TRAINSIZE = FidelitySpec("trainsize", 0.03, 1.0, integer=False)


def const(value=0.0):
    return lambda config, fidelity: value


def run_until_exhausted(ledger, fidelity, objective=None):
    objective = objective or const()
    n = 0
    while not ledger.exhausted:
        ledger.evaluate(objective, {"i": n}, fidelity)
        n += 1
        assert n < 100_000
    return n


def test_default_budget_is_50():
    assert DEFAULT_BUDGET == 50
    assert Ledger(REPL).budget == 50


def test_repl_1_11_is_charged_as_1_and_both_values_logged():
    ledger = Ledger(REPL)
    seen = []
    rec = ledger.evaluate(lambda c, f: seen.append(f) or 0.5, {}, 1.11)
    assert seen == [1]  # the objective receives the rounded fidelity
    assert rec.fidelity_requested == pytest.approx(1.11)
    assert rec.fidelity == 1
    assert rec.cost == pytest.approx(0.1)
    assert ledger.total_cost == pytest.approx(0.1)
    assert not rec.is_full_fidelity


@pytest.mark.parametrize(
    "requested, evaluated",
    [(1.11, 1), (3.33, 3), (1.0, 1), (10, 10), (9.6, 10), (2.5, 2), (3.5, 4)],  # half to even, as carps
)
def test_integer_fidelity_rounding(requested, evaluated):
    assert REPL.evaluated(requested) == evaluated
    assert REPL.cost(REPL.evaluated(requested)) == pytest.approx(evaluated / 10)


def test_float_fidelity_is_not_rounded():
    assert TRAINSIZE.evaluated(0.037) == pytest.approx(0.037)
    assert TRAINSIZE.cost(0.5) == pytest.approx(0.5)
    assert TRAINSIZE.is_full(1.0)


def test_epoch_cost():
    assert EPOCH.cost(52) == 1
    assert EPOCH.cost(EPOCH.evaluated(26.4)) == pytest.approx(26 / 52)


PD1 = FidelitySpec("epoch", 1, 19, integer=True, benchmark="pd1")  # translatewmt_xformer_64


def test_pd1_epoch_2_6_is_evaluated_and_charged_as_2():
    """carps's MFPBenchObjectiveFunction queries mfpbench at int(budget): charge what is evaluated."""
    seen = []
    ledger = Ledger(PD1)
    rec = ledger.evaluate(lambda c, f: seen.append(f) or 0.5, {"x": 1}, 2.6)
    assert seen == [2]  # the objective receives the truncated fidelity
    assert rec.fidelity_requested == pytest.approx(2.6)
    assert rec.fidelity == 2
    assert rec.cost == pytest.approx(2 / 19)
    assert ledger.total_cost == pytest.approx(2 / 19)


@pytest.mark.parametrize("requested, evaluated", [(2.6, 2), (2.5, 2), (3.5, 3), (1.0, 1), (18.99, 18), (19, 19)])
def test_pd1_truncates_where_yahpo_rounds(requested, evaluated):
    assert PD1.evaluated(requested) == evaluated
    assert PD1.is_full(PD1.evaluated(requested)) == (evaluated == 19)
    yahpo_epoch = FidelitySpec("epoch", 1, 19, integer=True)  # benchmark defaults to yahpo
    assert yahpo_epoch.evaluated(requested) == round(requested)


def test_pd1_task_entries_truncate():
    root = Path(__file__).resolve().parents[1] / "experiments" / "tasks"
    pd1 = [t for t in yaml.safe_load((root / "test.yaml").read_text())["tasks"] if t["benchmark"] == "pd1"]
    assert len(pd1) == 4
    for task in pd1:
        assert FidelitySpec.from_task(task).evaluated(2.6) == 2, task["id"]


@pytest.mark.parametrize("requested", [0.5, 10.5, 0.0, -1, math.nan, math.inf])
def test_fidelity_outside_range_raises(requested):
    with pytest.raises(ValueError):
        REPL.evaluated(requested)


def test_run_stops_once_total_reaches_budget_exactly():
    ledger = Ledger(REPL)
    n = run_until_exhausted(ledger, 10)  # cost 1 per evaluation
    assert n == 50
    assert ledger.total_cost == 50
    assert ledger.exhausted
    with pytest.raises(BudgetExhausted):
        ledger.evaluate(const(), {}, 10)
    assert len(ledger.records) == 50


def test_last_evaluation_may_cross_budget():
    ledger = Ledger(REPL)
    n = run_until_exhausted(ledger, 3)  # cost 0.3: 166 evaluations give 49.8, the 167th gives 50.1
    assert n == 167
    assert ledger.records[-2].cum_cost == pytest.approx(49.8)
    assert ledger.records[-1].cum_cost == pytest.approx(50.1)
    assert ledger.total_cost > 50
    with pytest.raises(BudgetExhausted):
        ledger.evaluate(const(), {}, 1)


def test_exact_sums_do_not_add_an_extra_evaluation():
    # 0.1 added 500 times in floating point is 49.99999999999...; the ledger must stop at 500.
    ledger = Ledger(REPL)
    assert run_until_exhausted(ledger, 1) == 500
    assert ledger.total_cost == 50
    # trainsize 0.1 is not exactly representable; float(0.1) * 500 still reaches B at evaluation 500
    ledger = Ledger(TRAINSIZE)
    n = run_until_exhausted(ledger, 0.1)
    assert n in (500, 501)
    assert ledger.records[-2].cum_cost < 50 <= ledger.records[-1].cum_cost


def test_total_never_exceeds_budget_by_more_than_one_evaluation():
    ledger = Ledger(EPOCH, budget=7)
    fidelities = [1.2, 52, 13, 26.6, 51.4, 7, 52, 3.3]
    i = 0
    while not ledger.exhausted:
        ledger.evaluate(const(), {}, fidelities[i % len(fidelities)])
        i += 1
    last = ledger.records[-1]
    assert last.cum_cost - last.cost < 7 <= last.cum_cost
    assert all(a.cum_cost < b.cum_cost for a, b in zip(ledger.records, ledger.records[1:]))


def test_incumbent_is_best_full_fidelity_value():
    ledger = Ledger(REPL)
    values = {(1, "a"): -0.9, (10, "b"): -0.5, (3, "c"): -0.99, (10, "d"): -0.4, (10, "e"): -0.7}
    expected = [None, -0.5, -0.5, -0.5, -0.7]
    for (fid, name), exp in zip(values, expected):
        rec = ledger.evaluate(lambda c, f, v=values[(fid, name)]: v, name, fid)
        assert rec.incumbent_value == exp
    assert ledger.incumbent_value == -0.7
    assert ledger.incumbent_config == "e"
    # a request of 9.6 is evaluated at 10, so it counts as full fidelity
    rec = ledger.evaluate(const(-0.8), "f", 9.6)
    assert rec.is_full_fidelity and ledger.incumbent_value == -0.8


def test_failed_evaluation_is_not_charged_and_propagates():
    ledger = Ledger(REPL)

    def boom(config, fidelity):
        raise RuntimeError("surrogate failed")

    with pytest.raises(RuntimeError, match="surrogate failed"):
        ledger.evaluate(boom, {}, 10)
    assert ledger.total_cost == 0 and ledger.records == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize("fidelity", [1, 10], ids=["low", "full"])
def test_non_finite_value_is_not_charged_and_fails(bad, fidelity):
    ledger = Ledger(REPL)
    ledger.evaluate(const(-0.5), "a", 10)
    with pytest.raises(ValueError, match="non-finite"):
        ledger.evaluate(const(bad), "b", fidelity)
    # nothing charged or recorded, and -inf never becomes the incumbent
    assert ledger.total_cost == 1 and len(ledger.records) == 1
    assert ledger.incumbent_value == -0.5 and ledger.incumbent_config == "a"


def test_records_are_numbered_in_order():
    ledger = Ledger(REPL, budget=2)
    run_until_exhausted(ledger, 5)
    assert [r.eval_index for r in ledger.records] == list(range(len(ledger.records)))


BOLT_TOKENS = FidelitySpec("tokens", 0, 1, integer=False, benchmark="bolt")
BOLT_MODEL = FidelitySpec("model_size", 0, 1, integer=True, benchmark="bolt")


@pytest.mark.parametrize("f, expected", [(0, Fraction(5, 100)), (0.5, Fraction(525, 1000)), (1, 1)])
def test_bolt_token_cost_is_published_model(f, expected):
    # bolt-bench 0.2.0, HPOMultiFidelityToken.cost: fidelity * (1 - 0.05) + 0.05
    assert BOLT_TOKENS.cost(BOLT_TOKENS.evaluated(f)) == expected
    assert float(BOLT_TOKENS.cost(f)) == pytest.approx(f * (1 - 0.05) + 0.05, abs=1e-15)


@pytest.mark.parametrize("f, expected", [(0, Fraction(53, 100)), (1, 1)])
def test_bolt_model_size_cost_is_published_model(f, expected):
    # bolt-bench 0.2.0, HPOMultiFidelityModel.cost: fidelity * (1 - 0.53) + 0.53
    assert BOLT_MODEL.cost(BOLT_MODEL.evaluated(f)) == expected
    assert float(BOLT_MODEL.cost(f)) == pytest.approx(f * (1 - 0.53) + 0.53, abs=1e-15)


def test_bolt_model_size_is_evaluated_at_0_or_1():
    # the package accepts only 0 (Qwen3-4B) or 1 (Qwen3-8B); requests are rounded half to even
    assert [BOLT_MODEL.evaluated(f) for f in (0, 0.4, 0.5, 0.6, 1)] == [0, 0, 0, 1, 1]
    assert BOLT_MODEL.is_full(1) and not BOLT_MODEL.is_full(0)


def test_bolt_lowest_fidelity_allowed_and_charged():
    ledger = Ledger(BOLT_TOKENS, budget=1)
    n = run_until_exhausted(ledger, 0)
    assert n == 20  # 20 x 0.05 = 1 exactly
    assert ledger.incumbent_value is None  # no full-fidelity evaluation
    ledger = Ledger(BOLT_MODEL, budget=50)
    n = run_until_exhausted(ledger, 0)
    assert n == 95 and ledger.total_cost == pytest.approx(50.35)  # 94 x 0.53 = 49.82 < 50, the 95th crosses


def test_bolt_fidelity_range_and_name_checked():
    with pytest.raises(ValueError):
        FidelitySpec("tokens", 0.1, 1, integer=False, benchmark="bolt")
    with pytest.raises(ValueError):
        FidelitySpec("epochs", 0, 1, integer=False, benchmark="bolt")
    with pytest.raises(ValueError):
        FidelitySpec("epoch", 0, 1, integer=True)  # min 0 only for BoLT
    with pytest.raises(ValueError):
        BOLT_TOKENS.evaluated(1.01)


def test_from_task_entries():
    root = Path(__file__).resolve().parents[1] / "experiments" / "tasks"
    n = 0
    for phase in ("dev", "test"):
        for task in yaml.safe_load((root / f"{phase}.yaml").read_text())["tasks"]:
            if task["status"] != "ready":
                with pytest.raises(ValueError):
                    FidelitySpec.from_task(task)
                continue
            spec = FidelitySpec.from_task(task)
            assert spec.cost(spec.evaluated(spec.max)) == 1
            assert spec.integer == (spec.name in ("repl", "epoch", "eval_index", "model_size"))
            n += 1
    assert n == 60 + 4 + 9 + 3 + 2  # YAHPO, PD1 (test only), HPO-RL-Bench, JAHS-Bench-201, BoLT


def test_bolt_model_size_half_snaps_to_0():
    # Tie rule: f = 0.5 (cost 0.765 on the
    # optimizers' scale) is rounded half to even, so it is evaluated and charged as model size 0 (4B).
    assert BOLT_MODEL.evaluated(0.5) == 0
    ledger = Ledger(BOLT_MODEL, DEFAULT_BUDGET)
    rec = ledger.evaluate(const(-0.2), {"x": 1}, 0.5)
    assert (rec.fidelity_requested, rec.fidelity, rec.cost) == (0.5, 0, 0.53)
    assert not rec.is_full_fidelity and ledger.incumbent_value is None
