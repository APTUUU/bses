"""T3, the NEW paths of BSES (docs/bses_spec.md section 10.2), and the behavior logs (section 9).

(a) fewer than four distinct levels (decision D1-a); (b) the B1 down rule; (c) continuous categoricals
with H2; (d) b1_raise; (e) non-finite values. (f), the forbidden-clause repair, is not implemented
(decision D1-b: only the adapter's check, tested in tests/test_runner.py).
Also: the listed-fidelity and level-index checks, the settings, the ask/tell
contract, and the behavior logs, which must not draw random numbers or change the run.
"""
import json
import math

import numpy as np
import pytest

import bses.optimizer as bopt
from benchmarks.cost import FidelitySpec
from bses.components.es import MixedES, PlainES
from bses.defaults import DEFAULTS, resolve
from bses.optimizer import BSES
from bses.schedule import b1_new_step, check_level_indices, se_tau, tau
from bses_carps.encoding import fidelity_levels
from bses_reference import B, SETTINGS, TASKS, first_difference, port_asks, ref_asks, to_settings

DEFAULT = to_settings(SETTINGS["default"])


def drive(task, level_indices, settings=None, seed=0, budget=B, value=None):
    """Ask/tell until the cost reaches budget; returns ([(level, x, v)], opt). value(x, level, i) -> v."""
    opt = BSES([("num", None)] * task.d if not hasattr(task, "hps") else _meta(task), level_indices, budget, seed,
               settings)
    cost, out, i = 0.0, [], 0
    while cost < budget:
        x, lev = opt.ask()
        v = value(x, lev, i) if value is not None else float(task.evaluate(x[None, :], lev)[0])
        c = task.costs[lev]
        opt.tell(v, c)
        cost += c
        out.append((lev, x, v))
        i += 1
    return out, opt


def _meta(task):
    from bses_reference import r2
    return r2.task_meta(task)


# ---------------------------------------------------------------- (a) fewer than four levels (D1-a)
def test_t3a_repl_range_keeps_levels_1_2_3():
    spec = FidelitySpec(name="repl", min=1, max=10, integer=True)
    assert fidelity_levels(spec) == {1: 1, 2: 3, 3: 10}


@pytest.mark.parametrize("task", ["mfh6_terrible", "mixed_toy"])
@pytest.mark.parametrize("b1", ["new", "old", "off"])
def test_t3a_run_starts_at_L0_and_never_goes_below(task, b1):
    evals, opt = drive(TASKS[task], [1, 2, 3], {**DEFAULT, "b1": b1})
    levels = [lev for lev, _, _ in evals]
    assert levels[0] == 1 and min(levels) == 1 and set(levels) == {1, 2, 3}
    assert opt.logs["gen_log"][0][1] == 1                        # first generation starts at index 1
    assert all(s >= 1 for _, s in opt.logs["start_log"])
    assert set(opt.logs["cost_per_level"]) == {1, 2, 3}
    first = opt.logs["gen_log"][0]
    assert first[2] + first[3] + first[4] == 12                  # NSTART[1] candidates


def test_t3a_bolt_model_size_keeps_levels_2_3():
    spec = FidelitySpec(name="model_size", min=0, max=1, integer=True, benchmark="bolt")
    assert fidelity_levels(spec) == {2: 0, 3: 1}
    evals, opt = drive(TASKS["mixed_toy"], [2, 3])
    assert {lev for lev, _, _ in evals} == {2, 3} and opt.logs["start_log"] == []
    assert all(g[1] == 2 and g[2] + g[3] + g[4] == 6 for g in opt.logs["gen_log"])


def test_t3a_four_levels_unchanged():
    """With L0 = 0 the D1-a rule is the reference's: T1 covers it; here one explicit check."""
    assert first_difference(ref_asks("default", "mfh3_good", 0), port_asks(DEFAULT, "mfh3_good", 0)) is None


@pytest.mark.parametrize("bad", [[0, 2, 3], [3], [0, 1, 2], [1, 3], []])
def test_level_indices_must_be_consecutive_to_full_fidelity(bad):
    with pytest.raises(ValueError):
        check_level_indices(bad)
    with pytest.raises(ValueError):
        BSES([("num", None)] * 2, bad, B, 0)


# ---------------------------------------------------------------- (b) the B1 down rule
def _pairs_with_tau(lo, hi, n=24, seed=0):
    """Synthetic (a, b) pairs whose tau - SE(n) lies in (lo, hi)."""
    rng = np.random.default_rng(seed)
    a = np.arange(n, dtype=float)
    for scale in np.linspace(0.0, 40.0, 4001):
        b = a + scale * rng.standard_normal(n)
        p = list(zip(a.tolist(), b.tolist()))
        if lo < tau(p) - se_tau(n) < hi:
            return p
    raise AssertionError("no pairs found")


def test_t3b_down_rule_moves_down_when_tau_minus_se_above_half():
    down = _pairs_with_tau(0.5, 0.6)
    window, d2, start, moved, check = b1_new_step([], down, start=1, L0=0)
    assert (start, moved, check) == (0, True, None)


def test_t3b_down_rule_stays_when_tau_minus_se_at_most_half():
    down = _pairs_with_tau(0.4, 0.5)
    assert b1_new_step([], down, start=1, L0=0)[2:4] == (1, False)
    anti = [(float(i), float(-i)) for i in range(24)]
    assert b1_new_step([], anti, start=2, L0=0)[2:4] == (2, False)


def test_t3b_down_rule_needs_12_pairs_and_start_above_L0():
    perfect = [(float(i), float(i)) for i in range(24)]
    assert b1_new_step([], perfect[:11], start=1, L0=0)[2:4] == (1, False)
    assert b1_new_step([], perfect[:12], start=1, L0=0)[2:4] == (0, True)
    assert b1_new_step([], perfect, start=1, L0=1)[2:4] == (1, False)       # never below L0
    assert b1_new_step([], perfect, start=2, L0=1)[2:4] == (1, True)


def test_t3b_down_rule_uses_last_24_pairs_and_raise_comes_first():
    perfect = [(float(i), float(i)) for i in range(24)]
    anti = [(float(i), float(-i)) for i in range(100)]
    w, d, start, moved, _ = b1_new_step([], anti + perfect, start=1, L0=0)
    assert (start, moved, len(d)) == (0, True, 24)
    # a poor window raises the start level, and the down rule is then not looked at
    w, d, start, moved, check = b1_new_step(anti[:36], perfect, start=1, L0=0)
    assert (start, moved, len(w)) == (2, True, 36) and check[0] == -1.0 and d is perfect


class FlipTask:
    """Level L0 is anti-correlated with the levels above for its first n_flip evaluations, then agrees.
    B1 should raise the start level after the first generation and come back down later."""

    def __init__(self, n_flip):
        self.d, self.levels, self.n_flip, self.n_low = 3, [4, 11, 33, 100], n_flip, 0
        self.costs = [z / 100 for z in self.levels]

    def value(self, x, lev, L0):
        f = float(np.sum((x - 0.3) ** 2) + 0.01 * lev)
        if lev == L0:
            self.n_low += 1
            if self.n_low <= self.n_flip:
                return -f
        return f


@pytest.mark.parametrize("levels,n_flip,expected", [([0, 1, 2, 3], 27, [1, 0]), ([1, 2, 3], 12, [2, 1])])
def test_t3b_down_move_end_to_end(levels, n_flip, expected):
    task = FlipTask(n_flip)
    evals, opt = drive(task, levels, DEFAULT, value=lambda x, lev, i: task.value(x, lev, levels[0]))
    assert [s for _, s in opt.logs["start_log"]][:2] == expected
    assert min(lev for lev, _, _ in evals) == levels[0]


# ---------------------------------------------------------------- (c) continuous categoricals with H2
def test_t3c_plain_es_recentre_all_dimensions_and_cap_once():
    rng = np.random.default_rng(0)
    es = PlainES(4, rng)
    es.es.sigma, es.es.D2, es.es.ps = 0.5, np.array([4.0, 1.0, 0.25, 1.0]), np.ones(4)
    x = np.array([0.1, 1.2, -0.3, 0.7])
    es.recentre(x, first=True, cap=0.05)
    assert np.array_equal(es.es.m, np.clip(x, 0, 1))
    assert es.step_size() == pytest.approx(0.05) and not es.es.ps.any()
    es.es.sigma, es.es.ps = 0.4, np.ones(4)
    y = np.array([0.2, 0.3, 0.4, 0.5])
    es.recentre(y, first=False, cap=0.05)
    assert np.array_equal(es.es.m, y) and es.es.sigma == 0.4 and es.es.ps.all()   # capped only once
    es.es.sigma = 0.01
    es.recentre(y, first=True, cap=0.05)
    assert es.es.sigma == 0.01                                                     # a cap, never a raise


def test_t3c_continuous_with_h2_end_to_end(monkeypatch):
    calls = []
    orig = PlainES.recentre

    def spy(self, x, first, cap=0.05):
        orig(self, x, first, cap)
        calls.append((first, np.array_equal(self.es.m, np.clip(x, 0, 1)), self.step_size() <= cap + 1e-12))

    monkeypatch.setattr(PlainES, "recentre", spy)
    settings = {**DEFAULT, "cat_handling": "continuous"}
    evals, opt = drive(TASKS["mixed_toy"], [0, 1, 2, 3], settings, budget=60)
    assert len(opt.logs["h2_log"]) == 1 and opt.logs["h2_log"][0] >= 0.75 * 60
    assert len(calls) >= 2 and calls[0] == (True, True, True)
    assert all(not f and centred for f, centred, _ in calls[1:])
    n_endgame = sum(1 for g in opt.logs["gen_log"] if g[3] == round(0.85 * (g[2] + g[3])))
    assert n_endgame >= len(calls) - 1


def test_t3c_mixed_es_unchanged_by_the_plain_rule():
    """The MixedES recentre is the reference's; T1's h2 settings cover it. Here: categoricals untouched
    by the numeric cap, numeric centre clipped."""
    meta = [("num", None), ("cat", 3), ("int", 0.1)]
    es = MixedES(meta, np.random.default_rng(1))
    es.recentre(np.array([1.5, 0.9, 0.2]), first=True)
    assert np.array_equal(es.es.m, [1.0, 0.2]) and es.q[0].argmax() == 2


# ---------------------------------------------------------------- (d) b1_raise
def test_t3d_b1_raise_030_gives_the_reference_traces():
    for sd in range(5):
        ref = ref_asks("default", "mfh6_terrible", sd)
        assert first_difference(ref, port_asks({**DEFAULT, "b1_raise": 0.30}, "mfh6_terrible", sd)) is None


def test_t3d_b1_raise_changes_when_b1_raises_on_mfh6_terrible():
    """Study setting (numpy without AVX-512): on mfh6_terrible seed 0 the three thresholds give
    the same start_log, so the property is shown on seed 3."""
    logs = {r: port_asks({**DEFAULT, "b1_raise": r}, "mfh6_terrible", 3, return_opt=True)[1].logs["start_log"]
            for r in (0.20, 0.30, 0.40)}
    assert logs == {0.20: [(26.34, 1), (42.86, 2)], 0.30: [(8.78, 1), (29.43, 2)], 0.40: [(4.39, 1), (16.78, 2)]}
    assert logs[0.20][1][0] > logs[0.30][1][0] > logs[0.40][1][0]   # lower threshold, later raise
    seed0 = port_asks({**DEFAULT, "b1_raise": 0.30}, "mfh6_terrible", 0, return_opt=True)[1].logs["start_log"]
    assert seed0 == [(4.39, 1), (16.78, 2)]


def test_t3d_spec_example_in_the_golden_numpy_environment():
    """Spec section 10.3's example (mfh6_terrible seed 0, b1_raise 0.30 -> [(4.39, 1), (25.04, 2)]) was
    computed with numpy's AVX-512 code: checked in that environment (tests/golden_env.py)."""
    from golden_env import golden_env

    r = golden_env("t3d")
    if not r["avx512_active"]:
        pytest.skip("the spec's example needs numpy's AVX-512 code; this CPU has none")
    logs = {float(k): [tuple(e) for e in v] for k, v in r["start_log"].items()}
    assert logs[0.30] == [(4.39, 1), (25.04, 2)]          # spec section 10.3
    assert logs[0.20][1][0] > logs[0.30][1][0] > logs[0.40][1][0]


# ---------------------------------------------------------------- (e) non-finite values
@pytest.mark.parametrize("settings", [DEFAULT, {**DEFAULT, "cat_handling": "continuous", "b1": "old"}])
def test_t3e_non_finite_values_do_not_crash(settings):
    task = TASKS["mixed_toy"]
    bad = [math.nan, math.inf, -math.inf]

    def value(x, lev, i):
        return bad[(i // 7) % 3] if i % 7 == 3 else float(task.evaluate(x[None, :], lev)[0])

    evals, opt = drive(task, [0, 1, 2, 3], settings, value=value)
    n_bad = sum(1 for _, _, v in evals if not math.isfinite(v))
    assert n_bad > 50 and len(opt.logs["nonfinite_log"]) == n_bad
    inc = opt.full_fidelity_incumbent()
    assert inc is not None and math.isfinite(inc[1])
    json.dumps(opt.logs)


# ---------------------------------------------------------------- settings and the ask/tell contract
def test_settings_defaults_and_checks():
    assert resolve(None) == DEFAULTS
    assert resolve({"h2": False, "b1": None, "swarm": True})["h2"] == "off"
    assert resolve({"b1": None})["b1"] == "off" and resolve({"h2_at": 0.6})["h2_at"] == 0.60
    for bad in ({"h2_at": 0.5}, {"b1_raise": 0.25}, {"h2_cap": 0.1}, {"b3": "sometimes"}, {"budget": 50},
                {"roles": True}, {"b1_raise": "0.3"}):
        with pytest.raises(ValueError):
            resolve(bad)


def test_ask_tell_contract():
    opt = BSES([("num", None)] * 3, [0, 1, 2, 3], B, 0)
    with pytest.raises(RuntimeError):
        opt.tell(1.0, 0.04)
    x, lev = opt.ask()
    with pytest.raises(RuntimeError):
        opt.ask()
    x[:] = 5.0                                                    # the caller's copy, not BSES's state
    opt.tell(1.0, 0.04)
    assert opt.full_fidelity_incumbent() is None and lev == 0


# ---------------------------------------------------------------- behavior logs (spec section 9)
@pytest.mark.parametrize("setting", ["default", "no_swarm", "no_es", "round1_design"])
def test_logs_content(setting):
    task = TASKS["mixed_toy"]
    evals, opt = drive(task, [0, 1, 2, 3], to_settings(SETTINGS[setting]))
    L = opt.logs
    n_gen = len(L["gen_log"])
    assert len(L["diversity_log"]) == len(L["source_log"]) == n_gen > 5
    assert [g for g, _, _ in L["diversity_log"]] == list(range(n_gen))
    assert all(d > 0 for _, _, d in L["diversity_log"])
    for _, _, sw, es, rnd in L["source_log"]:
        assert sw + es + rnd == pytest.approx(1.0) and min(sw, es, rnd) >= 0
    # budget per level: every evaluation, probes and down probes included
    for lev in range(4):
        expect = sum(task.costs[lev] for l_, _, _ in evals if l_ == lev)
        assert L["cost_per_level"][lev] == pytest.approx(expect)
    assert sum(L["cost_per_level"].values()) == pytest.approx(opt.cost_spent)
    assert L["cpu_time"] > 0
    json.dumps(L)


def test_logs_draw_no_random_numbers_and_do_not_change_the_run(monkeypatch):
    """Same asks and the same generator state with the log functions replaced by constants."""
    base, opt1 = port_asks(DEFAULT, "mixed_toy", 3, return_opt=True)
    monkeypatch.setattr(bopt, "diversity", lambda C: 0.0)
    monkeypatch.setattr(bopt, "source_shares", lambda src, top: (0.0, 0.0, 0.0))
    monkeypatch.setattr(bopt, "top_quarter", lambda key, lev_r: None)
    other, opt2 = port_asks(DEFAULT, "mixed_toy", 3, return_opt=True)
    assert first_difference(base, other) is None
    assert opt1.rng.bit_generator.state == opt2.rng.bit_generator.state
