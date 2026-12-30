"""analysis/metrics.py and analysis/collect.py: the regret rules of docs/protocols/test_phase.md, section 2, on small made-up runs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis import metrics
from analysis.collect import config_key, reduce_run
from analysis.scores import Scores

B = 50.0
RL, BOLT, DET = "hpo_rl_bench/X", "bolt/x", "yahpo/x"


def cfg(x):
    return {"x": x}


def run(task, method, changes, *, seed=0, status="ok", full=None):
    """changes: (cost, search value, x). full: (lowest, highest) full-fidelity search value."""
    vals = [v for _, v, _ in changes]
    lo, hi = full if full else (min(vals, default=None), max(vals, default=None))
    bench = {RL: "hpo_rl_bench", BOLT: "bolt", DET: "yahpo"}[task]
    return {"task_id": task, "method_id": method, "seed": seed, "benchmark": bench, "status": status,
            "changes": [(c, v, cfg(x)) for c, v, x in changes], "full_min": lo, "full_max": hi}


def regrets(runs, rule="primary", scores=None):
    df = pd.DataFrame(runs)
    return metrics.Regrets(df, metrics.bounds_table(df, scores, rule), scores, rule, B)


def test_grid_holds_both_budgets_exactly():
    g = metrics.cost_grid(B)
    assert g[100] == 10.0 and g[-1] == 50.0


def test_deterministic_task_bounds_crossing_evaluation_and_first_value():
    r = regrets([run(DET, "a", [(4.0, -1.0, 1), (10.0, -3.0, 2), (50.5, -5.0, 3)]),  # the last one crosses B
                 run(DET, "b", [(1.0, -2.0, 4)], full=(-2.0, 0.0))])
    assert tuple(r.bounds.loc[DET, ["best", "worst"]]) == (-5.0, 0.0)  # the crossing evaluation is in the bounds
    a = r.curves[DET, "a"][0]
    assert a[0] == a[39] == 1.0  # Q7: regret 1 before the first full-fidelity value (cost 0 and 3.9)
    assert a[40] == pytest.approx(0.8) and a[99] == pytest.approx(0.8)  # from cost 4 on
    assert a[100] == a[-1] == pytest.approx(0.4)  # cost <= c counts; the crossing evaluation does not count at B


def test_q7_runs_without_a_value_get_regret_1_and_are_counted():
    r = regrets([run(DET, "a", [(20.0, -1.0, 1)], seed=0), run(DET, "a", [(5.0, -1.0, 1)], seed=1),
                 run(DET, "a", [], seed=2), run(DET, "b", [(1.0, 0.0, 2)])])
    assert r.curves[DET, "a"][:, 100].tolist() == [1.0, 0.0, 1.0]
    assert r.curves[DET, "a"][:, -1].tolist() == [0.0, 0.0, 1.0]
    assert r.without_value(10.0).to_dict() == {"a": 2, "b": 0} and r.without_value(B).to_dict() == {"a": 1, "b": 0}


def test_failed_run_counts_with_regret_1_at_every_budget():
    r = regrets([run(DET, "a", [(1.0, -9.0, 1)], status="failed"), run(DET, "b", [(1.0, -1.0, 1)], full=(-1.0, 0.0))])
    assert (r.curves[DET, "a"] == 1.0).all() and r.without_value(B)["a"] == 1


def test_exhausted_run_is_held_flat():
    r = regrets([run(DET, "a", [(3.0, -1.0, 1), (14.0, -2.0, 2)], status="exhausted", full=(-2.0, 0.0))])
    assert (r.curves[DET, "a"][0, 140:] == 0.0).all() and (r.curves[DET, "a"][0, 30:140] == 0.5).all()


GRID = Scores({RL: {config_key(cfg(x)): s for x, s in ((1, 10.0), (2, 0.0), (3, 4.0), (4, 20.0))}},
              {RL: {config_key(cfg(x)): s for x, s in ((1, 5.0), (2, 3.0), (3, 1.0), (4, 9.0))}})


def test_rl_uses_the_scoring_value_with_bounds_of_the_whole_grid():
    runs = [run(RL, "a", [(1.0, 5.0, 1), (2.0, 3.0, 2), (3.0, 1.0, 3)])]  # never evaluates x = 4
    r = regrets(runs, scores=GRID)
    assert tuple(r.bounds.loc[RL, ["best", "worst"]]) == (0.0, 20.0)
    assert r.curves[RL, "a"][0, [5, 10, 20, 30]].tolist() == [1.0, 0.5, 0.0, 0.2]  # it rises: a better search value scores worse
    s = regrets(runs, "search", GRID)  # section 10: the search value, best and worst of the whole grid
    assert tuple(s.bounds.loc[RL, ["best", "worst"]]) == (1.0, 9.0)
    assert s.curves[RL, "a"][0, [10, 20, 30]].tolist() == [0.5, 0.25, 0.0]
    w = regrets(runs, "development", GRID)  # the rule of the development phase: best of the grid, worst seen
    assert tuple(w.bounds.loc[RL, ["best", "worst"]]) == (1.0, 5.0)


def test_bolt_bounds_are_the_noiseless_values_of_everything_evaluated_at_full_fidelity():
    sc = Scores({BOLT: {config_key(cfg(x)): s for x, s in ((1, -0.2), (2, -0.3), (7, -0.1), (8, -0.5))}})  # 7, 8: never incumbents
    runs = [run(BOLT, "a", [(1.0, -0.25, 1), (2.0, -0.28, 2)], full=(-0.28, -0.05))]
    r = regrets(runs, scores=sc)
    assert tuple(r.bounds.loc[BOLT, ["best", "worst"]]) == (-0.5, -0.1)
    assert r.curves[BOLT, "a"][0, [10, 20]] == pytest.approx([0.75, 0.5])
    s = regrets(runs, "search", sc)
    assert tuple(s.bounds.loc[BOLT, ["best", "worst"]]) == (-0.28, -0.05)


def test_a_regret_outside_0_and_1_stops_the_analysis():
    df = pd.DataFrame([run(DET, "a", [(1.0, -2.0, 1)])])
    b = pd.DataFrame({"best": [-1.0], "worst": [0.0]}, index=[DET])
    with pytest.raises(metrics.MetricError):
        metrics.Regrets(df, b, None, "primary", B)


def test_medians_over_seeds_and_ranks_with_the_tolerance():
    r = regrets([run(DET, "a", [(1.0, v, 1)], seed=i, full=(-10.0, 0.0)) for i, v in enumerate((-1.0, -2.0, -9.0))]
                + [run(DET, "b", [(1.0, -2.0 - 1e-15 * i, 1)], seed=i) for i in range(3)])
    assert r.medians(B).loc[DET, "a"] == pytest.approx(0.8)
    ranks = metrics.rank_curves(r.median_curves(), [DET], ["a", "b"])
    assert ranks.iloc[-1].tolist() == [1.5, 1.5] and ranks.iloc[0].tolist() == [1.5, 1.5]  # float noise is a tie; both 1 at cost 0


# ---- the reduction of a run --------------------------------------------------------------------------------------

def rows(*evals, stored=None):
    """evals: (cost, fidelity, value). The stored incumbent is computed as the ledger does, unless given."""
    out, cum, inc = [], 0.0, None
    for i, (c, f, v) in enumerate(evals):
        cum += c
        if f == 1.0 and (inc is None or v < inc):
            inc = v
        out.append({"eval_index": i, "config": cfg(i), "fidelity": f, "cost": c, "cum_cost": cum, "value": v,
                    "is_full_fidelity": f == 1.0, "incumbent_value": inc if stored is None else stored[i]})
    return out


def meta(rs, status="ok", budget=3.0, **kw):
    full = [(r["value"], r["config"]) for r in rs if r["is_full_fidelity"]]
    best = min(full, key=lambda x: x[0], default=(None, None))
    return {"budget": budget, "status": status, "n_evals": len(rs), "total_cost": rs[-1]["cum_cost"],
            "incumbent_value": best[0], "incumbent_config": best[1], **kw}


def test_reduce_run_keeps_the_first_of_two_equal_values():
    rs = rows((0.5, 0.5, -9.0), (1.0, 1.0, -1.0), (1.0, 1.0, -1.0), (1.0, 1.0, -2.0))
    r = reduce_run(meta(rs), rs, 1.0)
    assert r["problems"] == [] and (r["full_min"], r["full_max"]) == (-2.0, -1.0)
    assert r["changes"] == [(1.5, -1.0, cfg(1)), (3.5, -2.0, cfg(3))]  # the low-fidelity -9 is no incumbent


@pytest.mark.parametrize("word, rs, kw", [
    ("ended at cost", rows((1.0, 1.0, -1.0)), {}),
    ("reached B", rows((3.0, 1.0, -1.0)), {"status": "exhausted"}),
    ("after B was reached", rows((3.0, 1.0, -1.0), (1.0, 1.0, -2.0)), {}),
    ("gets worse", rows((2.0, 1.0, -2.0), (1.0, 1.0, -1.0), stored=[-2.0, -1.0]), {}),
    ("stored incumbent", rows((3.0, 1.0, -1.0), stored=[-7.0]), {}),
    ("meta.json incumbent", rows((3.0, 1.0, -1.0)), {"incumbent_value": -7.0}),
    ("incumbent_config", rows((3.0, 1.0, -1.0)), {"incumbent_config": cfg(9)}),
    ("rows, meta.json", rows((3.0, 1.0, -1.0)), {"n_evals": 4}),
])
def test_reduce_run_reports_what_does_not_add_up(word, rs, kw):
    m = {**meta(rs), **kw}
    assert any(word in p for p in reduce_run(m, rs, 1.0)["problems"])


def test_a_total_that_only_rounds_to_b_is_not_an_overrun():
    """Nine steps of 0.3333333333333333 are 3 as floats but less than 3 exactly, so the ledger allows one more (found on dev)."""
    rs = rows(*[(1 / 3, 0.5, 0.0)] * 9, (1.0, 1.0, -1.0))
    for i, r in enumerate(rs[:9]):
        r["cum_cost"] = float(round((i + 1) / 3, 12)) if (i + 1) % 3 == 0 else r["cum_cost"]
    rs[9]["cum_cost"] = 4.0
    assert rs[8]["cum_cost"] == 3.0 and reduce_run(meta(rs), rs, 1.0)["problems"] == []
