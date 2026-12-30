"""The whole analysis on a small made-up phase with all 14 methods and all five domains.

The dev results cannot exercise the parts below, so they run here on constructed data with known answers: the ablations A1 and
A2, the vision and language domains, BoLT and its panel, JAHS-Bench-201, runs without a full-fidelity value and failed runs.
The task ids are those of real tasks (their entries give domain and fidelity), but no benchmark is asked for anything and
every value is invented here: a configuration is a single number x, and its search value is x.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from analysis import collect
from analysis import run as analysis_run
from analysis import scores as scoring
from analysis.collect import config_key
from analysis.phases import ABLATIONS, ALL, BASELINES, BSES, MAIN, PHASES, Phase
from experiments.runner import job_dir, job_id, load_tasks

RL = ("hpo_rl_bench/DQN/Breakout-v0", "hpo_rl_bench/SAC/Ant-v2")
BOLT = ("bolt/qwen3_8b_lora/tokens", "bolt/qwen3_8b_lora/model_size")
JAHS = "jahs_bench_201/cifar10"
LCB = "yahpo/lcbench/167168/epoch"
OTHER = ("yahpo/rbv2_rpart/1468/repl", "yahpo/rbv2_svm/24/repl", "yahpo/rbv2_super/29/trainsize", "pd1/imagenet_resnet_512",
         "pd1/lm1b_transformer_2048")
TASKS = (*OTHER, LCB, JAHS, *BOLT, *RL)
COMMIT = PHASES["test"].reference
SEEDS = 3
# final value of a method (the lower the better): BSES 1, baselines 2 to 9, A1 = BSES, A2 worse, A3 better on every task
LEVEL = {BSES: 1.0, **{m: 2.0 + i for i, m in enumerate(BASELINES)}, "bses_A1": 1.0, "bses_A2": 5.5, "bses_A3": 0.5,
         "bses_A4": 1.5, "bses_A5": 1.5}


ENTRIES = {t: e for t, (_, e) in load_tasks().items()}


def entry(task):
    return ENTRIES[task]


def full_cost():
    return [2.0] + [8.0] * 6  # after the cheap start at cost 1: 3, 11, 19, ..., 43, 51 (the last one crosses B)


def write_run(root, job, commit):
    """One cheap evaluation, then full-fidelity values falling to the method's level; exceptions below."""
    t, m, s = job["task_id"], job["method_id"], job["seed"]
    top, bench = float(entry(t)["fidelity_max"]), job["benchmark"]
    xs = [20.0, 15.0, 12.0, 11.0, 10.0, LEVEL[m] + (s - 1) * 0.1, 30.0]
    evals = [(1.0, top / 2 if bench != "bolt" else 0.0, -99.0)] + [(c, top, x) for c, x in zip(full_cost(), xs)]
    status, error = "ok", None
    if m == "smac_mf" and t in RL:  # exhausted after its best value, at cost 43
        evals, status = evals[:7], "exhausted"
    if m in ("tpe", "de") and t == TASKS[0]:  # one failed run each, before the best value
        if s == 0:
            evals, status, error = evals[:3], "failed", "ValueError: made up"
    if m == "pso" and t == TASKS[1]:  # no full-fidelity value up to B in two of three runs
        if s < 2:
            evals = [(1.0, top / 2, -99.0)] * 49 + [(2.0, top, LEVEL[m])]
    rows, cum, inc = [], 0.0, None
    for i, (c, f, x) in enumerate(evals):
        cum += c
        cfg = {"x": x if f == top else -1.0}
        if f == top and (inc is None or x < inc[0]):
            inc = (x, cfg)
        rows.append({"eval_index": i, "config": cfg, "fidelity": f, "cost": c, "cum_cost": cum, "value": x,
                     "is_full_fidelity": f == top, "incumbent_value": inc[0] if inc else None})
    meta = {**job, "status": status, "error": error, "n_evals": len(rows), "code_commit": commit, "code_dirty": False,
            "standin": False, "max_evals": None, "python_hash_seed": str(s), "process_wall_time_s": 10.0, "peak_rss_mb": 100.0,
            "optimizer_time_s": 0.1, "bses_cpu_time_s": 0.02 if m.startswith("bses") else None}
    if bench == "jahs_bench_201":
        meta["task_info"] = {"server": {"metrics": ["valid-acc"]}}
    if status != "failed":
        meta |= {"total_cost": cum, "incumbent_value": inc[0], "incumbent_config": inc[1]}
    d = job_dir(root, job)
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if m.startswith("bses"):
        (d / "bses_logs.json").write_text(json.dumps({
            "level_fidelity": {"0": top / 2, "1": top}, "diversity_log": [[0, 5.0, 0.3], [1, 25.0, 0.2], [2, 45.0, 0.1]],
            "h2_log": [38.0]}))
    (d / "DONE").write_text(status + "\n")


def fake_modal(todo):
    """Scoring values that reverse the order of the search on the RL tasks; BoLT: the search value is the noiseless value."""
    out = {}
    for task, (e, configs) in todo.items():
        if e["benchmark"] == "hpo_rl_bench":
            xs = sorted({20.0, 15.0, 12.0, 11.0, 10.0, 30.0, 40.0} | {v + d * 0.1 for v in LEVEL.values() for d in (-1, 0, 1)})
            out[task] = {"rows": [{"config": {"x": x}, "search": x, "score": -x} for x in xs]}
        elif e["benchmark"] == "bolt":
            out[task] = {"values": [c["x"] for c in configs]}
        else:
            out[task] = {"values": [c["x"] - 100 for c in configs], "search": [c["x"] for c in configs]}
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from experiments import manifest

    root = tmp_path_factory.mktemp("made_up")
    commit = "540508cf11e5f0e752a2f135e197f666a063709d"  # the freeze: launch commit and reference are the same code
    jobs = []
    for t in TASKS:
        for m in ALL:
            for s in range(SEEDS):
                j = {"phase": "made_up", "task_id": t, "benchmark": entry(t)["benchmark"], "method_id": m, "seed": s,
                     "budget": 50.0, "memory_mb": 2048}
                j["job_id"] = job_id(j)
                jobs.append(j)
                write_run(root / "results", j, commit)
    phase = Phase("made_up", commit, COMMIT, len(jobs), {m: m for m in ALL}, ("yahpo/rbv2_super/29/trainsize", LCB), OTHER[:2])
    mp = pytest.MonkeyPatch()
    mp.setattr(manifest, "read", lambda name: jobs)
    mp.setattr(scoring, "score_lcbench", lambda e, cfgs, d: {"values": [0.5 + c["x"] / 100 for c in cfgs],
                                                             "search": [c["x"] for c in cfgs]})
    collect_scores = scoring.collect_scores
    asked = []

    def ask(todo):
        asked.append(sorted(todo))
        return fake_modal(todo)
    mp.setattr(scoring, "collect_scores", lambda *a: collect_scores(*a, ask=ask))
    draw = analysis_run.parallel.starmap  # one figure per task is slow: draw the first two only
    mp.setattr(analysis_run.parallel, "starmap",
               lambda fn, args, **k: draw(fn, args[:2] if fn is analysis_run.figures.regret_of_task else args, **k))
    try:
        analysis_run.analyse(phase, root / "results", root / "assets", reps=200)
        # the same request again: the stored answers are used, Modal is not asked a second time
        again = collect.load_runs(root / "results", "made_up", jobs, ENTRIES)
        analysis_run.scoring.collect_scores(root / "results", "made_up", again, ENTRIES, 50.0)
    finally:
        mp.undo()
    return root / "assets" / "made_up", asked, jobs, root


def table(built, name, index=0):
    return pd.read_csv(built[0] / "tables" / f"{name}.csv", index_col=index)


def test_modal_is_asked_once_and_only_for_what_it_holds(built):
    assert built[1] == [sorted([JAHS, *BOLT, *RL])]


def test_medians_failed_runs_and_runs_without_a_value(built):
    med = table(built, "regret_medians_budget_50")
    labels = analysis_run.method_labels(PHASES["test"])
    t0, t1 = TASKS[0], TASKS[1]
    # bounds of the deterministic tasks: 0.4 (A3, seed 0) to 30 (the crossing evaluation of every run)
    for m in ("bses", "cmaes", "bses_A2"):
        assert med.loc[t0, labels[m]] == pytest.approx((LEVEL[m] - 0.4) / 29.6)
    assert med.loc[t0, labels["tpe"]] == pytest.approx((LEVEL["tpe"] + 0.1 - 0.4) / 29.6)  # regrets: 1, level, level + 0.1
    assert med.loc[t1, labels["pso"]] == 1.0  # two of three runs have no value at B
    wo = table(built, "runs_without_value")
    assert wo.loc[labels["pso"]].tolist() == [2, 2]
    assert wo.loc[labels["tpe"]].tolist() == wo.loc[labels["de"]].tolist() == [1, 1]  # failed runs
    assert wo.drop([labels["pso"], labels["tpe"], labels["de"]]).to_numpy().sum() == 0
    fail = table(built, "failed_runs", None)
    assert fail[["method_id", "task_id", "seed"]].values.tolist() == [["tpe", t0, 0], ["de", t0, 0]]
    exh = table(built, "exhausted_runs", None)
    assert set(exh["task_id"]) == set(RL) and (exh["runs"] == SEEDS).all() and (exh["highest_cost"] == 43).all()


def test_scored_tasks_use_the_scoring_value(built):
    med, search = table(built, "regret_medians_budget_50"), table(built, "regret_medians_search_value_budget_50")
    labels = analysis_run.method_labels(PHASES["test"])
    b = table(built, "regret_bounds")
    for t in RL:  # score = -x over the grid 0.4 to 40: the best search value has the worst score
        assert b.loc[t, ["best", "worst"]].tolist() == [-40.0, -0.4]
        assert b.loc[t, ["best_search_value_check", "worst_search_value_check"]].tolist() == [0.4, 40.0]
        assert med.loc[t, labels["bses"]] == pytest.approx((40 - 1) / 39.6)
        assert search.loc[t, labels["bses"]] == pytest.approx((1 - 0.4) / 39.6)
    for t in BOLT:  # every configuration evaluated at full fidelity counts, the crossing one too
        assert b.loc[t, ["best", "worst"]].tolist() == [0.4, 30.0]


def test_baseline_and_ablation_families(built):
    labels = analysis_run.method_labels(PHASES["test"])
    f, a = table(built, "tests_baselines"), table(built, "tests_ablations")
    assert list(f.index) == [labels[m] for m in BASELINES] and list(a.index) == [labels[m] for m in ABLATIONS]
    n, k = len(TASKS), len(RL)
    # BSES has the lower value everywhere, so it is better except on the RL tasks, where the score is reversed
    assert (f["tasks_better"] == n - k).all() and (f["tasks_worse"] == k).all()
    assert a.loc[labels["bses_A1"], ["tasks_equal", "effect_size", "p_raw", "p_holm"]].tolist() == [n, 0, 1, 1]
    assert a.loc[labels["bses_A2"], "tasks_better"] == n - k and a.loc[labels["bses_A3"], "tasks_worse"] == n - k
    assert a["p_holm"].min() == pytest.approx(min(1, 5 * a["p_raw"].min()))
    assert f["p_holm"].min() == pytest.approx(min(1, 8 * f["p_raw"].min()))
    s = table(built, "sensitivity_search_baselines")
    assert (s["tasks_better"] == n).all() and (s["effect_size"] == 1).all()
    d = table(built, "sensitivity_dc_baselines")
    assert (d["tasks_better"] == n - k - 2).all()  # two deterministic tasks left out


def test_review_checks_flag_the_variant_that_does_nothing(built):
    g = table(built, "result_checks")
    c = g[g.index.str.startswith("The ablations")].iloc[0]
    assert c["result"] == "fail" and "bses_A1" in c["detail"] and "bses_A4" not in c["detail"]
    assert g[g.index.str.startswith("Failures")].iloc[0]["result"] == "pass"  # 2 of 462 failed, in two methods


def test_sensitivity_summary_names_every_change_of_side(built):
    s = table(built, "sensitivity_search_summary")
    assert ((s["conclusion main"] != s["conclusion check"]) == s["changes side"]).all() and len(s) == 8


def test_domains_and_the_bolt_panel(built):
    labels = analysis_run.method_labels(PHASES["test"])
    d, a = table(built, "domains_main"), table(built, "domains_ablations")
    names = {c.split(":")[0] for c in d.columns}
    assert names == {"Classical tabular ML (3)", "Tabular deep learning (1)", "Vision (2)", "Language and LLM (3)",
                     "BoLT only (part of Language and LLM) (2)", "Reinforcement learning (2)"}
    assert list(d.index) == [labels[m] for m in MAIN] and list(a.index) == [labels[m] for m in (BSES, *ABLATIONS)]
    assert (d.loc[labels["bses"], [c for c in d if "mean rank" in c and "Reinf" not in c]] == 1).all()
    assert d.loc[labels["bses"], "Reinforcement learning (2): mean rank"] == 9
    assert a.loc[labels["bses"], "Vision (2): mean rank"] == a.loc[labels["bses_A1"], "Vision (2): mean rank"] == 2.5


def test_rl_interquartile_mean(built):
    t = table(built, "rl_interquartile_mean", None)
    assert len(t) == 9 * 2 * 2
    r = t[(t["method"] == "BSES") & (t["budget"] == 50) & (t["value"] == "search value")].iloc[0]
    x = np.repeat([0.9, 1.0, 1.1], 2)  # 3 seeds x 2 tasks: the middle half
    assert r["iqm"] == pytest.approx((np.sort(x)[1:5].mean() - 0.4) / 39.6) and r["lower"] <= r["iqm"] <= r["upper"]


def test_test_metrics(built):
    m = table(built, "test_metric")
    labels = analysis_run.method_labels(PHASES["test"])
    assert set(m.index) == {LCB, JAHS, *BOLT, *RL}
    assert m.loc[JAHS, labels["bses"]] == pytest.approx(99.0) and m.loc[JAHS, "better"] == "higher"
    assert m.loc[LCB, labels["bses"]] == pytest.approx(0.51)
    assert m.loc[RL[0], labels["bses"]] == pytest.approx(-1.0) and m.loc[BOLT[0], labels["bses"]] == pytest.approx(1.0)


def test_every_planned_file_is_there(built):
    fig = {p.name for p in (built[0] / "figures").iterdir()}
    for name in ("bses_against_baselines", "ablations", "critical_difference_budget_10", "critical_difference_budget_50",
                 "rl_interquartile_mean", "regret_by_domain", "regret_by_domain_ablations", "mean_rank_over_budget", "behaviour"):
        assert {f"{name}.png", f"{name}.pdf"} <= fig
    assert len(list((built[0] / "figures" / "tasks").iterdir())) == 4  # two tasks, PNG and PDF
    tab = {p.name for p in (built[0] / "tables").iterdir()}
    for name in ("task_portfolio", "methods", "tests_baselines", "tests_ablations", "domains_main", "compute", "bses_cpu_time",
                 "friedman_nemenyi", "exhausted_runs", "failed_runs", "runs_without_value", "sensitivity_dc_summary"):
        assert {f"{name}.csv", f"{name}.tex"} <= tab
    text = (built[0] / "report.md").read_text()
    assert "made up" in text and "Exhausted runs: SMAC with Hyperband 6 of 6" in text


def test_the_analysis_stops_before_any_comparison(built, tmp_path, monkeypatch):
    """A run without a result: no table but the checks, and no report."""
    from experiments import manifest

    from analysis import checks
    jobs = built[2]
    monkeypatch.setattr(manifest, "read", lambda name: jobs + [{**jobs[0], "seed": 7, "job_id": job_id({**jobs[0], "seed": 7})}])
    phase = Phase("made_up", "540508cf11e5f0e752a2f135e197f666a063709d", COMMIT, len(jobs) + 1, {m: m for m in ALL}, (), ())
    with pytest.raises(checks.CheckFailed, match="no result"):
        analysis_run.analyse(phase, built[3] / "results", tmp_path)
    assert [p.name for p in (tmp_path / "made_up" / "tables").iterdir() if p.suffix == ".csv"] == ["checks.csv"]
    assert not (tmp_path / "made_up" / "report.md").exists()


# ---- scoring values ----------------------------------------------------------------------------------------------

def test_a_scoring_value_of_the_wrong_configuration_is_found():
    e = {JAHS: entry(JAHS), BOLT[0]: entry(BOLT[0]), RL[0]: entry(RL[0])}
    runs = pd.DataFrame([{"task_id": t, "method_id": "m", "seed": 0, "changes": [(1.0, 0.30, {"x": 1.0}), (60.0, 0.2, {"x": 2.0})]}
                         for t in e])
    k1, k2 = config_key({"x": 1.0}), config_key({"x": 2.0})
    good = scoring.Scores({BOLT[0]: {k1: 0.35, k2: 0.25}}, {JAHS: {k1: 0.30}, RL[0]: {k1: 0.30, k2: 0.2}})
    assert scoring.search_value_mismatches(runs, e, good, 50.0) == []
    bad = scoring.Scores({BOLT[0]: {k1: 0.30 + 0.022 * 6.5, k2: 0.2}}, {JAHS: {k1: 0.31}, RL[0]: {k1: 0.30, k2: 0.3}})
    assert [x.split()[0] for x in scoring.search_value_mismatches(runs, e, bad, 50.0)] == [JAHS, BOLT[0], RL[0]]


def test_requests_and_missing_scores():
    e = {t: entry(t) for t in (RL[0], BOLT[0], JAHS, OTHER[0])}
    ch = [(1.0, 5.0, {"x": 5.0}), (49.0, 4.0, {"x": 4.0}), (51.0, 3.0, {"x": 3.0})]
    runs = pd.DataFrame([{"task_id": t, "changes": ch, "full_configs": [{"x": 5.0}, {"x": 9.0}, {"x": 5.0}]} for t in e])
    r = scoring.requests(runs, e, 50.0)
    assert r == {RL[0]: [], BOLT[0]: [{"x": 5.0}, {"x": 9.0}], JAHS: [{"x": 4.0}]}  # JAHS: only the incumbent at B
    with pytest.raises(scoring.ScoreError):
        scoring.Scores({JAHS: {}}).value(JAHS, {"x": 1})
