"""Tests of exploratory/parallel_check.py (exploratory): the design ceiling and the wall-clock simulation against
numbers worked out by hand, the rung templates against what BSES really asks for, the replay on runs made by the study's own runner loop
(it must pass, and must stop at a changed configuration, level or value), and a whole run that has no half-B file to read.

No torch and no training: the constructed GPT runs use the stand-in objective of case_study/standin.py."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from case_study import analysis as A
from exploratory import parallel_check as P

from test_bses_batched import OBJECTIVES, SEEDS, run_batched


# ---- rungs and design ceiling --------------------------------------------------------------------------------------

def test_generation_rungs_of_the_three_start_levels():
    assert P.generation_rungs(0) == [("race", 0, 27), ("race", 1, 9), ("probes", 1, 3), ("race", 2, 3), ("race", 3, 1)]
    assert P.generation_rungs(1) == [("race", 1, 12), ("down probes", 0, 4), ("race", 2, 4), ("probes", 2, 1), ("race", 3, 1)]
    assert P.generation_rungs(2) == [("race", 2, 6), ("down probes", 1, 2), ("race", 3, 2)]
    assert P.generation_rungs(1, L0=1) == [("race", 1, 12), ("race", 2, 4), ("probes", 2, 1), ("race", 3, 1)]


@pytest.mark.parametrize("name", OBJECTIVES)
def test_the_templates_are_what_bses_asks_for(name):
    seen = set()
    for seed in SEEDS:
        evals, sizes, _ = run_batched(OBJECTIVES[name], seed)
        i, template = 0, []
        for n in sizes:
            level = evals[i][0]
            if not template:
                template = P.generation_rungs(level)
                seen.add(level)
            assert template.pop(0)[1:] == (level, n)
            i += n
    assert seen == {"mfh3_good": {0, 1}, "mfh6_terrible": {0, 1, 2}, "mixed_toy": {0}, "flip": {0, 1}}[name]


def test_design_ceiling_by_hand():
    t = P.design_ceiling().set_index(["start_level", "version"])
    # start 0: 27*48 + 12*144 + 3*432 + 1296; waiting chain 48 + 144 (+ 144 for the probes) + 432 + 1296
    # start 1: 12*144 + 4*48 + 5*432 + 1296; chain 144 + 48 + 432 (+ 432) + 1296
    # start 2: 6*432 + 2*144 + 2*1296; chain 432 + 144 + 1296, no probes
    want = {(0, "strict"): (5616, 2064), (0, "merged"): (5616, 1920), (1, "strict"): (5376, 2352), (1, "merged"): (5376, 1920),
            (2, "strict"): (5472, 1872), (2, "merged"): (5472, 1872)}
    assert {k: (r["steps_one_worker"], r["steps_waiting_chain"]) for k, r in t.iterrows()} == want
    assert t.loc[(0, "merged"), "design_ceiling"] == 5616 / 1920
    assert P.figure_ceiling() == 5616 / 2064  # the figure's line: strict, start level 0


def test_merge_puts_the_probes_with_the_rung_before_them():
    g = P.merge(P.generation_rungs(1))
    assert [[r[0] for r in x] for x in g] == [["race"], ["down probes"], ["race", "probes"], ["race"]]


# ---- wall clock ----------------------------------------------------------------------------------------------------

def test_wall_clock_by_hand():
    rungs = [[3.0, 1.0, 1.0, 1.0], [2.0]]
    assert P.wall_clock(rungs, 1) == 8
    assert P.wall_clock(rungs, 2) == 5  # 3 | 1 1 1, then 2
    assert P.wall_clock(rungs, 64) == 5
    # row order, not longest first: 1 | 1, then 1 | 3 -> 1 + 3 = 4
    assert P.wall_clock([[1.0, 1.0, 1.0, 3.0]], 2) == 4
    # start-up 10 once per worker, dispatch 1 per training: worker 1 10 + 4 = 14; worker 2 10 + 2 + 2 + 2 = 16; then 1 + 2
    assert P.wall_clock(rungs, 2, startup=10, dispatch=1) == 19
    assert P.wall_clock(rungs, 1, startup=10, dispatch=1) == 10 + 8 + 5
    assert P.wall_clock(rungs, 64, startup=10, dispatch=1) == 10 + 4 + 3


def test_simulated_speed_ups_by_hand():
    case = {"method": P.BSES, "version": "strict", "seed": 0, "rungs": [[60.0] * 4, [120.0]], "optimizer_s": 0.0}
    r = P.simulate(case, 4, 0, 0)
    assert (r["minutes"], r["speedup"], r["vs_sequential"]) == (3.0, 2.0, 2.0)
    r = P.simulate(case, 4, 30, 6)  # one worker 30 + 360 + 30 = 420; four workers 30 + 66 + 126 = 222; the logged run 360
    assert (r["minutes"], r["speedup"], r["vs_sequential"]) == (222 / 60, 420 / 222, 360 / 222)
    r = P.simulate({**case, "optimizer_s": 60.0}, 4, 0, 0)
    assert (r["minutes"], r["speedup"]) == (4.0, 420 / 240)


def test_many_trainings_raise_the_same_scenario_speed_up_but_not_the_one_against_the_logged_run():
    """Why the paper quotes vs_sequential: the same work, cut into more trainings, with a dispatch delay of 1 s."""
    few = {"method": P.BSES, "version": "strict", "seed": 0, "rungs": [[60.0] * 4], "optimizer_s": 0.0}
    many = {**few, "rungs": [[1.0] * 240]}
    a, b = P.simulate(few, 4, 0, 1), P.simulate(many, 4, 0, 1)  # 61 s and 120 s with 4 workers
    assert (a["speedup"], b["speedup"]) == (4.0, 4.0)  # the delay is invisible
    assert (a["vs_sequential"], b["vs_sequential"]) == (240 / 61, 240 / 120)


# ---- the figure ----------------------------------------------------------------------------------------------------

def test_figure_shows_the_speed_up_against_the_logged_run(monkeypatch, tmp_path):
    from matplotlib.colors import to_hex

    from analysis import figures as F

    # every number of the table is different, so a wrong column, scenario or version shows
    rows, k = [], 0
    for m, v in ((P.BSES, "strict"), (P.BSES, "merged"), (P.RANDOM, "-")):
        for sc in P.SCENARIOS:
            for w in P.WORKERS:
                row = {"method": m, "version": v, "scenario": sc, "workers": w}
                for c in ("minutes", "vs_sequential", "speedup"):
                    k += 1
                    row |= {f"{c}_median": 1 + k / 100, f"{c}_min": 1 + k / 100 - 0.001, f"{c}_max": 1 + k / 100 + 0.001}
                rows.append(row)
    table = pd.DataFrame(rows)
    seen = []
    monkeypatch.setattr(F, "save", lambda fig, out: seen.append(fig) or [])
    P.figure_speedup(table, P.figure_ceiling(), tmp_path / "f")
    ax = seen[0].axes[0]
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    assert "against the logged run" in ax.get_ylabel() and "realistic scenario" in ax.get_title(loc="left")
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    assert set(lines) == {"BSES strict", "BSES merged, not tested", "random search", "perfect speed-up", "design ceiling"}
    for label, m, v in (("BSES strict", P.BSES, "strict"), ("BSES merged, not tested", P.BSES, "merged"),
                        ("random search", P.RANDOM, "-")):
        want = table.query("method == @m and version == @v and scenario == 'realistic'")["vs_sequential_median"]
        assert list(lines[label].get_ydata()) == list(want) and list(lines[label].get_xdata()) == list(P.WORKERS)
    assert list(lines["perfect speed-up"].get_ydata()) == list(P.WORKERS)
    assert set(lines["design ceiling"].get_ydata()) == {5616 / 2064}
    strict, merged = lines["BSES strict"], lines["BSES merged, not tested"]
    assert strict.get_linestyle() == "-" and merged.get_linestyle() == "--"
    assert strict.get_linewidth() > 2 * merged.get_linewidth()
    assert to_hex(strict.get_color()) == to_hex(merged.get_color()) == F.COLORS["bses"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["BSES strict", "BSES merged, not tested", "random search"]


# ---- constructed GPT runs, made by the study's runner loop and the frozen BSES ----------------------------------------

STEP_S, FIXED_S = 0.045, 0.5


def make_run(root: Path, method: str, seed: int) -> None:
    import tempfile

    from benchmarks.cost import FidelitySpec
    from benchmarks.fidelity_map import OptimizerFidelity
    from case_study.standin import standin_objective
    from case_study.task import TASK_ID, configspace, task_entry
    from experiments.runner import StudyTask, run_loop

    entry = task_entry()
    spec, cs = FidelitySpec.from_task(entry), configspace(entry)
    cs.seed(seed)
    st = StudyTask(entry, spec, OptimizerFidelity(spec), cs, standin_objective(seed, A.S_MAX))
    rows, holder = [], {}
    with tempfile.TemporaryDirectory() as wd:
        summary = run_loop(st, method, seed, 50.0, Path(wd), rows, holder=holder)
    d = root / method / A.TASK_SLUG / f"seed{seed}"
    d.mkdir(parents=True)
    evals = [{"eval_index": r["eval_index"], "steps": int(r["fidelity"]), "loss": r["value"],
              "wall_s": FIXED_S + STEP_S * r["fidelity"]} for r in rows]
    meta = {**summary, "method_id": method, "seed": seed, "budget": 50.0, "task_id": TASK_ID, "status": "ok", "error": None,
            "process_wall_time_s": sum(e["wall_s"] for e in evals) + 9.0, "task_info": {"evals": evals}}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if method == P.BSES:
        (d / "bses_logs.json").write_text(json.dumps(holder["optimizer"].behaviour_logs()))
    (d / "DONE").write_text("ok\n")


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("o1")  # no t1 folder and no data folder: the check must not need them
    for m in (P.BSES, P.RANDOM):
        for s in range(A.N_SEEDS):
            make_run(root, m, s)
    return root


@pytest.fixture(scope="module")
def bses_run(runs_root):
    return A.load_tuning_runs(runs_root, methods=(P.BSES,))[0]


def test_replay_of_a_runner_run_passes(runs_root):
    for run in A.load_tuning_runs(runs_root, methods=(P.BSES,)):
        p = P.replay(run)
        assert p["n_checked"] == len(run["rows"]) == sum(r.run for r in p["rungs"]) and p["logs_equal"]
        assert all(r.run == r.size for r in p["rungs"][:-1])
        assert [r.first for r in p["rungs"][1:]] == [r.first + r.run for r in p["rungs"][:-1]]


@pytest.mark.parametrize("key,change", [
    ("config", lambda c: {**c, "dropout": c["dropout"] + 1e-12}), ("fidelity", lambda f: 1296.0 if f != 1296 else 48.0)])
def test_replay_stops_at_the_first_difference(bses_run, key, change):
    run = copy.deepcopy(bses_run)
    for i in (100, 200):
        run["rows"][i][key] = change(run["rows"][i][key])
    with pytest.raises(P.ReplayError, match=f"first difference at evaluation 100, {key}"):
        P.replay(run)


def test_replay_notices_a_changed_value(bses_run):
    run = copy.deepcopy(bses_run)
    worst = max(range(27), key=lambda i: run["rows"][i]["value"])
    run["rows"][worst]["value"] = 0.0  # it would then be promoted: the next rung differs
    with pytest.raises(P.ReplayError, match="first difference at evaluation 2[7-9]|first difference at evaluation 3"):
        P.replay(run)


def test_replay_needs_the_run_to_end_where_it_crossed_B(bses_run):
    run = copy.deepcopy(bses_run)
    run["rows"].pop()
    with pytest.raises(P.ReplayError, match="crossed B"):
        P.replay(run)


def test_replay_checks_the_settings_of_the_run(bses_run):
    run = copy.deepcopy(bses_run)
    run["meta"]["seed"] = 1
    with pytest.raises(P.ReplayError, match="built with seed"):
        P.replay(run)


def test_training_times_must_fit_the_rows(bses_run):
    run = copy.deepcopy(bses_run)
    run["meta"]["task_info"]["evals"][5]["loss"] += 1e-9
    with pytest.raises(P.ReplayError, match="does not fit"):
        P.training_times(run)


def test_whole_run_without_any_half_b_file(runs_root, tmp_path):
    r = P.run(runs_root, tmp_path / "out")
    t = r["tables"]
    s = t["speedup"].set_index(["method", "version", "scenario", "workers"])
    assert len(s) == 3 * 2 * len(P.WORKERS) and (s["n"] == A.N_SEEDS).all()
    one = s.xs(1, level="workers")
    assert (one["speedup_median"] == 1).all()
    pd.testing.assert_series_equal(s["speedup_median"].xs("ideal", level="scenario"),
                                   s["vs_sequential_median"].xs("ideal", level="scenario"), check_names=False)
    # 50 equal trainings: 64 workers need one round, 27 and 32 two, 16 four
    rs = s.sort_index().loc[("Random search", "-", "ideal"), "speedup_median"]
    assert [round(rs[w]) for w in (16, 27, 32, 64)] == [12, 25, 25, 50]
    # with enough workers every rung lasts as long as its longest training
    for v in P.VERSIONS:
        for run, p in zip(A.load_tuning_runs(runs_root, methods=(P.BSES,)), r["replays"]):
            groups = P.grouped(p["rungs"], v, lambda x: x.kind)
            want = sum(FIXED_S + STEP_S * P.STEPS[g[0].level] for g in groups) + run["meta"]["optimizer_time_s"]
            q = t["speedup_runs"].query("version == @P.VERSION_LABELS[@v] and scenario == 'ideal' and workers == 64 and seed == @run['seed']")
            assert q["minutes"].iloc[0] * 60 == pytest.approx(want, rel=1e-12)
    g = t["sensitivity"]
    labels = {"strict", "merged, not tested", "-"}
    assert len(g) == 3 * 2 * 9 and set(g["version"]) == labels and set(g["workers"]) == {4, 27}
    # the merged version is marked as not tested in every table, and vs_sequential comes before the same-scenario speed-up
    assert set(t["speedup"]["version"]) == set(t["speedup_runs"]["version"]) == labels
    assert set(t["ceiling"]["version"]) == labels - {"-"}
    for name in ("speedup", "speedup_runs", "sensitivity"):
        cols = [c.split("_m")[0] for c in t[name].columns]
        assert cols.index("vs_sequential") < cols.index("speedup")
    assert t["speedup"]["scenario"].iloc[0] == "realistic" and t["speedup"]["version"].iloc[0] == "strict"
    names = {p.name for p in (tmp_path / "out").iterdir()}
    for stem in ("bses_replay_per_run", "bses_rung_sizes", "bses_rungs", "speedup", "speedup_per_run", "design_ceiling",
                 "sensitivity", "training_times_per_level"):
        assert {f"{stem}.csv", f"{stem}.tex"} <= names
    assert {"f_speedup.png", "f_speedup.pdf", "report_parallel.md", "run.json"} <= names
    text = (tmp_path / "out" / "report_parallel.md").read_text()
    for phrase in ("Exploratory", "trace-driven simulation", "idealized upper bound", "One GPU per worker", "4 seeds",
                   "DEHB and SMAC with Hyperband are not simulated", "assumption"):
        assert phrase in text
    # the report leads with vs_sequential, realistic, strict: before the assumptions, with the table's own numbers
    head = text[:text.index("## Assumptions")]
    r = s.sort_index()
    for m, v in (("BSES", "strict"), ("Random search", "-")):
        for w in (4, 27):
            assert f"{r.loc[(m, v, 'realistic', w), 'vs_sequential_median']:.2f} with {w} workers" in head
    assert head.index("BSES strict") < head.index("Random search") < head.index("`speedup`, the second column")
    assert "untested upper bound" in head and "f_speedup.png" in head
