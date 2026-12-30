"""Tests of the analysis of the GPT case study (case_study/analysis.py; docs/protocols/gpt_case_study.md, section 4) on constructed result files with
known answers: incumbent curves, medians and ranges, Spearman with ties, the top-5 overlap with ties broken by
configuration index, the final recipe at B, the median-run rule of S1, and a whole run of the analysis.

No torch is needed (the T1 container's own test, on a toy model, is in tests/test_case_study.py)."""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from case_study import analysis as A
from case_study.task import eval_seed

S = A.S_MAX


def make_rows(spec: list[tuple[int, float]], run_seed: int = 0) -> tuple[list[dict], list[dict]]:
    """evals.jsonl rows and task_info evals for (steps, value) pairs, with the ledger's rules (exact cost sums,
    incumbent = best full-fidelity value so far, strictly lower replaces)."""
    rows, evals = [], []
    total, inc = Fraction(0), None
    for i, (steps, value) in enumerate(spec):
        total += Fraction(steps, S)
        full = steps == S
        if full and (inc is None or value < inc):
            inc = value
        cfg = {"learning_rate": 1e-3 * (i + 1), "weight_decay": 0.01, "warmup_fraction": 0.1, "beta2": 0.95,
               "dropout": 0.1, "lr_floor": 0.1}
        rows.append({"eval_index": i, "config": cfg, "fidelity": float(steps), "fidelity_requested": float(steps),
                     "fidelity_optimizer": float(steps), "cost": steps / S, "cum_cost": float(total), "value": value,
                     "is_full_fidelity": full, "incumbent_value": inc, "optimizer_time_s": 0.01, "eval_time_s": 1.0})
        evals.append({"eval_index": i, "steps": steps, "seed": eval_seed(run_seed, i), "loss": value, "diverged": False,
                      "wall_s": 2.0, "train_s": 1.5, "eval_s": 0.5})
    return rows, evals


def write_run(root: Path, method: str, seed: int, spec, *, status="ok", n_diverged=0, wall=100.0, opt=3.0, cpu=None):
    d = root / method / A.TASK_SLUG / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    rows, evals = make_rows(spec, seed)
    meta = {"job_id": f"{method}-{seed}", "method_id": method, "seed": seed, "status": status,
            "error": None if status == "ok" else "RuntimeError: boom", "stop_reason": "budget", "n_evals": len(rows),
            "total_cost": rows[-1]["cum_cost"] if rows else 0.0,
            "n_full_fidelity_evals": sum(r["is_full_fidelity"] for r in rows), "process_wall_time_s": wall,
            "optimizer_time_s": opt, "optimizer_setup_s": 0.5,
            "task_info": {"evals": evals, "n_diverged": n_diverged, "environment": {"gpu": "NVIDIA A10"}}}
    if cpu is not None:
        meta["bses_cpu_time_s"] = cpu
        (d / "bses_logs.json").write_text(json.dumps({"cpu_time": cpu}))
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "DONE").write_text(status + "\n")
    return rows


def full_budget_spec(final_values: list[float]) -> list[tuple[int, float]]:
    """A spec that ends exactly at B = 50: 47 full-fidelity evaluations of value 5, 27 at 48 steps, then the
    given full-fidelity values (two of them: 47 + 1 + 2 = 50)."""
    return [(S, 5.0)] * 47 + [(48, 4.0)] * 27 + [(S, v) for v in final_values]


# ---- incumbent, bands, recipes ------------------------------------------------------------------------------------

def test_incumbent_curve_known_values():
    rows, _ = make_rows([(S, 3.0), (48, 1.0), (S, 2.5), (S, 2.5), (S, 2.7)])
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.04, 2.05, 50.0])
    c = A.incumbent_curve(rows, grid)
    # cum costs: 1, 1+1/27, 2+1/27 (= 2.037), 3.037, 4.037; the 48-step value 1.0 never counts
    assert np.isnan(c[0]) and np.isnan(c[1])
    assert list(c[2:]) == [3.0, 3.0, 2.5, 2.5, 2.5]
    ch = A.incumbent_changes(rows)
    assert [(i, v) for _, v, i in ch] == [(0, 3.0), (2, 2.5)]  # the equal value at index 3 does not replace index 2


def test_incumbent_disagreeing_with_the_ledger_is_an_error():
    rows, _ = make_rows([(S, 3.0), (S, 2.0)])
    rows[1]["incumbent_value"] = 3.0
    with pytest.raises(A.O1AnalysisError):
        A.incumbent_changes(rows)


def test_band_median_and_range():
    curves = np.array([[np.nan, 3, 2], [4, 3, 1], [5, 2, 2], [6, 1, 1]], dtype=float)
    b = A.band(curves)
    assert np.isnan(b["median"][0]) and np.isnan(b["min"][0]) and np.isnan(b["max"][0])  # one seed has no value yet
    assert b["median"][1] == 2.5 and b["min"][1] == 1 and b["max"][1] == 3
    assert b["median"][2] == 1.5 and b["min"][2] == 1 and b["max"][2] == 2


def test_final_recipe_at_B_and_the_crossing_evaluation(tmp_path):
    # ends at 49 + 27/27 = 50 exactly, then one more full evaluation that crosses B with a better value
    spec = [(S, 5.0)] * 47 + [(48, 4.0)] * 27 + [(S, 3.0), (S, 2.0), (S, 1.0)]
    rows = write_run(tmp_path, "bses", 2, spec)
    assert rows[-2]["cum_cost"] == 50.0 and rows[-1]["cum_cost"] == 51.0
    for s in (0, 1):
        write_run(tmp_path, "bses", s, spec)
    run = [r for r in A.load_tuning_runs(tmp_path, methods=("bses",), n_seeds=3) if r["seed"] == 2][0]
    rec = A.final_recipe(run)
    i = len(spec) - 2
    assert rec["eval_index"] == i and rec["stored_value"] == 2.0 and rec["seed"] == eval_seed(2, i)
    assert rec["changed_after_B"] is True and rec["config"] == rows[i]["config"] and rec["steps"] == S
    # the same run without the crossing evaluation: not changed after B
    write_run(tmp_path / "b", "bses", 0, spec[:-1])
    r0 = A.load_tuning_runs(tmp_path / "b", methods=("bses",), n_seeds=1)[0]
    assert A.final_recipe(r0)["changed_after_B"] is False


def test_final_recipe_refuses_a_wrong_seed(tmp_path):
    write_run(tmp_path, "dehb", 0, [(S, 2.0)])
    run = A.load_tuning_runs(tmp_path, methods=("dehb",), n_seeds=1)[0]
    run["meta"]["task_info"]["evals"][0]["seed"] += 1
    with pytest.raises(A.O1AnalysisError, match="eval_seed"):
        A.final_recipe(run)


def test_missing_run_is_an_error(tmp_path):
    write_run(tmp_path, "dehb", 0, [(S, 2.0)])
    with pytest.raises(A.O1AnalysisError, match="seed 1"):
        A.load_tuning_runs(tmp_path, methods=("dehb",), n_seeds=2)


# ---- S1 median run ---------------------------------------------------------------------------------------------------

def test_median_run_lower_of_the_two_middle():
    assert A.median_run({0: 2.0, 1: 1.0, 2: 3.0, 3: 1.5}) == 3  # sorted 1.0 (s1), 1.5 (s3), 2.0 (s0), 3.0 (s2)
    assert A.median_run({0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}) == 1  # all tied: ordered by seed, position 1
    assert A.median_run({0: 2.0, 1: 1.0, 2: 2.0, 3: 0.5}) == 1  # middle values 1.0 (s1) and 2.0 (s0): the lower
    assert A.median_run({0: 3.0, 1: 1.0, 2: 2.0}) == 2  # odd number: the middle one
    assert A.median_run({5: 9.0}) == 5


# ---- fidelity reliability ---------------------------------------------------------------------------------------------

def test_spearman_with_ties():
    x, y = [1, 2, 2, 3], [1, 3, 2, 4]
    assert list(A.average_ranks(x)) == [1, 2.5, 2.5, 4]
    assert A.spearman(x, y) == pytest.approx(3 / math.sqrt(10), abs=1e-15)
    assert A.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(A.spearman([1, 1, 1], [1, 2, 3]))
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 5, 40).astype(float), rng.integers(0, 5, 40).astype(float)  # many ties
    assert A.spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic, abs=1e-12)


def test_top5_overlap_ties_broken_by_index():
    idx = list(range(7))
    assert A.top_k([1] * 7, idx) == [0, 1, 2, 3, 4]
    assert A.top_k([7, 6, 5, 4, 3, 2, 1], idx) == [6, 5, 4, 3, 2]
    assert A.top_k_overlap([1] * 7, [7, 6, 5, 4, 3, 2, 1], idx) == 3  # {0..4} & {2..6}
    assert A.top_k([1, 2, 2, 2, 2, 2, 0], idx) == [6, 0, 1, 2, 3]
    assert A.top_k_overlap([1, 2, 2, 2, 2, 2, 0], [0, 0, 0, 0, 0, 0, 0], idx) == 4  # {6,0,1,2,3} & {0..4}
    # the index, not the position in the list, breaks the tie
    assert A.top_k([1, 1, 1, 1, 1, 1], [10, 3, 7, 1, 2, 9]) == [1, 2, 3, 7, 9]


def write_reliability(root: Path, losses: dict[int, list[float]], diverged: set = frozenset()):
    """losses: configuration index -> losses at the four levels."""
    for k in range(4):
        d = root / f"part{k}"
        d.mkdir(parents=True, exist_ok=True)
        rows = [{"config_index": i, "steps": lv, "loss": losses[i][j], "diverged": (i, lv) in diverged, "seed": i}
                for i in range(10 * k, 10 * k + 10) for j, lv in enumerate(A.LEVELS)]
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "meta.json").write_text(json.dumps({"status": "ok", "n_trainings": 40, "n_trainings_expected": 40}))
        (d / "DONE").write_text("ok\n")


def test_reliability_table_known_values(tmp_path):
    # full = i; 432 steps = i (rho 1, overlap 5); 144 = -i (rho -1, overlap 0); 48: all equal (rho NaN; top 5 = 0..4)
    losses = {i: [7.0, 100.0 - i, float(i), float(i)] for i in range(40)}
    write_reliability(tmp_path, losses, diverged={(3, 48)})
    rel = A.load_reliability(tmp_path)
    t = A.reliability_table(rel).set_index("steps")
    assert math.isnan(t.loc[48, "spearman"]) and t.loc[48, "top5_overlap"] == 5 and t.loc[48, "top5_at_level"] == "0 1 2 3 4"
    assert t.loc[144, "spearman"] == pytest.approx(-1) and t.loc[144, "top5_overlap"] == 0
    assert t.loc[432, "spearman"] == pytest.approx(1) and t.loc[432, "top5_overlap"] == 5
    assert int(rel["diverged"].sum()) == 1


def test_incomplete_reliability_part_is_an_error(tmp_path):
    write_reliability(tmp_path, {i: [1.0] * 4 for i in range(40)})
    (tmp_path / "part2" / "meta.json").write_text(json.dumps({"status": "failed", "error": "x", "n_trainings": 3,
                                                               "n_trainings_expected": 40}))
    with pytest.raises(A.O1AnalysisError, match="part 2"):
        A.load_reliability(tmp_path)


# ---- the whole analysis on constructed results -------------------------------------------------------------------

FINAL = {  # method -> seed -> the two last full-fidelity values (the incumbent at B is their minimum)
    "bses": [[2.4, 2.2], [2.3, 2.6], [2.1, 2.9], [2.5, 2.45]],          # 2.2, 2.3, 2.1, 2.45 -> median run seed 0
    "random_search": [[3.0, 3.1], [2.9, 3.3], [2.95, 3.0], [3.2, 2.8]],  # 3.0, 2.9, 2.95, 2.8 -> seed 1 (2.9)
    "dehb": [[2.6, 2.6], [2.6, 2.7], [2.6, 2.8], [2.6, 2.9]],            # all 2.6 -> ordered by seed -> seed 1
    "smac_mf": [[2.7, 2.65], [2.5, 2.55], [2.75, 2.8], [2.66, 2.9]],     # 2.65, 2.5, 2.75, 2.66 -> seed 0 (2.65)
}
MEDIAN_SEED = {"bses": 0, "random_search": 1, "dehb": 1, "smac_mf": 0}


def build_results(tmp_path: Path, *, t1_shift: dict | None = None, s1_runs: dict | None = None):
    runs = tmp_path / "o1"
    for m, per_seed in FINAL.items():
        for s, vals in enumerate(per_seed):
            write_run(runs, m, s, full_budget_spec(vals), n_diverged=s if m == "dehb" else 0, wall=1000.0 + s,
                      opt=10.0 * (s + 1), cpu=5.0 + s if m == "bses" else None)
    write_reliability(runs / "reliability", {i: [10.0 - i % 7, float(i % 5), float(i), float(i)] for i in range(40)})
    loaded = A.load_tuning_runs(runs)
    recipes = [A.final_recipe(r) for r in loaded]
    t1 = tmp_path / "t1"
    t1.mkdir()
    rows = []
    for r in recipes:
        shift = (t1_shift or {}).get((r["method"], r["run_seed"]), 0.0)
        rows.append({"method": r["method"], "run_seed": r["run_seed"], "job_id": r["job_id"], "eval_index": r["eval_index"],
                     "seed": r["seed"], "stored_value": r["stored_value"], "half_a_loss": r["stored_value"] + shift,
                     "half_b_loss": r["stored_value"] + 0.1 * (r["run_seed"] + 1), "diverged": False})
    (t1 / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    chosen = s1_runs or MEDIAN_SEED
    stories = [{"method": m, "run_seed": s, "prompt": p, "ids": [1, 2], "text": f"{p} story of {m}"}
               for m, s in chosen.items() for p in ("Once upon a time,", "One day, a little girl named Lily",
                                                     "The dog was very sad because")]
    (t1 / "s1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in stories))
    (t1 / "meta.json").write_text(json.dumps({"status": "ok", "s1_runs": chosen, "code_commit": "abc",
                                              "environment": {"gpu": "NVIDIA A10"}}))
    (t1 / "DONE").write_text("ok\n")
    return runs, t1


def test_s1_runs_known(tmp_path):
    runs, _ = build_results(tmp_path)
    assert A.s1_runs(A.load_tuning_runs(runs)) == MEDIAN_SEED


def test_whole_analysis_on_constructed_results(tmp_path):
    runs, t1 = build_results(tmp_path, t1_shift={("smac_mf", 3): 1e-6})
    out = tmp_path / "paper_assets" / "o1"
    r = A.run(runs, t1, out)
    tabs = r["tables"]
    for name in ("f1_incumbent_half_a", "f2_fidelity_reliability"):
        assert (out / f"{name}.png").stat().st_size > 0 and (out / f"{name}.pdf").stat().st_size > 0
    for name in ("o1_runs", "f1_first_full_fidelity", "f1_incumbent_at_budgets", "t1_test_loss", "t1_test_loss_per_run",
                 "t1_half_a_check", "t2_times", "t2_times_per_run", "t3_fidelity_reliability", "diverged_counts"):
        assert (out / f"{name}.csv").exists() and (out / f"{name}.tex").exists(), name
    assert (out / "s1_stories.csv").exists()

    t1t = tabs["t1"].set_index("method")
    # half B = incumbent + 0.1 (seed + 1): BSES 2.3, 2.5, 2.4, 2.85 -> median 2.45, range 2.3 to 2.85
    assert t1t.loc["BSES", "half-B median"] == pytest.approx(2.45) and t1t.loc["BSES", "half-B min"] == pytest.approx(2.3)
    assert t1t.loc["BSES", "half-B max"] == pytest.approx(2.85)
    assert t1t.loc["BSES", "half-A median"] == pytest.approx(2.25)  # 2.1, 2.2, 2.3, 2.45
    assert t1t.loc["DEHB", "half-A min"] == t1t.loc["DEHB", "half-A max"] == 2.6
    assert list(t1t["n"]) == [4, 4, 4, 4]

    chk = tabs["half_a_check"]
    bad = chk[~chk["equal"]]
    assert len(bad) == 1 and bad.iloc[0]["method"] == "SMAC with Hyperband" and bad.iloc[0]["seed"] == 3
    assert bad.iloc[0]["difference"] == pytest.approx(1e-6)

    f1 = tabs["f1_at"].set_index(["method", "cost"])
    # every run's incumbent is 5.0 from cost 1 up to the last two evaluations; at B it is the minimum of the last two
    assert f1.loc[("BSES", 10.0), "median"] == 5.0
    assert f1.loc[("BSES", 50.0), "median"] == pytest.approx(2.25) and f1.loc[("BSES", 50.0), "max"] == 2.45
    assert f1.loc[("Random search", 50.0), "min"] == 2.8
    assert set(tabs["f1_first"]["first_full_fidelity_cost"]) == {1.0}

    t2 = tabs["t2"].set_index("method")
    assert t2.loc["BSES", "wall_clock_s median"] == 1001.5 and t2.loc["BSES", "optimizer_s max"] == 40.0
    assert t2.loc["BSES", "bses_cpu_s median"] == 6.5 and np.isnan(t2.loc["DEHB", "bses_cpu_s median"])
    n_evals = len(full_budget_spec([1, 1]))
    assert t2.loc["DEHB", "training_s median"] == 2.0 * n_evals

    dv = tabs["diverged"].set_index("set")
    assert dv.loc["tuning runs: DEHB", "diverged"] == 0 + 1 + 2 + 3 and dv.loc["tuning runs: BSES", "diverged"] == 0
    assert dv.loc["reliability set", "trainings"] == 160 and dv.loc["T1 retraining", "trainings"] == 16

    t3 = tabs["t3"].set_index("steps")
    assert t3.loc[432, "spearman"] == pytest.approx(1.0) and t3.loc[432, "top5_overlap"] == 5

    rep = (out / "report_o1.md").read_text()
    assert "exploratory" in rep and "15 of 16 equal" in rep and "story of bses" in rep
    assert "### BSES (seed 0)" in rep and "### DEHB (seed 1)" in rep


def test_t1_from_another_run_is_an_error(tmp_path):
    runs, t1 = build_results(tmp_path, s1_runs={"bses": 3, "random_search": 1, "dehb": 1, "smac_mf": 0})
    with pytest.raises(A.O1AnalysisError, match="median runs"):
        A.run(runs, t1, tmp_path / "out")
    runs, t1 = build_results(tmp_path / "x")
    rows = [json.loads(x) for x in (t1 / "rows.jsonl").read_text().splitlines()]
    rows[0]["eval_index"] -= 1
    (t1 / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    with pytest.raises(A.O1AnalysisError, match="final recipe"):
        A.run(runs, t1, tmp_path / "x" / "out")


def test_failed_t1_is_an_error(tmp_path):
    runs, t1 = build_results(tmp_path)
    (t1 / "meta.json").write_text(json.dumps({"status": "failed", "error": "RuntimeError: x"}))
    with pytest.raises(A.O1AnalysisError, match="did not end ok"):
        A.run(runs, t1, tmp_path / "out")
