"""Tests of the short-trainings measurement (POST HOC)."""
import gzip
import json

import numpy as np
import pytest

from analysis.collect import config_key
from post_hoc.short_trainings import ask, build, plan, rules, verify


# ---- the two pass-share rules ---------------------------------------------------------------------------------------

def test_number_of_good_and_passing():
    assert [rules.n_good(n) for n in (1000, 108, 90, 20, 21, 1)] == [50, 6, 5, 1, 2, 1]
    assert [rules.n_pass(n) for n in (1000, 108, 90, 20)] == [333, 36, 30, 6]


def test_at_most_kth_smallest_keeps_every_tie():
    assert rules.at_most_kth_smallest([3, 1, 2, 2, 5], 2).tolist() == [False, True, True, True, False]
    assert rules.at_most_kth_smallest([1, 1, 1], 1).all()
    with pytest.raises(ValueError):
        rules.at_most_kth_smallest([1.0, float("nan")], 1)
    with pytest.raises(ValueError):
        rules.at_most_kth_smallest([1.0, 2.0], 0)


def test_pass_share_without_ties():
    full = np.arange(60.0)  # good: k = 3, the values 0, 1, 2
    low = np.arange(60.0)
    low[[1, 40]] = low[[40, 1]]  # configuration 1 now has rank 41 at the lowest level; floor(60/3) = 20 pass
    assert rules.pass_share(low, full) == {"n_good": 3, "n_passing": 20, "pass_share": 2 / 3}


def test_pass_share_with_ties_among_the_good_ones():
    full = np.arange(60.0)
    full[3:6] = 2.0  # six configurations are at most the third smallest value
    low = np.arange(60.0)
    low[[5, 50]] = low[[50, 5]]
    assert rules.pass_share(low, full) == {"n_good": 6, "n_passing": 20, "pass_share": 5 / 6}


def test_pass_share_with_ties_at_the_cut():
    full, low = np.arange(60.0), np.arange(60.0)
    low[2] = low[30] = 19.0  # the 20th smallest value is 19, and every configuration with 19 passes
    out = rules.pass_share(low, full)
    assert out["pass_share"] == 1.0 and out["n_passing"] == int((low <= np.sort(low)[19]).sum())
    assert rules.pass_share(np.zeros(60), full) == {"n_good": 3, "n_passing": 60, "pass_share": 1.0}


def test_tau_b_corrects_ties():
    assert rules.tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert rules.tau_b([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(5 / np.sqrt(5 * 6))
    assert np.isnan(rules.tau_b([1, 1, 1], [1, 2, 3]))


# ---- the candidate rule ---------------------------------------------------------------------------------------------

def test_a_training_after_the_budget_does_not_count():
    rows = [("a", 1.0, 10.0), ("b", 1.0, 20.0), ("a", 3.0, 30.0), ("c", 10.0, 50.0), ("a", 10.0, 50.5), ("d", 1.0, 50.6)]
    c = rules.candidates(rows, 10.0)
    assert list(c) == ["a", "b", "c"]  # d was trained only after cost 50; c exactly at 50 counts
    assert c["a"] == {"first_cost": 10.0, "highest_fidelity": 3.0, "full_in_run": 0}  # its full training crossed the budget
    assert c["c"] == {"first_cost": 50.0, "highest_fidelity": 10.0, "full_in_run": 1}


def test_a_configuration_is_counted_once():
    c = rules.candidates([("a", 10.0, 1.0), ("a", 1.0, 1.1), ("a", 10.0, 2.1)], 10.0)
    assert c == {"a": {"first_cost": 1.0, "highest_fidelity": 10.0, "full_in_run": 1}}


# ---- the split ------------------------------------------------------------------------------------------------------

def test_split():
    s = rules.split([0.3, 0.1, 0.5], [10.0, 1.0, 10.0], 0.3)
    assert s["search_part"] == 0.1 and s["final_regret"] == 0.3 and s["selection_part"] == pytest.approx(0.2)
    assert s["best_highest_fidelity"] == 1.0 and s["n_best"] == 1


def test_split_negative_regret_is_not_cut_off_and_ties_take_the_highest_fidelity():
    s = rules.split([-0.2, 0.0, -0.2], [1.0, 10.0, 3.0], 0.0)
    assert s["search_part"] == -0.2 and s["selection_part"] == 0.2 and s["n_best"] == 2 and s["best_highest_fidelity"] == 3.0
    with pytest.raises(ValueError):
        rules.split([], [], 0.0)
    with pytest.raises(ValueError):
        rules.split([0.1, float("nan")], [1.0, 1.0], 0.1)


def test_regret_uses_the_given_bounds():
    assert rules.regret(np.array([-1.0, 0.0, 4.0]), 0.0, 2.0).tolist() == [-0.5, 0.0, 2.0]


# ---- questions and answers ------------------------------------------------------------------------------------------

def _plan(bench="yahpo"):
    a, b, c = {"x": 1}, {"x": 2}, {"x": 3}
    return {"task_id": "t/1", "benchmark": bench, "levels": [[1, 1], [2, 3], [3, 10]], "random": [a, b], "new": [c],
            "check_full": [[a, 0.5]], "check_low": [[b, 0.7]], "stored_again": [[a, 0.5]]}


def test_order_of_the_questions():
    a, b, c = {"x": 1}, {"x": 2}, {"x": 3}
    items = plan.items_of(_plan())
    assert [x[:2] for x in items] == [[a, 1], [a, 3], [a, 10], [b, 1], [b, 3], [b, 10], [c, 10], [a, 10], [b, 1]]
    assert [x[2] for x in items] == list(range(9))  # the running index, a new noise seed on BoLT
    assert len(plan.items_of(_plan("bolt"))) == 6 and plan.noiseless_configs(_plan("bolt")) == [a, b, c, a]
    assert plan.noiseless_configs(_plan()) == []


def _store(folder, items, start, stop, values, errors=None):
    job = {"task_id": "t/1", "kind": "search", "start": start, "stop": stop, "sha256": ask.digest(items[start:stop])}
    (folder / f"search__t__1__{start:06d}.json.gz").write_bytes(
        gzip.compress(json.dumps({"job": job, "values": values, "errors": errors or {}}).encode()))


def test_answers_are_put_in_the_order_of_the_questions(tmp_path):
    items = plan.items_of(_plan())
    _store(tmp_path, items, 5, 9, [5.0, 6.0, 7.0, 8.0])
    with pytest.raises(build.CheckFailed, match="5 questions without a value"):
        build.read_answers("t/1", "search", items, tmp_path)
    _store(tmp_path, items, 0, 5, [0.0, 1.0, 2.0, 3.0, 4.0])
    assert build.read_answers("t/1", "search", items, tmp_path) == [float(i) for i in range(9)]


def test_a_failed_query_or_an_answer_to_another_question_stops_the_work(tmp_path):
    items = plan.items_of(_plan())
    _store(tmp_path, items, 0, 9, [0.0] * 8 + [None], {"8": "ValueError: x"})
    with pytest.raises(build.CheckFailed, match="ValueError: x"):
        build.read_answers("t/1", "search", items, tmp_path)
    _store(tmp_path, items, 0, 9, [0.0] * 9)
    with pytest.raises(build.CheckFailed, match="does not answer"):
        build.read_answers("t/1", "search", items[::-1], tmp_path)


def test_a_known_value_is_used_before_a_new_one():
    a, b, c = ({"x": i} for i in range(3))
    cand = {config_key(x): x for x in (a, b)}
    mv = build.main_values(cand, {config_key(a): 1.0}, "logged", [(a, 9.0), (b, 2.0)])
    assert mv == {config_key(a): (1.0, "logged"), config_key(b): (2.0, "new")}
    with pytest.raises(build.CheckFailed):
        build.main_values({config_key(c): c}, {}, "logged", [])


def test_part_a_row_of_a_task_with_three_levels():
    p = {"levels": [[1, 1], [2, 3], [3, 10]]}
    full = np.arange(60.0)
    row = build.part_a({"id": "t/1", "benchmark": "yahpo"}, p, np.column_stack([full, -full, full]), full)
    assert row["tau_level0"] is None and row["tau_level1"] == pytest.approx(1) and row["tau_level2"] == pytest.approx(-1)
    assert row["tau_lowest"] == row["tau_level1"] and row["tau_below_full"] == row["tau_level2"]
    assert row["pass_share"] == 1.0 and row["pass_share_search_loss"] is None  # deterministic: one version only
    noisy = build.part_a({"id": "t/1", "benchmark": "bolt"}, p, np.column_stack([full, full, -full]), full)
    assert noisy["tau_lowest"] == pytest.approx(1) and noisy["tau_lowest_search_loss"] == pytest.approx(-1)
    assert noisy["pass_share"] == 1.0 and noisy["pass_share_search_loss"] == 0.0


# ---- the configurations ---------------------------------------------------------------------------------------------

def test_config_id_is_the_start_of_the_sha256():
    import hashlib

    key = config_key({"b": 1, "a": 2.5})
    assert key == '{"a": 2.5, "b": 1}' and rules.config_id(key) == hashlib.sha256(key.encode()).hexdigest()[:16]


def test_the_draw_is_different_and_reproducible():
    e = plan.entries()
    svm = e["yahpo/rbv2_svm/41164/trainsize"]
    one, two = plan.random_configs(svm), plan.random_configs(svm)
    assert one == two and len({config_key(c) for c in one}) == 1000
    assert [len(plan.random_configs(e[t])) for t in ("hpo_rl_bench/SAC/Ant-v2", "hpo_rl_bench/DQN/Breakout-v0")] == [90, 108]


# ---- after the launch, before any result ------------------------------------------------------------------------------

def test_returned_values_are_counted():
    items = plan.items_of(_plan())
    job = {"task_id": "t/1", "start": 0, "stop": 5, "sha256": ask.digest(items[0:5])}
    c, values = verify.count_values(items, [{"job": job, "values": [0.0, None, 2.0, float("inf"), 4.0], "errors": {"1": "ValueError: x"}}])
    assert {k: c[k] for k in ("asked", "returned", "missing", "failed", "not_finite")} == {"asked": 9, "returned": 3, "missing": 4, "failed": 1,
                                                                                             "not_finite": 1}
    assert c["errors"] == {"1": "ValueError: x"} and values[2] == 2.0
    with pytest.raises(verify.CheckFailed):
        verify.count_values(items[::-1], [{"job": job, "values": [0.0] * 5}])


def test_bolt_limit_is_in_regret():
    a = verify.bolt_agreement([-0.2, -0.3], [-0.2, -0.3 + 1e-8], -0.35, -0.10)
    assert a["passed"] and a["max_difference"] == pytest.approx(1e-8) and a["max_difference_in_regret"] == pytest.approx(4e-8)
    assert not verify.bolt_agreement([-0.2], [-0.2 + 5e-7], -0.35, -0.10)["passed"]  # 5e-7 in the score is 2e-6 in regret


def test_cost_so_far():
    from analysis.job_cost import job_cost_usd

    s = [{"function": "f", "gib": 2.0, "arrived_s": a, "total_s": t} for a, t in ((50.0, 40.0), (None, None), (None, None), (None, None))]
    # two containers: job 0 ended after 50 s, job 1 runs since 0, job 2 since 50, job 3 waits
    assert ask.cost_so_far(s, 80.0, 2) == pytest.approx(job_cost_usd(40 + ask.CONTAINER_S, 2.0) + job_cost_usd(80, 2.0) + job_cost_usd(30, 2.0))


class _FakeApp:
    def run(self):
        import contextlib

        return contextlib.nullcontext()


class _FakeFunction:
    """Stands for a Modal function: spawn(...) gives a call whose get() returns after a while, or raises."""

    def __init__(self, seconds=0.0):
        self.seconds = seconds

    def spawn(self, job, *rest):
        import types

        def get():
            import time

            time.sleep(self.seconds)
            if isinstance(job, dict) and job["items"][0][0] == {"x": "bad"}:
                raise RuntimeError("container died")
            n = len(job["items"]) if isinstance(job, dict) else len(rest[0])
            return {"values": [1.0] * n, "errors": {}, "total_s": 0.1}
        return types.SimpleNamespace(get=get)


@pytest.fixture
def fake_modal(tmp_path, monkeypatch):
    from analysis import modal_scores
    from post_hoc.short_trainings import modal_app

    monkeypatch.setattr(ask, "WORK", tmp_path)
    monkeypatch.setattr(ask, "ANSWERS", tmp_path / "answers")
    monkeypatch.setattr(ask, "content", lambda j: j["part"])
    monkeypatch.setattr(modal_app, "app", _FakeApp())
    monkeypatch.setattr(modal_scores, "app", _FakeApp())
    monkeypatch.setattr(modal_scores, "bolt_noiseless", _FakeFunction())
    return modal_app


def _job(kind, start, part, **kw):
    return {"kind": kind, "task_id": "t/1", "benchmark": "bolt", "start": start, "stop": start + len(part), "part": part, **kw}


def test_run_keeps_the_answers_and_reports_a_failed_job(fake_modal, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fake_modal, "FUNCTIONS", {"bolt": (_FakeFunction(), 4.0)})
    todo = [_job("search", 0, [[{"x": 1}, 1, 0], [{"x": 2}, 1, 1]]), _job("search", 2, [[{"x": "bad"}, 1, 2]]),
            _job("noiseless", 0, [{"x": 1}], variant="tokens")]
    out = ask.run(todo, store=True)
    assert [r["status"] for r in out] == ["ok", "failed", "ok"] and "container died" in out[1]["error"]
    assert sorted(f.name for f in (tmp_path / "answers").iterdir()) == ["noiseless__t__1__000000.json.gz", "search__t__1__000000.json.gz"]
    assert "FAILED t/1 2" in capsys.readouterr().out and "container died" in (tmp_path / "failed_jobs.jsonl").read_text()


def test_run_stops_at_the_cost_limit(fake_modal, monkeypatch, capsys):
    monkeypatch.setattr(fake_modal, "FUNCTIONS", {"bolt": (_FakeFunction(30.0), 4.0)})
    monkeypatch.setattr(ask, "COST_LIMIT_USD", 1e-9)
    out = ask.run([_job("search", 0, [[{"x": 1}, 1, 0]])], store=True)
    assert out[0]["status"] == "failed" and out[0]["error"] == "stopped at the cost limit"
    assert "STOPPED" in capsys.readouterr().out
