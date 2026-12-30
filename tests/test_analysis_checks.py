"""analysis/checks.py and analysis/guard.py: the checks before any comparison, the review of the results, and the lock on the test results."""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import pytest

from analysis import checks, guard
from analysis.phases import PHASES
from experiments import history
from experiments.runner import job_id

needs_history = pytest.mark.skipif(not history.available(), reason=history.MESSAGE)
COMMIT = PHASES["test"].launch_commit


def phase_runs(n_seeds=60, methods=("bses", "tpe")):
    jobs, runs = [], []
    for m in methods:
        for t in ("t1", "t2"):
            for s in range(n_seeds):
                j = {"phase": "x", "task_id": t, "method_id": m, "seed": s, "budget": 50.0, "benchmark": "yahpo"}
                j["job_id"] = job_id(j)
                jobs.append(j)
                runs.append({**{k: j[k] for k in ("job_id", "task_id", "method_id", "seed", "budget", "benchmark")},
                             "found": {k: j[k] for k in ("job_id", "task_id", "method_id", "seed", "budget", "benchmark")},
                             "status": "ok", "error": None, "code_commit": COMMIT, "code_dirty": False, "standin": False,
                             "max_evals": None, "python_hash_seed": str(s), "problems": [], "total_cost": 50.0,
                             "n_evals": 50, "server_metrics": None})
    return jobs, pd.DataFrame(runs)


def set_(runs, i, **kw):
    for k, v in kw.items():
        runs.at[i, k] = v


def test_a_clean_phase_passes():
    jobs, runs = phase_runs()
    all_ = [checks.check_complete(jobs, runs, [], len(jobs)), checks.check_identity(jobs, runs, COMMIT),
            *checks.check_runs(runs), checks.check_failures(runs), checks.check_same_grid(runs)]
    assert [c.status for c in all_] == ["pass"] * 6
    checks.stop_if_failed(all_)


def test_missing_unrecorded_and_unknown_results_fail():
    for change, word in (({"status": "missing"}, "no result"), ({"status": "failed"}, "without a recorded error"),
                         ({"status": "odd"}, "unknown status")):
        jobs, runs = phase_runs()
        set_(runs, 3, **change)
        c = checks.check_complete(jobs, runs, [], len(jobs))
        assert c.status == "fail" and word in c.problems[0]
        with pytest.raises(checks.CheckFailed, match=word):
            checks.stop_if_failed([c])
    jobs, runs = phase_runs()
    set_(runs, 3, status="failed", error="ValueError: x")
    assert checks.check_complete(jobs, runs, [], len(jobs)).status == "pass"  # a recorded failure is a result
    assert checks.check_complete(jobs, runs, ["tpe/t9/seed0"], len(jobs)).status == "fail"
    assert checks.check_complete(jobs, runs, [], len(jobs) + 1).status == "fail"


@pytest.mark.parametrize("change", [{"code_commit": "0" * 40}, {"code_dirty": True}, {"standin": True}, {"max_evals": 5},
                                    {"python_hash_seed": "99"}])
def test_a_run_that_was_not_launched_like_this_fails(change):
    jobs, runs = phase_runs()
    set_(runs, 7, **change)
    assert checks.check_identity(jobs, runs, COMMIT).status == "fail"


@pytest.mark.parametrize("field, value", [("seed", 5), ("budget", 10.0), ("job_id", "x"), ("task_id", "t2")])
def test_a_result_with_another_identity_fails(field, value):
    jobs, runs = phase_runs()
    runs.at[7, "found"] = {**runs.at[7, "found"], field: value}
    c = checks.check_identity(jobs, runs, COMMIT)
    assert c.status == "fail" and field in c.problems[0]


def test_problems_inside_runs_fail_the_right_check():
    jobs, runs = phase_runs()
    runs.at[0, "problems"] = ["status ok, but the run ended at cost 49 < B = 50"]
    assert [c.status for c in checks.check_runs(runs)] == ["fail", "pass"]
    runs.at[0, "problems"] = ["row 3: the stored incumbent gets worse, -2 to -1"]
    assert [c.status for c in checks.check_runs(runs)] == ["pass", "fail"]


def test_review_failures_under_one_percent_and_not_in_one_method():
    def status(rows):
        _, runs = phase_runs()  # 240 runs, so 1% is 2.4
        for i in rows:
            set_(runs, i, status="failed", error="e")
        return checks.check_failures(runs).status

    assert status([]) == "pass"
    assert status([0, 200]) == "pass"  # 2 of 240, in two methods
    assert status([0, 1]) == "fail"  # all in one method
    assert status([0, 1, 200]) == "fail"  # 1.25%


@needs_history
def test_the_code_check_reads_git():
    for name in ("dev", "test"):
        c = checks.check_code(PHASES[name])
        assert c.status == "pass", c.problems
    assert "experiments/jobs/test.jsonl" in checks.check_code(PHASES["test"]).detail
    from dataclasses import replace
    assert checks.check_code(replace(PHASES["test"], allowed_changes=())).status == "fail"
    assert checks.check_code(replace(PHASES["test"], sha256={"experiments/tasks/test.yaml": "0" * 64})).status == "fail"
    assert checks.check_code(PHASES["pilot"]).status == "n/a"


def test_review_ablations_are_read_per_variant():
    med = pd.DataFrame({"bses": np.linspace(0.1, 0.9, 9)})
    for i in range(1, 6):
        med[f"bses_A{i}"] = med["bses"]
        med.loc[0, f"bses_A{i}"] += 0.01  # ties on 8 of 9 tasks: expected, passes
    assert checks.check_ablations(med).status == "pass"
    med["bses_A4"] = med["bses"] + 1e-15  # differs by float noise only
    c = checks.check_ablations(med)
    assert c.status == "fail" and len(c.problems) == 1 and "bses_A4" in c.problems[0]
    assert checks.check_ablations(med[["bses"]]).status == "n/a"


def test_review_known_pattern():
    med = pd.DataFrame({"random_search": [0.5, 0.5, 0.5, 0.0], "dehb": [0.1, 0.1, 0.1, 0.1], "smac_mf": [0.1, 0.1, 0.5, 0.1]},
                       index=list("abcd"))
    c = checks.check_known_pattern(med, list("abcd"))  # worse than DEHB on 3, than SMAC on only 2 of 4
    assert c.status == "fail" and len(c.problems) == 1 and "smac_mf" in c.problems[0]
    assert checks.check_known_pattern(med, list("ab")).status == "pass"


@needs_history
def test_review_test_metrics_and_same_grid():
    _, runs = phase_runs()
    assert checks.check_test_metric_access(PHASES["test"], runs).status == "pass"
    runs.at[0, "server_metrics"] = ["valid-acc"]
    assert checks.check_test_metric_access(PHASES["test"], runs).status == "pass"
    runs.at[1, "server_metrics"] = ["test-acc"]
    assert checks.check_test_metric_access(PHASES["test"], runs).status == "fail"
    assert checks.check_same_grid(runs.iloc[1:]).status == "fail"


# ---- the lock ----------------------------------------------------------------------------------------------------

LINE = "**Commit hash of the analysis code:** "


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "available", lambda root=None: True)  # the lock as in the study, on a repository made here

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / guard.PROTOCOL).parent.mkdir(parents=True)
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "a.py").write_text("x = 1\n")
    (tmp_path / guard.PROTOCOL).write_text(LINE + "_filled in later_\n")
    git("add", "-A")
    git("commit", "-qm", "code")
    return tmp_path, git


def test_test_results_stay_locked_until_the_hash_is_committed_and_the_code_is_that_code(repo):
    root, git = repo
    assert guard.check("dev", root) is None and guard.check("pilot", root) is None
    with pytest.raises(guard.TestResultsLocked, match="no commit hash"):
        guard.check("test", root)
    code = git("rev-parse", "HEAD")
    (root / guard.PROTOCOL).write_text(f"{LINE}`{code}`\n")
    with pytest.raises(guard.TestResultsLocked):  # filled in, but not committed
        guard.check("test", root)
    git("commit", "-qam", "hash")
    assert guard.check("test", root) == code
    (root / "analysis" / "b.py").write_text("")  # a new file
    with pytest.raises(guard.TestResultsLocked, match="b.py"):
        guard.check("test", root)
    (root / "analysis" / "b.py").unlink()
    (root / "analysis" / "a.py").write_text("x = 2\n")
    git("commit", "-qam", "changed code")
    with pytest.raises(guard.TestResultsLocked, match="a.py"):
        guard.check("test", root)


def test_every_reader_of_results_asks_the_lock(monkeypatch, tmp_path):
    from analysis import collect, scores

    def locked(phase):
        raise guard.TestResultsLocked(phase)
    monkeypatch.setattr(guard, "check", locked)
    for f in (lambda: collect.load_runs(tmp_path, "test", [], {}), lambda: collect.load_phase(tmp_path, "test"),
              lambda: collect.unlisted_folders(tmp_path, "test", []),
              lambda: scores.collect_scores(tmp_path, "test", pd.DataFrame(), {}, 50.0)):
        with pytest.raises(guard.TestResultsLocked):
            f()
