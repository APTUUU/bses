"""The checks before any comparison (docs/protocols/test_phase.md, section 3), and the numbers for the review of the results.

`protocol_checks`: the analysis stops if one of them fails. `review_checks`: seven checks for reviewing the results.
Only the first one stops the analysis. Checks 2 and 5 are read as the
protocol says: check 2 is about the search-value incumbent, check 5 is per ablation and fails only if a variant ties
with BSES on every task.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from analysis.phases import ABLATIONS, BSES, Phase
from analysis.stats import tie_round
from experiments import history

ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = ("bses", "bses_carps", "benchmarks", "experiments", "reference", "requirements")
MAX_FAILED_SHARE = 0.01


class CheckFailed(RuntimeError):
    """A check of protocol section 3 failed: no comparison is made."""


@dataclass
class Check:
    name: str
    status: str  # "pass", "fail", or "n/a" (this phase cannot show it), or "to do" (by hand)
    detail: str
    problems: list[str] = field(default_factory=list)


def _result(name: str, problems: list[str], detail: str) -> Check:
    return Check(name, "fail" if problems else "pass", detail, problems)


def stop_if_failed(checks: list[Check]) -> None:
    failed = [c for c in checks if c.status == "fail"]
    if failed:
        lines = [f"- {c.name}: {c.detail}" + "".join(f"\n    {p}" for p in c.problems[:10]) for c in failed]
        raise CheckFailed("the analysis stops before any comparison (protocol, section 3):\n" + "\n".join(lines))


# ---- section 3 -----------------------------------------------------------------------------------------

def check_complete(jobs: list[dict], runs: pd.DataFrame, extra_folders: list[str], n_jobs: int) -> Check:
    p = [] if len(jobs) == n_jobs else [f"the job list has {len(jobs)} jobs, launched were {n_jobs}"]
    if list(runs["job_id"]) != [j["job_id"] for j in jobs]:
        p.append("the runs read are not the jobs of the list")
    p += [f"no result: {r.method_id} {r.task_id} seed {r.seed}" for r in runs[runs["status"] == "missing"].itertuples()]
    p += [f"unknown status {r.status}: {r.method_id} {r.task_id} seed {r.seed}"
          for r in runs[~runs["status"].isin(["ok", "exhausted", "failed", "missing"])].itertuples()]
    p += [f"failed without a recorded error: {r.method_id} {r.task_id} seed {r.seed}"
          for r in runs[runs["status"] == "failed"].itertuples() if not r.error]
    p += [f"a result that is not in the job list: {f}" for f in extra_folders]
    n = runs["status"].value_counts()
    return _result("Every job has a result or a recorded failure", p,
                   f"{len(jobs)} jobs: " + ", ".join(f"{int(n.get(s, 0))} {s}" for s in ("ok", "exhausted", "failed", "missing")))


def check_identity(jobs: list[dict], runs: pd.DataFrame, launch_commit: str) -> Check:
    from experiments.runner import job_id

    p = []
    for j, r in zip(jobs, runs.itertuples()):
        if r.status == "missing":
            continue
        name = f"{j['method_id']} {j['task_id']} seed {j['seed']}"
        if job_id(j) != j["job_id"]:
            p.append(f"{name}: the job id in the list is not the hash of the job")
        wrong = [k for k, v in r.found.items() if v != j[k] and not (k == "benchmark" and v is None)]
        if wrong:
            p.append(f"{name}: the result says " + ", ".join(f"{k} = {r.found[k]}" for k in wrong))
        if r.code_commit != launch_commit:
            p.append(f"{name}: ran commit {r.code_commit}")
        if r.code_dirty or r.standin or not pd.isna(r.max_evals):
            p.append(f"{name}: uncommitted code, a stand-in objective or a cut run")
        if not pd.isna(r.python_hash_seed) and r.python_hash_seed not in (str(j["seed"]),):
            p.append(f"{name}: Python hash seed {r.python_hash_seed}")
    return _result("Job ids, seeds, budget and commit are as launched", p,
                   f"commit {launch_commit[:12]}, {runs['seed'].nunique()} seeds, B = {runs['budget'].iloc[0]:g}")


def check_code(phase: Phase, root: Path = ROOT) -> Check:
    """Without the history of the development repository only the files named in the protocol are compared."""
    p = []
    no_history = history.skipped(root)
    for f, want in phase.sha256.items():
        blob = None if no_history else subprocess.run(["git", "show", f"{phase.launch_commit}:{f}"], cwd=root, capture_output=True, check=True).stdout
        for where, data in (("launch commit", blob), ("working tree", (root / f).read_bytes())):
            if data is not None and hashlib.sha256(data).hexdigest() != want:
                p.append(f"{f} ({where}) is not the file named in the protocol")
    name = "The code that ran is the frozen code"
    if phase.reference is None:
        return Check(name, "fail" if p else "n/a", "no reference commit was fixed for this phase", p)
    if no_history:
        return Check(name, "fail" if p else "n/a", "not compared with the launch commit: the Git history is not in this copy; "
                     f"files named in the protocol: {len(phase.sha256)} compared", p)
    r = subprocess.run(["git", "diff", "--name-only", phase.reference, phase.launch_commit, "--", *CODE_PATHS], cwd=root,
                       capture_output=True, text=True, check=True)
    changed = r.stdout.split()
    p += [f"changed since {phase.reference[:12]}: {f}" for f in changed if f not in phase.allowed_changes]
    return _result(name, p, f"launch commit {phase.launch_commit[:12]} against {phase.reference[:12]}; allowed changes: "
                   + (", ".join(f for f in changed if f in phase.allowed_changes) or "none needed"))


def check_runs(runs: pd.DataFrame) -> list[Check]:
    """What analysis/collect.py found inside the runs, split into budget and incumbent."""
    budget_p, inc_p = [], []
    for r in runs.itertuples():
        for x in r.problems:
            (inc_p if "incumbent" in x else budget_p).append(f"{r.method_id} {r.task_id} seed {r.seed}: {x}")
    done = runs[runs["status"].isin(["ok", "exhausted"])]
    ok = done[done["status"] == "ok"]
    return [
        _result("Every ok run reached B, and no run went on after it", budget_p,
                f"{len(ok)} ok runs ended at cost {ok['total_cost'].min():.4g} to {ok['total_cost'].max():.4g}"
                if len(ok) else "no ok run"),
        _result("Recomputed incumbents equal the stored ones and never get worse", inc_p,
                f"search value, {len(done)} runs, {int(done['n_evals'].sum())} evaluations")]


def check_failures(runs: pd.DataFrame) -> Check:
    """Review check 1: failures under 1% and spread evenly, not all in one method. "Evenly" has no number, so only
    the two parts that have one stop the analysis; the table of failed runs shows the rest."""
    failed = runs[runs["status"] == "failed"]
    p, share = [], len(failed) / len(runs)
    if share >= MAX_FAILED_SHARE:
        p.append(f"{share:.2%} of the jobs failed")
    if len(failed) and failed["method_id"].nunique() == 1:
        p.append(f"every failure is in {failed['method_id'].iloc[0]}")
    return _result("Failures are under 1% and not all in one method", p,
                   f"{len(failed)} of {len(runs)} jobs failed ({share:.2%})")


def protocol_checks(phase: Phase, jobs: list[dict], runs: pd.DataFrame, extra_folders: list[str]) -> list[Check]:
    return [check_complete(jobs, runs, extra_folders, phase.n_jobs), check_identity(jobs, runs, phase.launch_commit),
            check_code(phase), *check_runs(runs), check_failures(runs)]


# ---- review of the results ---------------------------------------------------------------------------------------------------

def check_known_pattern(med_search: pd.DataFrame, yahpo: list[str]) -> Check:
    """Review check 3. med_search: per-task medians at B (tasks x methods)."""
    m = tie_round(med_search.loc[yahpo])
    counts = {o: int((m["random_search"] > m[o]).sum()) for o in ("dehb", "smac_mf")}
    p = [f"random search is worse than {o} on only {n} of {len(m)} tasks" for o, n in counts.items() if n <= len(m) / 2]
    return _result("Random search ends worse than DEHB and SMAC on most YAHPO tasks", p,
                   f"worse than DEHB on {counts['dehb']} and than SMAC with Hyperband on {counts['smac_mf']} of {len(m)}")


def check_ablations(med: pd.DataFrame, variants: list[str] | None = None) -> Check:
    """Review check 5, per variant: it fails only if a variant ties with BSES on every task."""
    variants = variants if variants is not None else [v for v in ABLATIONS if v in med]
    if BSES not in med or not variants:
        return Check("The ablations give other results than BSES", "n/a", "this phase has no ablation runs")
    m = tie_round(med)
    ties = {v: int((tie_round(m[v] - m[BSES]) == 0).sum()) for v in variants}
    p = [f"{v} ties with BSES on every task: its switch may do nothing" for v, n in ties.items() if n == len(m)]
    return _result("The ablations give other results than BSES (per variant)", p,
                   "ties: " + ", ".join(f"{v.removeprefix('bses_')} {n} of {len(m)}" for v, n in ties.items()))


def check_test_metric_access(phase: Phase, runs: pd.DataFrame, root: Path = ROOT) -> Check:
    """Review check 6. The benchmark classes give a test metric only with allow_test=True, so the code that ran must not
    contain it outside analysis/ and tests/. The JAHS servers of the runs must have loaded the search metric only."""
    no_history = history.skipped(root)
    out = "" if no_history else subprocess.run(["git", "grep", "-nE", r"allow_test\s*=\s*True|\.test_value\(|\.score\(", phase.launch_commit, "--",
                          "bses", "bses_carps", "benchmarks", "experiments"], cwd=root, capture_output=True, text=True).stdout
    p = []
    for line in out.splitlines():
        code = line.split(":", 3)[3].strip()
        in_docs = re.search(r"\(analysis|raise PermissionError|it never opens|only with", code, re.I)
        if not in_docs:
            p.append(line)
    loaded = {tuple(m) for m in runs["server_metrics"] if isinstance(m, list)}
    p += [f"a benchmark server loaded {m}" for m in loaded if m != ("valid-acc",)]
    if no_history:
        return Check("Test metrics were not used during the search", "fail" if p else "n/a",
                     "the code of the launch commit was not searched: the Git history is not in this copy"
                     + (f"; JAHS servers loaded only {sorted(loaded)}" if loaded else ""), p)
    return _result("Test metrics were not used during the search", p,
                   "no run code asks for a test metric" + (f"; JAHS servers loaded only {sorted(loaded)}" if loaded else ""))


def check_same_grid(runs: pd.DataFrame) -> Check:
    n = runs.groupby(["task_id", "method_id"])["seed"].agg(lambda s: tuple(sorted(s)))
    full = runs["task_id"].nunique() * runs["method_id"].nunique()
    p = [] if len(n) == full and n.nunique() == 1 else [f"{len(n)} task and method pairs of {full}, {n.nunique()} seed sets"]
    return _result("Every method ran the same tasks and seeds", p,
                   f"{runs['task_id'].nunique()} tasks, {runs['method_id'].nunique()} methods, {runs['seed'].nunique()} seeds")


def review_checks(phase: Phase, runs: pd.DataFrame, med: pd.DataFrame, med_search: pd.DataFrame, yahpo: list[str],
              section3: list[Check]) -> list[Check]:
    """The seven checks of the review of the results. med: primary per-task medians at B; med_search: search value."""
    inside = [c for c in section3 if c.name.startswith(("Every ok run", "Recomputed"))]
    two = _result("Incumbent curves (search value) never get worse, and every run stops at B",
                  [x for c in inside for x in c.problems], "; ".join(c.detail for c in inside))
    four = Check("Results on 2-3 tasks look like carps's published baselines", "to do",
                 "by hand: the published results are not in this repository; tables/final_search_values.csv holds ours")
    return [next(c for c in section3 if c.name.startswith("Failures")), two, check_known_pattern(med_search, yahpo), four,
            check_ablations(med), check_test_metric_access(phase, runs), check_same_grid(runs)]
