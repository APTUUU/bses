"""Check 5's result, report.md and SHA256SUMS.txt of the population check (POST HOC).

Usage: .venv-main/bin/python -m post_hoc.population_check.report     (after analyse --run and recheck.py --out work/recheck.json)
Every number comes from out/, work/ and the run files; the deviations are the text of deviations.md.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

from analysis.tables import markdown
from experiments import history
from post_hoc.population_check import versions
from post_hoc.population_check.versions import PHASE

HERE = Path(__file__).resolve().parent
RULE_COMMIT = "3fac712"  # the version in which the rule and the readings were written down, before the first run
ROOT, OUT, WORK = HERE.parents[1], HERE / "out", HERE / "work"
NAMES = {"bses": "BSES", "pso": "PSO, default (40)", "de": "DE, default (30)", "pso_pop10": "PSO, population 10", "de_pop10": "DE, population 10",
         "random_search": "Random search", "hyperband": "Hyperband", "dehb": "DEHB", "smac_mf": "SMAC with Hyperband", "tpe": "TPE", "cmaes": "CMA-ES"}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def check_5(main: pd.DataFrame) -> dict:
    """The independent results against the analysis: counts exactly, the rest within 1e-12 (relative)."""
    again = json.loads((WORK / "recheck.json").read_text())
    worst, bad = 0.0, []
    for r in main.to_dict("records"):
        t = again["tests"][r["method"]]
        for k, v in t.items():
            gap = abs(r[k] - v) / max(abs(v), 1e-300) if v else abs(r[k])
            worst = max(worst, gap)
            if gap > (0 if k.startswith("tasks_") else 1e-12):
                bad.append(f"{r['method']} {k}: {r[k]} and {v}")
    return {"independent_results": again, "largest_relative_difference": worst, "problems": bad, "pass": not bad and set(again["tests"]) == set(main["method"])}


def named(t: pd.DataFrame) -> pd.DataFrame:
    return t.replace({c: NAMES for c in ("first", "second", "method") if c in t}).rename(columns=lambda c: c.replace("_", " "))


def build() -> None:
    main, pairs, ranks, outside = read("tests_main"), read("descriptive_counts"), read("mean_ranks"), read("regret_outside_bounds")
    checks = json.loads((OUT / "checks.json").read_text())
    checks["5_independent_recalculation"] = c5 = check_5(main)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    if not c5["pass"]:
        raise SystemExit(f"check 5 failed: {c5['problems']}")
    metas = [json.loads(p.read_text()) for m in versions.defaults(PHASE) for p in sorted((ROOT / "results" / PHASE / m).glob("*/seed*/meta.json"))]
    launches = [json.loads(x) for x in (WORK / "launches.jsonl").read_text().splitlines()]
    repro = json.loads((WORK / "reproduction.json").read_text())
    commits = Counter(m["code_commit"] for m in metas)
    versions_used = {p: sorted({m["packages"][p] for m in metas}) for p in ("nevergrad", "carps", "numpy", "scipy", "configspace", "yahpo_gym", "mf-prior-bench")}
    versions_used |= {p: sorted({m["packages_server"][p] for m in metas if p in (m.get("packages_server") or {})}) for p in ("jahs-bench", "bolt-bench")}
    if any(len(v) != 1 for v in versions_used.values()):
        raise SystemExit(f"a package has several versions, or none: {versions_used}")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    no_history = history.skipped(ROOT)
    tag = history.FROZEN_COMMIT if no_history else git("rev-parse", "v1.0-freeze^{commit}")
    c1, c2, c4, env = (checks[k] for k in ("1_status", "2_full_fidelity_and_random_start", "4_stored_medians_again", "environment_as_in_the_test_runs"))
    L = ["# Post hoc check: PSO and DE with a population of 10", "",
         "**Post hoc: this check was added after the test results were known.** It is reported whatever it shows, and it changes no result of docs/protocols/test_phase.md. Rule and readings: "
         "docs/protocols/population_check.md.", "",
         "## Main result", "", "Two-sided Wilcoxon signed-rank tests (zero differences split) over the 47 task medians at budget 50, Holm over these two tests. Regret, medians and tie rule: "
         "docs/protocols/test_phase.md, sections 2 and 4. A positive difference and a positive effect size mean that BSES is better.", ""]
    show = main.assign(method=main["method"].map(NAMES))
    L += [markdown(show[["method", "p_raw", "p_holm", "effect_size", "tasks_better", "tasks_worse", "tasks_equal", "median_regret_bses", "median_regret_other",
                         "median_difference", "conclusion"]].rename(columns={"method": "BSES against"})), ""]
    old = pd.read_csv(ROOT / "paper_assets" / "test" / "tables" / "tests_baselines.csv", float_precision="round_trip")
    old = old[old["BSES against"].isin(["PSO", "DE"])]
    L += ["For comparison, the stored main analysis with the default populations (Holm over 8 tests there, so only the raw p values compare directly):", "",
          markdown(old[["BSES against", "p_raw", "p_holm", "effect_size", "tasks_better", "tasks_worse", "tasks_equal", "median_regret_bses", "median_regret_other",
                        "median_difference", "conclusion"]]), "",
          "## Descriptive results, without tests", "", "### BSES against the new versions, both budgets", "",
          "Better, worse and equal are from the side of the first method; the difference is second minus first.", "", markdown(named(pairs[pairs["first"] == "bses"])), "",
          "### Each new version against its default version", "",
          "At budget 10 the two are equal by construction: a run has made 10 trainings, and these are the same random start.", "",
          markdown(named(pairs[pairs["first"] != "bses"])), "",
          "### Mean ranks of nine methods", "", "Rank 1 = lowest task median, ties get the average rank. Left: the new versions in place of the default ones. Right, for comparison: the same nine places with the "
          "default versions.", ""]
    wide = ranks.assign(place=ranks["method"].replace(versions.defaults(PHASE)), col=ranks["versions"] + ", " + ranks["tasks"] + ", budget " + ranks["budget"].astype(str))
    w = wide.pivot(index="place", columns="col", values="mean_rank")
    order = [f"{v}, {t}, budget {b}" for v in ("new", "default") for t in ("all", "deep learning") for b in (10, 50)]
    w = w[order].sort_values("new, all, budget 50")
    w.index = pd.Index([{"pso": "PSO", "de": "DE"}.get(m, NAMES[m]) for m in w.index], name="method")
    L += [markdown(w), "", "All = 47 tasks; deep learning = 23 tasks (LCBench 8, PD1 4, JAHS-Bench-201 3, BoLT 2, HPO-RL-Bench 6).", "",
          "### Regret outside the stored bounds", "", "The stored best and worst values were not changed, and such regrets are kept as they are.", "", markdown(named(outside)), "",
          "## Checks", "",
          f"1. **Status:** {', '.join(f'{k} {v}' for k, v in c1['counts'].items())}; together {c1['total']} of {c1['expected']}. Failed runs: {len(c1['failed_runs'])}.",
          f"2. **Full fidelity and random start:** {c2['runs_inspected']:,} runs with {c2['evaluations']:,} evaluations, all at full fidelity. In every run exactly the first 10 configurations are Nevergrad's random "
          "start, and they equal the first 10 of the stored default run of the same task and seed.",
          f"3. **Population:** the optimizer object reports 10 in all {checks['3_population_of_10']['runs_inspected']:,} runs.",
          f"4. **Stored medians again:** BSES, PSO and DE at both budgets, largest difference {max(c4['largest_difference'].values()):g}.",
          f"5. **Independent recalculation** (`recheck.py`, standard library only, from the archives): the same counts; largest relative difference of the other numbers {c5['largest_relative_difference']:.1e}.", "",
          f"**Reproduction test before the launch** (commit {repro['commit'][:12]}): with populations 40 and 30 the same code path gave {sum(r['equal'] for r in repro['comparison'])} of {len(repro['comparison'])} stored test "
          "runs of PSO and DE again exactly (5 tasks from 5 benchmarks, seeds 0 and 1; configurations, fidelities, costs, values and incumbents of every evaluation).", ""]
    bolt = checks["bolt_noiseless_values"]
    L += ["**BoLT, noiseless values of the new incumbents:** " + "; ".join(
        f"{t}: {b['incumbent_configurations']} configurations, {b['without_a_stored_value']} without a stored value"
        + (f", {b['asked_again']} stored ones asked for again, largest difference {b['largest_difference']:.1e} ({b['largest_difference_in_regret']:.1e} in regret)" if "asked_again" in b else "")
        for t, b in bolt.items()) + ".", "",
        "## Commits, versions and time", "",
        f"- Rule and readings: {RULE_COMMIT}, before the first run. Runs: "
        + ", ".join(f"{c} ({n} runs)" for c, n in commits.items()) + f". Frozen study code: v1.0-freeze, {tag}.",
        f"- Versions: Python {metas[0]['python'].split()[0]}, " + ", ".join(f"{p} {v[0]}" for p, v in versions_used.items())
        + ". In every run the packages, lock files and CPU settings equal those of the stored default run of the same task and seed." * env["pass"],
        "- CPU types: " + ", ".join(f"{k} ({v})" for k, v in sorted(env["cpu_types"].items(), key=lambda x: -x[1])) + ".",
        "- Launches: " + "; ".join(f"{x['jobs']} jobs, {x['back']} back in {x['seconds']:.0f} s" + (" (failed ones again)" if x.get("rerun_failed") else "") for x in launches if x["kind"] == "launch")
        + f". Job time {sum(m['process_wall_time_s'] for m in metas) / 3600:.2f} h.", "",
        "## Deviations and notes", "", (HERE / "deviations.md").read_text().strip(), "",
        "## Files", "", "| file | content |", "| --- | --- |",
        "| `population_check__pso_pop10.tar.gz`, `population_check__de_pop10.tar.gz` | every file of the 2 x 940 runs, packed like test__pso.tar.gz, plus population.json per run |",
        "| `regret_per_run.csv` | incumbent value and regret of every run at budgets 10 and 50: the two new versions, and BSES, PSO and DE for comparison |",
        "| `task_medians.csv` | task medians of the regret, nine stored methods and the two new versions, both budgets |",
        "| `tests_main.csv`, `descriptive_counts.csv` | the two tests; the counts and medians without tests |", "| `mean_ranks.csv` | the mean ranks |",
        "| `regret_outside_bounds.csv`, `checks.json` | runs outside the stored bounds; the checks with their numbers |", "| `SHA256SUMS.txt` | checksums of all files here |"]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    files = sorted(p for p in OUT.iterdir() if p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    build()
