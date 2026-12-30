"""report.md: at most two pages, facts only (POST HOC). Called by build.py."""
from __future__ import annotations

import gzip
import json

import pandas as pd

from post_hoc.short_trainings import rules
from post_hoc.short_trainings.ask import ANSWERS
from post_hoc.short_trainings.plan import HERE, ROOT, WORK

EIGHT = ("yahpo/rbv2_aknn/4541/trainsize", "yahpo/rbv2_aknn/40996/trainsize", "yahpo/rbv2_svm/41164/trainsize", "pd1/imagenet_resnet_512",
         "jahs_bench_201/fashion_mnist", "bolt/qwen3_8b_lora/model_size", "hpo_rl_bench/SAC/Ant-v2", "hpo_rl_bench/SAC/Pendulum-v0")
OTHERS = "median of the other 39 tasks"
SHORT = {"bses": "BSES", "hyperband": "HB", "dehb": "DEHB", "smac_mf": "SMAC-HB"}
MAIN_PACKAGES = ("carps", "configspace", "yahpo-gym", "onnxruntime", "mf-prior-bench", "numpy", "scipy", "pandas")
SERVER_PACKAGES = {"bolt": ("bolt-bench", "torch"), "jahs_bench_201": ("jahs-bench", "xgboost")}


def num(v, column: str = "") -> str:
    if v is None or pd.isna(v):
        return "-"
    if "_n_" in column:  # a count, or a median of counts
        return f"{v:g}"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}" if v == 0 or abs(v) >= 0.001 else f"{v:.1e}"


def table(summary: pd.DataFrame, columns: dict[str, str]) -> list[str]:
    """The 8 tasks and the median over the other 39; a value that a task does not have is left out of its median."""
    s = summary.set_index("task_id")
    others = s.drop(index=list(EIGHT))
    if len(others) != 39:
        raise RuntimeError(f"{len(others)} other tasks")
    out = ["| task | " + " | ".join(columns.values()) + " |", "| --- |" + " ---: |" * len(columns)]
    out += [f"| {t.removeprefix('yahpo/')} | " + " | ".join(num(s.loc[t, c], c) for c in columns) + " |" for t in EIGHT]
    med = [pd.to_numeric(others[c]).median() for c in columns]
    return [*out, f"| **{OTHERS}** | " + " | ".join(num(v, c) for v, c in zip(med, columns)) + " |", ""]


def run_facts() -> dict:
    launches = [json.loads(x) for x in (WORK / "launches.jsonl").read_text().splitlines()]
    versions: dict[str, set] = {}
    for f in sorted(ANSWERS.glob("*.json.gz")):
        a = json.loads(gzip.decompress(f.read_bytes()))
        if a["job"]["kind"] != "search":
            continue
        for names, found in ((MAIN_PACKAGES, a["packages"]), (SERVER_PACKAGES.get(a["job"]["benchmark"], ()), a["packages_server"] or {})):
            for n in names:
                versions.setdefault(n, set()).add({k.replace("_", "-"): v for k, v in found.items()}.get(n))
    return {"launches": launches, "versions": {k: sorted(map(str, v)) for k, v in versions.items()}}


def verdict(check: dict) -> str:
    return "**Passed.**" if check["passed"] else "**FAILED.**"


def write_report(summary: pd.DataFrame, parts: pd.DataFrame, checks: dict) -> None:
    from experiments import history

    facts = run_facts()
    commit = (history.commit_or_none(ROOT) or "")[:7] or "an unknown commit (no Git repository)"
    jobs = [j for run in facts["launches"] for j in run["jobs"]]
    ok = [j for j in jobs if j["status"] == "ok"]
    n_search = sum(j["stop"] - j["start"] for j in ok if j["kind"] == "search")
    n_noiseless = sum(j["stop"] - j["start"] for j in ok if j["kind"] == "noiseless")
    seconds = sum(j["total_s"] or 0 for j in ok)
    c = {k.split("_")[0]: v for k, v in checks.items()}
    o = checks["other_facts"]
    n_pairs, n_cand = c["4"]["different_pairs"], sum(c["4"]["candidates_per_method"].values())
    md = ["# Short trainings and rejected candidates", "",
          "**Post hoc: chosen after the test results were known.** Definitions: docs/protocols/short_trainings.md, written before any value was "
          "computed. All 47 test tasks. No optimizer was run.", "",
          f"- **Commits:** values asked for at {', '.join(sorted({r['commit'][:7] for r in facts['launches']}))}, outputs built at {commit}. **Versions:** "
          + ", ".join(f"{k} {'/'.join(v)}" for k, v in facts["versions"].items()) + ".",
          f"- **Queries:** {n_search + n_noiseless:,} ({n_search:,} search losses, {n_noiseless:,} noiseless BoLT values) in {len(ok)} jobs; failed jobs "
          f"{len(jobs) - len(ok)}, failed queries {sum(j['query_errors'] for j in ok)}. **Time:** {sum(r['wall_s'] for r in facts['launches']) / 60:.1f} minutes, "
          f"{seconds / 3600:.2f} hours of work in the search jobs.", "",
          "## Part A: quality of the short trainings", "",
          "tau = Kendall's tau-b between the search loss at a lower level and the main value at full fidelity, at the lowest level and at the level just below "
          "full. Pass share = share of the good configurations (best 5% at full fidelity) that are in the best third at the lowest level. SL = with the search "
          "loss at full fidelity in place of the main value (noisy tasks only; 5 of the other 39).", "",
          *table(summary, {"tau_lowest": "tau, lowest", "tau_below_full": "tau, below full", "pass_share": "pass share",
                           "tau_lowest_search_loss": "tau, lowest, SL", "tau_below_full_search_loss": "tau, below full, SL",
                           "pass_share_search_loss": "pass share, SL"}),
          "## Part B: rejected candidates", "",
          "Medians over the 20 seeds, budget 50. Search = lowest regret among all candidates of a run; final = regret of the run; selection = final - search (the "
          "median of the differences, not the difference of the medians). Highest fidelity = the highest that the run's best candidate reached, as a share of the "
          "task's maximum (BoLT model_size has two: 0 is the 4B model, 1 the 8B model). BSES:", "",
          *table(summary, {f"bses_{q}_median": n for q, n in (("search_part", "search"), ("final_regret", "final"), ("selection_part", "selection"),
                                                             ("best_highest_fidelity_share", "highest fidelity"), ("n_candidates", "candidates"),
                                                             ("n_full_training", "with full training"))}),
          "The other three methods (HB = Hyperband, SMAC-HB = SMAC with Hyperband):", "",
          *table(summary, {f"{m}_{q}_median": f"{SHORT[m]} {n}" for m in rules.METHODS[1:]
                           for q, n in (("search_part", "search"), ("final_regret", "final"), ("selection_part", "selection"))}),
          "## Checks", "",
          f"1. Logged values asked again, 39 deterministic tasks: {c['1']['queries_full']:,} at full fidelity and {c['1']['queries_lowest']:,} at the lowest level; "
          f"largest difference {c['1']['largest_difference']:.3g}, {c['1']['bit_equal']:,} equal bit for bit. {verdict(c['1'])}",
          f"2. Medians of the final regret against regret_medians_budget_50.csv, 4 methods, 47 tasks: largest difference {c['2']['largest_difference']:.3g}. "
          f"{verdict(c['2'])}",
          f"3. Lowest selection part over {c['3']['runs']:,} runs: {c['3']['lowest']:.3g}. {verdict(c['3'])}",
          "4. Candidates: " + ", ".join(f"{m} {v:,}" for m, v in c["4"]["candidates_per_method"].items()) + f"; different pairs {n_pairs:,}; the independent count "
          f"from the archives gives the same numbers. {verdict(c['4'])}",
          f"5. pytest: {c['5']['text']}. {verdict(c['5'])}", "",
          "## Further counts", "",
          f"- Regret below 0: {sum(o['pairs_with_regret_below_0'].values()):,} of {n_pairs:,} (task, configuration) pairs, on "
          f"{len(o['pairs_with_regret_below_0'])} tasks; {o['candidates_of_runs_with_regret_below_0']:,} of {n_cand:,} candidates of runs; lowest value "
          f"{min(o['lowest_regret_of_a_pair'].values(), default=0):.4g}. Runs with a negative search part: {o['runs_with_a_negative_search_part']:,} of "
          f"{len(parts):,}. Pairs with a regret above 1: {sum(o['pairs_with_regret_above_1'].values()):,}.",
          "- Source of the main value of the pairs: " + ", ".join(f"{k} {v:,}" for k, v in o["source_of_the_pairs"].items())
          + ". Runs (of 940 per method) in which several candidates share the lowest regret: "
          + ", ".join(f"{SHORT[m]} {v}" for m, v in o["runs_with_several_best_candidates"].items()) + ".",
          "- BoLT, stored noiseless values asked again in the container of the new ones, largest absolute difference: " + "; ".join(
              f"{t.split('/')[-1]} {x['max_difference']:.2g} in the score, {x['max_difference_in_regret']:.2g} in regret ({x['n']} values)"
              for t, x in o["bolt_stored_values_again"]["per_task"].items()) + ". The stored values are the ones used.",
          "- Returned values, equal to the independent recount: " + ", ".join(
              f"{b} {x['returned']:,}" for b, x in o["returned_values"]["per_benchmark"].items()) + "; missing "
          + ", failed ".join(str(sum(x[k] for x in o["returned_values"]["per_benchmark"].values())) for k in ("missing", "failed")) + ", not finite "
          + f"{sum(x['not_finite'] for x in o['returned_values']['per_benchmark'].values())}.",
          f"- Tasks with a tau-b that is not defined: {', '.join(o['tasks_with_an_undefined_tau']) or 'none'}.", "",
          "## Deviations and readings", "", *(HERE / "deviations.md").read_text().strip().splitlines(), ""]
    (HERE / "out" / "report.md").write_text("\n".join(md))
