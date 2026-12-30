"""The analysis of a phase: every figure and table of docs/protocols/test_phase.md, from the raw result files.

Usage: python -m analysis.run --phase pilot|dev|test [--results-root results] [--out paper_assets]

Writes <out>/<phase>/report.md, tables/ (CSV and LaTeX) and figures/ (PNG and PDF); the two folders are emptied first.
The test phase is refused until the protocol names the commit of this code (analysis/guard.py).

Order of the work: read the runs (collect.py), check them and stop if a check fails (checks.py, protocol section 3),
get the scoring values (scores.py; on Modal the first time, then stored in results/<phase>/scores/), compute the regrets
(metrics.py, section 2), then the comparisons of sections 4 to 10 (stats.py) and the figures. Failed runs count with regret
1, exhausted runs keep their last incumbent, and nothing is left out.
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import checks, collect, figures, guard, metrics, parallel, scores as scoring, stats, tables, development_check
from analysis.phases import (ABLATIONS, ALL, BASELINES, BOLT_PANEL, BSES, BUDGETS, DOMAIN_ORDER, MAIN, PHASES, Phase,
                             domain)

ROOT = Path(__file__).resolve().parents[1]
SMALL, B = BUDGETS


@dataclass
class Report:
    """Collects the report and writes tables and figures next to it."""

    out: Path
    lines: list[str] = field(default_factory=list)

    def add(self, *text: str) -> None:
        self.lines += [*text, ""]

    def table(self, name: str, df: pd.DataFrame, show: bool = True) -> pd.DataFrame:
        tables.write(df, self.out / "tables", name)
        self.add(tables.markdown(df) if show else f"Table: `tables/{name}.csv`")
        return df

    def figure(self, name: str) -> Path:
        self.add(f"![{name}](figures/{name}.png)")
        return self.out / "figures" / name

    def write(self) -> Path:
        p = self.out / "report.md"
        p.write_text("\n".join(self.lines))
        return p


# ---- pieces used by more than one section ---------------------------------------------------------------

def method_labels(phase: Phase) -> dict[str, str]:
    """Role -> name in figures and tables. Stand-ins of the dev phase say which setting they are."""
    from experiments.runner import load_methods

    all_labels = {m: s["label"] for m, s in load_methods()["methods"].items()}
    out = {}
    for method, role in phase.roles.items():
        out[role] = all_labels[role] if method == role else f"{all_labels[role]} [{method.removeprefix('bses_')}]"
    return out


def comparisons(med: pd.DataFrame, med_small: pd.DataFrame) -> dict:
    """Every test of sections 4, 5 and 6. med, med_small: per-task medians at B and at the small budget."""
    out: dict = {}
    if BSES in med:
        out["baselines"] = stats.paired_family(med, [m for m in BASELINES if m in med])
        present = [m for m in ABLATIONS if m in med]
        if present:
            out["ablations"] = stats.paired_family(med, present)
    if all(m in med for m in MAIN) and len(med) >= stats.MIN_TASKS_FRIEDMAN:
        out["ranks"] = {b: stats.rank_test(m[list(MAIN)]) for b, m in ((SMALL, med_small), (B, med))}
    return out


def pair_table(t: pd.DataFrame, labels: dict[str, str]) -> pd.DataFrame:
    """A Holm family as it goes into the paper."""
    out = t[["median_regret_bses", "median_regret_other", "median_difference", "tasks_better", "tasks_worse", "tasks_equal",
             "effect_size", "p_raw", "p_holm", "conclusion"]].copy()
    out.index = pd.Index([labels[m] for m in t.index], name="BSES against")
    return out


def differences(main: dict, other: dict, labels: dict[str, str]) -> pd.DataFrame:
    """Main analysis next to a sensitivity check, test by test: does a result change side of the 0.05 level?"""
    rows = []
    for fam in ("baselines", "ablations"):
        if fam in main and fam in other:
            for m in main[fam].index:
                a, c = main[fam].loc[m], other[fam].loc[m]
                rows.append({"test": f"Wilcoxon, BSES against {labels[m]}, budget {B:g}", "p main": a["p_holm"],
                             "p check": c["p_holm"], "effect main": a["effect_size"], "effect check": c["effect_size"],
                             "conclusion main": a["conclusion"], "conclusion check": c["conclusion"]})
    for b in main.get("ranks", {}):
        if "ranks" not in other:
            break
        a, c = main["ranks"][b], other["ranks"][b]
        rows.append({"test": f"Friedman, budget {b:g}", "p main": a.p_friedman, "p check": c.p_friedman, "effect main": np.nan,
                     "effect check": np.nan, "conclusion main": "rejected" if a.rejected else "not rejected",
                     "conclusion check": "rejected" if c.rejected else "not rejected"})
        for i, x in enumerate(MAIN):
            for y in MAIN[i + 1:]:
                u, v = bool(a.different.loc[x, y]), bool(c.different.loc[x, y])
                if u != v:  # only the pairs that change are listed
                    rows.append({"test": f"Nemenyi, {labels[x]} and {labels[y]}, budget {b:g}", "p main": np.nan,
                                 "p check": np.nan, "effect main": np.nan, "effect check": np.nan,
                                 "conclusion main": "different" if u else "no difference shown",
                                 "conclusion check": "different" if v else "no difference shown"})
    out = pd.DataFrame(rows)
    out["changes side"] = out["conclusion main"] != out["conclusion check"]
    return out


def domain_table(med: pd.DataFrame, domains: dict[str, list[str]], methods: list[str], labels: dict[str, str]) -> pd.DataFrame:
    """Final regret per domain: median over the domain's tasks of the per-task medians, and the mean rank among `methods`."""
    cols = {}
    for name in (*DOMAIN_ORDER, BOLT_PANEL):
        tasks = domains.get(name) or []
        if not tasks:
            continue
        m = stats.tie_round(med.loc[tasks, methods])
        cols[f"{name} ({len(tasks)}): median regret"] = m.median()
        cols[f"{name} ({len(tasks)}): mean rank"] = m.rank(axis=1).mean()
    out = pd.DataFrame(cols)
    out.index = pd.Index([labels[m] for m in out.index], name="method")
    return out


def rl_table(regrets: dict[str, metrics.Regrets], tasks: list[str], methods: list[str], reps: int) -> pd.DataFrame:
    keys = [(m, b, v) for b in BUDGETS for v in ("scoring value", "search value") for m in methods]
    values = [regrets["primary" if v == "scoring value" else "search"].run_values(m, tasks, b) for m, b, v in keys]
    res = parallel.starmap(stats.iqm_interval, [(v, reps) for v in values])
    return pd.DataFrame([{"method": m, "budget": b, "value": v, "iqm": r[0], "lower": r[1], "upper": r[2]}
                         for (m, b, v), r in zip(keys, res)])


# ---- the analysis ---------------------------------------------------------------------------------------

def analyse(phase: Phase, results_root: Path, out_root: Path, reps: int = stats.BOOTSTRAP_REPS) -> Path:
    from experiments import manifest
    from experiments.runner import load_tasks

    commit = guard.check(phase.name)
    out = Path(out_root) / phase.name
    for sub in ("tables", "figures"):
        shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").unlink(missing_ok=True)
    rep = Report(out)
    rep.add(f"# Analysis of the {phase.name} phase", )
    rep.add("Built by `python -m analysis.run --phase " + phase.name + "` as docs/protocols/test_phase.md says"
            + (f" (analysis code: commit {commit})." if commit else "."), *phase.notes)

    jobs = manifest.read(phase.name)
    entries = {t: e for t, (_, e) in load_tasks().items()}
    task_ids = list(dict.fromkeys(j["task_id"] for j in jobs))
    entries = {t: entries[t] for t in task_ids}
    labels = method_labels(phase)
    bses_id = next((m for m, r in phase.roles.items() if r == BSES), None)
    print(f"{phase.name}: reading {len(jobs)} runs", flush=True)
    all_runs = collect.load_runs(results_root, phase.name, jobs, entries, (bses_id, phase.example_tasks) if bses_id else None)
    extra, attempts = collect.unlisted_folders(results_root, phase.name, jobs)

    # section 3: nothing is compared if one of these fails
    section3 = checks.protocol_checks(phase, jobs, all_runs, extra)
    rep.add("## Checks before any comparison (protocol, section 3)")
    rep.table("checks", pd.DataFrame([{"check": c.name, "result": c.status, "detail": c.detail} for c in section3]))
    checks.stop_if_failed(section3)

    print("scoring values", flush=True)
    sc = scoring.collect_scores(results_root, phase.name, all_runs, entries, B)
    bad = scoring.search_value_mismatches(all_runs, entries, sc, B)
    if bad:
        raise scoring.ScoreError("a search value computed again is not the stored one:\n" + "\n".join(bad[:10]))

    # section 2: the bounds come from all runs of the phase, the regrets are computed for the methods with a role
    runs = all_runs[all_runs["method_id"].isin(phase.roles)].assign(method_id=lambda d: d["method_id"].map(phase.roles))
    order = {m: i for i, m in enumerate(ALL)}
    runs = runs.sort_values("method_id", key=lambda s: s.map(order), kind="stable")
    runs = runs.sort_values("task_id", key=lambda s: s.map({t: i for i, t in enumerate(task_ids)}), kind="stable")
    bounds = {r: metrics.bounds_table(all_runs, sc, r) for r in ("primary", "search")}
    reg = {r: metrics.Regrets(runs, bounds[r], sc, r, B) for r in ("primary", "search")}
    methods = [m for m in ALL if m in reg["primary"].methods]
    main = [m for m in MAIN if m in methods]
    variants = [m for m in ABLATIONS if m in methods]
    med = {(r, b): reg[r].medians(b)[methods] for r in reg for b in BUDGETS}
    primary, small = med["primary", B], med["primary", SMALL]
    curves = reg["primary"].median_curves()
    grid = reg["primary"].grid
    domains: dict[str, list[str]] = {}
    for t in task_ids:
        domains.setdefault(domain(entries[t]), []).append(t)
    domains[BOLT_PANEL] = [t for t in task_ids if entries[t]["benchmark"] == "bolt"]
    scored = [t for t in task_ids if entries[t]["benchmark"] in ("hpo_rl_bench", "bolt")]
    rl = [t for t in task_ids if entries[t]["benchmark"] == "hpo_rl_bench"]

    yahpo = [t for t in task_ids if entries[t]["benchmark"] == "yahpo"]
    review = checks.review_checks(phase, all_runs, primary, med["search", B], yahpo, section3)
    rep.add("## Numbers for the review of the results", "Only the first check stops the analysis.")
    rep.table("result_checks", pd.DataFrame([{"check": c.name, "result": c.status, "detail": "; ".join([c.detail, *c.problems[:5]])}
                                             for c in review]))

    # sections 4 to 6
    print("tests", flush=True)
    res = comparisons(primary, small)
    rep.add("## BSES against each baseline (section 4)", f"Budget {B:g}, {len(primary)} tasks. Two-sided Wilcoxon signed-rank "
            "tests over the per-task medians, Holm over this family. Differences are other minus BSES, so positive numbers and a "
            "positive effect size mean BSES is better.")
    if "baselines" in res:
        rep.table("tests_baselines", pair_table(res["baselines"], labels))
        figures.paired_comparison(res["baselines"], labels, rep.figure("bses_against_baselines"),
                                  f"BSES against each baseline at budget {B:g}, {len(primary)} tasks")
        rep.add("## Ablations (section 5)")
        if "ablations" in res:
            rep.table("tests_ablations", pair_table(res["ablations"], labels))
            figures.paired_comparison(res["ablations"], labels, rep.figure("ablations"),
                                      f"BSES against its ablations at budget {B:g}, {len(primary)} tasks")
    else:
        rep.add("Not shown: this phase has no BSES run.")
    rep.add("## Friedman and Nemenyi (section 6)")
    if "ranks" in res:
        rows = []
        for b, t in res["ranks"].items():
            rows += [{"budget": b, "method": labels[m], "mean rank": r, "p Friedman": t.p_friedman, "critical difference": t.cd,
                      "different from": ", ".join(labels[x] for x in t.different.columns[t.different.loc[m]]) or "none"}
                     for m, r in t.mean_ranks.items()]
            figures.critical_difference(t, b, labels, rep.figure(f"critical_difference_budget_{b:g}"))
        rep.table("friedman_nemenyi", pd.DataFrame(rows))
    else:
        rep.add(f"Not shown: it needs the 9 main methods and at least {stats.MIN_TASKS_FRIEDMAN} tasks.")

    # section 7
    n_seeds = runs["seed"].nunique()
    rep.add("## Reinforcement learning: interquartile mean (section 7)")
    if rl:
        print("bootstrap intervals", flush=True)
        t = rl_table(reg, rl, main, reps)
        exh = runs[(runs["status"] == "exhausted") & runs["task_id"].isin(rl)].groupby("method_id").size()
        note = (f"{len(rl)} tasks x {n_seeds} runs; 95% percentile intervals, stratified bootstrap, {reps:,} resamples, seed "
                f"{stats.BOOTSTRAP_SEED}. Filled: scoring value (primary); open: search value.\nThe regret saturates on these small "
                "grids at the full budget. Exhausted runs: "
                + (", ".join(f"{labels[m]} {n} of {len(rl) * n_seeds}" for m, n in exh.items()) or "none") + ".")
        figures.rl_iqm(t, labels, rep.figure("rl_interquartile_mean"), note)
        rep.table("rl_interquartile_mean", t.assign(method=t["method"].map(labels)))
        rep.add(note.replace("\n", " "))

    # section 8
    rep.add("## Results per domain (section 8)")
    note = ("Line: median over the domain's tasks of the per-task medians. Band: interquartile range over the tasks.")
    figures.regret_by_domain(curves, grid, domains, main, labels, rep.figure("regret_by_domain"), note)
    rep.add(f"Final regret at budget {B:g}. Mean ranks are among the {len(main)} main methods.")
    rep.table("domains_main", domain_table(primary, domains, main, labels))
    if variants:
        figures.regret_by_domain(curves, grid, domains, [BSES, *variants], labels, rep.figure("regret_by_domain_ablations"), note)
        rep.add(f"The ablations. Mean ranks are among BSES and its {len(variants)} variants.")
        rep.table("domains_ablations", domain_table(primary, domains, [BSES, *variants], labels))

    # section 9
    rep.add("## Descriptive results (section 9)", "### Mean rank over budget")
    ranks = metrics.rank_curves(curves, task_ids, main)
    figures.mean_rank_over_budget(ranks, grid, len(task_ids), labels, rep.figure("mean_rank_over_budget"))
    tables.write(ranks.rename(columns=labels).assign(budget=grid).set_index("budget"), out / "tables", "mean_rank_over_budget")
    if bses_id and phase.example_tasks:
        rep.add("### Behaviour of BSES on two example tasks")
        sel = runs[(runs["method_id"] == BSES) & runs["task_id"].isin(phase.example_tasks) & (runs["status"] != "failed")]
        beh = {t: [x for x in g["behaviour"] if isinstance(x, dict)] for t, g in sel.groupby("task_id")}
        figures.behaviour([t for t in phase.example_tasks if beh.get(t)], beh, B, rep.figure("behaviour"),
                          f"{n_seeds} runs per task. Top: thin lines are runs, the thick line is their median. Bottom: mean over the "
                          "runs; level 0 is the cheapest, the darkest is full fidelity.")
    if bses_id:
        rep.add("### BSES's own CPU time per run (seconds)",
                "Modal's process clock counts in steps of 0.01 s, so the shortest times are rounded.")
        c = runs[runs["method_id"] == BSES].groupby("task_id", sort=False)["bses_cpu_time_s"]
        cpu = pd.DataFrame({"median": c.median(), "mean": c.mean(), "max": c.max()})
        cpu.loc["all runs"] = runs.loc[runs["method_id"] == BSES, "bses_cpu_time_s"].agg(["median", "mean", "max"]).to_numpy()
        tables.write(cpu, out / "tables", "bses_cpu_time")
        rep.add(tables.markdown(cpu.loc[["all runs"]].rename_axis("tasks")))
    rep.add("### Test metric of the incumbent", f"Median over the runs that have an incumbent at budget {B:g}. "
            "rbv2, iaml and PD1 tasks store no test metric. LCBench: YAHPO stores no plain test accuracy, so this is the "
            "balanced one, while the search uses val_accuracy.")
    tm = scoring.test_metric_table(runs, entries, sc, B)
    if len(tm):
        tables.write(tm, out / "tables", "test_metric_long")
        wide = tm.pivot_table(index=["task_id", "metric", "better"], columns="method_id", values="median", sort=False)[methods]
        rep.table("test_metric", wide.rename(columns=labels).reset_index().set_index("task_id"))
        short = tm[tm["runs_with_incumbent"] < tm["runs"]]
        rep.add(f"Runs without an incumbent at budget {B:g}, left out of these medians: {int((short['runs'] - short['runs_with_incumbent']).sum())}.")
    rep.add("### Exhausted runs, failed runs, and runs without a full-fidelity value")
    exh = runs[runs["status"] == "exhausted"]
    rep.table("exhausted_runs", exh.assign(method=exh["method_id"].map(labels)).groupby(["method", "task_id"], sort=False).agg(
        runs=("seed", "size"), lowest_cost=("total_cost", "min"), highest_cost=("total_cost", "max")).reset_index())
    fail = runs[runs["status"] == "failed"]
    rep.add("Failed runs (counted with regret 1 at every budget):")
    rep.table("failed_runs", fail[["method_id", "task_id", "seed", "error"]].reset_index(drop=True))
    if attempts:
        rep.add("Earlier failed attempts of runs that were relaunched:")
        rep.table("failed_attempts", pd.DataFrame(attempts))
    wo = pd.DataFrame({f"budget {b:g}": reg["primary"].without_value(b) for b in BUDGETS}).loc[methods]
    wo.index = pd.Index([labels[m] for m in wo.index], name="method")
    rep.add(f"Runs without a full-fidelity value yet (regret 1), of {len(task_ids) * n_seeds} per method:")
    rep.table("runs_without_value", wo)

    # section 10
    rep.add("## Sensitivity checks (section 10)")
    if res:
        if phase.dc_tasks:
            keep = [t for t in task_ids if t not in phase.dc_tasks]
            dc = comparisons(primary.loc[keep], small.loc[keep])
            rep.add(f"### D-c: without {' and '.join(phase.dc_tasks)} ({len(keep)} tasks)")
            for fam in ("baselines", "ablations"):
                if fam in dc:
                    rep.table(f"sensitivity_dc_{fam}", pair_table(dc[fam], labels))
            rep.add("Next to the main analysis (of the Nemenyi pairs, only those that change are listed):")
            rep.table("sensitivity_dc_summary", differences(res, dc, labels))
        if scored and "baselines" in res:
            sv = {"baselines": comparisons(med["search", B], med["search", SMALL])["baselines"]}
            rep.add(f"### Search value on the {len(scored)} scored tasks too (section 4 repeated)")
            rep.table("sensitivity_search_baselines", pair_table(sv["baselines"], labels))
            rep.add("Next to the main analysis:")
            rep.table("sensitivity_search_summary", differences(res, sv, labels))
    else:
        rep.add("Not shown: there are no tests to repeat.")

    # tables behind the results, and the paper's descriptive tables
    rep.add("## More tables")
    for b in BUDGETS:
        rep.table(f"regret_medians_budget_{b:g}", med["primary", b].rename(columns=labels), show=False)
        rep.table(f"regret_medians_search_value_budget_{b:g}", med["search", b].rename(columns=labels), show=False)
    rep.table("regret_bounds", bounds["primary"].join(bounds["search"], rsuffix="_search_value_check"), show=False)
    final = {(t, m): [ch[-1][1] for ch in ([c for c in x if c[0] <= B] for x in g["changes"]) if ch]
             for (t, m), g in runs.groupby(["task_id", "method_id"], sort=False)}
    fv = pd.Series({k: float(np.median(v)) if v else np.nan for k, v in final.items()}).unstack()[methods].loc[task_ids]
    rep.table("final_search_values", fv.rename(columns=labels).rename_axis("task_id"), show=False)
    rep.table("task_portfolio", tables.task_portfolio(list(entries.values()), domain), show=False)
    rep.table("methods", tables.methods_table(phase.roles, labels), show=False)
    rep.add("### Compute")
    rep.table("compute", tables.compute_report(runs, jobs, labels))

    if phase.name == "dev":
        rep.add("## BSES's own settings on the development tasks")
        saved = Path(results_root) / "dev" / "selection"
        cmp, med6 = development_check.compare(all_runs, sc, B, saved)
        rep.add("The selection of the development phase computed again by this pipeline (its own rules, tie tolerance off), against the stored files:")
        rep.table("development_check", pd.DataFrame({"value": [str(v) for v in cmp.values()]}, index=pd.Index(cmp, name="comparison")))
        if not cmp["identical"]:
            raise RuntimeError(f"the selection of the development phase does not come out the same: {cmp}")
        from analysis import selection
        from experiments.runner import load_settings

        settings = {s: e["settings"] for s, e in load_settings().items()}
        h = selection.heatmap_table(med6, selection.mean_ranks(med6[list(settings)]), settings)
        rep.table("sensitivity_heatmap", h)
        selection.plot_heatmap(h, rep.figure("sensitivity_heatmap").with_suffix(".png"), len(med6))

    print("one figure per task", flush=True)
    rep.add("## One regret figure per task (appendix)", "`figures/tasks/`")
    args = []
    for t in task_ids:
        note = (f"Line: median over {n_seeds} runs; band: interquartile range over the runs. Bounds of the regret: "
                f"{bounds['primary'].loc[t, 'source']}.")
        if t in scored:
            note += " A curve can rise: the incumbent is chosen by its search value."
        args.append((t, {m: reg["primary"].curves[t, m] for m in methods}, grid, labels,
                     out / "figures" / "tasks" / t.replace("/", "__"), note))
    parallel.starmap(figures.regret_of_task, args)
    return rep.write()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", required=True, choices=sorted(PHASES))
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "paper_assets")
    args = ap.parse_args(argv)
    print(analyse(PHASES[args.phase], args.results_root, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
