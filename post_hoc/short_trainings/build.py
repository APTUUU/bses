"""Builds every output of the short-trainings measurement from the stored runs and the answers of ask.py.

POST HOC. Usage: .venv-main/bin/python -m post_hoc.short_trainings.build
Writes out/ (see README.md). The checks are computed first; if one fails, only checks.json is written and the script stops.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from post_hoc.short_trainings.plan import (HERE, NOISY, RESULTS, ROOT, SEEDS, WORK, bses_levels, entries, items_of, logged,
                                                noiseless_configs, read_plan, read_rows, slug)

import numpy as np
import pandas as pd

from analysis import collect, guard, metrics, parallel, scores
from analysis.collect import config_key
from post_hoc.short_trainings import rules, verify
from post_hoc.short_trainings.ask import ANSWERS, digest
from post_hoc.short_trainings.verify import CheckFailed

OUT = HERE / "out"
QUANTITIES = ("search_part", "final_regret", "selection_part", "best_highest_fidelity", "best_highest_fidelity_share", "n_candidates",
              "n_full_training")
EXPECTED = {"per_method": {"bses": 220065, "hyperband": 148578, "dehb": 183221, "smac_mf": 147645}, "pairs": 645391}
LABELS = {"bses": "BSES", "hyperband": "Hyperband", "dehb": "DEHB", "smac_mf": "SMAC with Hyperband"}


# ---- answers ------------------------------------------------------------------------------------------------------

def read_answers(task_id: str, kind: str, asked: list, folder: Path = ANSWERS) -> list[float]:
    """The values of a task in the order of the questions. Stops if a question has no answer, or an answer belongs to other questions."""
    out, errors = [None] * len(asked), {}
    for f in sorted(folder.glob(f"{kind}__{slug(task_id)}__*.json.gz")):
        a = json.loads(gzip.decompress(f.read_bytes()))
        j = a["job"]
        if j["task_id"] != task_id or digest(asked[j["start"]:j["stop"]]) != j["sha256"] or len(a["values"]) != j["stop"] - j["start"]:
            raise CheckFailed(f"{f.name} does not answer the questions of the plan")
        out[j["start"]:j["stop"]] = a["values"]
        errors |= a.get("errors") or {}
    missing = [i for i, v in enumerate(out) if v is None]
    if missing or errors:
        raise CheckFailed(f"{task_id}, {kind}: {len(missing)} questions without a value; errors: {dict(list(errors.items())[:3])}")
    return out


def main_values(cand: dict[str, dict], known: dict[str, float], known_source: str, new: list[tuple[dict, float]]) -> dict[str, tuple[float, str]]:
    """Part B, 3: every candidate's main value at full fidelity and where it comes from. A known value is always the one used."""
    asked = {config_key(c): v for c, v in new}
    out = {}
    for k in cand:
        if k in known:
            out[k] = (known[k], known_source)
        elif k in asked:
            out[k] = (asked[k], "new")
        else:
            raise CheckFailed(f"no main value for {k}")
    return out


# ---- one task -----------------------------------------------------------------------------------------------------

def part_a(entry: dict, p: dict, search: np.ndarray, main: np.ndarray) -> dict:
    """search: configurations x levels, lowest level first; main: the main value at full fidelity."""
    levels = p["levels"]
    row = {"task_id": entry["id"], "benchmark": entry["benchmark"], "n_configs": len(main), "n_levels": len(levels)}
    for lv in range(4):
        row[f"fidelity_level{lv}"] = dict((n, float(f)) for n, f in levels).get(lv)
    variants = [("", main)] + ([("_search_loss", search[:, -1])] if entry["benchmark"] in NOISY else [])
    for name, target in [("", main), ("_search_loss", None)]:
        target = dict(variants).get(name)
        taus = {} if target is None else {n: rules.tau_b(search[:, i], target) for i, (n, _) in enumerate(levels[:-1])}
        for lv in range(3):
            row[f"tau_level{lv}{name}"] = taus.get(lv)
        row[f"tau_lowest{name}"] = taus.get(levels[0][0])
        row[f"tau_below_full{name}"] = taus.get(levels[-2][0])
        ps = {} if target is None else rules.pass_share(search[:, 0], target)
        for q in ("n_good", "n_passing", "pass_share"):
            row[f"{q}{name}"] = ps.get(q)
    return row


def one_task(entry: dict, best: float, worst: float, final: dict[str, list[float]]) -> dict:
    """Everything of one task. final: method -> final regret of the 20 seeds, from the main analysis."""
    task, bench, full_f = entry["id"], entry["benchmark"], float(entry["fidelity_max"])
    p = read_plan(task)
    if [list(x) for x in bses_levels(entry)] != p["levels"]:
        raise CheckFailed(f"{task}: the levels are not those of the plan")
    cand, full, low, _ = logged(entry, float(p["levels"][0][1]))
    asked = items_of(p)
    values = read_answers(task, "search", asked)
    n, n_lv = len(p["random"]), len(p["levels"])
    search = np.asarray(values[:n * n_lv], dtype=float).reshape(n, n_lv)
    check: dict = {}
    if bench == "hpo_rl_bench":
        stored = json.loads((RESULTS / "test" / "scores" / f"{slug(task)}.json").read_text())["rows"]
        known, source, new = {config_key(r["config"]): r["score"] for r in stored}, "stored score", []
        main = np.asarray([known[config_key(c)] for c in p["random"]])
        s = {config_key(r["config"]): r["search"] for r in stored}
        check["grid_search_value_max_difference"] = float(max(abs(s[config_key(c)] - v) for c, v in zip(p["random"], search[:, -1])))
    elif bench == "bolt":
        stored = json.loads((RESULTS / "test" / "scores" / f"{slug(task)}.json").read_text())
        known, source = {config_key(c): v for c, v in zip(stored["configs"], stored["values"], strict=True)}, "stored score"
        nl = read_answers(task, "noiseless", noiseless_configs(p))
        main = np.asarray(nl[:n], dtype=float)
        new = list(zip(p["new"], nl[n:n + len(p["new"])], strict=True))
    else:
        known, source, main = full, "logged", search[:, -1]
        a = n * n_lv
        b = a + len(p["new"])
        c = b + len(p["check_full"])
        new = list(zip(p["new"], values[a:b], strict=True))
        for name, rows, got in (("full", p["check_full"], values[b:c]), ("lowest", p["check_low"], values[c:])):
            table = full if name == "full" else low
            d = [abs(v - table[config_key(cfg)]) for (cfg, _), v in zip(rows, got, strict=True)]
            check[f"again_{name}"] = {"n": len(d), "max_difference": float(max(d)), "n_bit_equal": sum(x == 0 for x in d)}

    # part A
    ids = [rules.config_id(config_key(c)) for c in p["random"]]
    rv = pd.DataFrame({"task_id": task, "config_id": np.repeat(ids, n_lv), "fidelity": np.tile([float(f) for _, f in p["levels"]], n),
                       "search_loss": search.ravel(), "main_value": np.nan})
    rv.loc[n_lv - 1::n_lv, "main_value"] = main
    rc = pd.DataFrame({"task_id": task, "config_id": ids, "config": [config_key(c) for c in p["random"]]})
    summary = part_a(entry, p, search, main)

    # part B
    mv = main_values(cand, known, source, new)
    cid = {k: rules.config_id(k) for k in cand}
    if len(set(cid.values())) != len(cand):
        raise CheckFailed(f"{task}: two configurations share a config_id")
    rows, parts, per_method = [], [], {}
    for method in rules.METHODS:
        per_method[method] = 0
        for seed in SEEDS:
            c = rules.candidates(((config_key(r["config"]), r["fidelity"], r["cum_cost"]) for r in read_rows(method, task, seed)), full_f)
            t = pd.DataFrame({"method_id": method, "task_id": task, "seed": seed, "config_id": [cid[k] for k in c],
                              "first_cost": [x["first_cost"] for x in c.values()], "highest_fidelity": [x["highest_fidelity"] for x in c.values()],
                              "full_in_run": [x["full_in_run"] for x in c.values()], "main_value_full": [mv[k][0] for k in c],
                              "source": [mv[k][1] for k in c]})
            t.insert(8, "regret_full", rules.regret(t["main_value_full"], best, worst))
            rows.append(t)
            per_method[method] += len(t)
            s = rules.split(t["regret_full"], t["highest_fidelity"], final[method][seed])
            parts.append({"method_id": method, "task_id": task, "seed": seed, "search_part": s["search_part"], "final_regret": s["final_regret"],
                          "selection_part": s["selection_part"], "best_highest_fidelity": s["best_highest_fidelity"],
                          "best_highest_fidelity_share": s["best_highest_fidelity"] / full_f, "n_candidates": len(t),
                          "n_full_training": int(t["full_in_run"].sum()), "n_best": s["n_best"],
                          "n_regret_below_0": int((t["regret_full"] < 0).sum()), "n_regret_above_1": int((t["regret_full"] > 1).sum())})
    parts_t = pd.DataFrame(parts)
    for method, g in parts_t.groupby("method_id", sort=False):
        for q in QUANTITIES:
            summary[f"{method}_{q}_median"] = float(np.median(g[q]))
    v = np.asarray([x for x, _ in mv.values()])
    check |= {"pairs": len(cand), "per_method": per_method, "sources": pd.Series([s for _, s in mv.values()]).value_counts().to_dict(),
              "pairs_regret_below_0": int((v < best).sum()), "pairs_regret_above_1": int((v > worst).sum()),
              "lowest_regret_of_a_pair": float(rules.regret(v.min(), best, worst)),
              "random_regret_below_0": int((main < best).sum())}
    return {"task_id": task, "summary": summary, "check": check, "parts": parts_t, "random_values": rv.to_csv(index=False, header=False),
            "random_configs": rc.to_csv(index=False, header=False), "candidates": pd.concat(rows).to_csv(index=False, header=False)}


# ---- main analysis ------------------------------------------------------------------------------------------------

def main_analysis(task_entries: dict[str, dict]) -> tuple[pd.DataFrame, dict, dict]:
    """The bounds of the main analysis (all 14 methods), and the final regret and its medians for the four methods."""
    from experiments import manifest

    def refuse(todo):
        raise CheckFailed(f"scoring values are missing for {sorted(todo)}")

    jobs = manifest.read("test")
    runs = collect.load_runs(RESULTS, "test", jobs, task_entries)
    if len(runs) != 13160 or not runs["status"].isin(["ok", "exhausted"]).all() or any(runs["problems"].map(len)):
        raise CheckFailed("the stored runs are not the 13,160 finished runs of the main analysis")
    sc = scores.collect_scores(RESULTS, "test", runs, task_entries, rules.BUDGET, ask=refuse)
    bounds = metrics.bounds_table(runs, sc, "primary")
    four = runs[runs["method_id"].isin(rules.METHODS)]
    reg = metrics.Regrets(four, bounds, sc, "primary", rules.BUDGET)
    final = {t: {m: reg.run_values(m, [t], rules.BUDGET)[:, 0].tolist() for m in rules.METHODS} for t in task_entries}
    return bounds, final, reg.medians(rules.BUDGET)


def scores_state() -> str:
    h = hashlib.sha256()
    for f in sorted((RESULTS / "test" / "scores").iterdir()):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def run_checks(res: list[dict], medians: pd.DataFrame, parts: pd.DataFrame) -> dict:
    checks: dict = {}
    det = {r["task_id"]: r["check"] for r in res if "again_full" in r["check"]}
    largest = max(max(c["again_full"]["max_difference"], c["again_lowest"]["max_difference"]) for c in det.values())
    again = [c[x] for c in det.values() for x in ("again_full", "again_lowest")]
    checks["1_logged_values_again"] = {
        "passed": len(det) == 39 and largest <= 1e-9, "tasks": len(det), "queries_full": sum(c["again_full"]["n"] for c in det.values()),
        "queries_lowest": sum(c["again_lowest"]["n"] for c in det.values()), "bit_equal": sum(a["n_bit_equal"] for a in again),
        "largest_difference": largest, "limit": 1e-9,
        "per_task": {t: {k: c[k] for k in ("again_full", "again_lowest")} for t, c in det.items()}}
    stored = pd.read_csv(ROOT / "paper_assets" / "test" / "tables" / "regret_medians_budget_50.csv", index_col="task_id",
                         float_precision="round_trip")[list(LABELS.values())]
    own = medians.rename(columns=LABELS).loc[stored.index, stored.columns]
    from_parts = parts.pivot_table(index="task_id", columns="method_id", values="final_regret", aggfunc="median").rename(columns=LABELS)
    diff = max(float((own - stored).abs().max().max()), float((from_parts.loc[stored.index, stored.columns] - stored).abs().max().max()))
    checks["2_final_regret_medians"] = {"passed": len(stored) == 47 and bool((own == stored).all().all()) and diff == 0.0,
                                        "tasks": len(stored), "methods": len(stored.columns), "largest_difference": diff}
    low = float(parts["selection_part"].min())
    checks["3_selection_part"] = {"passed": low >= -1e-12, "runs": len(parts), "lowest": low, "limit": -1e-12}
    archive = json.loads((WORK / "archive_counts.json").read_text())
    per_method = {m: sum(r["check"]["per_method"][m] for r in res) for m in rules.METHODS}
    pairs = sum(r["check"]["pairs"] for r in res)
    checks["4_counts"] = {
        "passed": per_method == archive["candidates_per_method"] == EXPECTED["per_method"] and pairs == EXPECTED["pairs"]
        == archive["different_task_configuration_pairs"] and all(archive["archive_sha256_ok"].values()),
        "candidates_per_method": per_method, "different_pairs": pairs, "independent_count_from_archives": archive, "expected": EXPECTED}
    tests = json.loads((WORK / "pytest.json").read_text())
    checks["5_pytest"] = {**tests, "passed": tests["n_failed"] == 0 and tests["n_passed"] > 0}
    return checks


def write_gz(name: str, header: str, pieces: list[str]) -> None:
    (OUT / name).write_bytes(gzip.compress((header + "\n" + "".join(pieces)).encode(), 6, mtime=0))


def main() -> None:
    guard.check("test")
    verified = verify.main()  # every value is there, and BoLT's stored and repeated values agree; stops before any result otherwise
    task_entries = entries()
    before = scores_state()
    bounds, final, medians = main_analysis(task_entries)
    res = parallel.starmap(one_task, [(e, float(bounds.loc[t, "best"]), float(bounds.loc[t, "worst"]), final[t]) for t, e in task_entries.items()])
    if scores_state() != before:
        raise CheckFailed("a stored scoring file changed")
    parts = pd.concat([r["parts"] for r in res], ignore_index=True)
    parts["method_id"] = pd.Categorical(parts["method_id"], rules.METHODS)
    parts = parts.sort_values("method_id", kind="stable").astype({"method_id": str}).reset_index(drop=True)
    checks = run_checks(res, medians, parts)
    c = {r["task_id"]: r["check"] for r in res}
    checks["other_facts"] = {
        "candidates_of_runs_with_regret_below_0": int(parts["n_regret_below_0"].sum()),
        "candidates_of_runs_with_regret_above_1": int(parts["n_regret_above_1"].sum()),
        "pairs_with_regret_below_0": {t: x["pairs_regret_below_0"] for t, x in c.items() if x["pairs_regret_below_0"]},
        "pairs_with_regret_above_1": {t: x["pairs_regret_above_1"] for t, x in c.items() if x["pairs_regret_above_1"]},
        "lowest_regret_of_a_pair": {t: x["lowest_regret_of_a_pair"] for t, x in c.items() if x["lowest_regret_of_a_pair"] < 0},
        "random_configurations_with_regret_below_0": {t: x["random_regret_below_0"] for t, x in c.items() if x["random_regret_below_0"]},
        "runs_with_a_negative_search_part": int((parts["search_part"] < 0).sum()),
        "runs_with_several_best_candidates": {m: int((parts.loc[parts["method_id"] == m, "n_best"] > 1).sum()) for m in rules.METHODS},
        "source_of_the_pairs": pd.DataFrame([x["sources"] for x in c.values()]).sum().astype(int).to_dict(),
        "bolt_stored_values_again": verified["bolt_stored_against_repeated"], "returned_values": verified["returned_values"],
        "hpo_rl_bench_grid_search_value_max_difference": {t: x["grid_search_value_max_difference"] for t, x in c.items()
                                                          if "grid_search_value_max_difference" in x},
        "tasks_with_an_undefined_tau": [r["task_id"] for r in res if any(k.startswith("tau_") and isinstance(v, float) and np.isnan(v)
                                                                       for k, v in r["summary"].items())]}
    OUT.mkdir(exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1) + "\n")
    failed = [k for k, v in checks.items() if v.get("passed") is False]
    for k, v in checks.items():
        print(k, v.get("passed", ""), {a: b for a, b in v.items() if not isinstance(b, dict)}, flush=True)
    if failed:
        raise CheckFailed(f"failed: {failed}; only checks.json was written")
    write_gz("random_values.csv.gz", "task_id,config_id,fidelity,search_loss,main_value", [r["random_values"] for r in res])
    write_gz("random_configs.csv.gz", "task_id,config_id,config", [r["random_configs"] for r in res])
    write_gz("candidates.csv.gz", "method_id,task_id,seed,config_id,first_cost,highest_fidelity,full_in_run,main_value_full,regret_full,source",
             [r["candidates"] for r in res])
    parts.to_csv(OUT / "parts_per_run.csv", index=False)
    summary = pd.DataFrame([r["summary"] for r in res])
    summary.to_csv(OUT / "summary_per_task.csv", index=False)
    from post_hoc.short_trainings.report import write_report

    write_report(summary, parts, checks)


if __name__ == "__main__":
    main()
