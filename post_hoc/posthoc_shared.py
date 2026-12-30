"""Protocol sections 4, 5 and 6 repeated without the test tasks that share a data set with an earlier task.

POST HOC: decided after the test results were read.

Usage: .venv-main/bin/python post_hoc/posthoc_shared.py   (after dataset_map.py)
Uses analysis/ unchanged: `analysis.run.comparisons` (the function behind the main analysis and its check without two tasks, "D-c"), which calls
`stats.paired_family` and `stats.rank_test`. Input: the per-task medians of the test analysis at full precision
(paper_assets/test/tables/regret_medians_budget_{10,50}.csv). First the main analysis and the D-c check are computed again;
the script stops if a number differs from the stored tables.

As in the protocol, the paired tests of sections 4 and 5 are at budget 50 and section 6 is at budgets 10 and 50. The task text
asks for "sections 4, 5 and 6 at both budgets", so the paired tests are also given at budget 10, in files of their own
(`*_budget_10_not_in_protocol.csv`): the protocol has no such tests, not even in the main analysis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import guard, run, stats
from analysis.phases import ABLATIONS, BASELINES, PHASES
from post_hoc.common import OUT, ROOT

LABEL = "post hoc, decided after the test results were read"
TABLES = ROOT / "paper_assets" / "test" / "tables"
EXPECTED = {"a": {"tasks": 41, "largest Holm p of the six": 0.0075, "smac_mf": 0.271, "tpe": 0.622},
            "b": {"tasks": 33, "largest Holm p of the six": 0.0183, "smac_mf": 0.527, "tpe": 0.655}}


def read(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv", float_precision="round_trip", **kw)


def rank_rows(res: dict, labels: dict) -> pd.DataFrame:
    """The same table as in analysis.run (friedman_nemenyi)."""
    return pd.DataFrame([{"budget": b, "method": labels[m], "mean rank": r, "p Friedman": t.p_friedman, "critical difference": t.cd,
                          "different from": ", ".join(labels[x] for x in t.different.columns[t.different.loc[m]]) or "none"}
                         for b, t in res["ranks"].items() for m, r in t.mean_ranks.items()])


def same(name: str, new: pd.DataFrame, index: str | None) -> None:
    old = read(name, index_col=index)
    pd.testing.assert_frame_equal(new, old, check_exact=False, rtol=1e-12, atol=1e-15, check_dtype=False, check_names=False)
    print(f"equal to the stored table: {name}")


def main() -> None:
    guard.check("test")
    labels = run.method_labels(PHASES["test"])
    ids = {v: k for k, v in labels.items()}
    med = {b: read(f"regret_medians_budget_{b}", index_col="task_id").rename(columns=ids) for b in (10, 50)}
    if len(med[50]) != 47 or list(med[10].index) != list(med[50].index):
        raise RuntimeError("the stored medians are not those of the 47 test tasks")

    full = run.comparisons(med[50], med[10])
    same("tests_baselines", run.pair_table(full["baselines"], labels), "BSES against")
    same("tests_ablations", run.pair_table(full["ablations"], labels), "BSES against")
    same("friedman_nemenyi", rank_rows(full, labels), None)
    keep = [t for t in med[50].index if t not in PHASES["test"].dc_tasks]
    dc = run.comparisons(med[50].loc[keep], med[10].loc[keep])
    for fam in ("baselines", "ablations"):
        same(f"sensitivity_dc_{fam}", run.pair_table(dc[fam], labels), "BSES against")

    shared = pd.read_csv(OUT / "shared_datasets.csv")
    drop = {"a": shared.loc[shared["shared_with_prototype"] == "yes", "test_task"].tolist(), "b": shared["test_task"].tolist()}
    what = {"a": "without the test tasks that share a data set with a prototype task",
            "b": "without the test tasks that share a data set with a prototype or development task"}
    md = [f"# Check for shared data sets ({LABEL})", "", "Functions of analysis/ unchanged; the main analysis and the D-c check "
          "came out equal to the stored tables first. Holm within each family (8 baselines, 5 ablations), as in the protocol.", ""]
    for k in ("a", "b"):
        if missing := set(drop[k]) - set(med[50].index):
            raise RuntimeError(f"unknown tasks {missing}")
        rest = [t for t in med[50].index if t not in drop[k]]
        big, small = med[50].loc[rest], med[10].loc[rest]
        res = run.comparisons(big, small)
        out = {"section4_baselines_budget_50": run.pair_table(res["baselines"], labels).reset_index(),
               "section5_ablations_budget_50": run.pair_table(res["ablations"], labels).reset_index(),
               "section6_friedman_nemenyi_budgets_10_50": rank_rows(res, labels),
               "against_main_analysis": run.differences(full, res, labels),
               "section4_baselines_budget_10_not_in_protocol":
                   run.pair_table(stats.paired_family(small, list(BASELINES)), labels).reset_index(),
               "section5_ablations_budget_10_not_in_protocol":
                   run.pair_table(stats.paired_family(small, list(ABLATIONS)), labels).reset_index()}
        md += [f"## ({k}) {what[k]}: {len(rest)} tasks", "", f"Left out ({len(drop[k])}): {', '.join(drop[k])}", ""]
        for name, t in out.items():
            t.insert(0, "label", LABEL)
            t.insert(1, "tasks", len(rest))
            t.to_csv(OUT / f"posthoc_{k}_{name}.csv", index=False)
            md += [f"### {name.replace('_', ' ')}", "", run.tables.markdown(t.drop(columns=["label", "tasks"])), ""]
        p = res["baselines"]["p_holm"]
        better = [m for m in BASELINES if res["baselines"].loc[m, "conclusion"] == "BSES better"]
        found = {"tasks": len(rest), "largest Holm p of the six": max(p[m] for m in better), "smac_mf": p["smac_mf"], "tpe": p["tpe"]}
        main_better = [m for m in BASELINES if full["baselines"].loc[m, "conclusion"] == "BSES better"]
        md += ["### Expected against found", "", "| quantity | expected | found |", "| --- | --- | --- |",
               *[f"| {q} | {EXPECTED[k][q]} | {v:.6g} |" for q, v in found.items()],
               f"| baselines beaten | the same six as in the main analysis | {len(better)}, "
               f"{'the same' if better == main_better else 'NOT the same'} |", ""]
        for q, v in found.items():
            digits = 0 if q == "tasks" else len(str(EXPECTED[k][q]).split(".")[1])
            print(k, q, "expected", EXPECTED[k][q], "found", round(float(v), 6), "OK" if round(float(v), digits) == EXPECTED[k][q] else "DIFFERS")
        print(k, "beaten:", [labels[m] for m in better], "same as main:", better == main_better)
        ch = out["against_main_analysis"]
        print(k, "results that change side:", ch.loc[ch["changes side"], "test"].tolist())
    (OUT / "posthoc_report.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
