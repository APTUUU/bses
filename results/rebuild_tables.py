"""Rebuild the result tables of the thesis from the stored results, and print the numbers of Chapter 5.

Usage:  python results/rebuild_tables.py [--figures] [--out results/rebuilt]

It calls the scripts in figures/ and post_hoc/population_tables.py and computes nothing itself. It reads results/raw,
results/inputs, post_hoc/short_trainings/out and post_hoc/population_check/out directly, so nothing has to be unpacked
first. Written to the output folder:
  supplementary/       the tables of results/tables, built again. Each one is compared with the stored file.
  appendix_tables/     the rows of the tables of the appendix (LaTeX)
  chapter_5.txt        the numbers of Tables 5.2 to 5.6 and 5.8 and the mean ranks of Section 5.2
  figures/             with --figures: the figures that show data. The font can differ (see figures/README.md).
  runs.pkl             the reduced runs, kept so that a second call is faster
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES, RAW, INPUTS, STORED = ROOT / "figures", ROOT / "results" / "raw", ROOT / "results" / "inputs", ROOT / "results" / "tables"
sys.path.insert(0, str(FIGURES))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import make_appendix as ma  # noqa: E402
import results_data as rd  # noqa: E402

TEST, SHORT, GPT = INPUTS / "test", ROOT / "post_hoc" / "short_trainings" / "out", RAW / "gpt"
POPULATION = ROOT / "post_hoc" / "population_check" / "out"
SOURCES = dict(support=ROOT / "post_hoc" / "out", dev=INPUTS / "development_selection", test=TEST, short=SHORT,
               carps=INPUTS / "comparison_with_carps.csv", gpt=INPUTS / "gpt", gpt_runs=GPT / "o1", gpt_repo=ROOT, repo=ROOT,
               parallel=INPUTS / "parallel")
APPENDIX = [("task_list",), ("results", 50), ("results", 10), ("settings",), ("other_tasks", "development"),
            ("other_tasks", "prototype"), ("shared",), ("checks",), ("pairs",), ("test_metric",), ("ended",), ("short",),
            ("bayes",), ("targets",), ("published",), ("gpt",), ("gpt_timing",), ("stories",), ("parallel",), ("versions",),
            ("sources",)]


def content(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def compare(new: Path, old: Path) -> int:
    """Compare each rebuilt file with the stored file of the same name. Returns the number of files that differ or are
    not there."""
    different = 0
    for f in sorted(p for p in old.rglob("*") if p.is_file() and p.name != "README.txt"):
        g = new / f.relative_to(old)
        state = "NOT BUILT" if not g.exists() else "identical" if content(f) == content(g) else "DIFFERENT"
        different += state != "identical"
        print(f"  {state:15s}{f.relative_to(old)}")
    return different


def chapter_5(res: rd.Results) -> str:
    out = []

    def add(title, table):
        out.append(f"{title}\n{table.to_string() if hasattr(table, 'to_string') else table}\n")
    med = res.medians(50)
    columns = ["better", "worse", "equal", "effect", "p", "p_holm"]
    add("Table 5.2: BSES against the baselines at 50 FFE", rd.paired_family(med, rd.BASELINES)[columns])
    for budget in (10, 50):
        add(f"Section 5.2: mean ranks at {budget} FFE", rd.rank_test(res.medians(budget))[0].round(2))
    cost = {m: rd.cost_to_reach(res, "bses", m) for m in rd.BASELINES}
    add("Table 5.3: tasks on which BSES reaches the final regret of the baseline, and the median cost",
        pd.DataFrame({m: {"tasks": int(np.isfinite(c).sum()), "median cost": c.median()} for m, c in cost.items()}).T)
    add("Table 5.4: median regret in the five domains", med[rd.MAIN].groupby(res.domains).median())
    add("Table 5.5: BSES against the versions without one part", rd.paired_family(med, rd.PARTS)[columns])
    add("Table 5.6: activity of the parts", rd.part_table(res))
    own = pd.DataFrame([{"method": m, "seconds": r["optimizer_s"]} for (m, _, _), r in res.runs.items()])
    add("Table 5.8: optimizer time per run in seconds", own.groupby("method").seconds.agg(["median", "mean", "max"]))
    return "\n".join(out)


def draw(res: rd.Results, a: ma.Appendix, out: Path) -> None:
    import fig_discussion as fd
    import fig_results as fr
    import short_trainings as st
    for name, fig in fr.figures(res, pd.read_csv(TEST / "tables" / "rl_interquartile_mean.csv"),
                                pd.read_csv(TEST / "exploratory" / "tables" / "bayes_all_rope_widths.csv")):
        fig.savefig(out / f"{name}.pdf")
    selection = st.parts_per_task(st.parts_per_run(SHORT, res), "selection").bses
    fd.selection_figure(st.ranking_quality(SHORT, res.tasks), selection, st.lost_tasks(res.medians(rd.B))).savefig(
        out / "fig_dis_selection.pdf")
    list(a.curves())
    runs, check = GPT / "o1", GPT / "o1" / "reliability"
    for script, *args in (("fig_background.py", out), ("fig_intro.py", check, out),
                          ("fig_run.py", runs / "bses" / "o1__tinystories_gpt" / "seed1", out / "fig_run.pdf"),
                          ("fig_gpt.py", runs, GPT / "t1" / "rows.jsonl", check, out), ("fig_par.py", runs, INPUTS / "parallel", out)):
        subprocess.run([sys.executable, str(FIGURES / script), *map(str, args)], check=True)
    print("figures:", len(list(out.glob("*.pdf"))))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "rebuilt")
    args = ap.parse_args()
    folders = {k: args.out / k for k in ("supplementary", "appendix_tables", "figures")}
    for f in folders.values():
        f.mkdir(parents=True, exist_ok=True)
    tasks = pd.read_csv(TEST / "tables" / "task_portfolio.csv").iloc[:, 0].tolist()
    res = rd.Results(rd.load_runs(RAW, args.out / "runs.pkl"), INPUTS / "scores" / "test", tasks)
    print(f"{len(res.runs)} test runs read")
    text = chapter_5(res)
    (args.out / "chapter_5.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    a = ma.Appendix(res, folders["appendix_tables"], folders["figures"], SOURCES)
    for name, *arguments in APPENDIX:
        getattr(a, name)(*arguments)
    print("tables of the appendix:", len(list(folders["appendix_tables"].glob("*.tex"))))
    a.supplementary(folders["supplementary"])
    tables = folders["supplementary"] / "tables"
    print("\nTable C.6:", flush=True)
    subprocess.run([sys.executable, str(ROOT / "post_hoc" / "population_tables.py"), str(POPULATION), str(tables / "tasks.csv"), str(tables)],
                   check=True)
    print("\nThe rebuilt tables against results/tables:")
    different = compare(folders["supplementary"], STORED)
    if args.figures:
        draw(res, a, folders["figures"])
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
