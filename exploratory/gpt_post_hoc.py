"""GPT case study, post hoc (EXPLORATORY): fidelity use, rank changes against the learning rate, and mojibake in the training text.

Added **after the results of the GPT case study had been read**, so everything here is exploratory and post hoc.
It adds views and changes no output of the case study (docs/protocols/gpt_case_study.md, paper_assets/o1/); case_study/ is used only as a library and
stays as at the analysis commit 14c9cb2. No statistical test is made; every output is descriptive.

Inputs (read only):
- the raw GPT tuning runs and the reliability set (results/o1_volume/o1/: <method>/o1__tinystories_gpt/seed<s>/
  and reliability/part<k>/); every value in them is a half-A value;
- the frozen training data: the four train parquet files of TinyStories (their SHA-256 is checked against
  case_study/frozen_data.json before they are read).
It never reads half B: not the T1 results (results/o1_t1/), not the validation parquet, not val_b.*.

Outputs, in paper_assets/o1/exploratory/ (tables as CSV and LaTeX through analysis/tables.py, the figure as PNG and PDF in the
main study's style through analysis/figures.py, and report_o1_post_hoc.md):
(a) level_use_per_run, level_use_per_method: per run, the number of evaluations at each level (48, 144, 432, 1,296 steps)
    and the share of the run's cost spent at each level; per method, the median, min and max over the seeds.
    Reading: all evaluations of the run are counted, the one that crossed B included, because its cost was spent; the
    share is the level's cost divided by the run's total cost (the shares add up to 1; total_cost is in the per-run table).
(b) rank_change_configurations, rank_change_spearman, f_rank_change_lr: for the 40 reliability configurations, the half-A
    loss and the rank (1 = lowest loss, average ranks for ties) at each level, the rank change (rank at the lower level
    minus rank at 1,296 steps) and the six hyperparameters; Spearman's correlation (average ranks for ties) of the rank change
    with log10(learning rate) at 48, 144 and 432 steps; the figure: rank change against the learning rate (log axis), one
    panel per lower level.
(c) mojibake_count: the number of training stories whose text contains the characters "\u00e2\u20ac" ("â€", the start of
    UTF-8 punctuation read as Windows-1252), out of all training stories. Training split only. The training stories are the
    non-empty ones (case_study/data.py::drop_empty, 2,119,489); the rows of the train files (empty ones included) are given too.

Run: python -m exploratory.gpt_post_hoc  (defaults: the paths above).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from case_study import analysis as A
from case_study import data as D

ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "results" / "o1_volume" / "o1"
DATA_DIR = ROOT / "data" / "o1_tinystories"
OUT = ROOT / "paper_assets" / "o1" / "exploratory"
LEVELS = A.LEVELS
LOWER = LEVELS[:-1]
S_MAX = A.S_MAX
HYPERPARAMETERS = ("learning_rate", "weight_decay", "warmup_fraction", "beta2", "dropout", "lr_floor")
MOJIBAKE = "\u00e2\u20ac"  # "â€"
LABEL = "Exploratory, post hoc (GPT case study; chosen after its results were read)."


class PostHocError(RuntimeError):
    """An input that does not agree with what the records of the case study say (an unknown level, a configuration that changes)."""


# ---- (a) evaluations and cost per level ------------------------------------------------------------------------

def level_use(rows: list[dict], levels=LEVELS, s_max: int = S_MAX) -> dict:
    """Per level: n_<level> (evaluations), cost_<level> (cost units, steps / S_max each) and share_<level> (of the total)."""
    n = {lv: 0 for lv in levels}
    cost = {lv: 0.0 for lv in levels}
    for r in rows:
        f = float(r["fidelity"])
        if f not in n:
            raise PostHocError(f"evaluation {r.get('eval_index')}: fidelity {f} is not one of the levels {levels}")
        n[f] += 1
        cost[f] += float(r["cost"])
        if not math.isclose(float(r["cost"]), f / s_max, rel_tol=1e-12):
            raise PostHocError(f"evaluation {r.get('eval_index')}: cost {r['cost']} is not {f:g} / {s_max}")
    total = sum(cost.values())
    out = {"n_evals": sum(n.values()), "total_cost": total}
    for lv in levels:
        out[f"n_{lv}"] = n[lv]
    for lv in levels:
        out[f"cost_{lv}"] = cost[lv]
    for lv in levels:
        out[f"share_{lv}"] = cost[lv] / total if total > 0 else float("nan")
    return out


def level_use_per_run(runs: list[dict], labels: dict) -> pd.DataFrame:
    out = []
    for r in runs:
        u = level_use(r["rows"])
        if not math.isclose(u["total_cost"], float(r["meta"]["total_cost"]), rel_tol=1e-9):
            raise PostHocError(f"{r['method']} seed {r['seed']}: cost {u['total_cost']} != meta.json {r['meta']['total_cost']}")
        out.append({"method": labels.get(r["method"], r["method"]), "seed": r["seed"], "status": r["status"], **u})
    return pd.DataFrame(out)


def level_use_per_method(per_run: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Median, min and max over the seeds of each count and share (runs with status ok only; column n gives their count)."""
    cols = [f"n_{lv}" for lv in LEVELS] + [f"share_{lv}" for lv in LEVELS]
    out = []
    for m in order:
        sub = per_run[(per_run["method"] == m) & (per_run["status"] == "ok")]
        row = {"method": m, "n": len(sub)}
        for c in cols:
            v = sub[c].to_numpy(dtype=float)
            row[f"{c}_median"] = float(np.median(v)) if len(v) else float("nan")
            row[f"{c}_min"] = float(v.min()) if len(v) else float("nan")
            row[f"{c}_max"] = float(v.max()) if len(v) else float("nan")
        out.append(row)
    return pd.DataFrame(out)


# ---- (b) rank changes ------------------------------------------------------------------------------------------

def load_reliability_configs(rel_root: str | Path, n_parts: int = 4) -> pd.DataFrame:
    """config_index and the six hyperparameters, from the reliability rows; a configuration must be the same at every level."""
    conf: dict[int, dict] = {}
    for k in range(n_parts):
        for r in A._jsonl(Path(rel_root) / f"part{k}" / "rows.jsonl"):
            c = {h: float(r["config"][h]) for h in HYPERPARAMETERS}
            i = int(r["config_index"])
            if i in conf and conf[i] != c:
                raise PostHocError(f"configuration {i} differs between levels")
            conf[i] = c
    return pd.DataFrame([{"config_index": i, **c} for i, c in sorted(conf.items())])


def rank_changes(rel: pd.DataFrame, configs: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration: loss_<level>, rank_<level>, rank_change_<lower level>, and the hyperparameters."""
    wide = rel.pivot(index="config_index", columns="steps", values="loss").sort_index()
    if list(wide.index) != list(configs["config_index"]):
        raise PostHocError("the reliability losses and the configurations name different configurations")
    out = pd.DataFrame({"config_index": wide.index.to_numpy()})
    for lv in LEVELS:
        out[f"loss_{lv}"] = wide[lv].to_numpy(dtype=float)
    for lv in LEVELS:
        out[f"rank_{lv}"] = A.average_ranks(out[f"loss_{lv}"])
    for lv in LOWER:
        out[f"rank_change_{lv}"] = out[f"rank_{lv}"] - out[f"rank_{S_MAX}"]
    for h in HYPERPARAMETERS:
        out[h] = configs[h].to_numpy()
    return out


def rank_change_spearman(ch: pd.DataFrame) -> pd.DataFrame:
    lg = np.log10(ch["learning_rate"].to_numpy(dtype=float))
    return pd.DataFrame([{"steps": lv, "against": S_MAX, "n_configurations": len(ch),
                          "spearman_rank_change_log10_lr": A.spearman(ch[f"rank_change_{lv}"], lg)} for lv in LOWER])


def figure_rank_change(ch: pd.DataFrame, sp: pd.DataFrame, out: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from analysis import figures as F

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for ax, lv, color, t in zip(axes, LOWER, F.LEVELS[1:], sp.itertuples()):
        ax.axhline(0.0, color=F.NEUTRAL, linewidth=0.8, zorder=1)
        ax.scatter(ch["learning_rate"], ch[f"rank_change_{lv}"], s=16, color=color, edgecolor=F.TEXT, linewidth=0.4,
                   zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("learning rate (log axis)", fontsize=9, color=F.TEXT)
        ax.set_title(f"{lv} vs {S_MAX} steps\nSpearman with log10(lr) {t.spearman_rank_change_log10_lr:.3f}",
                     fontsize=8.5, loc="left", color=F.TEXT)
        F._clean(ax)
    axes[0].set_ylabel(f"rank at the lower level minus rank at {S_MAX}", fontsize=9, color=F.TEXT)
    fig.text(0.01, -0.04, f"Reliability set: {len(ch)} configurations; rank 1 = lowest half-A loss, average ranks for ties. "
             + LABEL, fontsize=7.5, color=F.NEUTRAL)
    fig.tight_layout()
    return F.save(fig, out)


# ---- (c) mojibake ----------------------------------------------------------------------------------------------

def count_mojibake(texts, pattern: str = MOJIBAKE) -> dict:
    """texts: a pyarrow array (or list) of story texts. Counts rows, non-empty stories, and non-empty stories containing
    `pattern` (each story counted once, however often it holds the pattern)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = texts if isinstance(texts, (pa.Array, pa.ChunkedArray)) else pa.array(list(texts), type=pa.string())
    if arr.null_count:
        raise PostHocError(f"{arr.null_count} story texts are null")
    nonempty = pc.not_equal(arr, "")
    hit = pc.and_(nonempty, pc.match_substring(arr, pattern))
    return {"rows": len(arr), "stories": int(pc.sum(nonempty).as_py() or 0), "with_pattern": int(pc.sum(hit).as_py() or 0)}


def mojibake_in_train(data_dir: str | Path = DATA_DIR) -> pd.DataFrame:
    """The count in each train file and in all of them; the files' SHA-256 are checked against the frozen record first."""
    import pyarrow.parquet as pq

    names = ["raw/" + n for n in D.PARQUET["train"]]
    D.verify(data_dir, D.load_frozen(), names)
    out = []
    for n in names:
        c = count_mojibake(pq.read_table(Path(data_dir) / n, columns=["text"]).column("text"))
        out.append({"file": Path(n).name, **c})
    df = pd.DataFrame(out)
    tot = {"file": "all train files", **{k: int(df[k].sum()) for k in ("rows", "stories", "with_pattern")}}
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    df["share"] = df["with_pattern"] / df["stories"]
    return df


# ---- run -------------------------------------------------------------------------------------------------------

def _commit() -> str:
    from experiments import history

    if history.commit_or_none(ROOT) is None:
        return "not recorded (no Git repository)"
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


def run(runs_root: str | Path = RUNS_ROOT, data_dir: str | Path = DATA_DIR, out_dir: str | Path = OUT,
        with_mojibake: bool = True) -> dict:
    from analysis import tables as T

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = A._labels()
    order = [labels.get(m, m) for m in A.METHODS]
    runs = A.load_tuning_runs(runs_root)
    rel = A.load_reliability(Path(runs_root) / "reliability")
    configs = load_reliability_configs(Path(runs_root) / "reliability")
    tabs: dict[str, pd.DataFrame] = {}

    tabs["per_run"] = T.write(level_use_per_run(runs, labels), out, "level_use_per_run")
    tabs["per_method"] = T.write(level_use_per_method(tabs["per_run"], order), out, "level_use_per_method")
    tabs["rank_change"] = T.write(rank_changes(rel, configs), out, "rank_change_configurations")
    tabs["spearman"] = T.write(rank_change_spearman(tabs["rank_change"]), out, "rank_change_spearman")
    figs = figure_rank_change(tabs["rank_change"], tabs["spearman"], out / "f_rank_change_lr")
    if with_mojibake:
        tabs["mojibake"] = T.write(mojibake_in_train(data_dir), out, "mojibake_count")

    md = ["# GPT case study, post hoc (exploratory)", "",
          f"**{LABEL}** Descriptive only, no statistical test. Commit {_commit()}. Inputs: the raw GPT tuning runs and reliability",
          "set (half-A values only) and the frozen train files; half B is not read. Made by `python -m exploratory.gpt_post_hoc`.", "",
          "## (a) Evaluations and cost per level", "",
          "All evaluations of a run, the one that crossed B included; share = the level's cost / the run's total cost.", "",
          T.markdown(tabs["per_method"]), "", "Per run:", "", T.markdown(tabs["per_run"]), "",
          "## (b) Rank change against the learning rate (reliability set)", "",
          "Rank 1 = lowest half-A loss, average ranks for ties; rank change = rank at the lower level minus rank at 1,296 steps.", "",
          T.markdown(tabs["spearman"]), "", f"Figure: `{figs[0].name}`, `{figs[1].name}`.", "",
          T.markdown(tabs["rank_change"]), ""]
    if with_mojibake:
        md += ["## (c) Mojibake in the training text", "",
               f"Training stories (non-empty) whose text contains \"{MOJIBAKE}\". Training split only.", "",
               T.markdown(tabs["mojibake"]), ""]
    (out / "report_o1_post_hoc.md").write_text("\n".join(md))
    (out / "run.json").write_text(json.dumps({"commit": _commit(), "label": LABEL}, indent=1) + "\n")
    return {"tables": tabs, "figures": figs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default=str(RUNS_ROOT))
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    r = run(a.runs, a.data, a.out)
    print(f"wrote {len(r['tables'])} tables and {len(r['figures'])} figure files to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
