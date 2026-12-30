"""Tables: every table is written as CSV (full precision) and LaTeX (rounded), and shown in the report as Markdown."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.phases import BASELINES


def fmt(v, col: str = "") -> str:
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        if col.startswith(("p_", "p ")) or col == "p":
            return f"{v:.3f}" if v >= 0.001 else f"{v:.1e}"
        if v == 0 or 0.01 <= abs(v) < 1e4:
            return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
        return f"{v:.2e}"
    return str(v)


def formatted(df: pd.DataFrame) -> pd.DataFrame:
    flat = df.reset_index() if df.index.name else df
    return pd.DataFrame({str(c): [fmt(v, str(c)) for v in flat[c]] for c in flat.columns})


def markdown(df: pd.DataFrame) -> str:
    f = formatted(df)
    if not len(f):
        return "None."
    rows = [list(f.columns), ["---"] * len(f.columns)] + f.values.tolist()
    return "\n".join("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |" for r in rows)


def write(df: pd.DataFrame, folder: Path, name: str) -> pd.DataFrame:
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=bool(df.index.name))
    (folder / f"{name}.tex").write_text(formatted(df).to_latex(index=False, escape=True))
    return df


# ---- the paper's descriptive tables -------------------------------------------------------

def task_portfolio(entries: list[dict], domain_of) -> pd.DataFrame:
    return pd.DataFrame([{
        "task": e["id"], "domain": domain_of(e), "benchmark": e["benchmark"], "fidelity": e["fidelity"],
        "fidelity range": f"{e['fidelity_min']} to {e['fidelity_max']}", "search metric": e["metric"],
        "source": e.get("source", "")} for e in entries])


def methods_table(roles: dict[str, str], labels: dict[str, str]) -> pd.DataFrame:
    """Every method with its package version and settings, from experiments/methods.yaml and sensitivity.yaml."""
    from bses.defaults import resolve
    from experiments.runner import load_methods, method_spec

    packages = load_methods()["packages"]
    package_of = {"smac20": "smac", "dehb": "dehb", "optuna": "optuna", "nevergrad": "nevergrad"}
    rows = []
    for method, role in roles.items():
        s = method_spec(method)
        if role in BASELINES:
            pkg = package_of.get(s["carps_config"].split("/")[0], "carps")
            version, settings = f"{pkg} {packages[pkg]}", f"package defaults (carps config {s['carps_config']})"
        else:
            r = resolve(s["settings"])
            version, settings = "this study", ", ".join(f"{k}={v}" for k, v in r.items())
        rows.append({"method": labels[role], "id": method, "fidelity": s["fidelity"], "version": version,
                     "settings": settings})
    return pd.DataFrame(rows)


def compute_report(runs: pd.DataFrame, jobs: list[dict], labels: dict[str, str]) -> pd.DataFrame:
    """Per method: runs, time and memory of the jobs (without container start and idle time)."""
    r = runs
    g = r.groupby("method_id", sort=False)
    out = pd.DataFrame({
        "runs": g.size(), "exhausted": g["status"].agg(lambda s: int((s == "exhausted").sum())),
        "failed": g["status"].agg(lambda s: int((s == "failed").sum())),
        "mean time (s)": g["process_wall_time_s"].mean(), "max time (s)": g["process_wall_time_s"].max(),
        "total time (h)": g["process_wall_time_s"].sum() / 3600, "max memory (MB)": g["peak_rss_mb"].max(),
        "mean evaluations": g["n_evals"].mean(), "mean optimizer time (s)": g["optimizer_time_s"].mean()})
    out.loc["all"] = [len(r), int(out["exhausted"].sum()), int(out["failed"].sum()), r["process_wall_time_s"].mean(),
                      r["process_wall_time_s"].max(), r["process_wall_time_s"].sum() / 3600, r["peak_rss_mb"].max(),
                      r["n_evals"].mean(), r["optimizer_time_s"].mean()]
    out.index = [labels.get(m, m) for m in out.index]
    for c in ("runs", "exhausted", "failed"):
        out[c] = out[c].astype(int)
    return out.rename_axis("method")
