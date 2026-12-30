"""Shared by the scripts of post_hoc/: the three task lists as they are in the repository."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "post_hoc" / "out"


def prototype_rows() -> list[dict]:
    rows = []
    for line in (ROOT / "reference" / "prototype_tasks.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            family, scenario, instance, _ = line.split("\t")
            rows.append({"list": "prototype", "task": f"{family}/{scenario}/{instance}", "benchmark": family,
                         "scenario": scenario, "instance": instance})
    return rows


def entries(phase: str) -> list[dict]:
    """The tasks of experiments/tasks/<phase>.yaml, without its section of excluded tasks."""
    return yaml.safe_load((ROOT / "experiments" / "tasks" / f"{phase}.yaml").read_text())["tasks"]


def study_rows(phase: str) -> list[dict]:
    rows = []
    for e in entries(phase):
        scenario = e.get("scenario") or e.get("mfpbench_name") or e.get("jahs_task") or e.get("variant") or e["algorithm"]
        instance = e.get("instance") or e.get("environment") or scenario
        rows.append({"list": {"dev": "development"}.get(phase, phase), "task": e["id"], "benchmark": e["benchmark"],
                     "scenario": scenario, "instance": str(instance)})
    return rows


def task_rows() -> list[dict]:
    rows = prototype_rows() + study_rows("dev") + study_rows("test")
    n = {k: sum(r["list"] == k for r in rows) for k in ("prototype", "development", "test")}
    if n != {"prototype": 31, "development": 31, "test": 47}:
        raise RuntimeError(f"unexpected task lists: {n}")
    return rows
