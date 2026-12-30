"""Search space, fidelity and metric of every development and test task.

Usage: .venv-main/bin/python post_hoc/task_details.py
Writes out/task_details.csv. The spaces are built by the study's own functions (experiments/runner.py::search_space, which
never touches a benchmark; bses_carps/encoding.py). Each row is then compared with the logs of one finished BSES run of the
task (number of dimensions and level map); the script stops if they differ.
Counts are of tuned hyperparameters: constants are counted apart, the fidelity is not a hyperparameter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from ConfigSpace import (CategoricalHyperparameter, Constant, OrdinalHyperparameter, UniformFloatHyperparameter,
                         UniformIntegerHyperparameter)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.cost import FidelitySpec
from bses_carps.encoding import Encoder, fidelity_levels
from experiments.runner import search_space, task_slug
from post_hoc.common import OUT, ROOT, entries

NOTE = {"hpo_rl_bench": "grid values are ordinal; the learning rate grid is in powers of ten (log10 values)",
        "bolt": "all inputs in the package's own units; the learning rate is already scaled to [0, 1]"}


def row(phase: str, e: dict) -> dict:
    cs = search_space(e)
    hps = list(cs.values())
    tuned = [h for h in hps if not isinstance(h, Constant)]
    n = lambda kind: sum(type(h) is kind for h in tuned)
    kinds = {"real": n(UniformFloatHyperparameter), "integer": n(UniformIntegerHyperparameter),
             "ordinal": n(OrdinalHyperparameter), "categorical": n(CategoricalHyperparameter)}
    if sum(kinds.values()) != len(tuned) or Encoder(cs).d != len(tuned) or e["fidelity"] in cs:
        raise RuntimeError(f"{e['id']}: the space is not as expected")
    conditional = {c.child.name for c in cs.conditions}
    levels = fidelity_levels(FidelitySpec.from_task(e))
    method = "bses_S01" if phase == "dev" else "bses"
    log = json.loads(next((ROOT / "results" / phase / method / task_slug(e["id"])).glob("seed0/bses_logs.json")).read_text())
    if log["n_dimensions"] != len(tuned) or {int(k): v for k, v in log["level_fidelity"].items()} != levels:
        raise RuntimeError(f"{e['id']}: differs from the logs of the finished run")
    return {"list": {"dev": "development"}.get(phase, phase), "task": e["id"], "benchmark": e["benchmark"], "domain": e["domain"],
            "hyperparameters": len(tuned), **kinds, "log_scale": sum(bool(getattr(h, "log", False)) for h in tuned),
            "conditional": "yes" if conditional else "no", "n_conditional": len(conditional),
            "constants": len(hps) - len(tuned), "fidelity": e["fidelity"], "fidelity_min": e["fidelity_min"],
            "fidelity_max": e["fidelity_max"], "fidelity_type": "integer" if e["fidelity_integer"] else "real",
            "bses_levels": len(levels), "bses_level_fidelities": "; ".join(f"{v:.6g}" for v in levels.values()),
            "search_metric": e["metric"], "note": NOTE.get(e["benchmark"], "")}


def main() -> None:
    t = pd.DataFrame([row(p, e) for p in ("dev", "test") for e in entries(p)])
    if (t["list"].value_counts().to_dict()) != {"development": 31, "test": 47}:
        raise RuntimeError("wrong number of tasks")
    t.to_csv(OUT / "task_details.csv", index=False)
    print(t.drop(columns=["note", "domain", "benchmark"]).to_string())


if __name__ == "__main__":
    main()
