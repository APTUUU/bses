"""Do the scoring seeds 6-9 of HPO-RL-Bench measure the same quantity as the search seeds 0-2 (docs/protocols/test_phase.md, Q4)?

Compares only the structure of the grid files of the 6 test tasks between the two seed groups: field names, number
of points of each evaluation curve, and any step or time axis. No return is printed, stored or compared, and nothing
is evaluated. Written before the test launch. `finite` counts the returns that are not finite, and where they are
(configuration, seed, evaluation index), after the wrapper's own filling of short curves: a run fails on such a value.

    modal run tests/scoring_value_check.py           # writes results/scoring_value_check/rl_structure.json
    modal run tests/scoring_value_check.py::finite   # writes results/scoring_value_check/rl_finite.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

try:
    from experiments.modal_app import DATA, TASK_DATA, data_volume, image
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.modal_app import DATA, TASK_DATA, data_volume, image

app = modal.App("your-app-scoring-value-check", image=image)  # placeholder
OUT = Path("results/scoring_value_check/rl_structure.json")


@app.function(volumes={DATA: data_volume}, cpu=1, memory=2048, timeout=600)
def structure(algo: str, env: str, group: str) -> dict:
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    from benchmarks import hporlbench as h

    root = Path(TASK_DATA) / "hpo_rl_bench"

    def one(entry):
        _, _, fold, name = entry
        d = json.loads((root / fold.removeprefix(h.DATA_PREFIX + "/") / name).read_text())
        types = tuple(sorted((k, type(v).__name__) for k, v in d.items()))
        curve = d["returns_eval"]
        axes = {k: (v[min(len(v), h.N_EVAL) - 1] if v else None) for k, v in d.items()
                if isinstance(v, list) and ("step" in k or "timestep" in k)}
        return types, len(curve), type(curve[0]).__name__, tuple(sorted(axes.items()))

    seeds = h.SEARCH_SEEDS if group == "search" else h.SCORE_SEEDS
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, h.grid_files(algo, env, seeds)))
    n = [r[1] for r in res]
    return {"task": f"{algo}/{env}", "group": group, "files": len(res), "fields": [str(t) for t in {r[0] for r in res}],
            "point_type": sorted({r[2] for r in res}), "curve_length": {str(k): v for k, v in sorted(Counter(n).items())},
            "share_full_length": sum(x >= h.N_EVAL for x in n) / len(n),
            "last_step_values": {str(k): v for k, v in Counter(r[3] for r in res).most_common(8)}}


@app.function(volumes={DATA: data_volume}, cpu=1, memory=2048, timeout=600)
def non_finite(algo: str, env: str, seed: int) -> dict:
    import math
    from concurrent.futures import ThreadPoolExecutor

    from benchmarks import hporlbench as h

    root = Path(TASK_DATA) / "hpo_rl_bench"

    def one(entry):
        cfg, _, fold, name = entry
        d = json.loads((root / fold.removeprefix(h.DATA_PREFIX + "/") / name).read_text())
        curve = d["returns_eval"]
        bad = [i + 1 for i, v in enumerate(h.pad_curve(curve)) if not math.isfinite(v)]
        return {"config": list(cfg), "n_points": len(curve), "non_finite_indices": [bad[0], bad[-1], len(bad)]} if bad else None

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(one, h.grid_files(algo, env, [seed])))
    return {"task": f"{algo}/{env}", "seed": seed, "files": len(res), "non_finite": [r for r in res if r]}


def _pairs() -> list[tuple[str, str]]:
    from experiments.runner import load_tasks

    return [(e["algorithm"], e["environment"]) for lst, e in load_tasks().values()
            if lst == "test" and e["benchmark"] == "hpo_rl_bench"]


@app.local_entrypoint()
def finite():
    res = list(non_finite.starmap([(a, e, s) for a, e in _pairs() for s in (0, 1, 2, 6, 7, 8, 9)]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_name("rl_finite.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["task"], "seed", r["seed"], r["files"], "files, non-finite:", r["non_finite"] or "none")


@app.local_entrypoint()
def main():
    args = [(a, e, g) for a, e in _pairs() for g in ("search", "score")]
    res = list(structure.starmap(args))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for r in res:
        print(json.dumps(r)[:1500])
