"""Record reference traces of the prototype BSES (bses_round4.run_a1z) for the port tests.

Each trace holds every evaluation in order: cumulative cost after it, fidelity level, value, and the
unit-cube point. A port of BSES is correct when, driven by the same task and seed, it asks for the same
points at the same levels, in the same order, up to and including the first evaluation that brings the
cumulative cost to B or above. (The prototype checks the budget once per batch, so its traces continue
to the end of the batch that crosses B; the ledger in the study stops after that first crossing.)

Usage:  python make_golden.py            (writes golden/*.json and golden/index.json next to this file)
The preferred test runs the prototype live in the study environment and compares (see docs/bses_spec.md,
section 9). These files are the second check: that the prototype itself reproduces there.
"""
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import scipy
import bses_prototype as bp
import bses_round4 as r4
from toy_tasks import MixedToy

B = 50.0
H2 = dict(cat=True, b1="new", b3="gated", share="adaptive", h2=True)      # "R2b core + H2" = BSES default
SETTINGS = {
    "default":        dict(H2),
    "no_swarm":       {**H2, "swarm": False},
    "no_es":          {**H2, "es": False},
    "no_b1":          {**H2, "b1": None},
    "no_b3":          {**H2, "b3": None},
    "no_h2":          {**H2, "h2": False},
    # "cat_continuous" with H2 has no prototype trace: the round-1 PlainES has no recentre step
    # (see docs/bses_spec.md, section 5.5). round1_design covers the PlainES path without H2.
    "b1_old":         {**H2, "b1": "old"},
    "b3_always":      {**H2, "b3": "always"},
    "split_fixed":    {**H2, "share": "fixed"},
    "round1_design":  dict(b1="old", b3="always"),
    "h2_at_0.60":     {**H2, "h2_at": 0.60},
    "h2_at_0.90":     {**H2, "h2_at": 0.90},
}


def make_tasks():
    return {
        "mfh3_good": bp.MFHTask(3, 2.5, 2.0, "mfh3_good"),
        "mfh6_terrible": bp.MFHTask(6, 4.0, 5.0, "mfh6_terrible"),
        "mixed_toy": MixedToy(),
    }


class RecRun(bp.Run):
    def __init__(self, task, B, seed):
        super().__init__(task, B, seed)
        self.xs = []

    def eval(self, X, level):
        X = np.atleast_2d(X)
        v = super().eval(X, level)
        self.xs.extend(X.tolist())
        return v


def trace(setting, task, seed):
    run = RecRun(task, B, seed)
    try:
        r4.run_a1z(run, **SETTINGS[setting])
    except bp.Budget:
        pass
    rows = [[float(c), int(l), float(v)] for c, l, v in run.rows]
    cross = next(i for i, r in enumerate(rows) if r[0] >= B)
    info = run.info
    return {
        "setting": setting, "switches": {k: v for k, v in SETTINGS[setting].items()},
        "task": task.name, "seed": seed, "B": B, "first_index_at_or_over_B": cross,
        "evals": [r + [x] for r, x in zip(rows, run.xs)],          # [cum_cost, level, value, x]
        "start_log": info["start_log"], "h2_log": info["h2_log"],
        "tau_log": info["tau_log"], "gen_log": info["gen_log"],
    }


def main():
    out = os.path.join(HERE, "golden")
    os.makedirs(out, exist_ok=True)
    tasks = make_tasks()
    jobs = [(s, t, 0) for s in SETTINGS for t in tasks]
    jobs += [("default", t, sd) for t in tasks for sd in (1, 2)]
    files = []
    for s, t, sd in jobs:
        tr = trace(s, tasks[t], sd)
        name = f"{s}__{t}__s{sd}.json"
        with open(os.path.join(out, name), "w") as fh:
            json.dump(tr, fh)
        files.append({"file": name, "n_evals_to_B": tr["first_index_at_or_over_B"] + 1,
                      "start_log": tr["start_log"], "h2_log": tr["h2_log"]})
    ref = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
           for f in ("bses_prototype.py", "bses_round2.py", "bses_round3.py", "bses_round4.py", "toy_tasks.py")}
    index = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
             "B": B, "reference_sha256": ref, "settings": SETTINGS, "traces": files}
    with open(os.path.join(out, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1, default=str)
    return index


if __name__ == "__main__":
    idx = main()
    print(len(idx["traces"]), "traces written")
