"""Two small helpers that other code uses: the list price of a cloud job, and the BSES run that stands for a task family.

The launchers in post_hoc/ use `job_cost_usd` for their own stop limit. The rates are Modal's public list prices at
the time of the study, per core-hour and per GiB-hour.
"""
from __future__ import annotations

CPU_PER_CORE_H = 0.0473
MEM_PER_GIB_H = 0.008
BSES_PROXY_BY_FAMILY = {"repl": "yahpo/rbv2_rpart/1468/repl", "trainsize": "yahpo/rbv2_super/29/trainsize",
                        "lcbench": "yahpo/lcbench/167168/epoch", "hpo_rl_bench": "hpo_rl_bench/DQN/Asteroids-v0"}


def job_cost_usd(seconds: float, memory_gib: float, cores: float = 1.0) -> float:
    return seconds / 3600 * (cores * CPU_PER_CORE_H + memory_gib * MEM_PER_GIB_H)


def bses_family(entry: dict) -> str:
    """The measured BSES run that stands for this task (BSES_PROXY_BY_FAMILY)."""
    b = entry["benchmark"]
    if b == "yahpo":
        if entry.get("scenario") == "lcbench":
            return "lcbench"
        return "repl" if entry["fidelity"] == "repl" else "trainsize"
    return "hpo_rl_bench" if b == "hpo_rl_bench" else "lcbench"
