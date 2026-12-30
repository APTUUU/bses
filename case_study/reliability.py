"""The reliability set of the GPT case study (docs/protocols/gpt_case_study.md, section 3; outputs F2/T3).

40 configurations drawn from the search space with ConfigSpace seed 2026, each trained on half A at all four levels
(S_max/27, /9, /3, S_max = 48, 144, 432, 1,296 steps) with the seed SeedSequence([2026, configuration index, 1]) at
every level. The 40 configurations are cut into 4 parts of 10 (configurations 0-9, 10-19, ...), one GPU container each.

Each part writes, under <out_dir> (on Modal: results/o1/reliability/part<k>/ on the results Volume):
- rows.jsonl: one row per training, in order (configuration index, configuration, steps, seed, the training's result);
- meta.json: status ok or failed with the error and traceback (study rule 4), counts (trainings, diverged
  trainings), times, environment, code commit;
- DONE: written last, for ok and failed parts alike. A part whose DONE exists is skipped; a part without it (a
  container lost to the infrastructure and restarted by Modal) runs again in full.
An error ends the part (as an error ends a tuning run); it is saved and never retried with changed settings.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from case_study.task import S_MAX, eval_seed
from case_study.train import HYPERPARAMETERS, TokenData, TrainSettings

SEED = 2026
N_CONFIGS = 40
N_PARTS = 4
ROW_KEYS = ("steps", "seed", "warmup_steps", "loss", "diverged", "diverged_step", "diverged_reason", "raw_loss",
            "final_train_loss", "wall_s", "train_s", "eval_s")


def levels(s_max: int = S_MAX) -> list[int]:
    return [s_max // 27, s_max // 9, s_max // 3, s_max]


def configs(n: int = N_CONFIGS, seed: int = SEED) -> list[dict]:
    from case_study.task import configspace

    cs = configspace()
    cs.seed(seed)
    return [{k: float(c[k]) for k in HYPERPARAMETERS} for c in cs.sample_configuration(n)]


def part_indices(part: int, n: int = N_CONFIGS, n_parts: int = N_PARTS) -> list[int]:
    if n % n_parts or not 0 <= part < n_parts:
        raise ValueError(f"part {part} of {n_parts} parts of {n} configurations")
    size = n // n_parts
    return list(range(part * size, (part + 1) * size))


def config_seed(index: int) -> int:
    """SeedSequence([2026, configuration index, 1]): the seed of every level of that configuration."""
    return eval_seed(SEED, index)


def run_part(part: int, data: TokenData, settings: TrainSettings, out_dir: str | Path, *, s_max: int = S_MAX,
             n: int = N_CONFIGS, n_parts: int = N_PARTS, environment: dict | None = None,
             expected_gpu: str | None = None, extra_meta: dict | None = None,
             log: Callable[[str], None] = print) -> dict:
    from case_study.train import train

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "DONE"
    if done.exists():
        return {"skipped": True, **json.loads((out / "meta.json").read_text())}
    for name in ("meta.json", "rows.jsonl"):
        (out / name).unlink(missing_ok=True)
    meta: dict[str, Any] = {"kind": "o1_reliability", "part": part, "n_parts": n_parts, "n_configs": n,
                            "config_indices": part_indices(part, n, n_parts), "levels": levels(s_max), "seed": SEED,
                            "environment": environment, "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            **(extra_meta or {})}
    rows: list[dict] = []
    t0 = time.perf_counter()
    try:
        if expected_gpu is not None and (environment or {}).get("gpu") != expected_gpu:
            raise RuntimeError(f"the reliability set runs only on {expected_gpu}, not on "
                               f"{(environment or {}).get('gpu')!r}")
        cfgs = configs(n)
        for i in meta["config_indices"]:
            for steps in levels(s_max):
                r = train(cfgs[i], steps, config_seed(i), data, settings)
                rows.append({"config_index": i, "config": cfgs[i], **{k: r[k] for k in ROW_KEYS}})
                log(f"part {part}: configuration {i}, {steps} steps done")
        meta["status"], meta["error"] = "ok", None
    except Exception as e:  # saved, never hidden (study rule 4)
        meta["status"], meta["error"] = "failed", f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()
        log(meta["traceback"])
    meta["n_trainings"] = len(rows)
    meta["n_trainings_expected"] = len(meta["config_indices"]) * len(meta["levels"])
    meta["n_diverged"] = sum(int(r["diverged"]) for r in rows)
    meta["training_s"] = sum(r["wall_s"] for r in rows)
    meta["wall_time_s"] = time.perf_counter() - t0
    meta["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    done.write_text(meta["status"] + "\n")
    return meta
