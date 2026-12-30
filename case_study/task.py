"""The task kind "o1_gpt" of the GPT case study: search space, fidelity, objective.

- Search space (six continuous hyperparameters): learning rate [1e-4, 0.03] log (upper limit from the range check
  after the pilot: 3 x the best tested rate 0.01; it was 1e-2 before); weight decay [1e-4, 0.3] log;
  warm-up fraction [0, 0.2]; Adam beta2 [0.9, 0.999]; dropout [0, 0.3]; final learning-rate floor [0, 0.2]
  (the learning rate at the end of the cosine decay, as a fraction of the peak).
- Fidelity: training steps, an integer from S_max/27 to S_max; S_max = 1,296 (set by the timing pilot), so the
  fidelity runs from 48 to 1,296 steps. Cost = evaluated steps / S_max (benchmarks/cost.py, unchanged: an
  integer fidelity is rounded half to even and charged as evaluated). BSES's levels are then S_max/27, /9, /3
  and S_max (48, 144, 432, 1,296), the same as the Hyperband brackets of DEHB and SMAC with eta 3.
- GPU: every tuning run on an A10G (entry["o1"]["expected_gpu"]); a run on any other GPU fails (O1Task checks it).
- Objective: case_study/train.py::train on half A, with the seed eval_seed(run seed, evaluation index). A diverged
  training (a NaN or infinite loss at any point) gets ln(4096), is charged in full, and the run goes on;
  info["n_diverged"] counts them, and each evaluation's entry says whether it diverged.
  Every evaluation trains from scratch (no continuation), so its cost is its full number of steps.
- Half B (test) is read only with allow_test=True (O1Task.test_value); the runner never passes it.

The task's entry has the same fields as the entries of experiments/tasks/*.yaml, so benchmarks/cost.py and the
runner read it as they read the others; it is defined here, not in the study's task lists. experiments/runner.py
finds it by its id prefix "o1/".
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from case_study.train import HYPERPARAMETERS, TrainSettings

BENCHMARK = "o1_gpt"
ID_PREFIX = "o1/"
TASK_ID = "o1/tinystories_gpt"
DATA_SUBDIR = "o1_tinystories"  # under the runner's data root (on Modal: /data/carps_task_data on the data Volume)
S_MAX = 1296  # timing pilot: 48 x 27; about 60 s per full training on an A10G
EXPECTED_GPU = "NVIDIA A10"  # what torch reports for Modal's A10G
SEED_TAG = 1  # domain separation of eval_seed's seed sequence

SPACE = {  # name: (lower, upper, log)
    "learning_rate": (1e-4, 0.03, True),  # upper limit from the range check after the pilot (3 x LR*, LR* = 0.01)
    "weight_decay": (1e-4, 0.3, True),
    "warmup_fraction": (0.0, 0.2, False),
    "beta2": (0.9, 0.999, False),
    "dropout": (0.0, 0.3, False),
    "lr_floor": (0.0, 0.2, False),
}
assert tuple(SPACE) == HYPERPARAMETERS


def task_entry(task_id: str = TASK_ID, s_max: int = S_MAX, settings: TrainSettings | None = None,
               data_subdir: str = DATA_SUBDIR, frozen_file: str | None = None, device: str | None = None,
               expected_gpu: str | None = EXPECTED_GPU) -> dict:
    """A task entry in the format of experiments/tasks/*.yaml, plus the settings of the GPT case study under "o1"."""
    if s_max % 27:
        raise ValueError(f"S_max must be a multiple of 27, got {s_max}")
    return {
        "id": task_id, "benchmark": BENCHMARK, "status": "ready",
        "fidelity": "steps", "fidelity_min": s_max // 27, "fidelity_max": s_max, "fidelity_integer": True,
        "o1": {"s_max": s_max, "train": (settings or TrainSettings()).to_dict(), "data_subdir": data_subdir,
               "frozen_file": frozen_file, "device": device, "expected_gpu": expected_gpu},
    }


TASKS: dict[str, dict] = {TASK_ID: task_entry()}


def is_case_study(task_id: str) -> bool:
    return task_id.startswith(ID_PREFIX)


def lookup(task_id: str) -> dict:
    if task_id not in TASKS:
        raise KeyError(f"unknown task of the GPT case study {task_id}")
    return TASKS[task_id]


def configspace(entry: dict | None = None):
    from ConfigSpace import ConfigurationSpace, Float

    cs = ConfigurationSpace(name=(entry or {}).get("id", TASK_ID))
    for name, (lo, hi, log) in SPACE.items():
        cs.add(Float(name, (lo, hi), log=log))
    return cs


def eval_seed(run_seed: int, eval_index: int) -> int:
    """The seed of one evaluation, from the run's seed and the evaluation's index (a 32-bit number)."""
    return int(np.random.SeedSequence([int(run_seed), int(eval_index), SEED_TAG]).generate_state(1)[0])


def environment_info() -> dict:
    """torch, CUDA and GPU of this container (recorded in meta.json's task_info). Never raises."""
    try:
        import torch

        info: dict[str, Any] = {"torch": str(torch.__version__), "cuda_available": torch.cuda.is_available(),
                                "cuda_build": torch.version.cuda}
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=torch.cuda.get_device_name(0), gpu_memory_mb=round(p.total_memory / 2**20),
                        gpu_capability=f"{p.major}.{p.minor}", cudnn=torch.backends.cudnn.version(),
                        driver_gpu_count=torch.cuda.device_count())
        return info
    except Exception as e:  # recorded, never fatal
        return {"error": f"{type(e).__name__}: {e}"}


class O1Task:
    """One task of the GPT case study in one container: checks the data hashes, puts the tokens on the device, evaluates configs.

    info is the runner's task_info (meta.json): environment, data checks, load time, and one entry per evaluation
    (index, steps, seed, loss, times, final training loss), appended as the run goes."""

    def __init__(self, entry: dict, data_root: str | Path, run_seed: int, *, allow_test: bool = False):
        from case_study import data as d
        from case_study.train import TokenData

        o1 = entry["o1"]
        self.entry = entry
        self.run_seed = int(run_seed)
        self.allow_test = allow_test
        self.settings = TrainSettings(**o1["train"])
        self.data_dir = Path(data_root) / o1["data_subdir"]
        self.frozen = d.load_frozen(o1["frozen_file"] or d.FROZEN_FILE)
        self.info: dict[str, Any] = {"o1_settings": o1, "environment": environment_info(), "evals": [], "n_diverged": 0}
        want = o1.get("expected_gpu")
        if want is not None and self.info["environment"].get("gpu") != want:  # one GPU type for all runs (answer 3)
            raise RuntimeError(f"this task runs only on {want}, not on {self.info['environment'].get('gpu')!r}")
        t0 = time.perf_counter()
        train_tokens = d.load_tokens(self.data_dir, "train", frozen=self.frozen)
        a_tokens = d.load_tokens(self.data_dir, "A", frozen=self.frozen)
        self.info["data_check_s"] = time.perf_counter() - t0
        self.info["data_sha256"] = {d.TOKEN_FILE[s]: self.frozen["files"][d.TOKEN_FILE[s]]["sha256"]
                                    for s in ("train", "A")}
        self.data = TokenData(train_tokens, a_tokens, self.settings, device=o1.get("device"))
        self.info["device_load_s"] = self.data.load_s
        self.info["device"] = self.data.device

    def evaluate(self, config, steps, eval_index: int) -> float:
        """Train with config for `steps` steps (seed from the run's seed and eval_index); the loss on half A."""
        from case_study.train import train

        cfg = {k: float(dict(config)[k]) for k in HYPERPARAMETERS}
        seed = eval_seed(self.run_seed, eval_index)
        r = train(cfg, int(steps), seed, self.data, self.settings)
        self.info["evals"].append({"eval_index": int(eval_index), **{k: r[k] for k in (
            "steps", "seed", "warmup_steps", "loss", "diverged", "diverged_step", "diverged_reason", "raw_loss",
            "final_train_loss",
            "wall_s", "train_s", "eval_s")}})
        self.info["n_diverged"] += int(r["diverged"])  # diverged trainings of this run
        return r["loss"]

    def test_value(self, config, steps: int, seed: int) -> dict:
        """Train with config and measure the loss on half B (the test half). Only with allow_test=True (analysis)."""
        from case_study import data as d
        from case_study.train import train

        if not self.allow_test:
            raise d.TestHalfLocked("the test value (half B) is read only with allow_test=True (study rule 5)")
        b_tokens = d.load_tokens(self.data_dir, "B", allow_test=True, frozen=self.frozen)
        cfg = {k: float(dict(config)[k]) for k in HYPERPARAMETERS}
        return train(cfg, int(steps), int(seed), self.data.with_eval(b_tokens), self.settings)


def default_data_root() -> Path:
    return Path(os.environ["CARPS_TASK_DATA_DIR"])
