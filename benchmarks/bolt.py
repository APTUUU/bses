"""BoLT tasks (bolt-bench 0.2.0, Qwen3-8B LoRA HPO), queried through the llm-group server.

The emulators run in a server in an environment of its own.

- Two test tasks, one underlying problem: tokens (HPOMultiFidelityToken, fidelity = training tokens
  seen, normalized to [0, 1] over 1e5..9.1e6 tokens, continuous) and model_size
  (HPOMultiFidelityModel, fidelity 0 = Qwen3-4B, 1 = Qwen3-8B).
- Search space: the package's 7 inputs, in its order and its units (the package normalizes them
  itself): learning rate [0, 1] float, batch size 2..4 int, LoRA rank 2..5 int, LoRA alpha 2..5 int,
  LoRA dropout [0, 1] float, LoRA layers 1..30 int, LoRA target module {0, 1, 2, 3} categorical.
- The emulator returns an evaluation score, higher is better (mean about 0.21, best known 0.358).
  Values are minimized in the study, as in carps, so the search value is minus the score.
- Search values are noisy, with the package's measured noise (tokens 0.0220, model size 0.0290).
  The noise of each evaluation is drawn by the package after torch.manual_seed(noise_seed), so an
  evaluation is reproducible from its noise_seed. A run derives it per evaluation with noise_seed()
  below.
- Scoring: the incumbent is scored on the noiseless emulator mean at full fidelity,
  minus the score. Only with allow_test=True (analysis/; study rule 5).
- Cost: BoLT's published cost model, in benchmarks/cost.py.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from benchmarks.server_client import BenchmarkServer

PYTHON_ENV = "BSES_LLM_PYTHON"  # the llm group's python; set in the llm Modal image
DEFAULT_PYTHON = "/opt/llm/bin/python"
HF_CACHE_SUBDIR = "bolt/hf_hub"  # under the data root (on Modal: /data/carps_task_data)

# (name, kind, lower, upper) in the package's input order (bolt-bench 0.2.0, HPO._bounds)
PARAMS = (
    ("learning_rate", "float", 0.0, 1.0),
    ("batch_size", "int", 2, 4),
    ("lora_rank", "int", 2, 5),
    ("lora_alpha", "int", 2, 5),
    ("lora_dropout", "float", 0.0, 1.0),
    ("lora_layers", "int", 1, 30),
    ("lora_target_module", "cat", 0, 3),
)

VARIANTS = {
    "tokens": {"class": "HPOMultiFidelityToken", "fidelity_integer": False, "noise_std": 0.0220},
    "model_size": {"class": "HPOMultiFidelityModel", "fidelity_integer": True, "noise_std": 0.0290},
}

# Emulator weights the package pins (revision v0.2.0); sha256 = the files' Git LFS oids on Hugging Face.
WEIGHTS_SHA256 = {
    "chewwt/hpo_qwen8b_emulator@v0.2.0": "abafc83f8220a7a36768e36f2451ba2ae231808d4cdf1a2a0b329c2e9ec49a4e",
    "chewwt/hpo_qwen4b_emulator@v0.2.0": "e7d290cbbf8f1a9f74d10707314d4b6b2709363c598f35ae71cbf227c46bbc2e",
}


def noise_seed(run_seed: int, eval_index: int) -> int:
    """The noise seed of one evaluation: from
    numpy's SeedSequence([run seed, evaluation index]), so a rerun reproduces every noisy value and
    different runs get independent noise. eval_index is the ledger's evaluation number (0, 1, ...)."""
    import numpy as np

    return int(np.random.SeedSequence([int(run_seed), int(eval_index)]).generate_state(1, np.uint32)[0])


def configspace(seed: int | None = None):
    """The search space the optimizers see (the fidelity is not part of it)."""
    from ConfigSpace import (CategoricalHyperparameter, ConfigurationSpace, UniformFloatHyperparameter,
                             UniformIntegerHyperparameter)

    hps = []
    for name, kind, lo, hi in PARAMS:
        if kind == "float":
            hps.append(UniformFloatHyperparameter(name, lower=lo, upper=hi))
        elif kind == "int":
            hps.append(UniformIntegerHyperparameter(name, lower=lo, upper=hi))
        else:
            hps.append(CategoricalHyperparameter(name, choices=list(range(lo, hi + 1))))
    cs = ConfigurationSpace(name="bolt_hpo_qwen3_8b_lora", seed=seed)
    cs.add(hps)
    return cs


def to_vector(config: Mapping[str, Any], fidelity: float) -> list[float]:
    """The package's 8-number input: the 7 hyperparameters in its order, then the fidelity."""
    x = []
    for name, kind, lo, hi in PARAMS:
        v = config[name]
        v = v.item() if hasattr(v, "item") else v
        if kind != "float" and v != int(v):
            raise ValueError(f"{name} must be an integer, got {v!r}")
        if not lo <= v <= hi:
            raise ValueError(f"{name}={v!r} outside [{lo}, {hi}]")
        x.append(float(v))
    return x + [float(fidelity)]


class BoLTTask:
    """One BoLT task (variant tokens or model_size) backed by a server subprocess."""

    def __init__(self, variant: str, data_root: str | os.PathLike, *, python: str | None = None,
                 offline: bool = True, allow_test: bool = False):
        if variant not in VARIANTS:
            raise ValueError(f"unknown BoLT variant {variant!r}")
        self.variant = variant
        self.allow_test = allow_test
        python = python or os.environ.get(PYTHON_ENV, DEFAULT_PYTHON)
        args = ["--problem", variant, "--hf-cache", str(Path(data_root) / HF_CACHE_SUBDIR)]
        self.server = BenchmarkServer(python, "bolt_server.py", args + (["--offline"] if offline else []))
        self.configspace = configspace()

    def start(self) -> dict:
        info = self.server.start()
        bad = {k: v for k, v in info["weights_sha256"].items() if WEIGHTS_SHA256.get(k) != v}
        if bad:
            self.server.close()
            raise RuntimeError(f"BoLT emulator weights do not match the pinned hashes: {bad}")
        return info

    def close(self) -> None:
        self.server.close()

    def __enter__(self) -> BoLTTask:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def query(self, config: Mapping[str, Any], fidelity: float, noise_seed: int) -> dict:
        """Noisy search query: {"value": minus the noisy score, "cost": the package's cost}."""
        r = self.server.call("evaluate", x=to_vector(config, fidelity), noise=True, noise_seed=int(noise_seed))
        return {"value": -r["value"], "cost": r["cost"]}

    def evaluate(self, config: Mapping[str, Any], fidelity: float, noise_seed: int) -> float:
        """Search value: minus the noisy emulator score at the given fidelity."""
        return self.query(config, fidelity, noise_seed)["value"]

    def score(self, config: Mapping[str, Any]) -> float:
        """Scoring value: minus the noiseless emulator mean at full fidelity (analysis only)."""
        if not self.allow_test:
            raise PermissionError("the noiseless scoring value is read only by analysis/ (allow_test=True)")
        return -self.server.call("evaluate", x=to_vector(config, 1.0), noise=False, noise_seed=None)["value"]
