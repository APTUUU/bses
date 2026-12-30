"""JAHS-Bench-201 tasks (jahs-bench 1.1.0 surrogates), queried through the jahs-group server.

The task follows MFPBench, and the queries go to a server in an environment of its own.

- Three test tasks: cifar10, fashion_mnist, colorectal_histology (all three, as the JAHS-Bench-201
  evaluation protocol asks).
- The task is defined as MFPBench (mf-prior-bench 1.10.0) defines it, because the study names the
  MFPBench route: search space = MFPBench's JAHSBenchmark._jahs_configspace (N=5, W=16,
  Resolution=1.0 and Optimizer=SGD fixed as constants; Op1..Op6, TrivialAugment, Activation,
  LearningRate, WeightDecay searched), fidelity epoch 1..200 (integer), search metric valid-acc.
  Only the query goes to the original jahs-bench 1.1.0 instead of through mfpbench, whose JAHS route
  does not work. tests/test_servers.py checks the space against
  mfpbench's own definition.
- valid-acc is in percent, higher is better. Values are minimized, as in carps (which reports
  lcbench's val_accuracy the same way), so the search value is minus valid-acc.
- The test value (minus test-acc at 200 epochs) is read only with allow_test=True (analysis/;
  study rule 5), through a separate server that loads the test-acc surrogate. A search-mode
  server loads only the valid-acc surrogate.
- Cost: epoch / 200 (benchmarks/cost.py).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from benchmarks.server_client import BenchmarkServer

PYTHON_ENV = "BSES_JAHS_PYTHON"  # the jahs group's python; set in the jahs Modal image
DEFAULT_PYTHON = "/opt/jahs/bin/python"
DATA_SUBDIR = "jahs_bench_201"  # under the data root; holds assembled_surrogates/
TASKS = ("cifar10", "fashion_mnist", "colorectal_histology")
FIDELITY = ("epoch", 1, 200)
SEARCH_METRIC = "valid-acc"
TEST_METRIC = "test-acc"
ACTIVATIONS = ("ReLU", "Hardswish", "Mish")  # jahs_bench.lib.core.constants.Activations, in order
CONSTANTS = {"N": 5, "W": 16, "Resolution": 1.0, "Optimizer": "SGD"}  # as in MFPBench
OPS = ("Op1", "Op2", "Op3", "Op4", "Op5", "Op6")  # cell operations, each in 0..4


def configspace(seed: int | None = None):
    """MFPBench's JAHS space (mf-prior-bench 1.10.0, JAHSBenchmark._jahs_configspace), same order."""
    from ConfigSpace import (CategoricalHyperparameter, ConfigurationSpace, Constant,
                             UniformFloatHyperparameter)

    cs = ConfigurationSpace(name="jahs_bench_config_space", seed=seed)
    cs.add([
        Constant("N", value=5),
        Constant("W", value=16),
        *[CategoricalHyperparameter(f"Op{i}", choices=list(range(5)), default_value=0) for i in range(1, 7)],
        Constant("Resolution", value=1.0),
        CategoricalHyperparameter("TrivialAugment", choices=[True, False], default_value=False),
        CategoricalHyperparameter("Activation", choices=list(ACTIVATIONS), default_value="ReLU"),
    ])
    cs.add([
        Constant("Optimizer", value="SGD"),
        UniformFloatHyperparameter("LearningRate", lower=1e-3, upper=1e0, default_value=1e-1, log=True),
        UniformFloatHyperparameter("WeightDecay", lower=1e-5, upper=1e-2, default_value=5e-4, log=True),
    ])
    return cs


def to_query(config: Mapping[str, Any]) -> dict:
    """A plain-Python JAHS config (the types jahs-bench's own sample_config gives), constants included."""
    names = {*OPS, "TrivialAugment", "Activation", "LearningRate", "WeightDecay"}
    q = {}
    for k, v in {**CONSTANTS, **dict(config)}.items():
        if k not in names and k not in CONSTANTS:
            raise ValueError(f"unknown JAHS hyperparameter {k!r}")
        v = v.item() if hasattr(v, "item") else v
        if k in CONSTANTS and v != CONSTANTS[k]:
            raise ValueError(f"{k} is fixed at {CONSTANTS[k]!r}, got {v!r}")
        if k in OPS or k in ("N", "W"):
            v = int(v)
        elif k == "TrivialAugment":
            v = bool(v)
        elif k in ("LearningRate", "WeightDecay", "Resolution"):
            v = float(v)
        else:
            v = str(v)
        q[k] = v
    missing = names - set(q)
    if missing:
        raise ValueError(f"missing JAHS hyperparameters {sorted(missing)}")
    return q


def epochs(fidelity: float) -> int:
    """The evaluated epoch: round half to even, as benchmarks/cost.py charges it."""
    e = round(float(fidelity))
    if not FIDELITY[1] <= e <= FIDELITY[2]:
        raise ValueError(f"epoch {fidelity} outside [{FIDELITY[1]}, {FIDELITY[2]}]")
    return e


class JAHSTask:
    """One JAHS-Bench-201 task backed by a server subprocess (valid-acc only unless allow_test)."""

    def __init__(self, task: str, data_root: str | os.PathLike, *, python: str | None = None,
                 allow_test: bool = False):
        if task not in TASKS:
            raise ValueError(f"unknown JAHS-Bench-201 task {task!r}")
        self.task = task
        self.allow_test = allow_test
        python = python or os.environ.get(PYTHON_ENV, DEFAULT_PYTHON)
        metric = TEST_METRIC if allow_test else SEARCH_METRIC
        self.server = BenchmarkServer(python, "jahs_server.py",
                                      ["--task", task, "--save-dir", str(Path(data_root) / DATA_SUBDIR),
                                       "--metrics", metric])
        self.configspace = configspace()

    def start(self) -> dict:
        return self.server.start()

    def close(self) -> None:
        self.server.close()

    def __enter__(self) -> JAHSTask:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def evaluate(self, config: Mapping[str, Any], fidelity: float) -> float:
        """Search value: minus valid-acc (percent) at the evaluated epoch."""
        if self.allow_test:
            raise PermissionError("this server is in test mode; use a search-mode JAHSTask to search")
        n = epochs(fidelity)
        return -self.server.call("evaluate", config=to_query(config), nepochs=n)["metrics"][SEARCH_METRIC]

    def test_value(self, config: Mapping[str, Any]) -> float:
        """Test value: minus test-acc at 200 epochs (analysis only)."""
        if not self.allow_test:
            raise PermissionError("test metrics are read only by analysis/ (allow_test=True)")
        return -self.server.call("evaluate", config=to_query(config), nepochs=FIDELITY[2])["metrics"][TEST_METRIC]
