"""carps optimizer wrapper around a BSES-style ask/tell object.

Implements the six methods carps asks for: convert_configspace, convert_to_trial, _setup_optimizer,
get_current_incumbent, ask, tell.

The inner object has BSES's interface: Inner(meta, level_indices, budget, seed, settings), with
ask() -> (unit-cube point, level index), tell(value, cost) and full_fidelity_incumbent(). Inner objects:
"bses" (bses.optimizer.BSES) and "dummy" (bses_carps.dummy.DummyAskTell, the stand-in of the pilot).

The adapter decodes points with bses_carps.encoding.Encoder and maps level indices to fidelities in
the benchmark's own units (spec section 3; for BoLT the package's f in [0, 1], not the cost scale the
carps baselines see). It therefore declares fidelity_units = "benchmark", and the runner passes its
budget to the ledger without the baselines' cost-scale conversion. tell() hands the inner object the
cost the ledger charged, which the runner puts in TrialValue.additional_info["cost"] (spec section 3,
rule 2: BSES never computes costs itself).

What the adapter checks or does around BSES (spec sections 2 and 3):
- encoding and decoding: bses_carps.encoding.Encoder (spec section 2's table and rules 1-3); a forbidden
  clause raises (decision D1-b in spec section 11: no dev or test task has one, so only the check is implemented, and
  `repairs` in the logs stays empty); another numeric type raises (rule 4);
- levels: bses_carps.encoding.fidelity_levels, with decision D1-a in spec section 11 (distinct levels only, each keeps its
  index; BSES starts at the lowest kept index);
- listed fidelity values: bses_carps.encoding.check_no_listed_fidelity, called by the runner before the
  adapter is built (spec section 3, rule 4: only the check);
- grids (rule 6): HPO-RL-Bench grid hyperparameters are Ordinal, so decoding lands on a grid point; the
  task (benchmarks/hporlbench.py) still snaps any off-grid value and logs it, and the runner copies that
  log into the BSES logs (`snaps`). BSES keeps its own point either way.

behaviour_logs() returns the inner object's logs (spec section 9) plus the adapter's own: the level map,
the settings in force, the number of dimensions, snaps and repairs. The runner writes it to
bses_logs.json in the run's result folder, for failed runs too.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from carps.optimizers.optimizer import Optimizer
from carps.utils.trials import TrialInfo, TrialValue

from benchmarks.cost import FidelitySpec
from bses_carps.encoding import Encoder, fidelity_levels


class SearchSpaceExhausted(Exception):
    """Raised by ask() when the optimizer has no new configuration to propose. The runner ends the run
    normally with status "exhausted"."""


def inner_class(name: str) -> Callable[..., Any]:
    if name == "bses":
        from bses.optimizer import BSES
        return BSES
    if name == "dummy":
        from bses_carps.dummy import DummyAskTell
        return DummyAskTell
    raise ValueError(f"unknown inner optimizer {name!r}")


class BSESAdapter(Optimizer):
    fidelity_units = "benchmark"

    def __init__(self, task, fidelity: FidelitySpec, inner: str, seed: int, budget: float,
                 settings: dict | None = None, loggers=None, expects_multiple_objectives: bool = False,
                 expects_fidelities: bool = False) -> None:
        super().__init__(task, loggers, expects_fidelities=expects_fidelities,
                         expects_multiple_objectives=expects_multiple_objectives)
        self.configspace = task.input_space.configuration_space
        self.encoder = Encoder(self.configspace)
        self.fidelity = fidelity
        self.levels = fidelity_levels(fidelity)
        self.top_level = max(self.levels)
        self.inner_name = inner
        self.seed = seed
        self.budget = budget
        self.settings = settings or {}
        self._pending: tuple[TrialInfo, int] | None = None
        self._incumbent: tuple[TrialInfo, TrialValue] | None = None
        self.counter = 0

    def convert_configspace(self, configspace):
        return Encoder(configspace).meta

    def convert_to_trial(self, x: np.ndarray, level: int) -> TrialInfo:  # type: ignore[override]
        if level not in self.levels:
            raise ValueError(f"level index {level} is not a kept level {sorted(self.levels)}")
        return TrialInfo(config=self.encoder.decode(x), budget=self.levels[level], seed=self.seed,
                         name=f"{self.counter}_L{level}")

    def _setup_optimizer(self):
        return inner_class(self.inner_name)(self.encoder.meta, sorted(self.levels), self.budget, self.seed,
                                            self.settings)

    def ask(self) -> TrialInfo:
        if self.solver is None:
            self.setup_optimizer()
        x, level = self.solver.ask()
        ti = self.convert_to_trial(x, level)
        self._pending = (ti, level)
        self.counter += 1
        return ti

    def tell(self, trial_info: TrialInfo, trial_value: TrialValue) -> None:
        if self._pending is None or self._pending[0] is not trial_info:
            raise RuntimeError("tell does not match the outstanding ask (one trial at a time)")
        _, level = self._pending
        self._pending = None
        cost = trial_value.additional_info["cost"]
        self.solver.tell(float(trial_value.cost), float(cost))
        if level == self.top_level and (self._incumbent is None or trial_value.cost < self._incumbent[1].cost):
            self._incumbent = (trial_info, trial_value)

    def get_current_incumbent(self):
        """The best full-fidelity evaluation so far, or None before the first (spec section 4.9)."""
        return self._incumbent

    def behaviour_logs(self, snaps: list | None = None) -> dict:
        """The inner object's logs plus the adapter's own, made JSON-safe (see json_safe)."""
        from bses.defaults import resolve

        inner = self.solver.logs if self.solver is not None else {}
        return json_safe({
            "inner": self.inner_name,
            "settings": resolve(self.settings) if self.inner_name == "bses" else dict(self.settings),
            "level_fidelity": {str(k): v for k, v in sorted(self.levels.items())},
            "n_dimensions": self.encoder.d,
            "budget": self.budget,
            "seed": self.seed,
            "n_asked": self.counter,
            "snaps": list(snaps or []),
            "repairs": [],  # decision D1-b: no forbidden clauses in any task, so no repair is ever made
            **inner,
        })


def json_safe(v):
    """Plain JSON: tuples -> lists, numpy scalars -> Python numbers, dict keys -> strings, and non-finite
    floats -> None. In the BSES logs None therefore means "not defined yet": no full-fidelity value yet
    (gen_log's best value), or no ES (gen_log's step size when es=off)."""
    if isinstance(v, dict):
        return {str(k): json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    if isinstance(v, np.ndarray):
        return [json_safe(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v
