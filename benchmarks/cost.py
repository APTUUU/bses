"""The one cost model and the budget ledger, used by every method (study rule 3).

The rules for budget, cost and incumbent:

- Cost of one evaluation = evaluated fidelity / max fidelity, except BoLT, which uses its published
  cost model (bolt-bench 0.2.0, `HPOMultiFidelityToken.cost` and `HPOMultiFidelityModel.cost`).
  Its fidelity f is in the package's own units, f in [0, 1]:
  tokens (training tokens, normalized): cost = 0.05 + 0.95 * f;
  model_size (0 = Qwen3-4B, 1 = Qwen3-8B): cost = 0.53 + 0.47 * f.
  Both give cost 1 at full fidelity, and BoLT's lowest fidelity f = 0 is allowed (cost 0.05 or 0.53).
- Integer fidelities (YAHPO repl, epoch) are rounded the way carps rounds them before the YAHPO
  query: Python's round(), half to even. DEHB's and SMAC's 1.11 and 3.33 are evaluated at 1 and 3,
  so they are charged 1 and 3. Every record keeps both values (requested and evaluated).
- PD1 epochs are truncated instead: carps's MFPBenchObjectiveFunction queries mfpbench at
  int(budget), so 2.6 requested is evaluated at epoch 2 and charged as 2.
  The charge is always the fidelity actually evaluated.
  Float fidelities (trainsize) are evaluated and charged as requested.
- The ledger adds up the cost. A run stops once the total reaches B; the last evaluation may cross
  B. Any evaluation asked for after that raises BudgetExhausted. The analysis cuts curves at B.
- No discounts: continuing a configuration from a lower fidelity is charged its full cost.
- Incumbent = best value among full-fidelity evaluations so far (values are minimized, as in carps).
- A failed evaluation or a non-finite value (NaN, +inf, -inf) is not charged and stops the run as
  failed, for every method.

Costs are summed as exact fractions, so the stop rule does not depend on floating-point rounding
(for example 0.3 added 166 times is exactly 49.8, not 49.79999...).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real
from typing import Any, Callable, Mapping

DEFAULT_BUDGET = 50  # B in cost units

# BoLT's published cost model, cost = intercept + (1 - intercept) * f, as exact fractions
# (bolt-bench 0.2.0: HPOMultiFidelityToken.cost = 0.95 f + 0.05, HPOMultiFidelityModel.cost = 0.47 f + 0.53).
BOLT_COST_INTERCEPT = {"tokens": Fraction(5, 100), "model_size": Fraction(53, 100)}


class BudgetExhausted(RuntimeError):
    """An evaluation was asked for after the total cost reached B."""


@dataclass(frozen=True)
class FidelitySpec:
    """The fidelity of one task: name, range, and whether the benchmark evaluates it as an integer."""

    name: str
    min: Real
    max: Real
    integer: bool
    benchmark: str = "yahpo"

    def __post_init__(self) -> None:
        if not self.min < self.max:
            raise ValueError(f"fidelity range must have min < max, got [{self.min}, {self.max}]")
        if self.benchmark == "bolt":
            if self.name not in BOLT_COST_INTERCEPT:
                raise ValueError(f"unknown BoLT fidelity {self.name!r}, expected one of {sorted(BOLT_COST_INTERCEPT)}")
            if (self.min, self.max) != (0, 1):
                raise ValueError(f"BoLT fidelities are in the package's units [0, 1], got [{self.min}, {self.max}]")
        elif self.min <= 0:
            raise ValueError(f"fidelity min must be positive, got {self.min}")

    @classmethod
    def from_task(cls, task: Mapping[str, Any]) -> FidelitySpec:
        """Build from one entry of experiments/tasks/dev.yaml or test.yaml."""
        if task.get("status") != "ready":
            raise ValueError(f"task {task.get('id')} is not ready (status {task.get('status')!r})")
        return cls(
            name=task["fidelity"],
            min=task["fidelity_min"],
            max=task["fidelity_max"],
            integer=bool(task["fidelity_integer"]),
            benchmark=task["benchmark"],
        )

    def evaluated(self, requested: Real) -> Real:
        """The fidelity the benchmark actually evaluates for a requested value."""
        r = float(requested)
        if not math.isfinite(r) or r < self.min or r > self.max:
            raise ValueError(f"fidelity {self.name}={requested} outside [{self.min}, {self.max}]")
        if self.integer:
            if self.benchmark == "pd1":
                return int(r)  # truncation, as carps's MFPBenchObjectiveFunction queries at int(budget)
            return round(r)  # half to even, as carps does before the YAHPO query
        return r

    def cost(self, evaluated: Real) -> Fraction:
        """Exact cost of an evaluation at an evaluated fidelity."""
        if self.benchmark == "bolt":
            a = BOLT_COST_INTERCEPT[self.name]
            return a + (1 - a) * Fraction(evaluated)
        return Fraction(evaluated) / Fraction(self.max)

    def is_full(self, evaluated: Real) -> bool:
        return Fraction(evaluated) == Fraction(self.max)


@dataclass(frozen=True)
class LedgerRecord:
    """One evaluation, in order. Field names follow the result file (experiments/runner.py)."""

    eval_index: int
    config: Any
    fidelity_requested: float
    fidelity: float  # evaluated
    cost: float
    cum_cost: float
    value: float
    is_full_fidelity: bool
    incumbent_value: float | None


@dataclass
class Ledger:
    """Budget ledger for one run: charge, evaluate, record, and track the incumbent."""

    spec: FidelitySpec
    budget: Real = DEFAULT_BUDGET
    records: list[LedgerRecord] = field(default_factory=list)
    _total: Fraction = field(default=Fraction(0), init=False, repr=False)
    _incumbent: float | None = field(default=None, init=False, repr=False)
    _incumbent_config: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.budget > 0:
            raise ValueError(f"budget must be positive, got {self.budget}")
        self._budget = Fraction(self.budget)

    @property
    def total_cost(self) -> float:
        return float(self._total)

    @property
    def remaining(self) -> float:
        return float(self._budget - self._total)

    @property
    def exhausted(self) -> bool:
        return self._total >= self._budget

    @property
    def incumbent_value(self) -> float | None:
        return self._incumbent

    @property
    def incumbent_config(self) -> Any:
        return self._incumbent_config

    def evaluate(self, objective: Callable[[Any, Real], float], config: Any, fidelity: Real) -> LedgerRecord:
        """Evaluate config at the requested fidelity through objective(config, evaluated_fidelity).

        Raises BudgetExhausted if the total already reached B. If the objective raises or returns a
        non-finite value (NaN, +inf, -inf), nothing is charged or recorded and the error propagates:
        the run then fails and is saved with status=failed (study rule 4).
        """
        if self.exhausted:
            raise BudgetExhausted(
                f"budget B={float(self._budget)} reached after {len(self.records)} evaluations "
                f"(total {float(self._total)})"
            )
        evaluated = self.spec.evaluated(fidelity)
        cost = self.spec.cost(evaluated)
        value = float(objective(config, evaluated))
        if not math.isfinite(value):
            raise ValueError(
                f"objective returned a non-finite value ({value}) for fidelity {evaluated} (config {config!r})"
            )
        self._total += cost
        full = self.spec.is_full(evaluated)
        if full and (self._incumbent is None or value < self._incumbent):
            self._incumbent = value
            self._incumbent_config = config
        rec = LedgerRecord(
            eval_index=len(self.records),
            config=config,
            fidelity_requested=float(fidelity),
            fidelity=float(evaluated),
            cost=float(cost),
            cum_cost=float(self._total),
            value=value,
            is_full_fidelity=full,
            incumbent_value=self._incumbent,
        )
        self.records.append(rec)
        return rec
