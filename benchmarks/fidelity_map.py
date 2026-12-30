"""The fidelity range the carps optimizers see, and its conversion back to the benchmark's units.

Decisions:

- BoLT: DEHB, SMAC's multi-fidelity facade and Hyperband get the *cost* as their fidelity
  (tokens 0.05..1, model size 0.53..1), because they need a positive minimum budget and build their
  brackets from max/min. Before each query the cost is converted back to the package's fidelity,
  f = (c - 0.05) / 0.95 (tokens) or f = (c - 0.53) / 0.47 (model size), and clipped to [0, 1].
  The ledger (benchmarks/cost.py) then snaps it to an allowed value (model size: 0 or 1, half to even,
  so f = 0.5, cost 0.765, goes to 0) and charges the snapped fidelity that was actually evaluated.
  The result row keeps the optimizer's value, the converted value and the evaluated value.
- Every other task: the optimizers see the benchmark's own range, and the conversion is the identity.

The same mapping is used for every carps optimizer (the full-fidelity-only ones ask for the maximum,
which maps to the package's maximum). BSES does not go through it: its adapter computes its levels in
the benchmark's own units (docs/bses_spec.md, section 3).

The conversion reads the optimizer's float through its shortest decimal form (repr), so a cost the
optimizer meant as 0.765 converts to exactly f = 1/2 and the half-to-even tie rule applies,
instead of depending on the binary rounding error of 0.765.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Real

from benchmarks.cost import BOLT_COST_INTERCEPT, FidelitySpec


@dataclass(frozen=True)
class OptimizerFidelity:
    """Fidelity range for the carps optimizers of one task, and the map back to the benchmark."""

    spec: FidelitySpec

    @property
    def is_cost_scale(self) -> bool:
        return self.spec.benchmark == "bolt"

    @property
    def min(self) -> float:
        if self.is_cost_scale:
            return float(BOLT_COST_INTERCEPT[self.spec.name])
        return self.spec.min

    @property
    def max(self) -> float:
        if self.is_cost_scale:
            return 1.0
        return self.spec.max

    def to_benchmark(self, requested: Real) -> float:
        """The benchmark fidelity for an optimizer's requested value (before the ledger's snapping)."""
        if not self.is_cost_scale:
            return requested
        c = Fraction(repr(float(requested)))
        a = BOLT_COST_INTERCEPT[self.spec.name]
        f = (c - a) / (1 - a)
        return float(min(max(f, Fraction(0)), Fraction(1)))
