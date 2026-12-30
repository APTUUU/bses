"""A pipeline stand-in with BSES's interface (docs/bses_spec.md section 10.1). Not an optimizer.

Used by the pilot so that the adapter, the level mapping, the ledger and the result files are
exercised before BSES exists. Each ask returns a uniform random point of the unit cube and a
uniformly drawn kept level index, from numpy.random.default_rng(seed). It learns nothing.
"""
from __future__ import annotations

import numpy as np


class DummyAskTell:
    def __init__(self, meta, level_indices, budget, seed, settings=None):
        self.d = len(meta)
        self.level_indices = list(level_indices)
        self.top = max(self.level_indices)
        self.budget = budget
        self.rng = np.random.default_rng(seed)
        self._pending: tuple[np.ndarray, int] | None = None
        self._best: tuple[np.ndarray, float] | None = None
        self.cost_spent = 0.0
        self.logs: dict = {"asks_per_level": {i: 0 for i in self.level_indices}}

    def ask(self) -> tuple[np.ndarray, int]:
        if self._pending is not None:
            raise RuntimeError("ask called twice without tell (spec section 10.1)")
        x = self.rng.random(self.d)
        level = self.level_indices[int(self.rng.integers(len(self.level_indices)))]
        self._pending = (x, level)
        self.logs["asks_per_level"][level] += 1
        return x.copy(), level

    def tell(self, value: float, cost: float) -> None:
        if self._pending is None:
            raise RuntimeError("tell without ask")
        x, level = self._pending
        self._pending = None
        self.cost_spent += cost
        if level == self.top and (self._best is None or value < self._best[1]):
            self._best = (x, value)

    def full_fidelity_incumbent(self):
        return self._best
