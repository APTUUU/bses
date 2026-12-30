"""BSES that asks for a whole rung at a time (EXPLORATORY, for the parallel simulation).

Added **after the results of the GPT case study had been read**. The study's BSES is bses/optimizer.py, frozen at
v1.0-freeze; nothing here replaces it or was used in a study run.

A rung is the set of rows of one `_eval` call of the generation loop: the candidates of one race level, or the probes, or the
down probes. BSES decides nothing between the rows of a rung (the loop only collects their values), so they can be
evaluated at the same time. BatchedBSES yields such a rung as one request:

    X, level = opt.ask_batch()          # X: one unit-cube point per row
    opt.tell_batch(values, costs)       # one value and one cost per row, in row order

The generation loop `_run`, the random draws and the bookkeeping are inherited. tell_batch calls the frozen `tell` once per
row, in row order, so cost spent, cost per level, incumbent and non-finite values are handled by the frozen code itself; only
the last row of the rung lets the loop go on. tests/test_bses_batched.py checks that the points, the levels, the logs and
the incumbent equal the frozen BSES's bit for bit.
"""
from __future__ import annotations

import numpy as np

from bses.optimizer import BSES


class BatchedBSES(BSES):
    """bses.optimizer.BSES with one request per rung. The arguments are the same."""

    def __init__(self, meta, level_indices, budget, seed, settings=None):
        self._outstanding: tuple[np.ndarray, int] | None = None
        self._rung_values: list[float] = []
        super().__init__(meta, level_indices, budget, seed, settings)  # runs the loop to its first rung

    # ------------------------------------------------------------------ interface
    def ask_batch(self) -> tuple[np.ndarray, int]:
        """The next rung: (points, one per row; level index)."""
        if self._outstanding is not None:
            raise RuntimeError("ask_batch called twice without tell_batch")
        self._outstanding = self._next
        X, level = self._outstanding
        return X.copy(), level

    def tell_batch(self, values, costs) -> None:
        """The values and costs of the whole rung, in row order."""
        if self._outstanding is None:
            raise RuntimeError("tell_batch called without a pending ask_batch")
        X, level = self._outstanding
        values, costs = [float(v) for v in values], [float(c) for c in costs]
        if not len(values) == len(costs) == len(X):
            raise ValueError(f"the rung has {len(X)} rows; got {len(values)} values and {len(costs)} costs")
        self._outstanding = None
        for x, value, cost in zip(X, values, costs):
            self._pending = (x, level)
            super().tell(value, cost)

    def ask(self):
        raise RuntimeError("BatchedBSES asks for whole rungs: use ask_batch")

    def tell(self, value, cost):
        raise RuntimeError("BatchedBSES is told whole rungs: use tell_batch")

    # ------------------------------------------------------------------ internals
    def _advance(self, value):
        """Called by the frozen __init__ (value None) and tell (one value): the loop goes on only after the rung's last value."""
        if value is None:
            return super()._advance(None)
        self._rung_values.append(value)
        if len(self._rung_values) < len(self._next[0]):
            return self._next
        values, self._rung_values = np.array(self._rung_values, dtype=float), []
        return super()._advance(values)

    def _eval(self, X, level):
        """One request for all rows, instead of one per row."""
        X = np.atleast_2d(X)
        if not len(X):  # the frozen _eval asks for nothing then
            return np.empty(0)
        v = yield (X.copy(), int(level))
        return v
