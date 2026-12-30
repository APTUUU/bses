"""The ES part of BSES: MixedES (default) and PlainES (docs/bses_spec.md sections 5.2 to 5.4).

MixedES ports reference/bses_round2.py::MixedES together with the H2 recentre of
reference/bses_round3.py::MixedES3 (only its separable path: E1's full covariance is not part of BSES).
PlainES ports reference/bses_round2.py::PlainES. Random draws happen in the reference's order.
"""
from __future__ import annotations

import math

import numpy as np

from bses.components.sepes import SepES


class MixedES:
    """SepES over numeric and integer dimensions, one probability vector per categorical dimension."""
    ETA_CAT, QMIN = 0.3, 0.02

    def __init__(self, meta, rng, sigma0=0.3):
        self.d = len(meta)
        self.num = np.array([i for i, (k, _) in enumerate(meta) if k != "cat"], int)
        self.cat = [(i, K) for i, (k, K) in enumerate(meta) if k == "cat"]
        self.floor = np.array([meta[i][1] if meta[i][0] == "int" else 0.0 for i in self.num])
        self.es = SepES(len(self.num), rng.random(len(self.num)), sigma0) if len(self.num) else None
        self.q = [np.full(K, 1.0 / K) for _, K in self.cat]

    def step_size(self):
        if self.es is None:
            return float("nan")
        return float(self.es.sigma * math.exp(0.5 * np.mean(np.log(self.es.D2))))

    def _apply_floor(self):
        """Integer dimensions keep a minimum step; the change persists (spec section 5.2)."""
        if self.es is not None and self.floor.any():
            self.es.D2 = np.maximum(self.es.D2, (self.floor / self.es.sigma) ** 2)

    def sample(self, n, rng):
        X = np.empty((n, self.d))
        if self.es is not None:
            self._apply_floor()
            X[:, self.num] = self.es.sample(n, rng)
        for (i, K), q in zip(self.cat, self.q):
            X[:, i] = (rng.choice(K, size=n, p=q) + 0.5) / K
        return X

    def update(self, Xsel, cheap=None, rate=0.0):
        shaped = False
        if self.es is not None:
            Y, w, mueff = self.es.update_mean_sigma(Xsel[:, self.num])
            if cheap is not None and rate > 0:
                shaped = bool(self.es.shape_from_cheap(cheap[0][:, self.num], cheap[1], rate))
            if not shaped:
                self.es.update_shape_rankmu(Y, w, mueff)
        if self.cat:
            w, _ = SepES.weights(len(Xsel))
            for j, (i, K) in enumerate(self.cat):
                k = np.minimum((Xsel[:, i] * K).astype(int), K - 1)
                freq = np.bincount(k, weights=w, minlength=K)
                q = self.q[j] + self.ETA_CAT * (freq - self.q[j])
                q = np.maximum(q, self.QMIN)
                self.q[j] = q / q.sum()
        return shaped

    def recentre(self, x, first, cap=0.05):
        """H2 (spec section 5.4): centre on x; on the first endgame generation cap the step once."""
        if self.num.size:
            e = self.es
            e.m = np.clip(x[self.num].copy(), 0.0, 1.0)
            if first:
                e.sigma = min(e.sigma, cap / math.exp(0.5 * float(np.mean(np.log(e.D2)))))
                e.ps = np.zeros_like(e.ps)
        for j, (i, K) in enumerate(self.cat):
            k = min(int(x[i] * K), K - 1)
            oh = np.zeros(K)
            oh[k] = 1.0
            q = 0.7 * self.q[j] + 0.3 * oh
            q = np.maximum(q, self.QMIN)
            self.q[j] = q / q.sum()


class PlainES:
    """One SepES over all d dimensions; categorical coordinates are treated as numbers (round 1)."""

    def __init__(self, d, rng, sigma0=0.3):
        self.es = SepES(d, rng.random(d), sigma0)
        self.cat = []

    def sample(self, n, rng):
        return self.es.sample(n, rng)

    def step_size(self):
        return float(self.es.sigma * math.exp(0.5 * np.mean(np.log(self.es.D2))))

    def update(self, Xsel, cheap=None, rate=0.0):
        Y, w, mueff = self.es.update_mean_sigma(Xsel)
        shaped = bool(cheap is not None and rate > 0 and self.es.shape_from_cheap(cheap[0], cheap[1], rate))
        if not shaped:
            self.es.update_shape_rankmu(Y, w, mueff)
        return shaped

    def recentre(self, x, first, cap=0.05):
        """NEW (spec section 5.4): MixedES's H2 rule on all d dimensions, with no categorical vectors.
        The reference PlainES has no recentre step; this combination exists only for the dev grid."""
        e = self.es
        e.m = np.clip(np.asarray(x, float).copy(), 0.0, 1.0)
        if first:
            e.sigma = min(e.sigma, cap / math.exp(0.5 * float(np.mean(np.log(e.D2)))))
            e.ps = np.zeros_like(e.ps)
