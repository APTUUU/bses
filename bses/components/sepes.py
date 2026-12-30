"""SepES, the numeric engine of BSES (docs/bses_spec.md section 5.1).

A line-by-line port of reference/bses_prototype.py::SepES, which reference/bses_round3.py::SepES3
extends with an evolution path `pc`. With the default switches that path has no effect and draws no
random numbers, so it is left out (spec section 5.1, last point). The numerics, including the order of
floating-point operations, are the reference's, so that test T1 can compare bit for bit.
"""
from __future__ import annotations

import math

import numpy as np


def reflect(X):
    """Reflect into [0, 1]: m = X mod 2, then m if m <= 1 else 2 - m (spec section 4.3)."""
    X = np.mod(X, 2.0)
    return np.where(X > 1.0, 2.0 - X, X)


class SepES:
    def __init__(self, d, m0, sigma0, D2=None):
        self.d = d
        self.m = np.array(m0, float)
        self.sigma = float(sigma0)
        self.D2 = np.ones(d) if D2 is None else np.array(D2, float)
        self.ps = np.zeros(d)
        self.chiN = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        self._clamp()

    @staticmethod
    def weights(mu):
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        return w, 1.0 / float(np.sum(w ** 2))

    def sample(self, n, rng):
        return reflect(self.m + self.sigma * np.sqrt(self.D2) * rng.standard_normal((n, self.d)))

    def steps(self, X):
        Y = (X - self.m) / self.sigma
        nz = np.linalg.norm(Y / np.sqrt(self.D2), axis=1)
        cap = math.sqrt(self.d) + 2.0
        return Y * np.minimum(1.0, cap / np.maximum(nz, 1e-12))[:, None]

    def update_mean_sigma(self, Xsel):
        """Mean and CSA step-size update from the selected points, best first."""
        w, mueff = self.weights(len(Xsel))
        Y = self.steps(Xsel)
        yw = w @ Y
        self.m = np.clip(self.m + self.sigma * yw, 0.0, 1.0)
        cs = (mueff + 2) / (self.d + mueff + 5)
        ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (self.d + 1)) - 1) + cs
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * mueff) * (yw / np.sqrt(self.D2))
        self.sigma = float(np.clip(self.sigma * math.exp((cs / ds) * (np.linalg.norm(self.ps) / self.chiN - 1)),
                                   1e-3, 0.6))
        return Y, w, mueff

    def update_shape_rankmu(self, Y, w, mueff):
        """Rank-mu update of the diagonal, used when B3 does not act."""
        d = self.d
        cmu = min(1.0, (d + 2) / 3 * 2 * (0.25 + mueff + 1 / mueff - 2) / ((d + 2) ** 2 + mueff))
        self.D2 = (1 - cmu) * self.D2 + cmu * (w @ (Y ** 2))
        self._clamp()

    def shape_from_cheap(self, Xc, vc, rate):
        """B3: shape from cheap points, keeping the geometric mean of D2. Returns True if it acted."""
        d = self.d
        if rate <= 0 or len(Xc) == 0:
            return False
        Z = (Xc - self.m) / (self.sigma * np.sqrt(self.D2))
        inside = np.linalg.norm(Z, axis=1) <= math.sqrt(d) + 2
        n = int(inside.sum())
        if n < max(2 * d, 10):
            return False
        Xs, vs = Xc[inside], vc[inside]
        k = n // 2
        w, _ = self.weights(k)
        T = Xs[np.argsort(vs)[:k]]
        mt = w @ T
        S = w @ ((T - mt) ** 2) + 1e-12
        logS = np.log(S)
        logS -= logS.mean()
        logD = np.log(self.D2)
        g = logD.mean()
        self.D2 = np.exp(g + (1 - rate) * (logD - g) + rate * logS)
        self._clamp()
        return True

    def _clamp(self):
        logD = np.log(self.D2)
        g = logD.mean()
        self.D2 = np.exp(g + np.clip(logD - g, -4, 4))
