"""Toy tasks for the BSES reference tests. Pure NumPy, deterministic, no benchmark data needed.

MixedToy has every kind of dimension the real tasks have: continuous (one on a log scale), a log-scaled
integer, two categoricals and an ordinal. Its cheap levels are deliberately misleading for one categorical,
so B1 and B3 have something to react to. The hyperparameter classes below only carry the attributes that
bses_round2.task_meta reads; their class names match ConfigSpace's on purpose.

Values are minimised. Levels and costs follow the prototype rule (max/27, max/9, max/3, max) with max = 100.
"""
import math
import zlib
import numpy as np


class UniformFloatHyperparameter:
    def __init__(self, name, lower, upper, log=False):
        self.name, self.lower, self.upper, self.log = name, lower, upper, log


class UniformIntegerHyperparameter:
    def __init__(self, name, lower, upper, log=False):
        self.name, self.lower, self.upper, self.log = name, lower, upper, log


class CategoricalHyperparameter:
    def __init__(self, name, choices):
        self.name, self.choices = name, list(choices)


class OrdinalHyperparameter:
    def __init__(self, name, sequence):
        self.name, self.sequence = name, list(sequence)


_A3 = np.array([[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]])
_P3 = np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]], float)
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def _hartmann3(x):
    inner = np.sum(_A3 * (x[None, :] - 1e-4 * _P3) ** 2, axis=-1)
    return -float(np.sum(_ALPHA * np.exp(-inner)))


class MixedToy:
    """7 dimensions: x0, x1, x2 (x1 log-scaled), n (integer 1..64, log), c1 (3 choices), c2 (5 choices), o (ordinal)."""

    def __init__(self, label="mixed_toy"):
        self.name = label
        self.hps = [
            UniformFloatHyperparameter("x0", 0.0, 1.0),
            UniformFloatHyperparameter("x1", 1e-3, 1.0, log=True),
            UniformFloatHyperparameter("x2", 0.0, 1.0),
            UniformIntegerHyperparameter("n", 1, 64, log=True),
            CategoricalHyperparameter("c1", ["a", "b", "c"]),
            CategoricalHyperparameter("c2", ["p", "q", "r", "s", "t"]),
            OrdinalHyperparameter("o", [1, 2, 4, 8]),
        ]
        self.d = len(self.hps)
        self.levels = [4, 11, 33, 100]
        self.costs = [z / 100 for z in self.levels]
        self.fstar = None

    def evaluate(self, X, level):
        z = self.levels[level]
        s = math.log(z) / math.log(100)                       # 1 at full fidelity
        out = np.empty(len(X))
        for i, x in enumerate(np.atleast_2d(X)):
            x = np.asarray(x, float)
            n = int(min(max(round(math.exp(x[3] * math.log(64))), 1), 64))
            c1 = min(int(x[4] * 3), 2)
            c2 = min(int(x[5] * 5), 4)
            o = min(int(x[6] * 4), 3)
            f = _hartmann3(x[:3])
            f += 0.4 * (c1 != 1) + 0.1 * abs(c2 - 3) + 0.05 * abs(math.log2(n) - 4) + 0.08 * abs(o - 2)
            f += (1 - s) * (0.8 * (c1 == 0) - 0.6 * (c1 == 1) + 0.5 * x[0])   # cheap levels mislead on c1 and x0
            u = zlib.crc32(x.tobytes() + bytes([level]))
            f += (1 - s) * 0.3 * float(np.random.default_rng(u).standard_normal())
            out[i] = f
        return out
