"""A stand-in objective for tests of the GPT case study: a smooth loss-like function, no training."""
from __future__ import annotations

import math

import numpy as np


def standin_objective(seed: int, s_max: int):
    """Loss-like: a configuration's quality (a fixed random function of its values) plus a term that falls with steps."""
    def f(config, steps, i):
        c = dict(config)
        q = (math.log10(c["learning_rate"]) + 2.5) ** 2 + 2 * c["dropout"] + 0.5 * abs(c["beta2"] - 0.98) * 10 \
            + 0.2 * c["lr_floor"] + 0.1 * c["warmup_fraction"] + 0.05 * abs(math.log10(c["weight_decay"]) + 2)
        noise = float(np.random.default_rng([int(seed), int(i), 11]).normal(0, 0.01))
        return 1.5 + 0.3 * q + 2.0 * (s_max / 27 / float(steps)) ** 0.5 + noise
    return f
