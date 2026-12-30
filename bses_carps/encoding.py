"""Unit-cube encoding and fidelity levels for BSES, done by the carps adapter (docs/bses_spec.md).

Spec section 2 says the adapter (bses_carps/) encodes and decodes, and bses/ only sees `meta`, one
entry per dimension. Spec section 3 gives the fidelity levels. Everything here is taken from those two
sections; nothing is chosen here.

meta entries and decoding of x in [0, 1]:
  UniformFloat linear     ("num", None)   lower + x (upper - lower), clipped
  UniformFloat log        ("num", None)   exp(log lower + x (log upper - log lower)), clipped
  UniformInteger linear   ("int", 0.5/(upper - lower + 1))   as float, round (half to even), clip
  UniformInteger log      ("int", 0.5 log((lower+1)/lower) / log(upper/lower))   as log float, round, clip
  Ordinal, sequence s     ("int", 0.5/len(s))   s[min(int(x len(s)), len(s) - 1)]
  Categorical, K choices  ("cat", K)      choices[min(int(x K), K - 1)]
  Constant                not a dimension, always its value
Rules: dimension order = ConfigSpace's hyperparameter order without constants; fidelity parameters
are not part of the space; inactive hyperparameters are removed after decoding; other numeric types
(Normal, Beta) raise (spec rule 4: report the task first); a forbidden clause raises (decision D1-b in spec section 11:
no task has one, so only the check is implemented).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from ConfigSpace import (CategoricalHyperparameter, Configuration, ConfigurationSpace, Constant,
                         OrdinalHyperparameter, UniformFloatHyperparameter, UniformIntegerHyperparameter)
from ConfigSpace.util import deactivate_inactive_hyperparameters

from benchmarks.cost import FidelitySpec


class Encoder:
    """Decode unit-cube points into valid configurations of one ConfigurationSpace."""

    def __init__(self, cs: ConfigurationSpace):
        self.cs = cs
        if list(cs.forbidden_clauses):
            raise NotImplementedError(
                "forbidden clauses: only the check is implemented (decision D1-b); this space has some")
        self.dims: list[Any] = []
        self.constants: dict[str, Any] = {}
        self.meta: list[tuple[str, Any]] = []
        for hp in cs.values():
            if isinstance(hp, Constant):
                self.constants[hp.name] = hp.value
                continue
            if isinstance(hp, UniformFloatHyperparameter):
                self.meta.append(("num", None))
            elif isinstance(hp, UniformIntegerHyperparameter):
                if hp.log:
                    eps = 0.5 * math.log((hp.lower + 1) / hp.lower) / math.log(hp.upper / hp.lower)
                else:
                    eps = 0.5 / (hp.upper - hp.lower + 1)
                self.meta.append(("int", eps))
            elif isinstance(hp, OrdinalHyperparameter):
                self.meta.append(("int", 0.5 / len(hp.sequence)))
            elif isinstance(hp, CategoricalHyperparameter):
                self.meta.append(("cat", len(hp.choices)))
            else:
                raise NotImplementedError(
                    f"{hp.name}: hyperparameter type {type(hp).__name__} is not in spec section 2's table "
                    "(rule 4: report the task before implementing it)")
            self.dims.append(hp)

    @property
    def d(self) -> int:
        return len(self.dims)

    def decode_values(self, x: np.ndarray) -> dict[str, Any]:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.d,):
            raise ValueError(f"expected a point with {self.d} coordinates, got shape {x.shape}")
        values: dict[str, Any] = {}
        for hp, xi in zip(self.dims, x):
            xi = float(xi)
            if isinstance(hp, UniformFloatHyperparameter):
                if hp.log:
                    v = math.exp(math.log(hp.lower) + xi * (math.log(hp.upper) - math.log(hp.lower)))
                else:
                    v = hp.lower + xi * (hp.upper - hp.lower)
                values[hp.name] = float(min(max(v, hp.lower), hp.upper))
            elif isinstance(hp, UniformIntegerHyperparameter):
                if hp.log:
                    v = math.exp(math.log(hp.lower) + xi * (math.log(hp.upper) - math.log(hp.lower)))
                else:
                    v = hp.lower + xi * (hp.upper - hp.lower)
                values[hp.name] = int(min(max(round(v), hp.lower), hp.upper))
            elif isinstance(hp, OrdinalHyperparameter):
                s = hp.sequence
                values[hp.name] = s[min(int(xi * len(s)), len(s) - 1)]
            else:
                c = hp.choices
                values[hp.name] = c[min(int(xi * len(c)), len(c) - 1)]
        values.update(self.constants)
        return values

    def decode(self, x: np.ndarray) -> Configuration:
        """A valid Configuration: inactive hyperparameters removed (spec section 2, rule 2)."""
        config = deactivate_inactive_hyperparameters(self.decode_values(x), self.cs)
        config.check_valid_configuration()
        return config


LISTED_FIDELITY_KEYS = ("fidelity_values", "fidelity_sequence", "fidelity_choices")


def check_no_listed_fidelity(entry: dict) -> None:
    """Spec section 3, rule 4 (listed fidelity values) is not implemented: only this check, which raises
    if a task entry lists its fidelity values (no dev or test task needs the rule).
    carps's FidelitySpace knows only a min and a max, so a task entry is the only place such a list
    could come from."""
    found = [k for k in LISTED_FIDELITY_KEYS if k in entry]
    if found:
        raise NotImplementedError(f"task {entry.get('id')}: listed fidelity values ({', '.join(found)}) are not "
                                  "supported by BSES (spec section 3, rule 4: only the check is implemented)")


def fidelity_levels(spec: FidelitySpec) -> dict[int, float]:
    """Kept level index -> fidelity, in the benchmark's own units (spec section 3, rules 1 and 3).

    Candidates f_max/27, f_max/9, f_max/3, f_max, each raised to at least f_min; integer fidelities
    rounded with Python's round. Duplicates are dropped counting from the top, and each kept level keeps
    its index (YAHPO repl 1..10 -> {1: 1, 2: 3, 3: 10}; BoLT model size -> {2: 0, 3: 1}).
    """
    f_min, f_max = spec.min, spec.max
    cand = [max(f_min, f_max / 27), max(f_min, f_max / 9), max(f_min, f_max / 3), f_max]
    if spec.integer:
        cand = [round(c) for c in cand]
    kept: dict[int, float] = {}
    for i in (3, 2, 1, 0):
        if cand[i] not in kept.values():
            kept[i] = cand[i]
    return dict(sorted(kept.items()))
