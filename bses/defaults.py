"""Default settings of BSES and the switches that turn each component off (docs/bses_spec.md section 6).

Every setting lives here and can be set from experiments/methods.yaml, so the ablation variants need
no code changes. The defaults are the prototype's choice, "R2b core + H2". Only the values the spec
allows are accepted; anything else raises, so a typo cannot silently change the design.

The budget B is not a setting here: it is the `budget` argument of bses.optimizer.BSES (spec 10.1).
"""
from __future__ import annotations

DEFAULTS: dict = {
    "cat_handling": "mixed",
    "b1": "new",
    "b3": "gated",
    "split": "adaptive",
    "h2": "on",
    "h2_at": 0.75,
    "h2_cap": 0.05,
    "b1_raise": 0.30,
    "swarm": "on",
    "es": "on",
}

ALLOWED: dict = {
    "cat_handling": ("mixed", "continuous"),
    "b1": ("new", "old", "off"),
    "b3": ("gated", "always", "off"),
    "split": ("adaptive", "fixed"),
    "h2": ("on", "off"),
    "h2_at": (0.60, 0.75, 0.90),
    "h2_cap": (0.05,),
    "b1_raise": (0.20, 0.30, 0.40),
    "swarm": ("on", "off"),
    "es": ("on", "off"),
}

_ON_OFF = ("h2", "swarm", "es")


def resolve(settings: dict | None) -> dict:
    """Defaults updated by `settings`, checked against the allowed values.

    YAML 1.1 reads unquoted on/off as booleans, so True/False are accepted for the on/off switches,
    and False (or None) for b1 and b3 means "off".
    """
    out = dict(DEFAULTS)
    for k, v in (settings or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f"unknown BSES setting {k!r}")
        if k in _ON_OFF and isinstance(v, bool):
            v = "on" if v else "off"
        elif k in ("b1", "b3") and (v is None or v is False):
            v = "off"
        elif k in ("h2_at", "h2_cap", "b1_raise"):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"BSES setting {k} must be a number, got {v!r}")
            v = float(v)
        if v not in ALLOWED[k]:
            raise ValueError(f"BSES setting {k}={v!r} is not allowed; allowed: {ALLOWED[k]}")
        out[k] = v
    return out
