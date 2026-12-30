"""T4, order invariance (docs/bses_spec.md section 10.2; section 2, rule 7).

BSES uses only the order of values. Replacing every value v by 3v + 7, or by exp(v), must give the same
asks. Checked on every T1 setting and toy task, seeds 0 and 1, up to the first evaluation that reaches B.
"""
import math

import pytest

from bses_reference import SETTINGS, TASK_NAMES, first_difference, port_asks, to_settings

TRANSFORMS = {"3v+7": lambda v: 3.0 * v + 7.0, "exp": math.exp}
CASES = [(s, t, sd) for s in SETTINGS for t in TASK_NAMES for sd in (0, 1)]


@pytest.mark.parametrize("setting,task,seed", CASES, ids=[f"{s}-{t}-s{sd}" for s, t, sd in CASES])
def test_t4_order_invariance(setting, task, seed):
    settings = to_settings(SETTINGS[setting])
    base = port_asks(settings, task, seed)
    for name, f in TRANSFORMS.items():
        other = port_asks(settings, task, seed, transform=f)
        diff = first_difference(base, other)
        assert diff is None, f"{name}: {diff[1]}"
