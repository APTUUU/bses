"""T1, reference equivalence (docs/bses_spec.md section 10.2): the main test of the port.

Every setting of reference/make_golden.py SETTINGS, on the three toy tasks, seeds 0-4. The reference
run_a1z runs live; the port runs through a minimal ask/tell driver. The (level, point) sequences must be
identical bit for bit up to and including the first evaluation where the cumulative cost reaches B.
"""
import pytest

from bses_reference import SETTINGS, TASK_NAMES, first_difference, port_asks, ref_asks, to_settings

CASES = [(s, t, sd) for s in SETTINGS for t in TASK_NAMES for sd in range(5)]


@pytest.mark.parametrize("setting,task,seed", CASES, ids=[f"{s}-{t}-s{sd}" for s, t, sd in CASES])
def test_t1_reference_equivalence(setting, task, seed):
    ref = ref_asks(setting, task, seed)
    port = port_asks(to_settings(SETTINGS[setting]), task, seed)
    diff = first_difference(ref, port)
    assert diff is None, f"{setting} / {task} / seed {seed}: first difference at {diff[1]}"
