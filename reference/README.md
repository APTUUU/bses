# reference: the prototype code

The code of the prototype rounds. The final version in `bses/` was written again from the function `run_a1z` in
`bses_round4.py`. The tests compare both versions candidate by candidate.

| File | Content |
| --- | --- |
| `bses_prototype.py`, `bses_round2.py`, `bses_round3.py`, `bses_round4.py` | the prototypes of the rounds |
| `prototype_tasks.txt` | the tasks of the rounds |
| `toy_tasks.py` | three artificial tasks for the tests |
| `make_golden.py`, `golden/` | stored traces of the prototype and the program that wrote them |

Main command, the comparison: `pytest -q tests/test_bses_t1_reference.py`
