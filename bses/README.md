# bses: the optimizer

BSES as a plain ask-and-tell optimizer. It works on points in the unit cube and knows nothing about benchmarks, ConfigSpace or carps.
Every rule is in [docs/bses_spec.md](../docs/bses_spec.md).

| File | Content |
| --- | --- |
| `optimizer.py` | the class `BSES` with `ask()`, `tell(value, cost)` and `full_fidelity_incumbent()`, and the main loop |
| `defaults.py` | the default settings and the switches that turn a part off |
| `schedule.py` | sizes of the races, fidelity control |
| `components/es.py`, `components/sepes.py` | the evolution strategy with category probabilities and shape learning |
| `logging.py` | what BSES logs about itself |
| `encoding.py` | empty. The encoding is in `bses_carps/encoding.py` |

Names in the code: B1 is the fidelity control, B3 the gated shape learning, H2 the finisher.

Main command: none. The section "BSES on your own problem" in the [main README](../README.md) shows how to use the class.
