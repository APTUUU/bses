# bses_carps: the adapter

Connects BSES with search spaces of ConfigSpace and with the carps framework.

| File | Content |
| --- | --- |
| `encoding.py` | from a point in the unit cube to a valid configuration, and the fidelity levels of a task |
| `adapter.py` | BSES as a carps optimizer |
| `dummy.py` | a random stand-in with the interface of BSES, used in the pilot |

Main command: none. The runner in `experiments/` uses the adapter.
