# Study rules

Comments in the code cite these rules as "study rule N". They were written down at the start of the project and kept their
numbers. The rules that are not listed here were about running the project (launches, tests before a merge, commits, backups).

1. Never change the experimental design without asking: task lists (`experiments/tasks/`), methods and settings
   (`experiments/methods.yaml`), budget B, seeds, cost model, metrics.
2. Before the tag v1.0-freeze exists, never run any method on test tasks. The only exception is the first load check: one random
   configuration per test task. After the tag, never change `bses/` without asking.
3. All methods use `benchmarks/cost.py` and the same incumbent rule (best full-fidelity value so far).
4. Never hide failures. A failed run is saved with status=failed and its error. Never retry with changed settings. Never drop a
   method, task or seed to avoid errors.
5. The optimizer never reads test metrics. Only `analysis/` reads them.
6. Change dependencies only through the lock files in `requirements/`, and ask first.
12. Never edit `reference/` or `prototype_rounds/`. They are the record of the prototype phase.

Rule 2 protects the study while it was running. If you want to run a test task yourself now, set `BSES_TEST_PHASE_ALLOWED=1`
(see the main README).
