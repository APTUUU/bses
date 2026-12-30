# Task lists

- `dev.yaml`: 31 development tasks. BSES and its default setting were chosen on them.
- `test.yaml`: 47 test tasks. No method ran on them before the code was frozen.

Each entry names the benchmark, the instance, the fidelity with its range, the metric, and the carps configuration. `excluded` lists
every task that was removed, with the reason.

`analysis/phases.py` checks the SHA-256 of `test.yaml` and of `experiments/jobs/test.jsonl`.

| File | SHA-256 |
| --- | --- |
| `dev.yaml` | `121b77c4deedef21023010a779d1b9f34b2fbd3787e604944c64ffcb3eed3eeb` |
| `test.yaml` | `c0282b2a6b92cc3b4fef4f3816de46fd3615804ae795e927e30078f0f6841ca6` |

The choice of the tasks is documented in [docs/task_selection.md](../../docs/task_selection.md). The study rules are in [docs/study_rules.md](../../docs/study_rules.md).
