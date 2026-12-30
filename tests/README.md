# tests

| Files | What they test |
| --- | --- |
| `test_bses_*.py`, `bses_reference.py`, `golden_env.py` | BSES against the prototype, the stored traces, and the specification |
| `test_cost.py`, `test_fidelity_map.py`, `test_hporlbench.py`, `test_servers.py` | cost model and benchmark code |
| `test_task_lists.py`, `test_methods.py`, `test_manifest.py`, `test_selection.py` | task lists, method settings, job lists, the choice of the default |
| `test_runner.py`, `test_reuse.py`, `test_cpu_env.py`, `test_cross_cpu.py`, `test_server_reuse_check.py` | runner and checks of the numbers |
| `test_analysis*.py`, `test_bayes_and_targets.py`, `test_parallel_check.py` | analysis programs, on invented results |
| `test_case_study.py`, `test_gpt_analysis.py`, `test_gpt_post_hoc.py` | GPT case study |
| `scoring_value_check.py`, `server_reuse_check.py` | two cloud checks from the time of the study. They are not run by pytest |
| `data/` | stored data for the tests |

Main command: `pytest -q`. Tests are skipped, with the reason in the output (`pytest -q -rs`), if benchmark data, PyTorch, a processor
feature, or the Git history of the study is missing.
