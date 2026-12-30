# post_hoc: work done after the test results were known

Three parts. None of them changes the study's code or results.

- This folder: facts about the tasks and data sets, and the check without shared data sets (Appendix C).
- `short_trainings/`: how good the short trainings are, and which candidates were rejected (Sections 5.9 and 5.10).
- `population_check/`: PSO and DE with a population of 10 (Appendix C.6).

No optimizer runs in this folder itself.

| Script | Writes to `out/` |
| --- | --- |
| `openml_fetch.py` (network) | `openml_records.json`: OpenML's answers for every number, asked as data set id and as task id |
| `dataset_map.py` | `dataset_map.csv`, `shared_datasets.csv`, `dataset_differences.md` |
| `posthoc_shared.py` | `posthoc_report.md` and one CSV per table: `posthoc_a_*` (41 tasks), `posthoc_b_*` (33 tasks) |
| `task_details.py` | `task_details.csv` |
| `run_times.py` | `run_times.json`: first start and last end of the dev and test runs, in seconds since the first start of the phase |
| `licences.py` (network) | `benchmarks_licences.csv` |

`population_tables.py` turns the output of `population_check/` into the four files `population_10_*.csv` (Table C.6). `results/rebuild_tables.py`
calls it.

Run in this order from the repository root with `.venv-main/bin/python post_hoc/<script>`. `posthoc_shared.py` needs
`paper_assets/test/tables/`, and `run_times.py` and `task_details.py` need the unpacked runs in `results/`: run
`python results/unpack.py` first.

**The outputs of `posthoc_shared.py` are post hoc, decided after the test results were read.** Its files `*_budget_10_not_in_protocol.csv`
hold paired tests at budget 10, which docs/protocols/test_phase.md does not have: its sections 4 and 5 test at budget 50 only.
