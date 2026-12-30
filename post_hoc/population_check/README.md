# PSO and DE with a population of 10

**Post hoc: chosen after the results of the test phase were known.** Rule, decisions and readings: [docs/protocols/population_check.md](../../docs/protocols/population_check.md). Nothing of the study's code or stored results is changed.

| File | What it does |
| --- | --- |
| `methods.yaml` | the two versions, and the two default sizes written out for the reproduction test |
| `versions.py`, `child.py` | give them to experiments/runner.py; the child process also writes `population.json` (what the optimizer object says) |
| `jobs.jsonl` | the 1,880 jobs |
| `modal_app.py`, `launch.py` | the Modal functions (images and settings of the test runs) and the launcher |
| `analyse.py` | checks 1 to 4, the two main tests, the descriptive tables |
| `recheck.py` | check 5: the two main tests with separate code from the archives |
| `report.py`, `deviations.md` | `out/report.md` |
| `../population_tables.py` | the four files `population_10_*.csv` in `results/tables/tables/`, from the files in `out/` |
| `tests/` | `.venv-main/bin/python -m pytest -q post_hoc/population_check/tests` |

Order: `analyse --rehearsal`, `launch --repro`, `launch --projection`, `launch --launch`, `launch --fetch DIR`, `analyse --run`, `recheck.py`, `report`. `work/` holds working files and is not in this repository, so `report` cannot be run again without a new launch.
