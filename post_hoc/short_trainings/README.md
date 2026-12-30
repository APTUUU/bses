# Short trainings and rejected candidates (Sections 5.9 and 5.10 of the thesis)

**Post hoc: chosen after the results of the test phase were known.** Definitions, decisions and readings:
[docs/protocols/short_trainings.md](../../docs/protocols/short_trainings.md). No optimizer runs here, and nothing of the study's code or stored results is changed.

| File | What it does |
| --- | --- |
| `rules.py` | the definitions as plain functions |
| `plan.py` | the random configurations, the candidates, and every question to ask (`work/plan/`) |
| `modal_app.py`, `ask.py` | ask Modal for the values (`work/answers/`); images, CPU settings, memory and Volume of the test runs |
| `count_archives.py` | check 4: the counts from the result archives, with code of its own |
| `verify.py` | after the launch: are all values there, and do BoLT's stored and repeated values agree |
| `build.py`, `report.py` | the five checks, then every file in `out/` |
| `tests/` | `.venv-main/bin/python -m pytest -q post_hoc/short_trainings/tests` |

Order: `count_archives.py`, `plan.py`, `ask.py --timing`, `ask.py --projection`, `ask.py --launch`, `verify.py`, `build.py`. `work/` holds the questions and the raw answers. `python results/unpack.py` puts the stored ones there, so `verify.py` and `build.py` run without a new launch. The outputs in `out/` keep every returned value. The `.csv.gz` files that `build.py` writes can have another size than the stored ones, but the content is the same.

| Output in `out/` | Content |
| --- | --- |
| `random_values.csv.gz`, `random_configs.csv.gz` | part A: every random configuration at every BSES level |
| `candidates.csv.gz` | part B: every candidate of every run with its main value and regret at full fidelity |
| `parts_per_run.csv` | one row per run: search part, final regret, selection part, highest fidelity of the best candidate, counts |
| `summary_per_task.csv` | one row per task: part A, and the medians of part B over the 20 seeds |
| `checks.json`, `report.md` | the five checks with their numbers; the report |

`config_id` = the first 16 characters of the SHA-256 of `analysis.collect.config_key(config)`. In `summary_per_task.csv`, `level0` to `level3` are BSES's level numbers (tasks with
fewer levels start at level 1 or 2), and `_search_loss` marks part A, 5c.
