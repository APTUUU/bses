# Raw runs of the prototype rounds

This folder holds every run of the five prototype rounds: 9,520 runs with 3,663,087 trainings. They belong to
Section 4.2 and Table 4.2 of the thesis. The main study uses none of these runs.

| Folder | Runs | Trainings | Content |
|---|---:|---:|---|
| `round_1/main` | 910 | 368,887 | 13 methods on the first 7 tasks, 10 seeds |
| `round_2/first_batch` | 1,050 | 408,135 | 15 methods on the first 7 tasks, 10 seeds |
| `round_2/second_batch` | 350 | 127,248 | 5 methods on the first 7 tasks, 10 seeds |
| `round_2/fresh_tasks` | 650 | 225,608 | 13 methods on 5 fresh tasks, 10 seeds |
| `round_3/budget_50` | 1,080 | 435,820 | 9 versions, 50 full trainings |
| `round_3/budget_150` | 720 | 516,128 | 6 versions, 150 full trainings |
| `round_3/budget_150_swarm_of_small_strategies` | 120 | 106,450 | one version, 150 full trainings |
| `round_4/confirmation` | 1,720 | 503,767 | test of the finisher with new seeds |
| `round_5/selection` | 280 | 90,221 | choice among 4 faster fidelity controls |
| `round_5/confirmation` | 2,640 | 880,823 | test on 12 unused tasks and 12 seen tasks, 20 new seeds |

No run ended with an error.

## Files

`trainings.csv.gz` has one row for each training, in the order of the run.

| Column | Meaning |
|---|---|
| `cum_cost` | cost spent after this training, in full trainings |
| `level` | fidelity level, 0 is the cheapest and 3 is the full training |
| `value` | loss of the training, lower is better |
| `method`, `task`, `seed` | the run that this training belongs to |

`runs.csv.gz` has one row for each run.

| Column | Meaning |
|---|---|
| `method`, `task`, `seed` | the run |
| `B` | budget in full trainings. Where the column is missing, the budget is 50, or 150 in `round_3/budget_150` |
| `err` | error message, empty in every run |
| `wall`, `cpu`, `eval_time` | times in seconds: wall time, processor time, and time inside the benchmark |
| `n_evals`, `final_cost` | number of trainings and total cost |
| `tau_log` | rank agreement between two levels: cost, level, Kendall's tau, and its standard error in later rounds |
| `level_raises`, `start_log` | changes of the start level: cost and new level |
| `gen_log` | one entry per generation: cost, start level, swarm size, strategy size, random configurations, step size, shape learning on or off, best full loss, and share of the strategy in later versions |
| `h2_log` | cost at which the finisher started |
| `full_log` | rank agreement between the start level and full trainings |
| `restart_log`, `b8_log`, `b6_log`, `h1_log`, `e1_log`, `e4_log` | logs of parts that were dropped later |

`versions.csv` explains every method name in the data. `stored_tables/` holds the tables that were written after each round, under the
names that the reports in `prototype_rounds/` use.

## Names in the reports

The reports name the run files differently. This table shows where they are now.

| Name in the reports | Folder here |
|---|---|
| `proto_runs.csv`, `proto_evaluations.csv.gz` | `round_1/main` |
| `round2_runs.csv`, `round2_evaluations.csv.gz` | `round_2/first_batch` |
| `round2b_runs.csv`, `round2b_evaluations.csv.gz` | `round_2/second_batch` |
| `fresh_runs.csv`, `fresh_evaluations.csv.gz` | `round_2/fresh_tasks` |
| `h2conf_runs.csv`, `h2conf_evaluations.csv.gz` | `round_4/confirmation` |
| `h4conf_runs.csv`, `h4conf_evaluations.csv.gz` | `round_5/confirmation` |

`*_runs.csv` is `runs.csv.gz` and `*_evaluations.csv.gz` is `trainings.csv.gz`. All other CSV files that the reports name are in
`stored_tables/`. The first word of a table name is the round: `proto` is round 1, `round2`, `round2b`, and `fresh` are round 2, `round3` is
round 3, `h2conf` and `holdout` are round 4, and `h4dev`, `h4conf`, and `new4` are round 5.

## What is not stored

The prototype stored the cost, the level, and the loss of every training. It did not store the configurations. The runs of the
main study store the configurations as well.

## Check

`python rebuild_table_4_2.py` rebuilds the results of Table 4.2 and the two comparisons of the final version in Section 4.2 from
these files. It needs numpy, pandas, and scipy.

## Tasks

`mfh3_*` and `mfh6_*` are Hartmann functions with several fidelities. All other tasks come from YAHPO Gym: `iaml_*`, `nb301_*`,
`lcbench_*`, and `rbv2_*`. The number at the end is the instance of the scenario.
