# results: all results of the study

| Folder or file | Content |
| --- | --- |
| `tables/` | the result tables that belong to the thesis (its supplementary file) |
| `inputs/` | files that the analysis and figure scripts read |
| `raw/` | the raw runs of the study and of the prototype rounds |
| `unpack.py` | puts raw results and inputs where the programs of the study look for them |
| `rebuild_tables.py` | builds `tables/` again and compares, prints the numbers of Chapter 5, draws the figures |

Main command: `python results/rebuild_tables.py --figures`

**Words used below.** Regret is normalized: 0 is the best and 1 the worst value of a task (Section 4.7 of the thesis). FFE means
full-fidelity evaluations: 1 FFE is the cost of one full training. The search loss is the value that the optimizers see. The scoring
value is the value that decides on the 8 noisy tasks. Lower is better in every column with a loss or a regret. The short ids of methods
and tasks are explained in [docs/names.md](../docs/names.md).

**Commit ids.** The commit ids in `code_commit` and similar fields are internal version ids of the code.

**Times.** Times are given in seconds since the first start of a phase. Calendar dates are not part of this release. The first start is 0,
so the order and the length of the runs can be read from the numbers. The three load checks, the timing runs of the GPT and the
processor checks (`cross_cpu_*`) stored only the time at which each file was written. There, 0 is the first time that was recorded. A file
that stands alone has the time 0. The clock times in the log files were changed in the same way: `[123 s]`. A new run of the programs
still writes clock times.

**Changes against the original files.** The id of the cloud container in `meta.json` was replaced by a neutral number
(`container-0001` and so on). The same container has the same number everywhere. In `inputs/load_check/` and in
`raw/technical_checks/`, the folder name of a cloud volume was replaced by `[removed]`. The same was done with the paths and cloud
addresses in two log files of a failed first attempt (`cross_cpu_2`). Dates and clock times were replaced as described above, and
dates were taken out of four file names in `raw/gpt/o1/`. All files in the archives have the same file time. No result was changed.

## tables/

`tables/README.txt` came with the supplementary file. The CSV files are in `tables/tables/`.

| File | Rows | Columns |
| --- | --- | --- |
| `regret_of_every_run.csv.gz` (in `tables/`) | one per task, method and seed; two on the noisy tasks | `number`, `task`, `method`; `value`: main analysis or search loss; `seed`; `0` to `50`: regret after so many FFE |
| `tasks.csv` | 47 test tasks | `number`, `task`, `domain`, `learner or model`, `dataset or environment`; `best value` and `worst value` define the regret |
| `median_regret_10_FFE.csv`, `median_regret_50_FFE.csv`, and the same with `_search_loss` | 47 tasks | `number`, `task`, then one column per method: the median regret over 20 seeds |
| `wilcoxon_tests_50_FFE.csv` | one per analysis and compared method | `analysis`: which tasks and values; `BSES against`; three counts of tasks; `effect size`; `raw p`; `median_other`, `median_bses`: median regret over the tasks; `median_difference`; `corrected p` (Holm) |
| `bayes_all_widths.csv` | one per budget, method and width | `budget`, `group`, `BSES against`; `width` of practical equivalence; three probabilities that add up to 1 |
| `fixed_targets.csv` | 9 methods | for the regret targets 0.1, 0.05 and 0.01: share of runs that reached it by 10 and by 50 FFE, and the median cost |
| `test_metric.csv` | 11 tasks | `number`, `task`, one column per method: median test metric |
| `runs_that_ended_early.csv` | one per method and task | `runs`: how many of 20; `lowest cost`, `highest cost`: cost at the end |
| `development_settings.csv` | settings 2 to 17 | `number`; `median_regret` of the setting and of the default; `direction`: does the setting have the lower median; three counts of tasks; `rank_sum_better`, `rank_sum_worse`; `p_raw`, `p_holm`; `passes`: does it replace the default |
| `short_trainings.csv` | 47 tasks | the columns of `post_hoc/short_trainings/out/summary_per_task.csv`, see below |
| `population_10_regret_of_every_run.csv` | 1,880 runs | `number`, `task`, `method`, `seed`, regret at 10 and at 50 FFE |
| `population_10_medians.csv` | 47 tasks | median regret of PSO and DE with a population of 10, at 10 and 50 FFE |
| `population_10_tests.csv` | 2 | the columns of `wilcoxon_tests_50_FFE.csv` |
| `population_10_mean_ranks.csv` | 8 | `tasks`, `FFE`, `populations of PSO and DE`, then the mean rank of each method |
| `published_results.csv` | 24 classical tasks | for four baselines: our value (`ours`), the published value (`carps`), and their difference as a share of the range of the task |
| `gpt_runs.csv` | 16 GPT runs | `status`, `error`, `stop_reason`; `n_evals`: trainings; `total_cost` in FFE; `n_full_fidelity_evals` |
| `gpt_losses_per_run.csv` | 16 | `training that made the incumbent`: its index in the run; `test loss`, `validation loss`; `diverged`; `incumbent changed after the budget` |
| `gpt_times_per_run.csv` | 16 | seconds: whole run, trainings, optimizer, set-up of the optimizer, processor time of BSES |
| `gpt_fidelity_check.csv` | 3 lengths of training | `steps`, `against`: the full length; `n_configurations`; `spearman`; `top5_overlap`: how many of the five best agree; the two lists of the five best |
| `gpt_stories.csv` | 12 | `method`, `seed`, `prompt`, `text` |
| `gpt_diverged.csv` | 6 | `set` of trainings, `runs`, `trainings`, `diverged` |
| `gpt_data_hashes.csv` | 18 | `sha256` and name of each data file of the GPT study |
| `parallel_speedup.csv` | one per method, version, scenario and number of GPUs | `n`: runs; `minutes_*`: simulated time; `speed-up *`: against the run as logged; `ratio to one GPU *`: against the simulation with one GPU; each as median, minimum and maximum |
| `parallel_delays.csv` | one per method, version, GPUs and delay | the same, with `start-up (s)` and `waiting per training (s)` |
| `parallel_design_ceiling.csv` | one per start level and version | `trainings`, `rungs`; `steps_one_worker`; `steps_waiting_chain`: the longest training of each rung added up; `design_ceiling`: their ratio; `simulated_64_*`: speed-up with 64 GPUs over the `n` generations or runs in `simulated_over` |

**Published values.** The columns `carps` in `published_results.csv` (Table E.1 of the thesis) come from Figure 13 on page 31 of the
carps paper, arXiv:2506.06143, version 2. `analysis/published_results.py` reads them from the PDF and writes the whole file. The paper is
not part of this repository.

## inputs/

| Folder or file | Content | Read by |
| --- | --- | --- |
| `scores/test/`, `scores/dev/` | one JSON file per task with scoring values or test metrics | `analysis/`, `figures/results_data.py` |
| `test/tables/` | tables of the main analysis, as `analysis.run` wrote them. Its table of computing time is left out, because it held the cloud cost | figure scripts, `post_hoc/` |
| `test/exploratory/tables/` | Bayesian test and fixed targets, as `bayes_and_targets.py` wrote them | figure scripts |
| `development_selection/` | the choice of the default setting | `figures/make_appendix.py` |
| `gpt/`, `parallel/` | tables of the GPT case study and of the parallel simulation | figure scripts |
| `comparison_with_carps.csv` | our values and the published values of carps on 24 tasks. Same columns as `published_results.csv` | `figures/make_appendix.py` |
| `population_check_scores/bolt.json` | scoring values of the BoLT configurations of the population check | `post_hoc/population_check/` |
| `load_check/` | one configuration per task from the first check of the benchmarks | tests, `experiments/cross_cpu.py` |
| `setup_data/rl_grid_optima.json` | best search loss of the three development grids of HPO-RL-Bench | `analysis/selection.py` |

**Scores.** `configs` and `values` are lists of the same length: a configuration and its scoring value (BoLT: the value without noise) or test
metric (LCBench, JAHS-Bench-201). `search` holds the search loss of the same configurations. In the HPO-RL-Bench files, `rows` lists every
configuration of the grid with `search` (seeds 0 to 2) and `score` (seeds 6 to 9). `request_sha256`, `n_configs`, `server` and `host` describe the request and the machine.

**HPO-RL-Bench.** The results on HPO-RL-Bench tasks contain values from that benchmark: the complete result grids in `inputs/scores/`, and single values
in the run logs and in the short trainings. We found no license for this data, and our licenses do not cover these values. Ask the
authors of HPO-RL-Bench for their permission before you publish them again.

**Columns that occur in many of these tables.** `task_id`, `method` or `method_id`, `seed`, `status`; `budget`: cost in FFE;
`median_regret_*`; `tasks_better`, `tasks_worse`, `tasks_equal`: tasks on which BSES has the lower, higher or same regret; `effect_size`;
`p_raw`, `p_holm`; `conclusion`.

| File | Other columns |
| --- | --- |
| `test/tables/checks.csv`, `result_checks.csv` | `check`, `result`, `detail` of the checks before the analysis |
| `regret_bounds.csv` | `best`, `worst` and their `source`; the same for the check with the search loss |
| `regret_medians_*.csv`, `final_search_values.csv` | one column per method |
| `mean_rank_over_budget.csv` | `budget` in steps of 0.1 FFE, one column per method |
| `friedman_nemenyi.csv` | `mean rank`, `p Friedman`, `critical difference`, `different from`: methods that differ significantly |
| `domains_*.csv` | median regret and mean rank per domain. The name of the column gives the number of tasks |
| `rl_interquartile_mean.csv` | `value`: scoring value or search loss; `iqm`; `lower`, `upper`: 95% bootstrap interval |
| `sensitivity_*.csv` | checks of the protocol. `dc`: without the two tasks that share a dataset with a prototype task; `search`: with the search loss; `changes side`: does the conclusion change |
| `task_portfolio.csv`, `methods.csv` | the tasks and the methods with their settings |
| `test_metric.csv`, `test_metric_long.csv` | `metric`, `better`: high or low; `runs_with_incumbent` |
| `exhausted_runs.csv`, `failed_runs.csv` (empty), `runs_without_value.csv` | runs that ended early, failed runs, runs without a full training by 10 and 50 FFE |
| `bses_cpu_time.csv` | processor seconds of BSES per run: `median`, `mean`, `max` |
| `bayes_*.csv` | probabilities for three widths (`ROPE`) of practical equivalence |
| `development_selection/run_regret_at_B.csv` | `total_cost`, `incumbent_at_B`: best value at the budget, `best`, `worst`, `regret_at_B` |
| `development_selection/heatmap.csv` | the settings with other values of two constants: `b1_raise` and `h2_at` |
| `development_selection/wilcoxon_vs_S01.csv` | as `development_settings.csv` above |
| `gpt/o1_runs.csv`, `t1_*.csv`, `t2_*.csv`, `t3_*.csv`, `s1_stories.csv` | as the `gpt_*` tables above. Half A is the validation half and half B the test half |
| `gpt/f1_*.csv` | cost of the first full training, and the best loss at two budgets |
| `gpt/exploratory/level_use_*.csv` | `n_48` to `n_1296`: trainings with so many steps; `cost_*`, `share_*`: their cost and share of the budget |
| `gpt/exploratory/rank_change_*.csv` | loss, rank and change of rank of the 40 configurations at each length, and the correlation with the learning rate |
| `gpt/exploratory/mojibake_count.csv` | stories with wrongly decoded characters in each data file |
| `parallel/bses_rungs.csv`, `bses_rung_sizes.csv`, `bses_replay_per_run.csv` | the rungs of the four BSES runs, and the check that the replay asks for the same configurations |
| `parallel/speedup*.csv`, `sensitivity.csv`, `design_ceiling.csv` | as the `parallel_*` tables above |
| `parallel/training_times_per_level.csv` | `wall_s_*`: seconds of a training; `proportional_to_steps_s`: what a time proportional to the steps would give |

## raw/

| Files | Content |
| --- | --- |
| `test__<method>.tar.gz` (14) | the 13,160 runs of the test phase |
| `dev__<method>.tar.gz` (25) | the 7,750 runs of the development phase |
| `population_check__<method>.tar.gz` (2) | the 1,880 runs of PSO and DE with a population of 10 |
| `pilot__<method>.tar.gz` (9) | the pilot. `bses_dummy` is a random stand-in, not BSES |
| `reuse_check__*.tar.gz` (2) | the same jobs on separate and on shared machines |
| `bses_check__bses.tar.gz`, `smoke__smac_mf.tar.gz` | small checks before the development phase |
| `short_trainings__answers.tar.gz` | the short trainings of Sections 5.9 and 5.10: every question (`plan/`) and every raw answer (`answers/`), with counts and launch times. Two files with cloud costs are left out |
| `technical_checks/*.tar.gz` (8) | the raw files of small technical checks, see below |
| `prototype_runs/` | the 9,520 runs of the five prototype rounds, with their own [README](raw/prototype_runs/README.md) |
| `gpt/o1/<method>/` | the 16 tuning runs of the GPT case study |
| `gpt/o1/reliability/` | 40 random configurations, each trained with 48, 144, 432 and 1,296 steps |
| `gpt/o1/pilot/` | timing runs. Five planning files with cloud prices are left out |
| `gpt/t1/` | the final trainings with the test loss (`rows.jsonl`), the sample stories (`s1.jsonl`), and their plan |

The archives in `technical_checks/`. No table or figure of the thesis uses them. `cross_cpu_*` are behind the sentence in Section 4.9 that
only the values of BoLT depend on the processor. `tar -xzf <archive> -C results` unpacks one of them.

| Archive | Files | Check |
| --- | ---: | --- |
| `cross_cpu_1.tar.gz` | 13 | the same queries on several types of processors: BoLT and JAHS-Bench-201 |
| `cross_cpu_2.tar.gz` | 83 | the same with BoLT, YAHPO Gym and PD1, and a setting for BoLT that did not help. `failed_attempt_1/` holds the first attempt, which stopped with an error |
| `cross_cpu_3.tar.gz` | 42 | the same with the processor settings of the study. `summary.json` compares the values bit by bit |
| `pipeline_check.tar.gz` | 163 | trial run of the baselines and the stand-in for BSES through the whole runner, with random numbers in place of the benchmark |
| `pipeline_check_bses.tar.gz` | 28 | the same with BSES |
| `population_check_repro.tar.gz` | 101 | 20 runs of PSO and DE with their default populations, repeated before the population check. `reproduction.json` compares them with the stored runs |
| `server_reuse_check.tar.gz` | 2 | jobs on separate and on shared machines give the same values (BoLT and JAHS-Bench-201) |
| `scoring_value_check.tar.gz` | 2 | the structure of the HPO-RL-Bench files for the search value and the scoring value |

Each run is a folder `<phase>/<method>/<task>/seed<n>/`:

| File | Content |
| --- | --- |
| `evals.jsonl` | one line per training: `eval_index`; `config`; `fidelity` (used), `fidelity_requested`, `fidelity_optimizer` (the unit that the optimizer sees); `cost` and `cum_cost` in FFE; `value`: the search loss; `is_full_fidelity`; `incumbent_value`: best full training so far; `optimizer_time_s`, `eval_time_s` |
| `meta.json` | the run: ids, seed, budget, `status` (`ok`, `exhausted`: no new configuration before the budget ended, or `failed`), counts, times, memory, versions of all packages, processor, commit |
| `bses_logs.json` | only BSES: settings, start levels, rank correlations (`tau_log`), sources of the candidates, cost per level |
| `population.json` | only the population check: the population size of the optimizer |
| `log.txt`, `DONE` | the output of the run, and a mark that it ended |

## Results next to their programs

`post_hoc/out/`, `post_hoc/short_trainings/out/` and `post_hoc/population_check/out/` hold the results of the later checks. Their columns:

| File | Columns |
| --- | --- |
| `short_trainings/out/candidates.csv.gz` | 699,509 candidates: `method_id`, `task_id`, `seed`, `config_id`; `first_cost`: cost when it was proposed; `highest_fidelity` that it got; `full_in_run`: did the run train it in full; `main_value_full`, `regret_full`: value and regret after a full training; `source` of this value |
| `random_values.csv.gz`, `random_configs.csv.gz` | random configurations: `search_loss` and `main_value` at each `fidelity`; `config` |
| `parts_per_run.csv` | `search_part`: regret of the best candidate; `final_regret`; `selection_part`: what the selection lost; how far the best candidate came; counts of candidates and of full trainings |
| `summary_per_task.csv` | `n_configs`, `fidelity_level*`; `tau_*`: rank correlation of a level with the full training; `n_good`, `n_passing`, `pass_share`: the share of the best 5% that a cut to one third keeps; `*_search_loss`: the same with the search loss; per method the medians of the columns of `parts_per_run.csv` |
| `population_check/out/*.csv` | regret per run, medians, the two tests, mean ranks, counts, and runs outside the bounds of the main study |
| `out/task_details.csv`, `dataset_map.csv`, `shared_datasets.csv` | search space, fidelity and dataset of every task, and datasets that occur in two lists |
| `out/posthoc_*.csv` | the tests without the tasks that share a dataset. `a`: 41 tasks, `b`: 33 tasks |
| `out/benchmarks_licences.csv` | version, source and license of every benchmark |
