# Post hoc check: PSO and DE with a population of 10

**Post hoc: this check was added after the test results were known.** It is reported whatever it shows, and it changes no result of docs/protocols/test_phase.md. Rule and readings: docs/protocols/population_check.md.

## Main result

Two-sided Wilcoxon signed-rank tests (zero differences split) over the 47 task medians at budget 50, Holm over these two tests. Regret, medians and tie rule: docs/protocols/test_phase.md, sections 2 and 4. A positive difference and a positive effect size mean that BSES is better.

| BSES against | p_raw | p_holm | effect_size | tasks_better | tasks_worse | tasks_equal | median_regret_bses | median_regret_other | median_difference | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PSO, population 10 | 2.0e-04 | 4.0e-04 | 0.622 | 35 | 9 | 3 | 0.022 | 0.052 | 0.011 | BSES better |
| DE, population 10 | 2.0e-04 | 4.0e-04 | 0.623 | 37 | 8 | 2 | 0.022 | 0.048 | 3.58e-03 | BSES better |

For comparison, the stored main analysis with the default populations (Holm over 8 tests there, so only the raw p values compare directly):

| BSES against | p_raw | p_holm | effect_size | tasks_better | tasks_worse | tasks_equal | median_regret_bses | median_regret_other | median_difference | conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PSO | 3.8e-05 | 2.6e-04 | 0.691 | 37 | 8 | 2 | 0.022 | 0.053 | 7.17e-03 | BSES better |
| DE | 2.2e-04 | 8.7e-04 | 0.620 | 37 | 8 | 2 | 0.022 | 0.047 | 5.53e-03 | BSES better |

## Descriptive results, without tests

### BSES against the new versions, both budgets

Better, worse and equal are from the side of the first method; the difference is second minus first.

| budget | first | second | n tasks | median regret first | median regret second | median difference | tasks better | tasks worse | tasks equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | BSES | PSO, population 10 | 47 | 0.074 | 0.087 | 0.014 | 40 | 7 | 0 |
| 10 | BSES | DE, population 10 | 47 | 0.074 | 0.105 | 0.012 | 39 | 8 | 0 |
| 50 | BSES | PSO, population 10 | 47 | 0.022 | 0.052 | 0.011 | 35 | 9 | 3 |
| 50 | BSES | DE, population 10 | 47 | 0.022 | 0.048 | 3.58e-03 | 37 | 8 | 2 |

### Each new version against its default version

At budget 10 the two are equal by construction: a run has made 10 trainings, and these are the same random start.

| budget | first | second | n tasks | median regret first | median regret second | median difference | tasks better | tasks worse | tasks equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | PSO, population 10 | PSO, default (40) | 47 | 0.087 | 0.087 | 0.000 | 0 | 0 | 47 |
| 10 | DE, population 10 | DE, default (30) | 47 | 0.105 | 0.105 | 0.000 | 0 | 0 | 47 |
| 50 | PSO, population 10 | PSO, default (40) | 47 | 0.052 | 0.053 | 0.000 | 21 | 20 | 6 |
| 50 | DE, population 10 | DE, default (30) | 47 | 0.048 | 0.047 | 2.30e-04 | 25 | 16 | 6 |

### Mean ranks of nine methods

Rank 1 = lowest task median, ties get the average rank. Left: the new versions in place of the default ones. Right, for comparison: the same nine places with the default versions.

| method | new, all, budget 10 | new, all, budget 50 | new, deep learning, budget 10 | new, deep learning, budget 50 | default, all, budget 10 | default, all, budget 50 | default, deep learning, budget 10 | default, deep learning, budget 50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMAC with Hyperband | 3.755 | 2.957 | 3.674 | 3.391 | 3.755 | 2.989 | 3.674 | 3.391 |
| TPE | 6.053 | 2.979 | 5.848 | 2.957 | 6.053 | 2.968 | 5.848 | 2.891 |
| BSES | 3.160 | 3.277 | 3.761 | 3.304 | 3.160 | 3.245 | 3.761 | 3.304 |
| Hyperband | 3.362 | 5.170 | 3.565 | 5.413 | 3.362 | 4.989 | 3.565 | 5.326 |
| DE | 5.713 | 5.309 | 6.109 | 5.326 | 5.713 | 5.979 | 6.109 | 6.348 |
| DEHB | 4.213 | 5.734 | 4.087 | 5.587 | 4.213 | 5.543 | 4.087 | 5.370 |
| CMA-ES | 7.149 | 6.149 | 6.522 | 5.391 | 7.149 | 5.904 | 6.522 | 5.152 |
| PSO | 5.947 | 6.457 | 6.196 | 6.565 | 5.947 | 6.436 | 6.196 | 6.283 |
| Random search | 5.649 | 6.968 | 5.239 | 7.065 | 5.649 | 6.947 | 5.239 | 6.935 |

All = 47 tasks; deep learning = 23 tasks (LCBench 8, PD1 4, JAHS-Bench-201 3, BoLT 2, HPO-RL-Bench 6).

### Regret outside the stored bounds

The stored best and worst values were not changed, and such regrets are kept as they are.

| method | budget | runs | below 0 | tasks below 0 | lowest regret | above 1 | highest regret |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PSO, default (40) | 10 | 940 | 0 | 0 | 0.000 | 0 | 0.869 |
| PSO, default (40) | 50 | 940 | 0 | 0 | 0.000 | 0 | 0.869 |
| DE, default (30) | 10 | 940 | 0 | 0 | 0.000 | 0 | 0.964 |
| DE, default (30) | 50 | 940 | 0 | 0 | 0.000 | 0 | 0.869 |
| BSES | 10 | 940 | 0 | 0 | 0.000 | 0 | 0.999 |
| BSES | 50 | 940 | 0 | 0 | 0.000 | 0 | 0.999 |
| PSO, population 10 | 10 | 940 | 0 | 0 | 0.000 | 0 | 0.869 |
| PSO, population 10 | 50 | 940 | 3 | 2 | -0.016 | 0 | 0.878 |
| DE, population 10 | 10 | 940 | 0 | 0 | 0.000 | 0 | 0.964 |
| DE, population 10 | 50 | 940 | 0 | 0 | 0.000 | 0 | 0.869 |

## Checks

1. **Status:** de_pop10: ok 940, pso_pop10: ok 940; together 1880 of 1880. Failed runs: 0.
2. **Full fidelity and random start:** 1,880 runs with 94,000 evaluations, all at full fidelity. In every run exactly the first 10 configurations are Nevergrad's random start, and they equal the first 10 of the stored default run of the same task and seed.
3. **Population:** the optimizer object reports 10 in all 1,880 runs.
4. **Stored medians again:** BSES, PSO and DE at both budgets, largest difference 0.
5. **Independent recalculation** (`recheck.py`, standard library only, from the archives): the same counts; largest relative difference of the other numbers 2.7e-15.

**Reproduction test before the launch** (commit b8d1d2697383): with populations 40 and 30 the same code path gave 20 of 20 stored test runs of PSO and DE again exactly (5 tasks from 5 benchmarks, seeds 0 and 1; configurations, fidelities, costs, values and incumbents of every evaluation).

**BoLT, noiseless values of the new incumbents:** bolt/qwen3_8b_lora/tokens: 142 configurations, 56 without a stored value, 200 stored ones asked for again, largest difference 0.0e+00 (0.0e+00 in regret); bolt/qwen3_8b_lora/model_size: 165 configurations, 75 without a stored value, 200 stored ones asked for again, largest difference 0.0e+00 (0.0e+00 in regret).

## Commits, versions and time

- Rule and readings: 3fac712, before the first run. Runs: 36ccdfbabe5ecd70a637e52c29b749734d8ca07b (1880 runs). Frozen study code: v1.0-freeze, 540508cf11e5f0e752a2f135e197f666a063709d.
- Versions: Python 3.12.16, nevergrad 1.0.12, carps 1.1.0, numpy 1.26.4, scipy 1.17.1, configspace 1.2.2, yahpo_gym 1.0.2, mf-prior-bench 1.10.0, jahs-bench 1.1.0, bolt-bench 0.2.0. In every run the packages, lock files and CPU settings equal those of the stored default run of the same task and seed.
- CPU types: AuthenticAMD family 25 model 1 (1384), AuthenticAMD family 25 model 17 (403), GenuineIntel family 6 model 106 (61), GenuineIntel family 6 model 85 (18), AuthenticAMD family 23 model 49 (10), GenuineIntel family 6 model 173 (4).
- Launches: 1880 jobs, 1880 back in 141 s. Job time 4.55 h.

## Deviations and notes

**From the task and the rule in docs/protocols/population_check.md there is no deviation:** no other population size was run, no job failed or was launched a second time, no stored result or bound was changed, and
the analysis ran once. These points are not deviations from the rule, but a reader should know them:

1. **The runner is not the file of the test launch.** experiments/runner.py has changed since then (0535d1c), only by the branches of the GPT case study, which no task here takes. bses/, bses_carps/,
   benchmarks/, experiments/modal_app.py, the methods, the task lists and the three lock files are as in v1.0-freeze. The reproduction test ran with the present runner.
2. **The two versions are added to the runner's list in memory,** from `post_hoc/population_check/methods.yaml`; experiments/methods.yaml is unchanged. carps's wrapper has no entry for ConfPSO, so
   `ng.families.ConfPSO` is added to its list of configurable optimizers in memory too.
3. **One extra file per run:** `population.json`, what the optimizer object says about its population. So the archives have 5 files per run; those of the test runs have 4.
4. **One line of the launcher changed between the reproduction test (b8d1d26) and the launch (36ccdfb):** a Modal argument that no longer has an effect was removed. The code that runs inside a job is the
   same. pytest was run again in full on 36ccdfb before the launch: 779 passed, 17 skipped, no failure.
5. **Regrets below 0:** three runs of `pso_pop10` found a value below the stored best one: `yahpo/rbv2_glmnet/54/repl` seeds 9 and 13 (-0.0162, -0.0102) and `yahpo/rbv2_svm/40981/repl` seed 0 (-0.0010). They
   are kept as they are. The medians of these two tasks are 0.0427 and 0.0265, so setting the three regrets to 0 would change no median and no test.
6. **BoLT:** 131 incumbents of the new runs (56 and 75) had no stored noiseless value. They were asked for on Modal with the function of the main analysis, after the runs and before the medians.
7. **What check 5 shares with the analysis:** the code is separate, but both read the same stored best and worst values, the same scoring values of the HPO-RL-Bench grid and the same noiseless BoLT values. It was
   started together with the analysis and run a second time afterwards; both results are identical.
8. **The median difference** is the median of the 47 differences per task, not the difference of the two medians.
9. **What this check does not show:** it covers one other population size, fixed beforehand. It says nothing about other sizes or other settings of PSO and DE.
10. **The report script was corrected after the analysis,** in one place: it looked up a package under a wrong name (`yahpo-gym` for `yahpo_gym`) and stopped. It now reads the versions from all runs and also names the two
   benchmark servers. It calculates no result; the analysis and the recalculation ran with the code of 36ccdfb.

## Files

| file | content |
| --- | --- |
| `population_check__pso_pop10.tar.gz`, `population_check__de_pop10.tar.gz` | every file of the 2 x 940 runs, packed like test__pso.tar.gz, plus population.json per run |
| `regret_per_run.csv` | incumbent value and regret of every run at budgets 10 and 50: the two new versions, and BSES, PSO and DE for comparison |
| `task_medians.csv` | task medians of the regret, nine stored methods and the two new versions, both budgets |
| `tests_main.csv`, `descriptive_counts.csv` | the two tests; the counts and medians without tests |
| `mean_ranks.csv` | the mean ranks |
| `regret_outside_bounds.csv`, `checks.json` | runs outside the stored bounds; the checks with their numbers |
| `SHA256SUMS.txt` | checksums of all files here |
