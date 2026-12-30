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
