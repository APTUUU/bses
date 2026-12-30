Supplementary data of the paper
Bio-Swarm-Evolution Strategy Optimizer: A Hybrid Approach for Hyperparameter Optimization in Deep Learning

All files are CSV. The numbers of the tasks are the ones of Table A.1 of the appendix. Regret is normalized: 0 is the best
and 1 the worst value of a task (Section 4.7). FFE means full-fidelity evaluations. This file contains no code.

regret_of_every_run.csv.gz
  The regret of the incumbent of every run of the test phase at every whole FFE from 0 to 50: 47 tasks, 14 methods, and
  20 seeds. On the 8 noisy tasks, the file has two rows per run: the scoring value of the main analysis and the search loss.
  Before its first full training, a run has the regret 1.

tables/
  tasks.csv                         the 47 test tasks with the best and the worst value that define the regret
  median_regret_*_FFE*.csv          median regret of every method on every task (Tables A.3 and A.4), also with the search loss
  test_metric.csv                   test metrics of 11 tasks (Table C.4)
  wilcoxon_tests_50_FFE.csv         the tests of Tables C.1 and C.2
  bayes_all_widths.csv              the Bayesian signed-rank test for all 41 widths (Table D.1)
  fixed_targets.csv                 Table D.2 (shares, not percent)
  runs_that_ended_early.csv         Table C.5
  development_settings.csv          settings 2 to 17 against the default setting on the 31 development tasks (Table B.1)
  short_trainings.csv               the measurement of Sections 5.9 and 5.10 for every task (Table C.7)
  population_10_regret_of_every_run.csv   the check of PSO and DE with a population of 10: regret of its 1,880 runs at 10 and 50 FFE
  population_10_medians.csv         the same check: median regret on every task
  population_10_tests.csv           the same check: the two tests of Table C.6
  population_10_mean_ranks.csv      the same check: mean ranks of the nine methods (Sections 5.6 and C.5)
  published_results.csv             our values and the published results of carps on the 24 classical tasks (Table E.1)
  gpt_*.csv                         the GPT study: runs, losses, times, fidelity check, stories, diverged trainings, data hashes
  parallel_*.csv                    the parallel check: speed-up, delays, design ceiling (Appendix G)
