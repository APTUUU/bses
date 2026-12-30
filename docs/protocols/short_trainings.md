`[removed]` marks a price or a volume name.

# Protocol of the short trainings and the rejected candidates

**Post hoc: the results of the test phase were already known when this measurement was chosen and when these definitions were written.** Written and
committed before any value of it was computed. The definitions do not change after a result is seen, and everything is reported, whatever it shows.

**Why.** On 8 of the 47 test tasks BSES has a higher median regret than random search at B = 50: `yahpo/rbv2_aknn/4541/trainsize`,
`yahpo/rbv2_aknn/40996/trainsize`, `yahpo/rbv2_svm/41164/trainsize`, `pd1/imagenet_resnet_512`, `jahs_bench_201/fashion_mnist`,
`bolt/qwen3_8b_lora/model_size`, `hpo_rl_bench/SAC/Ant-v2`, `hpo_rl_bench/SAC/Pendulum-v0`. The logs show only the candidates that survived the race, not a
good candidate that was rejected after a short training.

All 47 test tasks are measured, not only the 8. No optimizer run, no new tuning run, no change to bses/, bses_carps/,
benchmarks/, experiments/, analysis/, reference/ or a stored result. Code, tests and outputs are in `post_hoc/short_trainings/`.

**Part A, quality of the short trainings.**
1. Per task 1,000 different random configurations from `experiments.runner.search_space(entry)` with `cs.seed(2027)`, drawn again until there are 1,000 different
   ones (a smaller space: all it has, with the number reported). On the six HPO-RL-Bench tasks the complete grid (90 or 108).
2. Every configuration is trained at every fidelity level of BSES on the task: `level_fidelity` in the bses_logs.json files of its test runs, the same in all 20 seeds.
3. Values: `build_study_task(entry, data_root, seed=2027)` and `st.objective(config, fidelity, i)` with i as a running index, so they are the search losses an
   optimizer would see; on BoLT with its noise and a new noise seed for every training.
4. Main value at full fidelity = the value of the main analysis: the search loss on the 39 deterministic tasks; the stored scoring value of the grid on
   HPO-RL-Bench (results/test/scores/); the noiseless value on BoLT (`analysis.modal_scores.bolt_noiseless`).
5. Per task, with n configurations:
   a. Kendall's tau-b between the search loss at each lower level and the main value at full fidelity.
   b. Pass share of the first cut: k = ceil(0.05 n). A configuration is good if its main value at full fidelity is at most the k-th smallest one; it passes if its
      search loss at the lowest level is at most the floor(n/3)-th smallest one. Pass share = share of the good ones that pass.
   c. On the 8 noisy tasks (6 HPO-RL-Bench, 2 BoLT) also a and b with the search loss at full fidelity in place of the main value.

**Part B, rejected candidates.**
1. Methods bses, hyperband, dehb, smac_mf; 47 test tasks, 20 seeds: 3,760 runs, from the stored evals.jsonl files.
2. Candidate of a run = every different configuration with at least one training whose cum_cost is at most 50.
3. Main value at full fidelity of every candidate: deterministic tasks, the logged value if the configuration was trained in full in any of these runs, otherwise a new
   query at full fidelity; HPO-RL-Bench, the stored scoring values; BoLT, the noiseless value (stored if available, otherwise `bolt_noiseless`, one container per task).
4. Regret = (main value - best) / (worst - best) with the bounds of the main analysis (`analysis.metrics.bounds_table`, rule "primary", all 14 methods). The bounds are not
   updated: a regret can be negative, is not cut off, and such cases are counted.
5. Per run: search part = lowest regret among all candidates of the run; final regret = regret of the run at B = 50 as in the main analysis; selection part = final regret -
   search part; the highest fidelity that the best candidate reached in this run; number of candidates; number of candidates with a full training.
6. Per task and method the medians of these values over the 20 seeds.

**Checks; the work stops if one fails.** (1) On every deterministic task up to 200 configurations logged at full fidelity and up to 200 logged at the lowest level are queried
again; the difference is at most 1e-9. (2) The medians of the final regret equal `paper_assets/test/tables/regret_medians_budget_50.csv` for the four methods on all 47 tasks.
(3) No selection part is below -1e-12. (4) The counts equal an independent count from the archives; candidates summed over the runs: bses 220,065, hyperband 148,578,
dehb 183,221, smac_mf 147,645; different (task, configuration) pairs over the four methods: 645,391. (5) pytest passes, with new tests for the pass-share rules (ties included), the
candidate rule and the split into search part and selection part.

**Readings made here, where the text leaves a choice** (also before any value was computed):
1. Two configurations are different if `analysis.collect.config_key` differs. The draw asks for 1,000 at once and then for the missing number again; the order of the draw is kept.
2. Running index of part A: configuration by configuration in the order of the draw (the grid: `benchmarks.hporlbench.grid_configs`), within a configuration from the lowest
   level to full fidelity, starting at 0 for every task.
3. "Lowest level" in check 1 is BSES's lowest level on the task, as in part A. The up to 200 configurations are drawn with `numpy.random.default_rng(2027)` from the different ones
   that the 3,760 runs logged at that fidelity.
4. "Trained in full in any of these runs" includes a training that crossed B: its value is the same, and the bounds of the main analysis include it too. If the same
   configuration has two different logged values at full fidelity, the work stops.
5. Several candidates of a run can share the lowest regret (exactly equal values). The highest fidelity of the best candidate is then the highest that any of them reached; their
   number is reported (`n_best`). Fidelities, first costs and full trainings of a candidate count only trainings with cum_cost at most 50.
6. Fidelities have different units per benchmark. summary_per_task.csv has the median in the benchmark's units and as a share of the task's highest fidelity; only the share is
   used where tasks are put together.
7. BoLT values differ in the far decimals between CPU vendors. The new values of a task come from one container, but the stored ones from another. So up to 200
   stored configurations per BoLT task are asked for again in the same container, and the largest difference is reported. The stored value is the one used.
8. A tau-b that is not defined (all values equal) is left empty and reported. A query that fails is reported with its error and is never repeated with other settings.
9. The new code folder is added to the images of the test runs for the Modal functions; the environments, the CPU settings, the memory and the data Volume stay the same.

## Pre-launch confirmation

Given after the timing run (about 100 queries per benchmark, values not kept) and before any other value was asked for. The definitions above stay as they are.
1. **Launch scope:** 207 jobs, 739,155 queries.
2. **Readings 3 and 5 apply** (check 1 uses BSES's lowest level on the task; tied best candidates take the highest fidelity that any of them reached). The number of ties is
   reported per method.
3. **Reading 7 applies;** the stored BoLT values stay the ones that are used. The largest absolute difference between stored and repeated values is reported per task, in the score
   and in regret. If the largest difference in regret is above 1e-6, the work stops before any result is computed.
4. **Returned values:** the number per benchmark must equal the separate recount from the archives (yahpo 523,750; pd1 99,561; jahs_bench_201 96,114; bolt 17,282; hpo_rl_bench
   2,448). Missing, failed and non-finite values are reported.
