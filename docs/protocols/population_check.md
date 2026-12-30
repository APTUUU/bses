`[removed]` marks a price or a volume name. Commit ids are internal version ids of the code.

# Protocol of the check of PSO and DE with a population of 10

**Post hoc: this check was added after the test results were known.** The result is reported whatever it shows, and it changes no result of docs/protocols/test_phase.md. Written and committed
before the first run of the two new versions on a test task.

**Why.** In the test runs PSO has Nevergrad's default population of 40 and DE the default of 30. With 50 trainings per run, most of the budget is the random start. A reader can ask whether BSES
won only because of these defaults.

1. **Two new versions.** `pso_pop10`: the test method `pso` with population 10, in Nevergrad 1.0.12 `ConfPSO(transform="arctan", popsize=10)`. `de_pop10`: the test method `de` with `popsize` 10 in
   place of "standard". The size 10 is fixed because it gives five generations in 50 trainings. No other size is tried and nothing else changes.
2. **Runs:** the 47 tasks of experiments/tasks/test.yaml, seeds 0-19, budget 50: 2 x 47 x 20 = 1,880 runs, with the runner, ledger, lock files and images of the test phase. Only the new code folder is added
   to the images.
3. **Not changed:** bses/, the existing entries of experiments/methods.yaml, the test job list, the test results, and the stored best and worst values of the regret. If a new run finds a value below the
   stored best value, the negative regret is kept and the count reported.
4. **Order:** this protocol; the code and the test that populations 40 and 30 give the stored test runs of `pso` and `de` again exactly (5 tasks from different benchmarks, 2 seeds each); pytest; job count, time and
   projected cost; launch, with only missing or failed jobs launched again, with the same settings; the analysis, once.
5. **Main analysis:** two two-sided Wilcoxon signed-rank tests (zsplit) at budget 50 over the 47 task medians, BSES against `pso_pop10` and BSES against `de_pop10`, Holm over these two tests. For each: raw p, Holm p,
   effect size, tasks better/worse/equal, both medians, the median difference. Regret, medians and tie rule as in docs/protocols/test_phase.md, sections 2 and 4.
6. **Descriptive, without tests:** the same counts and medians at budget 10; each new version against its default version at budgets 10 and 50; the mean ranks of nine methods at both budgets with the new versions in
   place of the default ones, for all 47 tasks and for the 23 deep learning tasks (LCBench 8, PD1 4, JAHS-Bench-201 3, BoLT 2, HPO-RL-Bench 6).
7. **Checks:** (1) the status counts add up to 1,880 and every failure is reported; (2) every evaluation is at full fidelity and the first 10 configurations of each run are the random start; (3) the optimizer
   object reports a population of 10 in every run; (4) the analysis code gives the stored medians of BSES, PSO and DE again, with difference 0; (5) a second, independent piece of code computes the two main tests
   from the raw files.

**Readings made here, where the text leaves a choice** (before the first run):
1. **At budget 10 the new versions must equal the default ones.** Nevergrad draws the random start of population 10 with the same random numbers as the first 10 configurations of the default population, and a run has made
   exactly 10 trainings at budget 10. So "new against default at budget 10" should be 47 ties by construction. It says nothing about the population size; it is reported and used as a check.
2. **Check 2, random start:** a configuration belongs to it if Nevergrad's own record gives it generation 0 (sampled, without a parent). Exactly the first 10 must have it. In addition, the first 10 configurations must equal those
   of the stored default run of the same task and seed.
3. **Where the versions are defined:** in `post_hoc/population_check/methods.yaml`, added to the runner's list in memory, so that experiments/methods.yaml stays as it is. DE goes through the same carps configuration as `de`;
   carps's wrapper has no entry for ConfPSO, so `ng.families.ConfPSO` is added to its list of configurable optimizers in memory. The file also has `pso_pop40` and `de_pop30`, used only in the reproduction test.
4. **Runner:** experiments/runner.py has changed since the test launch (0535d1c), only by the branches of the GPT case study, which no task here takes. bses/, bses_carps/, benchmarks/, experiments/modal_app.py, the
   methods, the task lists and the three lock files are as launched. The reproduction test covers the difference.
5. **Reproduction test:** the first task of each of the five benchmarks in experiments/tasks/test.yaml (`yahpo/rbv2_aknn/24/repl`, `pd1/cifar100_wideresnet_2048`, `jahs_bench_201/cifar10`, `bolt/qwen3_8b_lora/tokens`,
   `hpo_rl_bench/DQN/Breakout-v0`), seeds 0 and 1: 20 runs, on Modal, because the data of four of them are only there. Exactly equal: configurations, fidelities, costs, values and incumbents of every evaluation. BoLT's values
   differ in the far decimals between CPU vendors, so a BoLT run is compared with a stored run of the same vendor; if the container has another vendor, this is reported and the run is asked for again.
6. **Regret on the scored tasks.** HPO-RL-Bench: the stored grid of scoring values. BoLT: the stored noiseless value where there is one, otherwise a new one from `analysis.modal_scores.bolt_noiseless`, one container per task. As in the short
   trainings, up to 200 stored configurations per task are asked for again there, the largest difference is reported, and the work stops if it is above 1e-6 in regret.
7. **Regret above 1** (a value worse than the stored worst one) is kept and counted too. A failed run counts with regret 1 at every budget (protocol of the test phase, section 12). Counts are given per method and budget.
8. **Relaunch:** at most one for failed jobs, after all jobs have ended; a second failure is final (protocol of the test phase, section 12). Missing jobs simply run again.
9. **Mean ranks:** medians rounded with the tie rule, rank 1 = lowest, ties get the average rank, as in section 6 of the protocol of the test phase but without its tests.
10. **New against default:** a positive difference means that the new version is better (default minus new).
11. **"Once":** the analysis code is written, tested on the stored runs of `pso` and `de`, and committed before the launch.
12. **Folders:** phase name `population_check`, on the Volume [removed] and in results/population_check/; the reproduction runs in `population_check_repro`.
