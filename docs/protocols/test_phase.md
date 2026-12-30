Short names such as `bses_A1` are explained in [docs/names.md](../names.md). Commit ids are internal version ids of the code.


# Protocol of the analysis of the test results

Written before the test launch and before any test result existed. Three points came after the test phase had ended and before any
test result was read: the bounds of the regret on the scored tasks were confirmed, and the reading of two checks of the review (section 3)
and the second set of development tie counts (section 5) were added. Choices on the 13 open questions are marked
with their number (Q1-Q13), and section 13 lists them. Nothing in this file changes without a written reason.

**Commit hash of the analysis code:** `3cab03d82830431ecbfe46d6f0dbdbd1015a47ef` (filled in before any test result was read)

What is analysed: the runs of the tag `v1.0-freeze` (commit `540508cf11e5f0e752a2f135e197f666a063709d`) on the 47 tasks of
`experiments/tasks/test.yaml` (SHA-256 `34bbf39074159a0180bdb510b1a051c44d89fb34b1c929fc7bec7c74e516bd01`), with
14 methods (8 baselines, BSES, ablations A1-A5), seeds 0-19 and B = 50: 13,160 jobs, listed in
`experiments/jobs/test.jsonl` (SHA-256 `79917397ad667ff4854d9687b93de14f45104f7d9e7a283d30ef3a3be7ca5565`). [experiments/tasks/README.md](../../experiments/tasks/README.md) gives the current SHA-256 of `test.yaml`.

## 1. When results may be read

- **Test results** here means every value a test run produced (`evals.jsonl`, `incumbent_value` and `incumbent_config` in
  `meta.json`, `bses_logs.json`, `log.txt`, which prints incumbents) and everything computed from them.
  **Test metrics** are the scores the search never saw (section 9), the scoring values of section 2 included.
- Neither is read before two things are committed: this protocol, and the
  analysis code, whose hash is filled in above. The code is written and tested on the pilot and development results only.
- **During the run** only job status and failure fields may be read: `status`, `error`, `traceback`, `stop_reason`,
  job identity, times, memory, container and CPU fields, `n_evals` and `total_cost`. `modal_app.py::status` shows nothing else.
  Downloading the result files is allowed; opening them is not.
- The best and worst grid values of the 6 HPO-RL-Bench test tasks (sections 2 and 10) are computed by the analysis code, after the same point.
- If the code must change after a test result has been read, the reason is written down, and what
  the numbers were before and after.

## 2. Primary metric

**Normalized regret at B = 50, as the median over the 20 seeds of each task and method.**

- **Incumbent at cost c:** the configuration with the best full-fidelity *search* value among evaluations with cumulative cost
  at most c. The evaluation that crosses B does not count (`analysis/metrics.py`). On every task the incumbent is chosen
  by search values only, and no optimizer ever sees a scoring value.
- **Which value gives the regret (Q4).** The rule: the primary regret uses the best available estimate of the objective the
  optimizer was asked to optimize.
  - YAHPO (LCBench included), PD1 and JAHS-Bench-201, 39 tasks: the surrogates are deterministic, so this is the **search
    value**.
  - HPO-RL-Bench (6 tasks) and BoLT (2 tasks): the **scoring value of the incumbent**. The search value there is a
    noisy estimate, and the best of many noisy draws looks better than it really is. The scoring value estimates
    the same objective without that selection: on HPO-RL-Bench minus the mean return over seeds 6-9 at evaluation index 100,
    on BoLT minus the noiseless emulator mean at full fidelity.
  - Checked before the launch: each scoring value measures the same quantity as its search value.
- **Normalized regret** = (value of the incumbent − best) / (worst − best), with bounds per task:
  - 39 deterministic tasks: the best and worst full-fidelity search values seen in all runs of all 14 methods, including
    the evaluation that crosses B, as in the development phase.
  - HPO-RL-Bench: the best and worst scoring value at index 100 over the whole grid.
  - BoLT: the best and worst noiseless full-fidelity value over all configurations that any run of any method
    evaluated at full fidelity.
- On the 8 scored tasks a regret curve can rise when the incumbent changes, because the incumbent is chosen by another value.
- **No full-fidelity value yet at the cost considered (Q7):** regret 1. The number of such runs is reported per
  method and budget.
- **Tie tolerance on, everywhere:** per-task medians are rounded to 12 decimals, and so are their paired
  differences, before any test or ranking (`analysis/stats.py::tie_round`, `TIE_DECIMALS = 12`).

Results at budget 10 are secondary.

## 3. Checks before any comparison

The analysis code first checks, and stops if one fails: every job of the list has a result or a recorded failure; job
ids, seeds, budget and commit are as launched; the code of that commit equals the tag (only the job list is new);
every ok run reached B; recomputed incumbents equal the stored ones and never get worse. Seven review checks are computed and saved in `result_checks.csv`. If the first one fails (failures under 1%
and spread evenly, not all in one method), the analysis stops.

Two of these checks are read as follows:

- **Check 2** ("incumbent curves never get worse") applies to the search-value incumbent. On the 8 scored tasks the
  scoring-value regret can rise by design (section 2).
- **Check 5** ("the ablation variants give different results from full BSES") is read per variant. Ties on some tasks are
  expected (section 5). The check fails only if a variant ties with BSES on every task, which would point to a switch that
  does nothing.

## 4. BSES against each baseline (main result)

- 8 paired Wilcoxon signed-rank tests, BSES against random search, Hyperband, DEHB, SMAC with Hyperband, TPE,
  CMA-ES, PSO and DE. Pairs: the per-task medians at B of the 47 tasks.
- Two-sided, zero differences split between both sides (`scipy.stats.wilcoxon(..., zero_method="zsplit")`), level
  0.05, as in the development phase (Q2). Holm correction over these 8 tests (Q1).
- Effect size: the matched-pairs rank-biserial correlation (R_better − R_worse) / (R_better + R_worse), from the test's own rank
  sums; −1 to 1, positive = BSES better. Its sign is the direction of the difference (Q3).
- All 8 are reported whatever they show: raw p, Holm p, effect size, tasks better/worse/equal, both
  medians over tasks, and the median of the paired per-task differences in regret (descriptive, no test; Q3).
- "BSES is better (or worse) than X" is written only when the Holm p is below the level. Otherwise: no
  difference was shown.

## 5. Ablations

- 5 paired Wilcoxon signed-rank tests at B, BSES against each of A1 (no swarm), A2 (no ES, so also no B3
  and no H2), A3 (no B1), A4 (no B3) and A5 (no H2), over the 47 per-task medians. Same settings,
  effect size and reporting as section 4; Holm correction over these 5 tests, apart from the 8 of section 4 (Q1).
- Many exact ties are expected: a switch does nothing on a task where its component never acts (A4 while B1's gate is
  shut, for example). On the 31 development tasks the settings equal to A3, A4 and A5 tied with BSES on 6, 7 and 10 tasks.
  These counts use the rules of the development phase; with the rules of this protocol (scoring values, tie tolerance) they are 5, 7 and 11.
  The number of ties is reported for each test.

## 6. Friedman and Nemenyi

- At budget 10 and at B: on each task the 9 main methods (BSES and the 8 baselines, without the ablations; Q6) are ranked by per-task median regret (rank 1 = lowest, ties get
  the average rank); Friedman test over the 47 tasks; Nemenyi post-hoc test; one critical difference
  diagram per budget.
- Tool: `autorank` with `force_mode="nonparametric"` and `order="ascending"`, because by default it may choose a parametric
  test from the data. Its mean ranks and p-value are checked against scipy's.
- Level 0.05. If the Friedman test does not reject, the diagram is still shown, but no pair is called different (Q6).

## 7. RL tasks: interquartile mean

- For the 6 HPO-RL-Bench tasks: the interquartile mean of the normalized regret over all runs (6 tasks × 20 seeds), at budget
  10 and at B, for each of the 9 main methods. The value is the scoring value (section 2); the same from the search
  value, with the search-value bounds of section 10, stands next to it (Q8).
- Intervals: 95% percentile intervals from a stratified bootstrap (runs resampled within each task) with `rliable`, 50,000
  resamples, random seed 2026 (Q8).
- The paper states next to it that regret saturates on these grids at B, and how many SMAC and Hyperband runs
  ended as exhausted.

## 8. Results per domain

- Five domains: classical tabular ML (24 tasks), tabular deep learning (8), vision (5), language and LLM (4:
  2 PD1 and 2 BoLT), reinforcement learning (6). BoLT is case evidence, not a domain of its own: its two tasks are
  one underlying problem and are also shown separately.
- Per domain: regret over budget (one panel per domain) and final regret at B, for every method. Summary: the median over the
  domain's tasks of the per-task medians, and the mean rank; bands in the curves are the interquartile range over tasks (Q9).
- No tests within domains (Q9): with 5 tasks a two-sided Wilcoxon test cannot give a p below 0.0625, and with 4 not below 0.125.

## 9. Descriptive results (no tests)

- Mean rank over budget across the 47 tasks; one regret plot per task; BSES's own CPU time per run.
- Test metric of the incumbent at B, where the benchmark stores one: 19 tasks (LCBench 8, JAHS-Bench-201 3, HPO-RL-Bench 6,
  BoLT 2). The rbv2 and PD1 tasks store none. A table with the median over the 20 seeds. LCBench: `test_balanced_accuracy` at
  epoch 52; YAHPO stores no plain test accuracy, while the search uses `val_accuracy`, and the paper says so. JAHS: test accuracy
  at epoch 200. HPO-RL-Bench and BoLT: the scoring value of section 2, before normalizing (Q5).
- Behaviour plots on two example tasks, picked before any result: `yahpo/rbv2_super/32/trainsize` and
  `yahpo/lcbench/168910/epoch`, the first of each kind in the frozen list (Q13).
- Exhausted runs and failed runs, per method and task; runs without a full-fidelity value, per method and budget.

## 10. Sensitivity checks

- **D-c.** The main analysis is repeated without the two test tasks that share a dataset with a prototype task,
  `yahpo/rbv2_ranger/40923/trainsize` and `yahpo/rbv2_svm/40981/repl`, so on 45 tasks ([docs/task_selection.md](../task_selection.md), rule (c)). Repeated: every test of sections 4, 5 and 6 with its effect sizes, both
  budgets included (Q12).
- **Search value.** Section 4 is repeated with the search value on the 8 HPO-RL-Bench and BoLT tasks too (Q4). The bounds are
  of the same kind as in section 2, so that this check differs from the main analysis only in the value used, not in the
  bounds: on HPO-RL-Bench the best and worst search value at index 100 over the whole grid; on BoLT the best and
  worst search value among all full-fidelity evaluations of any run of any method.
- Both results are reported each time. The conclusions come from the main analysis, and the paper names any result
  that changes side of the significance level.

## 11. Exhausted runs

A run whose optimizer has no new configuration before B ends with status `exhausted`. It is a completed run: not a
failure, not relaunched, never left out. Its incumbent is held flat up to B. The rule is the same for every method. The
counts per method and task are reported. Expected: SMAC with Hyperband and Hyperband on the 6 HPO-RL-Bench tasks,
up to 240 runs.

## 12. Failed jobs and relaunches

- **Failed job:** status `failed`, that is: an error or a non-finite value from an evaluation, an error in the
  optimizer or the task setup, a crash or out-of-memory kill of the job's process, or the time limit (just under 4 hours).
- **Not a failure:** `exhausted` runs; and a job without a DONE marker (queued, preempted by Modal, or its container
  was lost). Such a job is missing and simply runs again, from the start, through the same launch command.
- **Relaunch:** only failed and missing jobs, with unchanged settings, seed and code
  (`launch --phase test --rerun-failed`). The failed attempt is kept and reported. A result that is ok or exhausted is never rerun.
- **One relaunch (Q11)**, for all failed jobs of all methods together, after the phase has finished; a second failure is
  final. It may raise the memory or the time limit. It must not change code, seeds, method settings or the job list, so higher
  limits are given from outside the frozen files, and are written down.
- **If the cause is a bug in our code:** stop before relaunching (Q11).
- **No task, method or seed is dropped because of a failure** (study rule 4). A run that stays failed
  counts with regret 1 at every budget, for every method (Q10). The report lists the failed runs per method and task.

## 13. Pre-specified protocol choices

| | Decision | Section |
|---|---|---|
| Q1 | two Holm families, 8 baseline tests and 5 ablation tests | 4, 5 |
| Q2 | the test settings of the development phase | 4 |
| Q3 | the rank-biserial correlation as effect size, plus the median of the paired per-task differences | 4 |
| Q4 | scoring value primary on RL and BoLT, search value as the sensitivity check; bounds confirmed before any test result was read | 2, 10 |
| Q5 | the test metric of the incumbent on the 19 tasks that store one | 9 |
| Q6 | 9 methods; no pair is called different if the Friedman test does not reject | 6 |
| Q7 | regret 1 before the first full-fidelity value, plus the count of runs without one | 2, 9 |
| Q8 | the interquartile mean with bootstrap intervals on the RL tasks, for the scoring value and the search value | 7 |
| Q9 | a summary per domain, and no tests within domains | 8 |
| Q10 | a run that stays failed counts with regret 1, plus the list of failed runs | 9, 12 |
| Q11 | one relaunch; it may raise memory or the time limit, nothing else | 12 |
| Q12 | the check without the two tasks repeats every test, both budgets included | 10 |
| Q13 | two example tasks for the behavior plots, picked before any result | 9 |

Any other analysis added after the results are seen is labelled exploratory.
