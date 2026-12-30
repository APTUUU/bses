# Short trainings and rejected candidates

**Post hoc: chosen after the test results were known.** Definitions: docs/protocols/short_trainings.md, written before any value was computed. All 47 test tasks. No optimizer was run.

- **Commits:** values asked for at ad7d211, outputs built at 2448ee3. **Versions:** carps 1.1.0, configspace 1.2.2, yahpo-gym 1.0.2, onnxruntime 1.32.0, mf-prior-bench 1.10.0, numpy 1.26.4, scipy 1.17.1, pandas 2.3.3, bolt-bench 0.2.0, torch 2.16.0+cpu, jahs-bench 1.1.0, xgboost 1.5.2.
- **Queries:** 739,155 (727,873 search losses, 11,282 noiseless BoLT values) in 207 jobs; failed jobs 0, failed queries 0. **Time:** 4.2 minutes, 1.44 hours of work in the search jobs.

## Part A: quality of the short trainings

tau = Kendall's tau-b between the search loss at a lower level and the main value at full fidelity, at the lowest level and at the level just below full. Pass share = share of the good configurations (best 5% at full fidelity) that are in the best third at the lowest level. SL = with the search loss at full fidelity in place of the main value (noisy tasks only; 5 of the other 39).

| task | tau, lowest | tau, below full | pass share | tau, lowest, SL | tau, below full, SL | pass share, SL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rbv2_aknn/4541/trainsize | 0.273 | 0.411 | 0.440 | - | - | - |
| rbv2_aknn/40996/trainsize | 0.300 | 0.449 | 0.340 | - | - | - |
| rbv2_svm/41164/trainsize | 0.462 | 0.745 | 0.240 | - | - | - |
| pd1/imagenet_resnet_512 | 0.704 | 0.803 | 1.000 | - | - | - |
| jahs_bench_201/fashion_mnist | 0.368 | 0.332 | 0.500 | - | - | - |
| bolt/qwen3_8b_lora/model_size | 0.514 | 0.514 | 0.940 | 0.480 | 0.480 | 0.880 |
| hpo_rl_bench/SAC/Ant-v2 | 0.232 | 0.402 | 0.000 | 0.302 | 0.344 | 0.000 |
| hpo_rl_bench/SAC/Pendulum-v0 | 0.401 | 0.557 | 0.400 | 0.384 | 0.581 | 0.800 |
| **median of the other 39 tasks** | 0.601 | 0.775 | 0.980 | 0.485 | 0.695 | 0.980 |

## Part B: rejected candidates

Medians over the 20 seeds, budget 50. Search = lowest regret among all candidates of a run; final = regret of the run; selection = final - search (the median of the differences, not the difference of the medians). Highest fidelity = the highest that the run's best candidate reached, as a share of the task's maximum (BoLT model_size has two: 0 is the 4B model, 1 the 8B model). BSES:

| task | search | final | selection | highest fidelity | candidates | with full training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rbv2_aknn/4541/trainsize | 0.063 | 0.101 | 0.036 | 0.037 | 324 | 11 |
| rbv2_aknn/40996/trainsize | 0.023 | 0.074 | 0.062 | 0.037 | 324 | 11 |
| rbv2_svm/41164/trainsize | 3.7e-04 | 0.031 | 0.030 | 0.037 | 279 | 11 |
| pd1/imagenet_resnet_512 | 0.040 | 0.078 | 0.039 | 0.111 | 324 | 11 |
| jahs_bench_201/fashion_mnist | 0.002 | 0.006 | 0.003 | 0.073 | 324 | 11 |
| bolt/qwen3_8b_lora/model_size | 0.049 | 0.092 | 0.037 | 0.000 | 60 | 18 |
| hpo_rl_bench/SAC/Ant-v2 | 0.000 | 0.470 | 0.470 | 0.040 | 58 | 3 |
| hpo_rl_bench/SAC/Pendulum-v0 | 0.000 | 0.022 | 0.022 | 0.220 | 56.5 | 4.5 |
| **median of the other 39 tasks** | 0.004 | 0.019 | 0.002 | 0.300 | 294 | 11 |

The other three methods (HB = Hyperband, SMAC-HB = SMAC with Hyperband):

| task | HB search | HB final | HB selection | DEHB search | DEHB final | DEHB selection | SMAC-HB search | SMAC-HB final | SMAC-HB selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rbv2_aknn/4541/trainsize | 0.064 | 0.082 | 0.019 | 0.063 | 0.103 | 0.033 | 0.050 | 0.076 | 0.024 |
| rbv2_aknn/40996/trainsize | 0.012 | 0.030 | 0.015 | 0.014 | 0.030 | 0.008 | 0.014 | 0.027 | 0.018 |
| rbv2_svm/41164/trainsize | 0.004 | 0.008 | 0.004 | 0.004 | 0.008 | 0.004 | 4.7e-04 | 0.009 | 0.005 |
| pd1/imagenet_resnet_512 | 0.039 | 0.073 | 0.037 | 0.027 | 0.063 | 0.039 | 0.032 | 0.068 | 0.035 |
| jahs_bench_201/fashion_mnist | 0.003 | 0.006 | 0.004 | 0.002 | 0.004 | 0.002 | 0.002 | 0.005 | 0.003 |
| bolt/qwen3_8b_lora/model_size | 0.054 | 0.074 | 0.009 | 0.053 | 0.080 | 0.028 | 0.046 | 0.075 | 0.034 |
| hpo_rl_bench/SAC/Ant-v2 | 0.000 | 0.418 | 0.397 | 0.000 | 0.471 | 0.471 | 0.000 | 0.374 | 0.374 |
| hpo_rl_bench/SAC/Pendulum-v0 | 0.000 | 0.023 | 0.023 | 0.000 | 0.021 | 0.021 | 0.000 | 0.023 | 0.023 |
| **median of the other 39 tasks** | 0.012 | 0.038 | 0.000 | 0.026 | 0.048 | 0.005 | 0.006 | 0.019 | 6.2e-04 |

## Checks

1. Logged values asked again, 39 deterministic tasks: 7,800 at full fidelity and 7,800 at the lowest level; largest difference 0, 15,600 equal bit for bit. **Passed.**
2. Medians of the final regret against regret_medians_budget_50.csv, 4 methods, 47 tasks: largest difference 0. **Passed.**
3. Lowest selection part over 3,760 runs: 0. **Passed.**
4. Candidates: bses 220,065, hyperband 148,578, dehb 183,221, smac_mf 147,645; different pairs 645,391; the independent count from the archives gives the same numbers. **Passed.**
5. pytest: 768 passed, 17 skipped, no failure, in one process before the launch; the same again on the final code (five parts). **Passed.**

## Further counts

- Regret below 0: 29 of 645,391 (task, configuration) pairs, on 11 tasks; 29 of 699,509 candidates of runs; lowest value -0.05357. Runs with a negative search part: 21 of 3,760. Pairs with a regret above 1: 28.
- Source of the main value of the pairs: new 569,707, logged 69,211, stored score 6,473. Runs (of 940 per method) in which several candidates share the lowest regret: BSES 156, HB 52, DEHB 84, SMAC-HB 169.
- BoLT, stored noiseless values asked again in the container of the new ones, largest absolute difference: tokens 0 in the score, 0 in regret (200 values); model_size 0 in the score, 0 in regret (200 values). The stored values are the ones used.
- Returned values, equal to the independent recount: yahpo 523,750, pd1 99,561, jahs_bench_201 96,114, bolt 17,282, hpo_rl_bench 2,448; missing 0, failed 0, not finite 0.
- Tasks with a tau-b that is not defined: none.

## Deviations and readings

- Nine readings were written down before any value was computed, including 3, 5 and 7:
  check 1 uses BSES's lowest level on the task; if candidates tie for the lowest regret, the highest fidelity that any of them reached counts; stored BoLT values are asked for again.
  The others fix the draw, the running index, crossing trainings, undefined values, and fidelities as a share of the maximum (used in this report).
- Added to the text: up to 200 stored BoLT values per task were asked for again in the container of the new ones; counts of regrets above 1, of ties, and of the returned values.
- `pytest -q` alone runs only `tests/` (pyproject.toml, not changed). The new tests are run with `pytest -q tests post_hoc/short_trainings/tests`.
- Before the launch one old test failed once, while six test processes ran at the same time: `tests/test_servers.py::test_protocol_roundtrip_and_errors`. It expects the last error
  line of a server that dies; under load the client saw the end of the server's output before its other thread had read that line. Nothing was changed.
