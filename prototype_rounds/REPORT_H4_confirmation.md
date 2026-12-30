# H4 confirmation: a fast B1 on top of R2b core + H2

BSES prototype study, round 5 · budget B = 50 FFE

## Verdict

**T1 not confirmed.** H4a against R2b core + H2 on the 12 never-used tasks: 66 better, 66 worse, 108 ties (p = 0.84, Holm p = 1.00). R2b core + H2 stays the core.

**T2 not confirmed.** H4a against A1+B1+B3: 108 better, 112 worse, 20 ties (p = 0.73, Holm p = 1.00). There is no claim that H4a is the strongest version.

**The algorithm's structure holds on new benchmark families.** On the 12 never-used tasks (LCBench and rbv2), the three BSES versions cannot be told apart (R2b core + H2 against A1+B1+B3: 107:113, 20 ties, p = 0.81). All three beat every baseline. R2b core + H2 wins 192:28 against Random search, 167:53 against Hyperband, 174:46 against DEHB, 150:69 against TPE (Holm p ≤ 2.2e-10).

![H4 confirmation](h4_confirmation.png)

(a) Median normalized regret of the best full-fidelity result so far, over 240 runs (12 never-used tasks × 20 seeds). (b, c) Paired outcome per task for the two pre-declared tests; right column: Kendall τ between the cheapest level and full fidelity on random configurations. (d) Share of paired runs won by the first-named version in three task sets; filled = Holm p < 0.05 within its family.

## How the test was run

- `bses_round4.py` adds three B1 switches to round 3's function by exact text patches. With them off it reproduced 6 saved R2b core + H2 runs exactly.
- The selection rule (`DEV_SELECTION_H4.md`) was written before any H4 run. On the 7 development tasks (seeds 0–9) no candidate qualified:
  - H4a fast B1: against R2b core + H2 34:23, against A1+B1+B3 35:35, ratio to best baseline 0.732.
  - H4b fast B1 to full: against R2b core + H2 36:22, against A1+B1+B3 35:35, ratio to best baseline 0.752.
  - H4c fast B1 to full + full check: against R2b core + H2 32:38, against A1+B1+B3 27:43, ratio to best baseline 1.014.
  - H4d B1 to full: against R2b core + H2 0:0, against A1+B1+B3 34:36, ratio to best baseline 0.829.
- The rule said to stop. Before any confirmation run, H4a (the lowest ratio) was confirmed with two separate tests. `PROTOCOL_H4.md` records this change, the tests, the tasks and the code hash (sha256 8c5686b8ffbb85f3).
- The 12 never-used tasks were picked by a fixed rule from YAHPO's own instance order: 6 LCBench (neural nets, epochs as fidelity) and 2 each of rbv2 xgboost, ranger and SVM (training size as fidelity; categorical parameters; repetitions fixed at 10). rbv2 datasets used in earlier rounds were skipped.
- Seeds 30–49 were checked against every earlier run (all used seeds 0–29). A crash check (32 runs, seed 999) found no errors.
- 2,640 runs finished with no errors. Best known values include every run; the runs lowered them on 7 of the 12 new tasks.

## Results

### The pre-declared tests and the descriptive comparison

| Comparison, 12 never-used tasks, seeds 30–49 | Pairs | First better | First worse | Ties | p | Holm p |
|---|---|---|---|---|---|---|
| T1: H4a vs R2b core + H2 | 240 | 66 | 66 | 108 | 0.84 | 1.00 |
| T2: H4a vs A1+B1+B3 | 240 | 108 | 112 | 20 | 0.73 | 1.00 |
| Descriptive: R2b core + H2 vs A1+B1+B3 | 240 | 107 | 113 | 20 | 0.81 | 0.81 |

### Per task

| Task | T1: better / ties / worse | T2: better / ties / worse | Median regret: H4a, R2b core + H2, A1+B1+B3 | τ cheap–full |
|---|---|---|---|---|
| lcbench_3945 | 2 / 15 / 3 | 6 / 0 / 14 | 0.0041, 0.0041, 0.0032 | 0.62 |
| lcbench_7593 | 9 / 8 / 3 | 7 / 0 / 13 | 0.1340, 0.1343, 0.1180 | 0.53 |
| lcbench_34539 | 1 / 16 / 3 | 11 / 0 / 9 | 0.0040, 0.0040, 0.0049 | 0.58 |
| lcbench_126025 | 11 / 2 / 7 | 10 / 0 / 10 | 0.3304, 0.3424, 0.3386 | 0.28 |
| lcbench_126026 | 5 / 5 / 10 | 9 / 0 / 11 | 0.1908, 0.1570, 0.1987 | 0.43 |
| lcbench_126029 | 10 / 2 / 8 | 10 / 0 / 10 | 0.0900, 0.0896, 0.0662 | 0.24 |
| rbv2_xgboost_16 | 9 / 4 / 7 | 7 / 0 / 13 | 0.0666, 0.0666, 0.0663 | 0.35 |
| rbv2_xgboost_40923 | 0 / 20 / 0 | 0 / 20 / 0 | 0.0000, 0.0000, 0.0000 | 0.60 |
| rbv2_ranger_4135 | 5 / 6 / 9 | 13 / 0 / 7 | 0.2170, 0.2360, 0.2520 | 0.21 |
| rbv2_ranger_4134 | 9 / 2 / 9 | 9 / 0 / 11 | 0.6012, 0.5979, 0.5962 | 0.50 |
| rbv2_svm_1220 | 1 / 13 / 6 | 11 / 0 / 9 | 0.1262, 0.1143, 0.1184 | 0.09 |
| rbv2_svm_40978 | 4 / 15 / 1 | 15 / 0 / 5 | 0.0075, 0.0084, 0.0164 | 0.67 |

rbv2_xgboost_40923 is a ceiling task: the median run of every version and baseline reaches the best known value (100 % accuracy), and all 20 pairs of each test are ties.

### By family (descriptive)

| Family | H4a vs R2b core + H2 | H4a vs A1+B1+B3 | R2b core + H2 vs A1+B1+B3 |
|---|---|---|---|
| LCBench (6 tasks) | 38:34, 48 ties (p = 0.61) | 53:67, 0 ties (p = 0.36) | 54:66, 0 ties (p = 0.50) |
| rbv2 (6 tasks) | 28:32, 60 ties (p = 0.73) | 55:45, 20 ties (p = 0.11) | 53:47, 20 ties (p = 0.24) |

### Secondary: tasks seen in the H2 round, seeds 30–49 (descriptive)

| Task set | H4a vs R2b core + H2 | H4a vs A1+B1+B3 | R2b core + H2 vs A1+B1+B3 |
|---|---|---|---|
| 12 tasks of the H2 round | 116:98 (Holm p = 0.046) | 100:140 (Holm p = 0.038) | 102:138 (Holm p = 0.0091) |
| Dataset 1067 (3 of them) | 39:18 (Holm p = 0.0013) | 24:36 (Holm p = 0.081) | 21:39 (Holm p = 0.0007) |

### How H4a differs from the core

- Runs identical to the core: 1 of 240 on the new tasks. The runs first differ at a median of 18.1 FFE, even where neither version ever raises the start level.
- The reason is the shorter window of B1 (30 pairs instead of 36). From the third generation on, B1's τ differs slightly. τ sets the weight of B3's cheap-level shape in the ES update, so the runs drift apart without any change of start level. Most of the 108 T1 ties are runs that took different paths but reached the same final value.
- Where cheap levels mislead, the fast trigger acts earlier. On iaml_super_1067 H4a raised the start level in 95% of runs (median 8.7 FFE), the core in 75% (median 30.3 FFE). This is where H4a beats the core (dataset 1067: 39:18).
- H4b never started at full fidelity on the new tasks, so it gave the same final results as H4a in all 240 pairs.

### Against the baselines (12 never-used tasks)

| Method | Ratio to best baseline (11 tasks) | Pooled median regret (12 tasks) |
|---|---|---|
| R2b core + H2 | 0.679 | 0.0735 |
| H4a | 0.684 | 0.0722 |
| A1+B1+B3 | 0.710 | 0.0676 |
| TPE | 1.174 | 0.1333 |
| DEHB | 1.331 | 0.1612 |
| Hyperband | 1.384 | 0.2105 |
| Random search | 1.978 | 0.2700 |

Ratio: median regret per task at 50 FFE divided by the lowest baseline median on that task, geometric mean; the ceiling task is left out (zero medians).

## What this means for BSES

1. **The structure is confirmed on new ground.** Swarm and ES racing in a successive-halving scaffold, with an adaptive start level, beat Hyperband, DEHB, TPE and random search on two benchmark families that no version had seen, by about 30 % against the best baseline.
2. **R2b core + H2 stays the core.** The fast B1 did not improve it on the never-used tasks, and neither version beat A1+B1+B3 there.
3. **The refinements since round 1 are second-order.** On the never-used tasks, the round-1 prototype A1+B1+B3 performs the same as R2b core + H2. On the iaml tasks seen before it does better (138:102, descriptive). The gains of the later rounds that hold up are narrower: the H2 finisher (confirmed in the H2 round) and better handling of categorical parameters (seen on nb301, a development task, not confirmed).
4. **The fast B1 is a targeted fix.** It helps where cheap levels mislead (dataset 1067: 39:18 against the core), but such tasks were rare among the never-used ones.

## Files

- `PROTOCOL_H4.md`, `DEV_SELECTION_H4.md`: the rules, written before the runs they govern.
- `bses_round4.py`: the code that ran (sha256 8c5686b8ffbb85f3).
- `h4conf_paired_tests.csv`, `h4conf_per_task.csv`, `h4conf_ratios.csv`, `h4conf_mechanism.csv`, `h4conf_best_known_values.csv`, `h4conf_anytime.csv`, `h4conf_final_regret.csv`, `h4dev_selection.csv`, `h4dev_median_regret.csv`: analysis tables.
- `h4conf_runs.csv`, `h4conf_evaluations.csv.gz`: every run and evaluation of the confirmation; `new4_reference_values.csv`, `new4_fidelity_agreement.csv`: the new tasks' references.
