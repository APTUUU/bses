# BSES prototype screening: a first look

Rough prototypes, not the final BSES. Use these numbers for direction only.

## What ran

- **910 runs:** 13 methods × 7 tasks × 10 seeds, about 6 minutes on 2 cloud CPU cores.
- **Budget:** B = 50 full-fidelity equivalents. One evaluation costs fidelity / maximum fidelity. Four fidelity levels with η = 3.
- **Tasks.**
  - Four multi-fidelity Hartmann functions with mf-prior-bench's "good" and "terrible" presets (H3 and H6 below). They are re-implemented from that library's source.
  - Three YAHPO Gym surrogates that are not part of our study: iaml_xgboost (OpenML 40981), iaml_super (OpenML 1489, where the learner itself is a categorical choice) and NAS-Bench-301 (CIFAR-10).
  - None of the 41 test tasks was touched.
- **Methods.**
  - Baselines: random search (RS), Hyperband (HB), and DEHB 0.1.2 with its default settings.
  - Quick BSES prototypes: A1 (race in each generation) and A2 (scouts and settlers), each with B1 (reliability sensor) and B3 (cheap shape) switched on or off.
  - Two C1 checks: A1 without its swarm, and A1 without its ES.
- **Measure.** Normalized regret = (best full-fidelity value found − best known value) / (median random value − best known value). 0 is the best known value and 1 is a typical random configuration. A run with no full-fidelity result yet counts as 1.

![Prototype screening results](proto_screening.png)

(a) Median normalized regret at the full budget, over 10 seeds. The outlined cell in each column is the lowest median. (b) Mean rank among all 13 methods, over 7 tasks × 10 seeds, at 10, 25, 50 and 100% of the budget. Only 7 methods are drawn. H3/H6 are the 3- and 6-dimensional multi-fidelity Hartmann functions.

## Mean rank (1 = best of 13)

|  | rank at 10% | rank at 25% | rank at 50% | rank at 100% | tasks ahead of DEHB (of 7) | runs without a full-fidelity result at 10% (of 70) |
|---|---|---|---|---|---|---|
| RS | 5.59 | 7.50 | 9.14 | 9.49 | 3 | 0 |
| HB | 4.91 | 6.56 | 7.68 | 8.51 | 4 | 0 |
| DEHB | 5.06 | 6.54 | 8.74 | 8.93 |  | 0 |
| A1 | 5.81 | 6.18 | 7.21 | 6.20 | 6 | 0 |
| A1+B1 | 5.81 | 6.10 | 5.98 | 5.14 | 6 | 0 |
| A1+B3 | 5.81 | 5.93 | 6.95 | 6.14 | 6 | 0 |
| A1+B1+B3 | 5.81 | 5.62 | 6.01 | 4.91 | 6 | 0 |
| A1 no swarm | 5.59 | 5.59 | 7.17 | 7.44 | 4 | 0 |
| A1 no ES | 5.17 | 5.56 | 5.41 | 5.49 | 6 | 0 |
| A2 | 10.36 | 8.86 | 5.69 | 6.13 | 6 | 70 |
| A2+B1 | 10.36 | 8.86 | 6.38 | 6.91 | 6 | 70 |
| A2+B3 | 10.36 | 8.86 | 7.15 | 7.71 | 5 | 70 |
| A2+B1+B3 | 10.36 | 8.86 | 7.49 | 8.01 | 5 | 70 |

## Median normalized regret at the full budget

|  | H3 good | H3 terrible | H6 good | H6 terrible | XGBoost (iaml) | iaml_super | NB301 |
|---|---|---|---|---|---|---|---|
| RS | 0.15 | 0.088 | 0.49 | 0.48 | 0.076 | 0.13 | 0.57 |
| HB | 0.078 | 0.12 | 0.33 | 0.43 | 0.071 | 0.086 | 0.47 |
| DEHB | 0.045 | 0.12 | 0.49 | 0.54 | 0.083 | 0.064 | 0.44 |
| A1 | 0.024 | 0.082 | 0.11 | 0.39 | 0.1 | 0.018 | 0.25 |
| A1+B1 | 0.024 | 0.076 | 0.11 | 0.29 | 0.086 | 0.02 | 0.29 |
| A1+B3 | 0.022 | 0.11 | 0.11 | 0.45 | 0.1 | 0.013 | 0.18 |
| A1+B1+B3 | 0.023 | 0.032 | 0.12 | 0.17 | 0.091 | 0.019 | 0.26 |
| A1 no swarm | 0.021 | 0.26 | 0.18 | 0.59 | 0.1 | 0.028 | 0.21 |
| A1 no ES | 0.021 | 0.054 | 0.11 | 0.41 | 0.1 | 0.021 | 0.059 |
| A2 | 0.019 | 0.076 | 0.1 | 0.36 | 0.1 | 0.033 | 0.32 |
| A2+B1 | 0.037 | 0.11 | 0.094 | 0.25 | 0.1 | 0.041 | 0.34 |
| A2+B3 | 0.027 | 0.14 | 0.13 | 0.24 | 0.11 | 0.038 | 0.38 |
| A2+B1+B3 | 0.019 | 0.13 | 0.2 | 0.39 | 0.1 | 0.033 | 0.42 |

## How reliable the cheap fidelity is on each task

Kendall τ on 300 random configurations. "Cheapest" is the 1/27 level and "next" is the 1/9 level.

|  | cheapest vs full | cheapest vs next | cheapest vs next, top third only |
|---|---|---|---|
| H3 good | 0.24 | 0.14 | 0.34 |
| H3 terrible | -0.09 | 0.01 | 0.03 |
| H6 good | 0.18 | 0.14 | 0.24 |
| H6 terrible | -0.02 | -0.03 | 0.07 |
| XGBoost (iaml) | 0.08 | 0.19 | 0.59 |
| iaml_super | 0.51 | 0.67 | 0.79 |
| NB301 | 0.44 | 0.68 | 0.41 |

## Paired comparisons at the full budget

Each comparison uses 70 task-seed pairs. A negative difference means a is better. The p-values are not corrected for the 14 comparisons, so treat them as rough.

|  | median difference (a − b) | pairs where a is better | pairs where b is better | Wilcoxon p | tasks where a is better |
|---|---|---|---|---|---|
| A1+B1 vs A1 | -0.008 | 39 | 22 | 0.061 | 5 |
| A1+B3 vs A1 | +0.000 | 34 | 33 | 0.786 | 3 |
| A1+B1+B3 vs A1 | -0.012 | 44 | 26 | 0.007 | 6 |
| A1+B1+B3 vs A1+B1 | -0.004 | 36 | 33 | 0.242 | 5 |
| A1 no swarm vs A1 | +0.016 | 25 | 45 | 0.009 | 2 |
| A1 no ES vs A1 | -0.009 | 40 | 30 | 0.081 | 4 |
| A1+B1+B3 vs A1 no ES | -0.001 | 35 | 35 | 0.854 | 4 |
| A2 vs A1 | +0.003 | 33 | 37 | 0.435 | 2 |
| A2+B1+B3 vs A2 | +0.013 | 18 | 49 | < 0.0001 | 0 |
| A1 vs DEHB | -0.077 | 50 | 20 | < 0.0001 | 6 |
| A1+B1+B3 vs DEHB | -0.086 | 56 | 14 | < 0.0001 | 6 |
| A1 no ES vs DEHB | -0.060 | 51 | 19 | < 0.0001 | 6 |
| A2 vs DEHB | -0.045 | 49 | 21 | < 0.0001 | 6 |
| HB vs DEHB | -0.010 | 37 | 33 | 0.262 | 3 |

## What the first look says

1. **The prototypes beat the baselines on most tasks.**
   - A1+B1+B3 has the best final mean rank (4.91). DEHB has 8.93, Hyperband 8.51 and random search 9.49.
   - A1, A1+B1, A1+B3, A1+B1+B3 and A1 without its ES each end ahead of DEHB on 6 of the 7 tasks. A1 without its swarm manages only 4.
   - The exception is iaml_xgboost. There every BSES variant ends behind Hyperband (0.071) and random search (0.076).
2. **B1 behaves as designed.**
   - It raised the cheapest fidelity used in almost every run on the four Hartmann tasks and on iaml_xgboost. On all of these the cheapest level agrees poorly with the next one (τ at most 0.19).
   - It rarely raised it on iaml_super, where τ is 0.67.
   - On NAS-Bench-301 it raised it in 70–100% of runs, although τ there is 0.68. Promotions only see the top third, where τ is 0.41.
3. **B3 depends on its assumption, and B1 protects it.**
   - On its own, B3 helps where the cheap fidelity is reliable: NB301 goes from 0.25 to 0.18 and iaml_super from 0.018 to 0.013.
   - It hurts where the cheap fidelity is terrible: H6 terrible goes from 0.39 to 0.45.
   - With B1 switched on as well, the combination is the best method on both terrible Hartmann tasks (0.032 and 0.17). Against plain A1 it is ahead on 6 of 7 tasks (paired p = 0.007).
4. **Warning for C1: the ES part does not pull its weight yet.**
   - Without its swarm, A1 gets worse (rank 7.44 against 6.20).
   - Without its ES, A1 gets slightly better (5.49), and much better on NAS-Bench-301 (0.059 against 0.25). That task has 34 categorical hyperparameters, and this quick ES handles categorical values crudely.
   - A1+B1+B3, where the ES learns the shape, only ties A1 without its ES (paired p = 0.85).
5. **A2 is weak in this version.**
   - Its final rank is like A1's (6.13), but it starts very late. It has no full-fidelity result at 10% of the budget in any of its 70 runs (rank 10.36).
   - Adding B1 or B3 makes it worse. In this prototype, A1 carries B1 and B3 better than A2 does.
6. **The overhead is negligible.** Below 0.1 ms per evaluation for every BSES variant, against 0.8 ms for DEHB.

## Limits

- These are quick prototypes: a separable ES, crude handling of categorical variables, and fixed constants that nobody tuned. A2's budget split and hand-over rule are guesses.
- Seven tasks, all cheap surrogates or synthetic functions, and none from our planned task set.
- DEHB ran with its defaults. B = 50 is small for DE-based methods, which may explain why DEHB was not ahead of Hyperband here.
- For the YAHPO tasks, the best known value is the best of 20,000 random configurations and all runs, not the true optimum.
- Differences of a few hundredths in normalized regret are within the noise between seeds.

## Suggested next steps

1. Give the ES a proper mixed-space distribution (CatCMA-style), then rerun the C1 check.
2. Add the missing variant "A1 without ES + B1", to see whether B1 alone explains the gain.
3. Give A2 an early full-fidelity anchor (B7) before judging it again.
4. Repeat on our own development tasks in the next stage before fixing the spec.

## Files

- bses_prototype.py: the prototype code (tasks, baselines, A1, A2, B1, B3).
- proto_runs.csv: one row per run.
- proto_evaluations.csv.gz: every evaluation.
- proto_incumbents.csv: incumbents at each budget mark.
- proto_median_regret_at_B.csv, proto_mean_ranks.csv, proto_paired_tests.csv, proto_fidelity_agreement.csv, proto_reference_values.csv: the summary tables.
