# H2 confirmation: the ES as endgame finisher

BSES prototype study, round 4 · budget B = 50 full-fidelity equivalents (FFE)

## Verdict

**Confirmed on the pre-declared test.** On the 5 fresh tasks with 20 new seeds (100 pairs), R2b core + H2 beat R2b core in 63 pairs, lost 20 and tied 17 (two-sided Wilcoxon signed-rank test, ties split: p = 0.000011). H2 won more pairs than it lost on all 5 tasks.

**Smaller on tasks never used before.** On 7 new iaml task instances (140 pairs), H2 won 58, lost 44 and tied 38 (p = 0.21). The direction holds, but the gain is not significant there. H2 won more pairs on 4 tasks, fewer on 2, and the same number on 1.

**Decision: H2 joins the core.** It never changes a run before the finisher starts, the median regret changes little on the tasks where it loses more pairs, and its two constants need no tuning (robustness check below).

![H2 confirmation](h2_confirmation.png)

(a, b) Median normalized regret of the best full-fidelity result so far, pooled over all runs of a task set (100 and 140 runs). The two R2b versions are identical until the finisher starts, so the core's line covers the H2 line before the shaded part. (c) Paired outcome of each task-seed pair at 50 FFE. (d) Median regret per task at 50 FFE divided by the lowest median among random search, Hyperband, DEHB and TPE.

## How the test was run

- The protocol (`PROTOCOL_H2_confirmation.md`) was written before any confirmation run, with the hash of the code. The batch ran that exact code (sha256 157e2dfa4a05fe37).
- Before the runs, the edited module reproduced 6 saved round-3 runs exactly. The analysis code reproduced the round-3 result for H2 against the core exactly: 34:13 with 23 ties on the development tasks (p = 0.004165).
- Seeds 10–29 were checked against every earlier run: all earlier runs used seeds 0–9. No earlier run used the 7 new tasks.
- Reference values for the 7 new tasks (median and best of 20,000 random configurations) were computed before the runs.
- 1,720 runs finished with no errors. They cover R2b core and R2b core + H2 on the fresh and new tasks, the four baselines on the same tasks and seeds, and four H2 variants on the development tasks.
- Normalized regret is defined as in round 3. Best known values include every run. The confirmation runs lowered them on 3 new tasks (iaml_ranger_1489, iaml_xgboost_1489, iaml_xgboost_41146) and on none of the fresh or development tasks.

## Results

### The two tests

| Test | Pairs | H2 better | H2 worse | Ties | Win rate | p |
|---|---|---|---|---|---|---|
| Primary, pre-declared: 5 fresh tasks, seeds 10–29 | 100 | 63 | 20 | 17 | 0.715 | 0.000011 |
| Secondary: 7 new tasks, seeds 10–29 | 140 | 58 | 44 | 38 | 0.550 | 0.21 |
| Descriptive: every H2-vs-core pair so far (rounds 3 and 4) | 360 | 182 | 92 | 86 | 0.625 | 3.2e-07 |

Win rate counts ties as half. The third row mixes seeds 0–9 (round 3) with seeds 10–29 (this round), so it is descriptive only.

### Per task, seeds 10–29

| Task | Set | H2 better | Ties | H2 worse | Median regret, core → H2 | H2 ÷ best baseline | Best baseline |
|---|---|---|---|---|---|---|---|
| mfh3_bad | fresh | 10 | 5 | 5 | 0.0405 → 0.0296 | 0.36 | HB |
| mfh6_moderate | fresh | 16 | 0 | 4 | 0.1860 → 0.1467 | 0.46 | DEHB |
| iaml_ranger_41146 | fresh | 11 | 4 | 5 | 0.0938 → 0.0908 | 0.55 | HB |
| iaml_xgboost_1067 | fresh | 12 | 6 | 2 | 0.8097 → 0.8077 | 1.59 | RS |
| iaml_super_41146 | fresh | 14 | 2 | 4 | 0.0189 → 0.0169 | 0.74 | TPE |
| iaml_ranger_40981 | new | 4 | 10 | 6 | 0.3343 → 0.3507 | 1.17 | DEHB |
| iaml_ranger_1489 | new | 13 | 1 | 6 | 0.1187 → 0.1119 | 1.03 | TPE |
| iaml_ranger_1067 | new | 12 | 1 | 7 | 0.6772 → 0.6182 | 1.92 | RS |
| iaml_xgboost_1489 | new | 11 | 1 | 8 | 0.0514 → 0.0541 | 0.48 | TPE |
| iaml_xgboost_41146 | new | 7 | 3 | 10 | 0.0160 → 0.0166 | 0.31 | DEHB |
| iaml_super_40981 | new | 5 | 14 | 1 | 0.2987 → 0.2895 | 0.93 | HB |
| iaml_super_1067 | new | 6 | 8 | 6 | 0.6002 → 0.6092 | 2.06 | RS |

The table is in `h2conf_per_task.csv`. All paired tests are in `h2conf_paired_tests.csv`.

### How the finisher works

- In all 640 finisher runs (360 with the default settings, 280 variants), the run matched R2b core exactly until the finisher started. So every difference between the two versions comes from the finisher.
- The default finisher started at a median of 39.0 FFE (range 37.5–41.7).
- After the split, a run made only 2 to 5 more full-fidelity evaluations (task medians; 14 of 19 tasks: 2). The finisher can change the final result only through these few evaluations. This explains the many ties.
- Repeated evaluations were rare. In 628 of 640 finisher runs, no evaluation after the split repeated an earlier value at the same level (largest share in any run: 0.04). So the ties are not wasted duplicate evaluations.

### Robustness of H2's two constants (exploratory: development tasks, seeds 0–9)

| Variant | Against R2b core (better:worse, ties) | Holm p | Against default H2 | Holm p | Ratio to best baseline |
|---|---|---|---|---|---|
| Default H2 (start at 75 %, step-size cap 0.05) | 34:13, 23 | — | — | — | 0.829 |
| Start at 60 % | 44:19, 7 | 0.005 | 33:32, 5 | 0.77 | 0.787 |
| Start at 85 % | 21:9, 40 | 0.085 | 20:28, 22 | 0.77 | 0.887 |
| Step-size cap 0.03 | 37:18, 15 | 0.024 | 30:19, 21 | 0.77 | 0.794 |
| Step-size cap 0.1 | 28:16, 26 | 0.085 | 19:20, 31 | 0.81 | 0.842 |
| R2b core (reference) | — | — | — | — | 0.931 |

All four variants won more pairs than they lost against the core. None differed clearly from the default (Holm p ≥ 0.76). The finisher does not need tuning, so the default settings stay.

### Against the baselines

| Method | Fresh tasks: ratio to best baseline | Fresh: pooled median regret | New tasks: ratio | New: pooled median regret |
|---|---|---|---|---|
| R2b core + H2 | 0.641 | 0.0908 | 0.942 | 0.2530 |
| R2b core | 0.737 | 0.1003 | 0.946 | 0.2723 |
| DEHB | 1.076 | 0.1896 | 1.319 | 0.2572 |
| Hyperband | 1.146 | 0.1612 | 1.457 | 0.2676 |
| Random search | 1.438 | 0.1930 | 1.519 | 0.2979 |
| TPE | 1.885 | 0.4495 | 1.672 | 0.3368 |

Ratio: median regret per task at 50 FFE divided by the lowest baseline median on that task, geometric mean over tasks (lower is better).

On the fresh tasks, H2 beat every baseline in paired runs (Holm p ≤ 0.005). On the new tasks, H2 won most pairs against each baseline (RS 89:51; HB 84:56; DEHB 82:58; TPE 95:45), but only the TPE comparison was significant (Holm p = 0.000011). The next section looks at the likely reason.

### Post hoc: dataset 1067 is the weak spot (not pre-declared)

- Three tasks use OpenML dataset 1067: iaml_xgboost_1067 (fresh), iaml_ranger_1067 and iaml_super_1067 (new). On them, H2 lost to random search in 56 of 60 pairs (pooled median regret 0.649 against 0.368). Hyperband (0.474) and DEHB (0.503) also trail random search there, which points to cheap levels that mislead every multi-fidelity method on this dataset.
- On the other 9 fresh and new tasks, H2 beat every baseline: random search 159:21, Hyperband 146:34, DEHB 140:40, TPE 138:42 (all Holm p < 1e-10). Pooled median regret: H2 0.080, best baseline 0.177 (Hyperband).
- Part of the reason is visible in the code. B1 can raise the start level only up to level 2, and it compares neighbouring levels, not a level with full fidelity. On iaml_ranger_1067, B1 raised the start to level 2 in 16 of 20 core runs, but level 2 barely agrees with full fidelity there (Kendall τ = 0.07 on 300 random configurations). Hyperband and DEHB keep one bracket that samples at full fidelity directly; BSES has none.
- On iaml_xgboost_1067 and iaml_super_1067, the agreement measured on random configurations looks moderate (τ between the cheapest level and full fidelity: 0.36 and 0.23). Explaining those two would need the agreement among the best configurations.

## What this means for BSES

1. **Final core: R2b core + H2.** Swarm and mixed ES race in a successive-halving scaffold, with B1, gated B3 and the adaptive share. In the last quarter of the budget, the ES moves to the incumbent, caps its step size and takes most of the slots.
2. **The ES's job is now clear.** The swarm and the racing scaffold do the exploring. The ES adds measurable value as the finisher that refines around the best point. Learning from the cheap levels did not help (round 3), and the finisher is the one ES role confirmed on new seeds.
3. **Known weak spot: cheap levels that mislead.** A candidate fix, to test as one more pre-declared change: let B1 raise the start level up to full fidelity (or keep a small share of full-fidelity samples, as Hyperband's last bracket does), and judge agreement against full fidelity.

## Files

- `PROTOCOL_H2_confirmation.md`: the test, written before the runs.
- `bses_round3.py`: the code that ran (adds the 7 new tasks and the four H2 variants as switches).
- `h2conf_paired_tests.csv`, `h2conf_per_task.csv`, `h2conf_ratios.csv`, `h2conf_posthoc_dataset1067.csv`, `h2conf_mechanism.csv`, `h2conf_best_known_values.csv`, `h2conf_anytime.csv`, `h2conf_final_regret.csv`: the analysis tables.
- `h2conf_runs.csv` and `h2conf_evaluations.csv.gz`: every run and every evaluation of this round.
- `holdout_reference_values.csv` and `holdout_fidelity_agreement.csv`: reference values and fidelity agreement for the 7 new tasks.
