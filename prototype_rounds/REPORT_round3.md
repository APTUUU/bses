# BSES prototype, round 3: the ES hypotheses

First look only. Plain NumPy prototype on surrogate and synthetic benchmarks, 10 seeds per version and task. Nothing here is a final result for the paper.

## Summary

- **H2, the ES as endgame finisher, is the only hypothesis that helps.** From 75 % of the budget, the ES searches around the incumbent with a small step and gets 85 % of the slots. Against R2b core it wins 34 : 13 paired runs on the development tasks (23 ties; Holm p = 0.037) and 27 : 15 on the fresh tasks (8 ties; p = 0.064, Holm p = 0.386, not significant). Its ratio to the best baseline drops from 0.931 to 0.829 (development) and from 0.622 to 0.486 (fresh).
- **Learning from the cheap level does not help.** H1 (an ES inner loop at the start level) gives no gain; doubling its budget (H1 strong) and adding soft elite weights (H1 + E2) both lose significantly on the fresh tasks.
- **E1 (map maker) and E3 (compass) show no significant effect.** E1 has the lowest development ratio of all new versions (0.751), but its paired tests against R2b core are flat (30 : 28 and 25 : 24).
- **E4 (swarm of small ES) loses at B = 50 (significantly on the fresh tasks) and draws at B = 150.**
- **H3: with three times the budget, the ES still makes no significant difference** (40 : 30 on development, Holm p = 0.467; 26 : 24 on fresh). BSES's lead over the baselines grows: R2b core's ratio to the best baseline is 0.592 (development) and 0.505 (fresh) at B = 150.

At this budget, the job that makes the ES matter is local refinement around the incumbent at the end of the run. Jobs that rely on learning from cheap levels or on more search structure did not pay.

## What was run

- **Versions.** Nine new versions, each one switch on R2b core (`bses_round3.py`, function `run_a1y`): H1, H1 strong, H1 + E2, H2, E1, E1 ES half only, E3, E1 + E3 and E4. Their exact rules are in the module's header. With every new switch off, the module reproduces the saved R2b core runs exactly (24 of 24 task-seed runs checked).
- **Budgets and tasks.** All nine at B = 50 on the 7 development and 5 fresh tasks, 10 seeds (1,080 runs). For H3: R2b core, R2b core without ES, E4 and the four baselines at B = 150, 10 seeds (840 runs). The seeds are the ones used before, so a B = 150 run equals its B = 50 run up to 50 FFE (checked: 100 % of 42,000 grid points identical).
- **Statistics.** Same as round 2b: normalized regret of the best full-fidelity result, paired Wilcoxon signed-rank tests over task-seed pairs (zsplit for ties), Holm correction within each family. Families: the 9 hypothesis tests per task set at B = 50, and 6 H3 tests per task set at each budget.
- **Choices that were mine** (one fixed value each, not tuned): H1 spends 1 FFE per race (2 in H1 strong); H2 starts at 75 % of the budget, caps the step size at 0.05 once and gives the ES 85 % of the slots; E1 uses the best 10 % (at least 10) with α = 0.1, and the ACoS coordinate change for half of the particle moves; E2 uses ρ = sin(πτ/2) from B1's τ; E4 uses 4 instances, initial step size 0.2, PS-CMA-ES's constants (c_p = 0.7, t_c = 0.1, b = 0.5) with communication after every race, and a 20 % pull of categorical probabilities towards the global best (my addition).
- **Correction to the ideas PDF.** In PS-CMA-ES, c_p = 0.7 weights the instance's own covariance; the rotated copy gets 0.3. The PDF said the rotated copy had weight 0.7. E4 here follows the paper.

**Best known values changed.** The B = 150 runs found better configurations on four tasks: iaml_super_1489 0.08301 → 0.081623; nb301_cifar10 4.6734 → 4.1954; iaml_ranger_41146 0.053749 → 0.053656; iaml_super_41146 0.052723 → 0.052474. The NB301 value came from E4 swarm of small ES at B = 150. All normalized regrets on these tasks are therefore higher than in the round-2 report. For example, R2b core's ratio to the best baseline at B = 50 is now 0.931 on development tasks (0.859 in the round-2 report) and 0.622 on fresh tasks (0.612). All comparisons in this round use the same values, and paired won : lost counts do not depend on them.

## B = 50: the hypotheses against R2b core

![ES hypotheses at B = 50](es_hypotheses_b50.png)

(a) Each version's median regret per task at 50 FFE divided by the best baseline's median, geometric mean over tasks. (b) Median regret of all 120 runs (12 tasks × 10 seeds) over the budget, one panel per hypothesis, each with R2b core and R2b core without ES. (c) Share of paired runs won against R2b core; filled markers are significant after Holm correction.

Ratio to the best baseline (geometric mean; lower is better) and pooled median regret at B = 50:

| Version | Development (7 tasks) | Fresh (5 tasks) | Median regret at B, all 12 tasks |
|---|---|---|---|
| H1 cheap ES loop | 0.821 | 0.682 | 0.108 |
| H1 strong (2 FFE per race) | 1.044 | 0.914 | 0.115 |
| H1 + E2 soft elite weights | 0.858 | 0.754 | 0.104 |
| H2 ES as finisher | 0.829 | 0.486 | 0.085 |
| E1 map maker | 0.751 | 0.562 | 0.094 |
| E1, ES half only | 0.841 | 0.518 | 0.091 |
| E3 compass | 0.980 | 0.642 | 0.104 |
| E1 + E3 | 0.817 | 0.587 | 0.092 |
| E4 swarm of small ES | 0.938 | 0.735 | 0.102 |
| R2b core | 0.931 | 0.622 | 0.093 |
| R2b core without ES | 0.892 | 0.680 | 0.097 |
| A1 + B1 + B3 | 0.749 | 0.492 | 0.073 |
| Hyperband | 1.706 | 1.140 | 0.146 |
| DEHB | 1.703 | 1.147 | 0.179 |
| Random search | 2.107 | 1.238 | 0.198 |
| TPE | 1.496 | 2.064 | 0.353 |

Paired tests against R2b core at B = 50 (\*\* = Holm p < 0.05):

| Comparison | Task set | Won : lost (ties) | Wilcoxon p | Holm p | Tasks better : worse |
|---|---|---|---|---|---|
| H1 cheap ES loop vs R2b core | development | 35 : 34 (1) | 0.788 | 1.000 | 4 : 3 |
| H1 strong (2 FFE per race) vs R2b core | development | 31 : 39 (0) | 0.394 | 1.000 | 3 : 4 |
| H1 + E2 soft elite weights vs R2b core | development | 34 : 35 (1) | 0.699 | 1.000 | 3 : 4 |
| H2 ES as finisher vs R2b core ** | development | 34 : 13 (23) | 0.004 | 0.037 | 4 : 0 |
| E1 map maker vs R2b core | development | 30 : 28 (12) | 0.428 | 1.000 | 4 : 2 |
| E1, ES half only vs R2b core | development | 31 : 28 (11) | 0.285 | 1.000 | 3 : 3 |
| E3 compass vs R2b core | development | 26 : 33 (11) | 0.545 | 1.000 | 1 : 5 |
| E1 + E3 vs R2b core | development | 28 : 31 (11) | 0.891 | 1.000 | 2 : 4 |
| E4 swarm of small ES vs R2b core | development | 30 : 40 (0) | 0.580 | 1.000 | 3 : 4 |
| H1 cheap ES loop vs R2b core | fresh | 21 : 29 (0) | 0.112 | 0.495 | 3 : 2 |
| H1 strong (2 FFE per race) vs R2b core ** | fresh | 11 : 38 (1) | 0.0001 | 0.001 | 0 : 5 |
| H1 + E2 soft elite weights vs R2b core ** | fresh | 16 : 33 (1) | 0.007 | 0.047 | 0 : 5 |
| H2 ES as finisher vs R2b core | fresh | 27 : 15 (8) | 0.064 | 0.386 | 3 : 1 |
| E1 map maker vs R2b core | fresh | 25 : 24 (1) | 0.802 | 1.000 | 3 : 2 |
| E1, ES half only vs R2b core | fresh | 23 : 25 (2) | 0.602 | 1.000 | 2 : 3 |
| E3 compass vs R2b core | fresh | 18 : 32 (0) | 0.099 | 0.495 | 1 : 4 |
| E1 + E3 vs R2b core | fresh | 20 : 28 (2) | 0.217 | 0.650 | 1 : 4 |
| E4 swarm of small ES vs R2b core ** | fresh | 16 : 34 (0) | 0.0009 | 0.007 | 1 : 4 |

## B = 150: H3

![H3 at B = 150](es_hypothesis_h3_b150.png)

(a) Median regret of all 120 runs over 150 FFE; the dotted line marks the earlier budget. (b) Share of paired runs won at each budget point, for R2b core against itself without ES and for E4 against R2b core; end markers open = not significant after Holm. (c) Ratio to the best baseline at 150 FFE.

| Version | Development (7 tasks) | Fresh (5 tasks) | Median regret at 50 / 100 / 150 FFE, all 12 tasks |
|---|---|---|---|
| R2b core | 0.592 | 0.505 | 0.093 / 0.065 / 0.036 |
| R2b core without ES | 0.648 | 0.522 | 0.097 / 0.058 / 0.044 |
| E4 swarm of small ES | 0.628 | 0.540 | 0.102 / 0.059 / 0.041 |
| DEHB | 1.114 | 1.013 | 0.179 / 0.093 / 0.070 |
| Hyperband | 2.072 | 1.575 | 0.146 / 0.112 / 0.084 |
| Random search | 2.889 | 1.897 | 0.198 / 0.136 / 0.108 |
| TPE | 1.787 | 2.129 | 0.353 / 0.172 / 0.155 |

Paired tests at B = 150 (\*\* = Holm p < 0.05):

| Comparison | Task set | Won : lost (ties) | Wilcoxon p | Holm p | Tasks better : worse |
|---|---|---|---|---|---|
| R2b core vs R2b core without ES | development | 40 : 30 (0) | 0.234 | 0.467 | 4 : 3 |
| E4 swarm of small ES vs R2b core | development | 35 : 35 (0) | 0.781 | 0.781 | 3 : 4 |
| R2b core vs Hyperband ** | development | 59 : 11 (0) | < 0.0001 | < 0.0001 | 6 : 1 |
| R2b core vs DEHB ** | development | 51 : 19 (0) | < 0.0001 | < 0.0001 | 6 : 1 |
| R2b core vs random search ** | development | 62 : 8 (0) | < 0.0001 | < 0.0001 | 6 : 1 |
| R2b core vs TPE ** | development | 59 : 11 (0) | < 0.0001 | < 0.0001 | 7 : 0 |
| R2b core vs R2b core without ES | fresh | 26 : 24 (0) | 0.939 | 1.000 | 2 : 3 |
| E4 swarm of small ES vs R2b core | fresh | 23 : 27 (0) | 0.811 | 1.000 | 3 : 2 |
| R2b core vs Hyperband ** | fresh | 41 : 9 (0) | < 0.0001 | < 0.0001 | 4 : 1 |
| R2b core vs DEHB | fresh | 36 : 14 (0) | 0.024 | 0.071 | 4 : 1 |
| R2b core vs random search ** | fresh | 40 : 10 (0) | 0.0007 | 0.003 | 4 : 1 |
| R2b core vs TPE ** | fresh | 46 : 4 (0) | < 0.0001 | < 0.0001 | 5 : 0 |

Across the budget, R2b core wins between 46 % and 57 % of the paired runs against itself without ES on development tasks and between 42 % and 63 % on fresh tasks; E4 wins between 39 % and 54 % against R2b core on development tasks and between 30 % and 52 % on fresh tasks (from 5 FFE on).

## What the mechanisms did

Medians over runs:

| Version | B | Races per run | Extra ES generations | ES updates | Finisher starts at (FFE) | Fitted shape: condition number | Start level raised (share of runs) |
|---|---|---|---|---|---|---|---|
| E4 swarm of small ES | 50 | 11 | – | 11.0 | – | – | 0.74 |
| E4 swarm of small ES | 150 | 33 | – | 33.0 | – | – | 0.79 |
| E1 map maker | 50 | 12 | – | 12.0 | – | 7.3 | 0.72 |
| E1, ES half only | 50 | 12 | – | 12.0 | – | 6.5 | 0.74 |
| E1 + E3 | 50 | 12 | – | 12.0 | – | 10.4 | 0.72 |
| E3 compass | 50 | 12 | – | 12.0 | – | – | 0.74 |
| H1 cheap ES loop | 50 | 10 | 12.0 | 21.0 | – | – | 0.69 |
| H1 strong (2 FFE per race) | 50 | 8 | 24.5 | 32.5 | – | – | 0.70 |
| H1 + E2 soft elite weights | 50 | 10 | 12.0 | 21.0 | – | – | 0.71 |
| H2 ES as finisher | 50 | 12 | – | 12.0 | 38.9 | – | 0.75 |

H1 roughly doubles the ES's updates (21 instead of 12) at the cost of two races. In about 70 % of runs B1 raised the start level, because the cheapest level's ranking disagreed with the next level's; at the raised level, 1 FFE buys only one inner generation. So the extra ES learning either rests on misleading cheap ranks or stays small. My reading of H1 + E2 also losing: the misranking at the cheap level behaves like a bias, which soft weights cannot average away, rather than like noise.

## Reading and next steps

1. **Adopt H2 as a candidate core change, and confirm it.** It is the only positive result, significant on development tasks only. The next fresh-task test should be declared in advance, with 20 seeds.
2. **Check H2's two constants once** (start at 60 % or 85 % instead of 75 %; step cap 0.03 or 0.1), as a sensitivity check rather than tuning.
3. **Try H2 + E1 together.** Among the new versions, E1 had the lowest development ratio and H2 the lowest fresh ratio. E1's paired tests were flat, so this is a cheap check, not a strong lead.
4. **Drop H1, E2 and E3 from the design.** Keep E4 only as a larger-budget variant: it catches up with R2b core at B = 150 but does not beat it.

## Limits

- One implementation per hypothesis, with constants I chose; a different design of the same idea could behave differently.
- E2 is a PEM-style adaptation (a Gaussian-copula re-ranking calibrated from B1's τ), not Wang and Lu's residual bootstrap.
- 10 seeds per task; surrogate and synthetic benchmarks only; the fresh-task check for H2 is not significant.
- The B = 150 runs changed four best known values, so earlier reports' numbers on those tasks are not directly comparable with this one.
