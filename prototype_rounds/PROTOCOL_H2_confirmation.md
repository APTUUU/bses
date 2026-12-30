# Pre-declared confirmation of H2

Written before any confirmation run. Code: `bses_round3.py`, sha256 157e2dfa4a05fe37.

## Hypothesis

Adding H2 (the ES as endgame finisher, exactly as in round 3) to R2b core lowers the normalized regret of the best full-fidelity result at B = 50.
H2, unchanged: from 75 % of the budget, at every race the ES centre moves to the incumbent, its categorical probabilities move 30 % towards the incumbent's categories and the ES gets 85 % of the non-random slots; at the first endgame race the step size is capped at 0.05 and the step-size path is reset.

## Primary test (decides "confirmed")

- Versions: "R2b core +H2" against "R2b core".
- Tasks: the 5 fresh tasks (mfh3_bad, mfh6_moderate, iaml_ranger_41146, iaml_xgboost_1067, iaml_super_41146).
- Seeds: 20 new seeds, 10 to 29 (never used before). 100 task-seed pairs. Budget B = 50.
- Test: two-sided Wilcoxon signed-rank test on the paired normalized regret at B = 50 (ties split, zero_method="zsplit"), alpha = 0.05.
- Confirmed if p < 0.05 and H2 wins more pairs than it loses. Otherwise not confirmed.

## Secondary analyses (reported, do not change the primary decision)

1. Task generalisation: the same test on the 7 iaml task instances not used so far (iaml_ranger_40981, iaml_ranger_1489, iaml_ranger_1067, iaml_xgboost_1489, iaml_xgboost_41146, iaml_super_40981, iaml_super_1067), seeds 10 to 29, 140 pairs, with its own p-value.
2. Context: random search, Hyperband, DEHB and TPE on the same tasks and seeds; ratio to the best baseline per task set; regret over the budget.
3. Robustness of H2's two constants (exploratory, development tasks only, seeds 0 to 9): finisher start at 60 % or 85 % of the budget, step-size cap 0.03 or 0.1, each against R2b core and against the default H2. No decision rule.

## Fixed analysis rules

Normalized regret as in round 3: (best full-fidelity value - best known value) / (median of random configurations - best known value), clipped at 0, 1 if no full-fidelity result. Best known value = minimum over 20,000 random configurations and over all runs on the task. For the 7 new tasks the random-configuration reference values are computed before the runs, with the same procedure as for the fresh tasks.
No other analysis will be used to decide whether H2 is confirmed.
