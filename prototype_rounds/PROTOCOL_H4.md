# Pre-declared confirmation of H4a (R2b core + H2 with a fast B1)

Written before any confirmation run. Code: `bses_round4.py`, sha256 8c5686b8ffbb85f3.

## Change to the development stop rule (before any confirmation run)

`DEV_SELECTION_H4.md` said to stop unless a candidate won more paired runs than it lost against both R2b core + H2 and A1+B1+B3
on the development tasks. No candidate did: H4a won 34:23 (13 ties) against R2b core + H2 and tied A1+B1+B3 at 35:35.
H4a had the lowest ratio to the best baseline (0.732), which is the pre-stated pick criterion. H4a is confirmed
with two separate tests, each with its own verdict, and to run H4b alongside as a descriptive arm.

## Versions

- H4a = "H4a fast B1": R2b core + H2, and B1 raises the start level once tau < 0.3 over the last 9 or more pairs (window 30).
- Comparators: "R2b core +H2 (round-4 code)" (gives the same runs as R2b core + H2) and "A1+B1+B3" (round-1 prototype code).
- Descriptive arm: H4b = H4a whose B1 may also raise the start level to full fidelity.

## Tasks, seeds, budget

- 12 task instances never used before, picked by a fixed rule from YAHPO's own instance order (6 LCBench; the first 2 rbv2_xgboost,
  rbv2_ranger and rbv2_svm instances whose dataset was not used before and not already picked):
  lcbench 3945, 7593, 34539, 126025, 126026, 126029; rbv2_xgboost 16, 40923; rbv2_ranger 4135, 4134; rbv2_svm 1220, 40978.
  Objective: 100 - validation accuracy (LCBench, in %) or 100 - accuracy (rbv2). rbv2's second fidelity parameter (repl) is fixed at 10.
- Seeds 30-49 (to be checked against every earlier run before the batch). Budget B = 50 FFE.
- Reference values (median and best of 20,000 random configurations) and fidelity agreement were computed during the development
  phase from random configurations only (`new4_reference_values.csv`); they played no part in choosing H4a.

## Primary tests (Holm correction over the two)

Two-sided Wilcoxon signed-rank test on paired normalized regret at 50 FFE (ties split), 240 pairs each.
- T1: H4a vs R2b core + H2. If Holm p < 0.05 and H4a wins more pairs than it loses: H4a replaces R2b core + H2 as the core.
  Otherwise R2b core + H2 stays the core.
- T2: H4a vs A1+B1+B3. If Holm p < 0.05 and H4a wins more pairs than it loses: H4a is the strongest version so far.
  Otherwise no claim of H4a over A1+B1+B3.

## Secondary analyses (reported, decide nothing)

1. Per task and per family (LCBench, rbv2).
2. H4b against H4a, R2b core + H2 and A1+B1+B3.
3. Random search, Hyperband, DEHB and TPE on the same tasks and seeds: ratio to the best baseline, regret over the budget.
4. The 12 fresh and new tasks of the H2 round (already seen, including dataset 1067), seeds 30-49: H4a, R2b core + H2 and A1+B1+B3.
5. Mechanism: when and how often B1 raises the start level.

## Fixed analysis rules

Normalized regret as in the H2 round: best full-fidelity value within 50 FFE minus the best known value, divided by the median of
the random configurations minus the best known value; clipped at 0; 1 if no full-fidelity result. Best known value = minimum over
the 20,000 random configurations and all runs on the task. Before the batch, one crash check per method on one rbv2 and one LCBench
task with seed 999 (only the error status is read). No other analysis decides the two verdicts.
