Short names such as `bses_A1` are explained in [docs/names.md](../names.md). Commit ids are internal version ids of the code.


# Protocol of the development phase: grid and selection rule

Written before any run of the development phase (selection rule D2-a). The commit hash below was
filled in before the first run; after that, nothing in this file changes without a written reason.

**Commit hash of the code of the development phase:** `42e764826f41ec632f06055174f8da64f0cfd860`

Commits after it, up to the launch, change only
documents; the launcher checks this (`experiments/manifest.py::check_protocol`) and refuses the dev phase
if bses/, bses_carps/, benchmarks/, experiments/ or requirements/ differ from this commit. Each result
records the launch commit in `meta.json`.

## Grid

- **Tasks:** the 31 development tasks in `experiments/tasks/dev.yaml` (28 YAHPO, 3 HPO-RL-Bench). Development
  tasks only; no test task is touched (study rule 2).
- **Methods:** the 8 baselines of `experiments/methods.yaml` (phase dev) and the 17 BSES settings
  `bses_S01`-`bses_S17` of `experiments/sensitivity.yaml` (spec section 7). S01 is the default (spec
  section 6). S10-S17 are numbered with `b1_raise` as the outer loop and `h2_at` as the inner one
  (see the comment in `experiments/sensitivity.yaml`).
- **Seeds:** 10 per task and method. **Budget:** B = 50 cost units per run. Cost model, incumbent rule
  (best full-fidelity value so far) and normalized regret as in `benchmarks/cost.py`.
- **Jobs:** 31 tasks × 25 methods × 10 seeds = 7,750 (`python -m experiments.manifest --phase dev`).
- No setting outside this grid is run on development tasks without a written reason.

## Selection rule (D2-a, the challenger rule)

1. For each development task and BSES setting, take the median normalized regret at B over the 10 seeds.
2. Compare each of S02-S17 with S01 in a paired Wilcoxon signed-rank test over the development tasks
   (pairs: the per-task medians of step 1; zero differences split, `scipy.stats.wilcoxon(...,
   zero_method="zsplit")`), with Holm correction over the 16 tests.
3. S01 stays unless a challenger has a lower median regret than S01 and Holm-corrected p < 0.05.
4. If several challengers pass, take the one with the best mean rank at B. On equal mean rank, take the
   one with fewer active components.
5. All 17 settings are reported in the paper: a table and the sensitivity heatmap (S01 and S10-S17 over
   `b1_raise` × `h2_at`).

The chosen setting becomes `bses`'s settings in `experiments/methods.yaml` at the freeze; the five
ablations follow it (`base: bses`, spec section 8).

## Readings of the rule

- **"Lower median regret" (step 3):** the median over the 31 tasks of the per-task medians of step 1 is
  lower for the challenger than for S01.
- **Test sidedness (step 2):** two-sided Wilcoxon p-values; the direction is required separately by
  step 3.
- **"Mean rank at B" (step 4):** on each task, rank the 17 settings by their step 1 median (ties get the
  average rank), then average over the 31 tasks.
- **"Active components" (step 4):** count the prototype gains that are on (the categorical ES, B1 in any
  form, B3 in any form, the adaptive split, H2). Among settings with the same number of active
  components, prefer the one closest to S01: first the fewest of `b1_raise` and `h2_at` changed from 0.30
  and 0.75, then the smallest total change (|b1_raise − 0.30| + |h2_at − 0.75|), then the lower id.
