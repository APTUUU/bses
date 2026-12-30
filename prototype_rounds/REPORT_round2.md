# BSES prototype, round 2

Screening of the five planned changes, modules B8 and B6, an adaptive swarm/ES share, a model-based baseline and a check on fresh tasks. This is prototype code. No study task was used: none of the 41 test tasks and none of the 26 development tasks.

## In short

1. **No round-2 version clearly beats round 1's best, A1 + B1 + B3.** On the 7 development tasks, the best geometric-mean ratios to the best baseline are A1 + B1 + B3 0.730, L1 (A1 + mixed-space ES) 0.731, A1 without ES 0.756 and core 2b + B6 0.764. Of the versions tested against it directly, core 2b is level with it and the round-2 core is worse.
2. **The role split hurt.** Adding it (step L2) made BSES worse on 6 of 7 tasks (51 of 70 runs worse; p < 0.0001 after Holm correction). It is part of the round-2 core, so that core ended behind A1 + B1 + B3 (49 of 70 runs worse; p = 0.004 after correction).
3. **Round 2b recovers.** It drops the role split and restarts, and lets the swarm/ES share follow which part produces the top results. This "core 2b" is level with A1 + B1 + B3 (development tasks p = 0.21, fresh tasks p = 0.94). It beats TPE, Hyperband and DEHB on 6 of 7 development tasks (p ≤ 0.0002 for each after correction).
4. **The fresh tasks confirm the direction.** On 5 tasks never used in design, A1 + B1 + B3 and core 2b each beat the best baseline on 4 of 5 tasks (geometric means 0.48 and 0.61). After correction, core 2b beats TPE (44 of 50 runs) and Hyperband (41 of 50). It is ahead of DEHB in 33 of 50 runs, but this is not significant after correction (p = 0.11).
5. **C1 is half met.** In core 2b, removing the swarm makes results worse: 5 of 7 development tasks and 4 of 5 fresh tasks (p = 0.07 and 0.015 before correction; not significant after). Removing the ES makes no measurable difference (p = 0.49 and 0.26). The ES part still has to earn its place.
6. **The mechanisms mostly behave as designed, but their gains are too small to measure here.**
   - The stricter B1 no longer raises the cheapest level on NAS-Bench-301 (0 of 10 runs, against 10 of 10 before).
   - B8 switched itself on in only 0–10 % of generations.
   - B6's model earned trust mainly on the super learner task.
   - Restarts kept the ES steps wider on XGBoost without improving results.
7. **Noise is large.** On the Hartmann tasks the mixed-space ES is the same algorithm as the round-1 ES, yet rounding makes their runs drift apart. Their medians differ by up to 0.06. A difference of that size on one task means nothing with 10 seeds.

## What was run

| Batch | Methods | Tasks | Seeds | Runs | Errors |
|---|---|---|---|---|---|
| Round 1 (reused, not repeated) | 13 | 7 development | 10 | 910 | 0 |
| Round 2 | 14 BSES versions + TPE | 7 development | 10 | 1,050 | 0 |
| Round 2b | 5 BSES versions | 7 development | 10 | 350 | 0 |
| Fresh-task check | 9 BSES versions + 4 baselines | 5 fresh | 10 | 650 | 0 |

Everything else is unchanged from round 1:
- **Budget:** B = 50 full-fidelity equivalents.
- **Cost ledger:** cost = fidelity / maximum fidelity.
- **Fidelity ladder:** four levels, η = 3.
- **Measure:** normalized regret of the best full-fidelity value at B.

With all runs included, the best known value moved on two tasks: NAS-Bench-301 went from 4.758 to 4.673, and the super learner from 0.0833 to 0.0830. Round-1 numbers for these two tasks therefore shift slightly from the round-1 report. All tables here use the new values.

**New baseline.** TPE with successive halving (Optuna 5.1.0):
- Multivariate TPE.
- A successive-halving pruner with η = 3 on the same four levels.
- Every reported level is charged as a separate evaluation.
- Categorical hyperparameters are handled as true categories.

**Fresh tasks.**
- Hartmann 3-D "bad" and Hartmann 6-D "moderate", two presets not used before.
- YAHPO iaml_ranger 41146, iaml_xgboost 1067 and iaml_super 41146. These are other learners or datasets than the development tasks, and none is in the study.
- Their reference values were computed as in round 1.
- The list of versions and the comparisons were fixed before any fresh result was seen.
- One slip during setup: the first launch of round 2 also included the fresh tasks, because an earlier import had added them to a shared task list. I stopped it after a minute and it saved nothing. The task lists are now hard-coded.

## What each change does in the code

| Change | What the code does | Settings (my picks) |
|---|---|---|
| 1a Mixed-space ES | sep-CMA on numeric hyperparameters; one probability vector per categorical hyperparameter, moved towards the weighted choices of the selected half (CatCMA-style); integers keep a minimum step | learning rate 0.3, minimum probability 0.02, minimum step half an integer unit |
| 1b + 4 Role split | 20 particles with a ring neighbourhood, as A2's scouts, explore; the ES refines; the ES share of each generation grows from 25 % to 75 % with the budget used | as stated |
| 2 Stricter B1 | adds probe pairs: random candidates that were not promoted, also measured at the next level (with the probes one level lower, about 0.3–0.5 full-fidelity equivalents per generation, so roughly 8–12 % of the budget over a run). Raises the cheapest level only if τ + SE < 0.3 over the last 36 pairs. Comes back down if probes one level lower give τ − SE > 0.5 | SE of Kendall's τ under independence |
| 3 Gated B3 | B3's cheap shape is used only while B1 shows τ − SE > 0.3 | as stated |
| 5 Restart | after 3 generations without a better full-fidelity result: ES step size doubled, categorical probabilities moved 30 % back to uniform, random share 25 % for two generations | as stated |
| B8 Fidelity-bias compass | a ridge model of the rank change (cheapest level to next) on the hyperparameters; used for promotions only while it improves held-out generations by at least 0.1 in τ | λ = 2, last 6 generations |
| B6 Model as a virtual particle | a ridge model (linear, squared and one-hot terms) on rank scores of the most reliable affordable level. Its best point joins the swarm's social term and replaces one ES candidate. Its weight is its τ on the newest results, or 0 below 0.3 | λ = 1, last 4 generations, 500 candidate points |
| 2b Adaptive share | 26 particles (global best). Each generation, the ES share moves 30 % towards the ES part's share of the top quarter of results, relative to how many candidates each part had | bounds 15–85 %, start 50 % |

With every new switch off, the round-2 code reproduces round-1 A1 and A1 + B1 exactly. I checked this on all 7 tasks: every evaluation of seed 0 is identical.

## Every version against the best baseline

![Every BSES version against the best baseline](round2_all_versions.png)

Each cell divides a version's median normalized regret at B = 50 (10 seeds) by the median of the best baseline on that task. The best baseline is the lowest of random search, Hyperband, DEHB and TPE. Below 1, the version beats the best baseline. The last column is the geometric mean over the 7 tasks. On Hartmann 3-D good every median is small (TPE 0.007; the A1 versions about 0.02–0.05). The ratios there exaggerate small absolute differences and weigh heavily in the geometric mean.

## What each step did (development tasks)

Paired Wilcoxon tests over 70 task-seed pairs. "Runs better : worse" counts the pairs where the first version had lower or higher regret. The Holm correction covers all 20 round-2 tests, and separately the 12 round-2b tests.

**Round 2**

| Comparison | Runs better : worse | Tasks better : worse | p | p after Holm |
|---|---|---|---|---|
| L1 (A1 + mixed-space ES) vs A1 | 41 : 28 | 4 : 3 | 0.018 | 0.27 |
| L2 (+ role split) vs L1 | 19 : 51 | 1 : 6 | < 0.0001 | < 0.0001 |
| L3 (+ stricter B1) vs L2 | 36 : 33 | 4 : 3 | 0.41 | 1.00 |
| L4 (+ gated B3) vs L3 | 10 : 13 | 0 : 1 | 0.51 | 1.00 |
| L5 = round-2 core (+ restart) vs L4 | 17 : 20 | 1 : 1 | 0.50 | 1.00 |
| round-2 core vs the same with plain ES | 35 : 31 | 2 : 4 | 0.87 | 1.00 |
| round-2 core vs the same without role split | 29 : 41 | 3 : 4 | 0.022 | 0.31 |
| round-2 core vs the same with round-1 B1 | 29 : 41 | 2 : 5 | 0.65 | 1.00 |
| round-2 core vs the same with B3 always on | 29 : 18 | 4 : 1 | 0.18 | 1.00 |
| round-2 core + B8 vs round-2 core | 2 : 4 | 0 : 0 | 0.66 | 1.00 |
| round-2 core + B6 vs round-2 core | 34 : 33 | 4 : 3 | 0.87 | 1.00 |
| round-2 core vs the same without ES | 39 : 31 | 5 : 2 | 0.84 | 1.00 |
| round-2 core vs the same without swarm | 27 : 43 | 1 : 6 | 0.041 | 0.50 |
| round-2 core vs A1 + B1 + B3 | 21 : 49 | 1 : 6 | 0.0002 | 0.004 |
| round-2 core vs TPE | 44 : 26 | 5 : 2 | 0.001 | 0.025 |

**Round 2b**

| Comparison | Runs better : worse | Tasks better : worse | p | p after Holm |
|---|---|---|---|---|
| fixed share (L1 + stricter B1 + gated B3) vs L1 | 33 : 37 | 3 : 4 | 0.12 | 0.81 |
| core 2b (adaptive share) vs fixed share | 39 : 31 | 4 : 3 | 0.76 | 1.00 |
| core 2b vs A1 + B1 + B3 | 32 : 38 | 3 : 4 | 0.21 | 1.00 |
| core 2b vs A1 without ES | 37 : 33 | 3 : 4 | 0.59 | 1.00 |
| core 2b vs round-2 core | 40 : 30 | 4 : 3 | 0.050 | 0.45 |
| C1: core 2b vs core 2b without ES | 37 : 33 | 3 : 4 | 0.49 | 1.00 |
| C1: core 2b vs core 2b without swarm | 45 : 25 | 5 : 2 | 0.072 | 0.58 |
| core 2b + B6 vs core 2b | 35 : 33 | 3 : 4 | 0.66 | 1.00 |
| core 2b vs TPE | 50 : 20 | 6 : 1 | < 0.0001 | 0.0002 |
| core 2b vs Hyperband | 48 : 22 | 6 : 1 | < 0.0001 | 0.0002 |
| core 2b vs DEHB | 50 : 20 | 6 : 1 | < 0.0001 | 0.0001 |

**My reading:**
- **Mixed-space ES.** It is a real change only on the three YAHPO tasks. The Hartmann tasks have no categorical hyperparameters, so there it is the same algorithm (see the A/A check below). It helped NAS-Bench-301 (median regret 0.275 to 0.165) and changed little on XGBoost and the super learner.
- **Role split.** The likely cause is speed. Twenty ring-connected particles, each moving every other generation, spread good positions slowly, and the budget allows only about 12 generations. The ES also had few slots early.
- **Stricter B1.** It does what it was built for (table below) but costs probe evaluations, and its overall effect is not measurable.
- **Gated B3.** The gate opened where cheap levels are reliable (super learner, NAS-Bench-301). NAS-Bench-301 has no numeric hyperparameters, so B3 had nothing to shape there. Net effect: none measurable.
- **Restart.** On XGBoost, the ES step size fell from 0.43 to 0.20 over 11 generations without restarts. With restarts it stayed between 0.30 and 0.45. Results did not improve, so the XGBoost gap is not caused by the ES step collapsing.
- **B8.** It stayed off because it rarely improved held-out generations. Either these tasks have no linear bias direction, or 9–12 pairs per generation are too few to find one.
- **B6.**
  - Where it was on: weight above 0 in 83 % of generations on the super learner (mean weight 0.47), and in 2–39 % elsewhere.
  - Where it helped: the super learner (0.038 to 0.023) and NAS-Bench-301 (0.332 to 0.279).
  - Where it hurt: Hartmann 6-D terrible (0.416 to 0.535).
  - Overall: no measurable effect, on the development or the fresh tasks.
- **Adaptive share.** The ES share averaged 0.36–0.52 per task and ended at 0.42–0.60 (medians over seeds). It never pushed one part out. Against the fixed share it makes no measurable difference. Core 2b's gain over the round-2 core comes from dropping the role split.

**B1 decisions on the development tasks**

| Task | True agreement, cheapest vs next level (τ, 300 random configurations) | Runs raised, round-1 B1 (A1 + B1) | Runs raised, stricter B1 (L3) | Generations with B3 gate open (round-2 core) |
|---|---|---|---|---|
| Hartmann 3-D good | 0.14 | 10 of 10 | 8 of 10 | 18 % |
| Hartmann 3-D terrible | 0.01 | 10 of 10 | 10 of 10 | 11 % |
| Hartmann 6-D good | 0.14 | 10 of 10 | 9 of 10 | 13 % |
| Hartmann 6-D terrible | -0.03 | 10 of 10 | 10 of 10 | 3 % |
| XGBoost 40981 | 0.19 | 10 of 10 | 9 of 10 | 39 % |
| Super learner 1489 | 0.67 | 1 of 10 | 0 of 10 | 100 % |
| NAS-Bench-301 | 0.68 | 10 of 10 | 0 of 10 | 81 % |

On the 5 fresh tasks, core 2b's B1 behaved as follows:

| Fresh task | τ cheapest vs next (all / top third) | Runs where core 2b raised the cheapest level |
|---|---|---|
| Hartmann 3-D bad | 0.06 / 0.04 | 10 of 10 |
| Hartmann 6-D moderate | 0.04 / -0.05 | 10 of 10 |
| Ranger 41146 | 0.47 / -0.02 | 10 of 10 |
| XGBoost 1067 | 0.60 / 0.38 | 3 of 10 |
| Super learner 41146 | 0.65 / 0.71 | 6 of 10 |

The stricter rule fixes NAS-Bench-301, but it is not yet right everywhere. On super learner 41146 it still raised the cheapest level in 6 of 10 runs, although agreement there is high.

## Fresh-task check

![Fresh-task check](fresh_task_check.png)

Same measure as the first figure, on 5 tasks never used in design. The versions were fixed before any result was seen.

| Comparison | Runs better : worse | Tasks better : worse | p | p after Holm |
|---|---|---|---|---|
| core 2b vs A1 + B1 + B3 | 22 : 28 | 3 : 2 | 0.94 | 1.00 |
| core 2b vs TPE | 44 : 6 | 5 : 0 | < 0.0001 | < 0.0001 |
| core 2b vs Hyperband | 41 : 9 | 4 : 1 | 0.0008 | 0.007 |
| core 2b vs DEHB | 33 : 17 | 4 : 1 | 0.019 | 0.11 |
| C1: core 2b vs core 2b without ES | 27 : 23 | 3 : 2 | 0.26 | 0.83 |
| C1: core 2b vs core 2b without swarm | 34 : 16 | 4 : 1 | 0.015 | 0.10 |
| core 2b + B6 vs core 2b | 23 : 27 | 2 : 3 | 0.76 | 1.00 |
| L1 (A1 + mixed-space ES) vs A1 | 29 : 21 | 4 : 1 | 0.21 | 0.83 |
| core 2b vs round-2 core | 42 : 8 | 5 : 0 | < 0.0001 | < 0.0001 |
| core 2b vs A1 without ES | 29 : 21 | 3 : 2 | 0.025 | 0.12 |

Pooled over the 5 fresh tasks, median regret at B is:

| Method | Median regret at B |
|---|---|
| A1 + B1 + B3 | 0.061 |
| core 2b | 0.078 |
| Hyperband | 0.169 |
| DEHB | 0.183 |
| Random search | 0.183 |
| TPE | 0.583 |

TPE is uneven. It was the best baseline on 3 of 7 development tasks (Hartmann 3-D good, super learner 1489, NAS-Bench-301) and on 1 of 5 fresh tasks (super learner 41146). On every other task it was the worst baseline, at up to 3.3 times the best one. TPE also costs about 4–5 ms of optimizer time per evaluation (median 3.97 ms on the development tasks, 4.75 ms on the fresh ones), against at most 0.25 ms for any BSES version.

## How big is noise? The A/A check

On the four Hartmann tasks, L1 is the same algorithm as A1, because these tasks have no categorical hyperparameters. The two code paths give identical samples at first. Tiny rounding differences in matrix products then make the runs drift apart after about 46 evaluations.

Their medians at B are:

| Task | A1 | L1 |
|---|---|---|
| Hartmann 3-D good | 0.024 | 0.008 |
| Hartmann 3-D terrible | 0.082 | 0.082 |
| Hartmann 6-D good | 0.107 | 0.117 |
| Hartmann 6-D terrible | 0.389 | 0.329 |

The paired test over these 40 pairs gives p = 0.25, correctly not significant. With 10 seeds, a difference in median regret of up to about 0.06 on one task can be pure chance. The paired tests are the safer guide. In my interim message I said "up to 0.08"; that is the median of the paired differences, and the gap between the two medians is 0.06.

## How reliable this is

- **The development tasks are optimistic.** There are 7 of them, and 4 are synthetic. Rounds 2 and 2b were designed after seeing them.
- **The fresh tasks are a check, but a small one.** There are only 5, 2 of them synthetic. Two of the three YAHPO fresh tasks use learners already seen on other datasets.
- **The implementations are rough.** Each idea has one untuned implementation, with settings I picked.
- **The baselines are not tuned.** Hyperband and DEHB run at their defaults, and TPE at library defaults with the multivariate option. A tuned DEHB (rule R9) is still to do.
- **The setup is narrow.** One budget, 10 seeds, and best known values for the YAHPO tasks that are estimated.
- **The ratio measure exaggerates.** It inflates differences where every regret is tiny (Hartmann 3-D good).

## What this means

- **Reference design.** A1 + B1 + B3 from round 1 is still the version to beat. It held up on fresh tasks: 4 of 5 better than the best baseline, geometric mean 0.48.
- **Candidate.** Core 2b (A1 + mixed-space ES + stricter B1 + gated B3 + adaptive share) is level with it. It is better founded on categorical spaces, and its B1 rule is easier to defend.
- **Drop or set aside:** the role split, restarts, and B8 as built.
- **Main open problem: C1 for the ES part.** No version has shown that the ES part is needed. The next design step should give the ES a job the swarm cannot do. One option is to make it the part that works at a different fidelity. Another is to use it as the swarm's local search near the end.
- **Next screening.** Move to our own development tasks, with 20 seeds or more tasks to resolve differences below about 0.05, a tuned DEHB, and the main measure fixed first.
- **Next stage.** It matters more now. Whether B1, B3 and B8 can pay off depends on how often cheap levels mislead on real tasks, and on whether a bias direction exists. That is exactly what the shape, bias and sensor tests measure.

## Files

- **Code:**
  - `bses_round2.py`: the round-2 and 2b switches, B8, B6, the adaptive share and the TPE baseline.
  - `bses_prototype.py`: round 1, unchanged.
- **Results, round 2:** `round2_runs.csv`, `round2_evaluations.csv.gz`, `round2_incumbents.csv`, `round2_median_regret_at_B.csv`, `round2_ratio_to_best_baseline.csv`, `round2_best_baseline.csv`, `round2_paired_tests.csv` and `round2_mechanisms.csv`.
- **Results, round 2b:** `round2b_runs.csv`, `round2b_evaluations.csv.gz` and `round2b_paired_tests.csv`.
- **Results, fresh tasks:** `fresh_runs.csv`, `fresh_evaluations.csv.gz`, `fresh_reference_values.csv`, `fresh_fidelity_agreement.csv`, `fresh_incumbents.csv`, `fresh_median_regret_at_B.csv`, `fresh_ratio_to_best_baseline.csv`, `fresh_best_baseline.csv` and `fresh_paired_tests.csv`.
