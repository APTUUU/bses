# Names used in the study

The thesis uses plain names. The code, the protocols and the stored results keep some short labels from the time of the study.
Changing them inside stored results would change the results, so they stay. This page explains all of them.

## Parts of the work

| Label | Meaning |
| --- | --- |
| phase `dev` | development phase: 31 tasks, 25 methods and settings, 10 seeds |
| phase `test` | test phase: 47 tasks, 14 methods, 20 seeds |
| phase `o1`, `o1_t1` | GPT case study (Chapter 6 of the thesis) |
| freeze, `v1.0-freeze` | the state of the code before the test phase |

## Decisions named in the code

| Label | Meaning |
| --- | --- |
| D1-a | what BSES does if a task has fewer than four different fidelity levels (`bses_spec.md`, section 3) |
| D1-b | a search space with forbidden clauses raises an error. No task of the study has one |
| D2-a | the rule that selects the default setting (`protocols/development_phase.md`) |
| D-c | the check without the two test tasks that share a data set with a prototype task (45 tasks) |
| Q1 to Q13 | pre-specified choices on open questions of the protocol (`protocols/test_phase.md`, section 13) |

## Methods

| Id in results | Name in the thesis |
| --- | --- |
| `bses` | BSES |
| `bses_A1` | BSES without the swarm |
| `bses_A2` | BSES without the evolution strategy |
| `bses_A3` | BSES without fidelity control |
| `bses_A4` | BSES without gated shape learning |
| `bses_A5` | BSES without the finisher |
| `bses_S01` to `bses_S17` | the 17 settings of the development phase. S01 is the default |
| `random_search`, `hyperband`, `dehb`, `smac_mf`, `tpe`, `cmaes`, `pso`, `de` | random search, Hyperband, DEHB, SMAC with Hyperband, TPE, CMA-ES, PSO, DE |
| `pso_pop10`, `de_pop10` | PSO and DE with a population of 10 (after the test phase) |

In the code of BSES, B1 is the fidelity control, B3 the gated shape learning, and H2 the finisher.

## Other names

| Name | Meaning |
| --- | --- |
| `o1/tinystories_gpt`, `o1_gpt`, `o1.lock` | task, benchmark name and environment of the GPT case study |
| T1, S1, F1, F2, T2, T3 (GPT protocol) | retraining of the final recipes, sample stories, and the figures and tables of the case study |
| half A, half B | the two halves of the validation stories: search value and test value |
| B | the budget of a run in cost units. One unit is one training at full fidelity |
| FFE | full-fidelity evaluations, the unit of the budget in the thesis |
| `behaviour_logs`, `"behaviour"` | what BSES logs about itself in `bses_logs.json` |
| commit ids such as `540508c` | internal version ids of the code |
