# How the tasks were chosen

The last point, on search and test values, was written down as an open question; the study used it as it stands
here. "The paper" is the paper of carps. The task lists themselves are in [experiments/tasks/](../experiments/tasks/README.md).

## YAHPO Gym tasks from carps

- **Task source (carps subsets).** Use the installed carps 1.1.0 `multifidelity/dev` and
  `multifidelity/test` subsets ("multi-fidelity/30"), without their HPOBench tasks (4 dev, 5 test;
  they need containers). The paper's 20+20 subsets (shipped only in carps 0.1.1) are not used.
  Rules, fixed before any test run:
  - (a) `iaml_super/1067/trainsize` is removed from test: it is a prototype task (round 3 holdout).
  - (b) Where the same learner and dataset appear in both dev and test (any fidelity), the task stays
    in test and is removed from dev. This removes `rbv2_ranger/40923/repl` and
    `rbv2_xgboost/375/trainsize` from dev.
  - (c) D-c: `rbv2_ranger/40923/trainsize` and `rbv2_svm/40981/repl` (same dataset as a prototype
    task, different learner) stay in test, and the main analysis is repeated without them as a
    sensitivity check. Both results are reported.

  Resulting YAHPO tasks from carps, 24 dev and 24 test:
  - Dev: iaml_glmnet/41146/trainsize, iaml_ranger/1067/trainsize, iaml_ranger/1489/trainsize,
    lcbench/167168/epoch, rbv2_aknn/18/repl, rbv2_aknn/1479/trainsize, rbv2_glmnet/312/repl,
    rbv2_ranger/41161/repl, rbv2_ranger/41161/trainsize, rbv2_rpart/1468/repl,
    rbv2_rpart/1493/trainsize, rbv2_rpart/23381/repl, rbv2_rpart/40900/repl,
    rbv2_super/29/trainsize, rbv2_super/1515/trainsize, rbv2_svm/24/repl, rbv2_svm/24/trainsize,
    rbv2_svm/1050/repl, rbv2_svm/1111/repl, rbv2_svm/40982/repl, rbv2_xgboost/24/repl,
    rbv2_xgboost/300/trainsize, rbv2_xgboost/458/trainsize, rbv2_xgboost/41163/repl.
  - Test: rbv2_aknn/24/repl, rbv2_aknn/24/trainsize, rbv2_aknn/1590/repl, rbv2_aknn/4541/trainsize,
    rbv2_aknn/40996/trainsize, rbv2_glmnet/54/repl, rbv2_glmnet/1476/repl,
    rbv2_ranger/1056/trainsize, rbv2_ranger/4154/repl, rbv2_ranger/4154/trainsize,
    rbv2_ranger/40923/trainsize, rbv2_ranger/41159/repl, rbv2_rpart/18/repl,
    rbv2_super/32/trainsize, rbv2_super/458/repl, rbv2_super/1479/repl,
    rbv2_super/40496/trainsize, rbv2_svm/1462/trainsize, rbv2_svm/40981/repl,
    rbv2_svm/41164/trainsize, rbv2_xgboost/375/repl, rbv2_xgboost/40498/repl,
    rbv2_xgboost/40685/trainsize, rbv2_xgboost/41162/repl.
  - Noted, not a rule: three datasets appear in dev and test with different learners (24: dev
    rbv2_svm, rbv2_xgboost / test rbv2_aknn; 458: dev rbv2_xgboost / test rbv2_super; 1479: dev
    rbv2_aknn / test rbv2_super). Rule (b) covers only the same learner, so they stay.

## LCBench tasks

- **LCBench draw.** Method: take the 34 YAHPO lcbench instances (from carps 1.1.0's YAHPO configs),
  remove the 6 prototype datasets (3945, 7593, 34539, 126025, 126026, 126029), sort the remaining 28
  IDs in ascending order, apply `numpy.random.default_rng(2026).permutation` (numpy 1.26.4), and take
  the first 8 for test and the next 4 for dev.
  Result: test 168910, 189873, 168329, 189865, 167190, 167201, 167152, 146212;
  dev 189905, 189866, 189908, 168908 (all with fidelity epoch).

## HPO-RL-Bench tasks

- **HPO-RL-Bench data** (Hugging Face dataset gresashala/HPO-RL-Bench-data, pinned to revision
  82be25c97b2fe7f4af4557cb13f7cceee4b96413). Folder suffix = seed group: `_0` seeds 0-2, `_1` seeds
  3-5, `_2` seeds 6-9 (official README). Each file is one run's evaluation curve, up to 100 points.
  Read with the standard library (HTTP API), so no new dependency.
- **Grid: the benchmark's static set**: 6 learning rates (log10 -6..-1) x 6 gammas
  (0.8, 0.9, 0.95, 0.98, 0.99, 1.0) x the algorithm's third hyperparameter, restricted to the values
  stored for both seeds 0-2 and 6-9: DQN epsilon {0.1, 0.2, 0.3} (108 points); PPO clip
  {0.1, 0.2, 0.3} (108; the official code lists 0.2-0.4, but no clip 0.4 file exists at seeds 6-9);
  SAC lr -6..-2 and tau {0.001, 0.005, 0.01} (90; lr 1e-1 is missing at seeds 6-9). Atari files are
  `*_random_*_eval.json`; classic control and MuJoCo use the extended files at layers=2, units=64
  (SAC units=256), as the official loader does. Grid hyperparameters are Ordinal (spec section 2,
  rule 6).
- **Fidelity** = evaluation index 1..100, cost = index/100. **Short curves** (runs that
  stopped early) are filled with their last value, as the official loader does. An empty
  curve is an error.
- **Cells**: test DQN-Atari, DQN-classic, PPO-Atari, PPO-MuJoCo, SAC-MuJoCo, SAC-classic
  (two per algorithm, two per environment type); dev DQN-Atari, PPO-classic, SAC-MuJoCo (one each).
  No environment appears twice among the 9 tasks.
- **Pick rule** (tie-breaker in place of a pick by size): eligible = the pair's grid files exist
  for all of seeds 0-2 and 6-9 (42 pairs; DQN Skiing and Tennis are not eligible). Within each cell,
  the eligible environments in the order of `numpy.random.default_rng(2026).permutation` of their
  alphabetically sorted names (numpy 1.26.4, a fresh generator per cell); test cells first, then dev,
  in the order above; take the first environment not yet used, skipping any whose grid files
  (seeds 0-2 and 6-9) exceed 1 GB (read as 10^9 bytes; only PPO Breakout, 1.18 GB, exceeds it, and
  it is never reached).
- **Degenerate-task rule** (fixed before any value was looked at): using seeds 0-2 only, each grid
  configuration's mean return at evaluation index 100 (after filling short curves); if more than half
  of the configurations share the same mean after rounding to 4 significant digits, the environment
  is degenerate and replaced by the next one in its cell's order. A degenerate pair would not count
  as "used". The check ran inside Modal on the seed 0-2 files only; the seed 6-9 files were fetched
  only for accepted tasks. Only the share of the largest tie group was recorded.
- **Draw** (orders per cell):
  - DQN-Atari: Breakout, Asteroids, Phoenix, Pong, Seaquest, Alien, BankHeist, SpaceInvaders,
    BeamRider, Boxing, Enduro, Bowling, Riverraid.
  - DQN-classic: CartPole, Acrobot, MountainCar.
  - PPO-Atari: Seaquest, Asteroids, BankHeist, Pong, Phoenix, Breakout, SpaceInvaders, Alien, Skiing,
    BeamRider, Boxing, Tennis, Enduro, Bowling, Riverraid.
  - PPO-MuJoCo: Hopper, Ant, Humanoid. PPO-classic: Pendulum, CartPole, Acrobot, MountainCar.
  - SAC-MuJoCo: Hopper, Ant, Humanoid. SAC-classic: Pendulum.
- **Result: 9 tasks, no replacement** (largest tie share in brackets; degenerate means > 0.5):
  - Test: DQN/Breakout-v0 (410.5 MB, 0.139), DQN/CartPole-v1 (661.4 MB, 0.046),
    PPO/Seaquest-v0 (230.7 MB, 0.102), PPO/Hopper-v2 (313.8 MB, 0.028), SAC/Ant-v2 (4.1 MB, 0.011),
    SAC/Pendulum-v0 (4.1 MB, 0.022).
  - Dev: DQN/Asteroids-v0 (152.2 MB, 0.167), PPO/Acrobot-v1 (136.6 MB, 0.296),
    SAC/Humanoid-v2 (4.1 MB, 0.022).
  - Total grid files 1.917 GB. `tests/test_hporlbench.py` reproduces the draw and the picks from a
    snapshot of the eligibility table (`tests/data/hporlbench_eligible.json`).
- **Search and test values:** the search value is minus the mean
  return over seeds 0-2 at the evaluated index (deterministic, the same quantity as the degeneracy
  rule); the test value is minus the mean return over seeds 6-9 at index 100, readable only with
  `allow_test=True` (analysis/), and the search mode never opens a seed 6-9 file.
