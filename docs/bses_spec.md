# BSES specification (D1)

Bio-Swarm-Evolution Strategy Optimizer, version for the OTDK study. Written from the prototype code.
The code in bses/ implements exactly this. Where this text is unclear or disagrees with the reference code,
the reference code is right.

**The reference implementation is the source of truth.** `reference/bses_round4.py`, function `run_a1z`,
with the switches of `default` in section 6, is the algorithm chosen and tested in the prototype rounds
("R2b core + H2"). sha256 of `bses_round4.py`: `8c5686b8ffbb85f3c8c83f44a490daf1ee2a5ceec25c02d7444f6a86660cef23`.
The new code in `bses/` is a port of that function, not a rewrite from this text. Section 10 has the test
that proves the port: on the toy tasks it must ask for exactly the same points at the same fidelity levels,
in the same order, as the reference. Parts marked **NEW** below are not in the reference. They have
their own unit tests.

---

## 1. The idea in one paragraph

BSES is a population-based multi-fidelity optimizer for single-objective minimization over a mixed search
space, which it encodes as the unit cube. It runs in generations. In each generation it proposes a batch of
candidates from three sources: a particle swarm (global-best PSO), a separable evolution strategy (a
diagonal CMA-type ES for numeric dimensions with one probability vector per categorical dimension), and
one uniform random point. The split between swarm and ES adapts to which source produced the better
candidates. The batch is evaluated by one successive-halving race with reduction factor 3, from a start
fidelity level up to full fidelity. Both sources then learn from the race: the ES from the best half of the
batch, and the swarm through personal and global bests. Three rules control fidelity use.
**B1** measures the rank agreement (Kendall's τ) between the start level and the next level, and moves
the start level up when that agreement is poor and back down when the lower level agrees again.
**B3** lets the ES take the shape of its search distribution from cheap evaluations, but only while B1's
τ is clearly high. **H2** switches the last quarter of the budget to exploitation: the ES is re-centred on
the incumbent each generation, its step size is capped once, and it gets 85 % of the proposal slots.

## 2. Search space encoding

BSES works only in the unit cube [0, 1]^d. The carps adapter (`bses_carps/`) encodes and decodes.
`bses/` sees one list, `meta`, with one entry per dimension:

| Hyperparameter (ConfigSpace type) | meta entry | Decode from x ∈ [0, 1] |
|---|---|---|
| UniformFloat, linear | `("num", None)` | lower + x·(upper − lower), clipped to [lower, upper] |
| UniformFloat, log | `("num", None)` | exp(log lower + x·(log upper − log lower)), clipped |
| UniformInteger, linear | `("int", 0.5/(upper − lower + 1))` | as float, then `round`, then clipped |
| UniformInteger, log | `("int", 0.5·log((lower+1)/lower)/log(upper/lower))` | as log float, then `round`, then clipped |
| Ordinal with sequence s | `("int", 0.5/len(s))` | s[min(int(x·len(s)), len(s)−1)] |
| Categorical with K choices | `("cat", K)` | choices[min(int(x·K), K−1)] |
| Constant | not a dimension | always set to its value |

Rules (all from the reference task wrapper `YahpoTask.decode` and `task_meta`, except where marked):

1. Dimension order is ConfigSpace's hyperparameter order, without constants. Fidelity parameters are not
   dimensions.
2. **Conditional spaces.** Every non-constant hyperparameter is a dimension, active or not. After decoding,
   inactive hyperparameters are removed (ConfigSpace `deactivate_inactive_hyperparameters`). BSES keeps
   and updates the coordinates of inactive dimensions like any other.
3. Python's `round` (half to even) is used for integers, as in the reference.
4. **NEW: other numeric types.** A float or integer type not listed (for example ConfigSpace 1.x Normal or
   Beta hyperparameters) is encoded as `num` or `int` over its bounds, with its log flag. Report every
   task that has one before implementing it.
5. **NEW: forbidden clauses.** If a decoded configuration violates a forbidden clause, the adapter resamples
   only the offending categorical or ordinal dimensions uniformly, with a separate generator
   `default_rng([seed, 1])`, up to 100 times, and logs the repair. BSES keeps its own point and learns as
   if that point had been evaluated. Before implementing this, report which dev and test tasks have
   forbidden clauses. If none do, implement only a check that raises an error.
6. **Grids** (HPO-RL-Bench). Grid hyperparameters are encoded as Ordinal, so decoding already lands on a
   stored grid point. If a numeric value can still miss the grid, the adapter snaps it to the nearest grid
   value and logs the snap. BSES keeps its own point.
7. BSES only uses the order of values, never their size (section 10, test T4). The adapter turns every
   objective into minimization.

## 3. Fidelity schedule and budget

1. **Levels.** Let the fidelity range be [f_min, f_max]. The four candidate levels are
   f_max/27, f_max/9, f_max/3 and f_max, each raised to at least f_min. Integer fidelities are rounded with
   Python `round`. Level indices are 0, 1, 2, 3; level 3 is full fidelity. This is the reference rule
   (`YahpoTask.__init__`).
2. **Cost.** One evaluation costs fidelity/f_max, or BoLT's cost model, as computed by
   `benchmarks/cost.py`. BSES receives the cost in `tell` and adds it to `cost_spent`. It never computes
   costs itself.
3. **NEW: fewer than four distinct levels.** On some tasks two candidate levels are equal after clipping
   and rounding. Examples: YAHPO `repl` fidelity with range 1..10 gives 1, 1, 3, 10; BoLT model size gives
   4B, 4B, 4B, 8B. Then keep only distinct levels, counting from the top. Each kept level keeps its index,
   and a lower duplicate is dropped. So `repl` keeps indices 1, 2, 3 (fidelities 1, 3, 10), and model size
   keeps 2, 3. Call the lowest kept index `L0`. BSES starts at `L0`, and B1 never moves below it. Down
   probes (section 4.4) and the down rule (4.7) run only when `start > L0`. The reference never meets
   this case: all prototype tasks had four distinct levels. **This rule was fixed before
   the implementation (decision D1-a).** It matters for 13 of the 32 YAHPO test tasks.
4. **NEW: listed fidelity values.** If the fidelity takes only listed values, each level becomes the largest
   listed value at or below it, or the smallest listed value if none is. Then rule 3 applies.
5. **Budget B.** It is passed to BSES as a setting (50 by default, fixed after the pilot). BSES uses
   B only for H2's start (section 4.8). The ledger outside BSES stops the run. The last evaluation may
   cross B.
6. **Generation cost.** Starting at level 0, one generation evaluates 27 + 9 + 3 + 1 candidates plus 3
   probes. That costs about 4.3–4.4 cost units, so 50 units are about 11 generations.

## 4. One generation

This section describes `run_a1z` with the default switches, in reference order. Constants are in
section 5.6. The order of random draws matters for test T1, so port the code structure (see section 10.1).

### 4.1 State

`rng = np.random.default_rng(seed)`, where `seed` is the integer seed carps gives the run. Initialization
draws, in this order:

1. The ES centre (`rng.random(n_num)` for MixedES, or `rng.random(d)` for PlainES).
2. Particle positions `rng.random((K, d))`.
3. Velocities `(rng.random((K, d)) − 0.5)·0.2`.

The rest of the state starts as follows:

| Item | Start value |
|---|---|
| Personal bests | positions, score (−1, +∞) |
| Global best | none, score (−1, +∞) |
| `start` | `L0` (0 on four-level tasks) |
| `gen` | 0 |
| `share_es` | 0.5 |
| `window`, `down`, `hist` | empty |
| `trust`, `gate` | 1.0, False |
| `endgame_started` | False |

**Scores are compared lexicographically:** a higher level is better, and on the same level a lower
value is better (`_better`).

### 4.2 Proposal counts

1. **H2 check.** If H2 is on, an ES exists, a global best exists and `cost_spent ≥ h2_at·B`, the generation
   is an endgame generation. The ES is then re-centred on the global best (section 5.4), with
   `first = not endgame_started`. After that, `endgame_started = True`.
2. `n0 = NSTART[start]`, `n_rand = 1`, `slots = n0 − 1`.
3. The split between swarm (`kk`) and ES (`n_es`), with `round` being Python `round`:
   - endgame: `n_es = round(0.85·slots)`, `kk = min(K, slots − n_es)`, `n_es = slots − kk`;
   - adaptive split with both swarm and ES on: `n_es = round(share_es·slots)`, `kk = min(K, slots − n_es)`,
     `n_es = slots − kk`;
   - otherwise (fixed split, or one source off): `kk = (min(K, slots) if es else slots) if swarm else 0`,
     `n_es = slots − kk`.

### 4.3 Proposals, in this order

1. **Swarm (`kk` candidates).** For q = 0 .. kk−1, take particle `i = (gen·kk + q) mod K`. The attractor
   is the global best point if one exists, else the particle's own best. Draw `r1 = rng.random(d)`, then
   `r2 = rng.random(d)`. Then:
   - `v_i ← clip(0.729·v_i + 1.494·r1·(pbest_i − x_i) + 1.494·r2·(attractor − x_i), −0.3, 0.3)`
   - `x_i ← reflect(x_i + v_i)`, where `reflect(x) = m if m ≤ 1 else 2 − m`, with `m = x mod 2`.

   The candidate is a copy of `x_i`, and its source is particle i. The swarm treats categorical
   coordinates as continuous numbers in [0, 1].
2. **ES (`n_es` candidates)**, from `ES.sample(n_es, rng)` (section 5).
3. **Random (`n_rand` = 1 candidate):** `rng.random(d)`.

### 4.4 The race (successive halving, η = 3)

```
alive = all n candidates; lev = start; prev = None; probes = []
loop:
    v = evaluate(C[alive], lev)                         # one ask/tell per row, in row order
    if lev == start + 1:
        pairs = [(prev[j], v_j) for j in alive]
        if probes: vp = evaluate(C[probes], lev); probes reach level lev; pairs += probe pairs
        window += pairs                                 # (start-level value, next-level value)
    record value, level and sort key for alive
    if lev == 3: break
    if lev == start and B1 is "new" and start > L0:     # down probes
        m = min(4 if start == 1 else 2, len(alive))
        dp = rng.choice(alive, size=m, replace=False)
        down += zip(evaluate(C[dp], start - 1), value_at_start[dp])
    prev = values at lev
    nxt = alive[np.argsort(v)[: max(1, len(alive) // 3)]]   # np.argsort default kind, as the reference
    if lev == start and B1 is "new":
        rest = np.setdiff1d(alive, nxt)
        m = min(NPROBE[start], len(rest))
        probes = rng.choice(rest, size=m, replace=False) if m > 0 else []
    alive = nxt; lev = lev + 1
```

Notes:
- Probes are measured one level up but are not raced further. Their pairs go into B1's window, and
  they count as having reached level `start + 1`.
- **The B1 sample is stratified, not uniform.** At level 0, all 9 promoted candidates and 3 random ones of
  the 18 rejected ones give pairs. Describe it that way in the paper, never as an unbiased sample.
- Down-probe values are used only in the `down` list. They never become bests.

### 4.5 Bests

For every candidate j in order, compare `(level reached, value there)` with the global best and, for
swarm candidates, with that particle's best. Replace the best when the new score is better.

### 4.6 Learning, in this order

1. `hist` gets this generation's (points, values) at the start level. Keep the last 3 generations.
2. **ES update.** `order = np.lexsort((key, −level_reached))[: n // 2]` gives the best half by level, then
   by value. Call `ES.update(C[order], cheap, rate)`:
   - If B3 is `always`, or `gated` and `gate` is True: `cheap` = all of `hist`, and `rate = 0.3·trust`.
   - Otherwise: no cheap data, and `rate = 0`.

   `gate` and `trust` here are the values from the previous generation's B1 step.
3. **Adaptive split** (adaptive split on, ES on, K > 0):
   - `top = np.lexsort((key, −level_reached))[: max(2, n // 4)]`.
   - `n_sw` and `n_e` are the numbers of swarm and ES candidates in the batch.
   - If both are positive:
     - `e_e = mean(top is ES)·n/n_e` and `e_s = mean(top is swarm)·n/n_sw`.
     - If `e_e + e_s > 0`: `share_es ← clip(0.7·share_es + 0.3·e_e/(e_e + e_s), 0.15, 0.85)`.
   - This update also runs in endgame generations.

### 4.7 B1 (fidelity control)

`se(n) = sqrt(2(2n + 5)/(9n(n − 1)))` is the standard error of Kendall's τ under independence. `tau(pairs)`
is `scipy.stats.kendalltau(...).statistic`, or 0 if it is not finite.

**B1 "new" (default):**

```
window = last 36 pairs
if len(window) >= 12:
    tau = tau(window); se = se(len(window))
    trust = clip(tau, 0, 1); gate = (tau − se > 0.3)
    if tau + se < b1_raise and start < 2: start += 1; moved = True       # b1_raise = 0.3 (NEW parameter)
if not moved and start > L0:
    down = last 24 pairs
    if len(down) >= 12 and tau(down) − se(len(down)) > 0.5: start −= 1; moved = True
if moved: window = down = hist = []; gate = False; log the move
```

**B1 "old"** (round 1, grid only):
- No probes and no down probes.
- `window` = last 30 pairs. Once there are 9 or more: `trust = clip(tau, 0, 1)`, `gate = tau − se > 0.3`.
- If `tau < 0.3` and `start < 2`: `start += 1`.
- It never moves down. On a move it clears `window` and `hist`, but not `gate`.

**B1 off:** the start level stays at `L0`, and there are no probes. `trust` stays 1.0 and `gate` stays
False, so gated B3 never acts.

**NEW parameter `b1_raise`.** It applies only to the raise rule of B1 "new". It does not change the gate
threshold (0.3) or old B1. At 0.3 the behavior is exactly the reference.

### 4.8 H2 (the finisher)

H2 is described in 4.2 step 1 and section 5.4. Once it has started, it stays on until the budget ends.

### 4.9 End

`gen += 1`, and the next generation starts. BSES stops when the ledger stops asking. The run's incumbent,
in the study's sense, is the best full-fidelity value seen. The adapter's `get_current_incumbent` returns
that point, or nothing before the first full-fidelity evaluation. The internal global best (4.5) may sit
at a lower level; it is used only as the swarm attractor and the H2 centre.

## 5. Components

### 5.1 SepES (numeric engine)

Dimension `n` is the number of numeric and integer dimensions. Start values: centre `m` = random
(4.1), `σ = 0.3`, `D2 = 1`, `ps = 0`, and `chiN = sqrt(n)(1 − 1/(4n) + 1/(21n²))`.

- **Sample:** `reflect(m + σ·sqrt(D2)·N(0, I))`, drawn as `rng.standard_normal((k, n))`.
- **Weights for μ selected points:** `w_i = log(μ + 0.5) − log(i)`, normalized; `μ_eff = 1/Σw²`.
- **Steps:** `Y = (X − m)/σ`, using `m` and `σ` from before the update. Each row's length `‖Y/sqrt(D2)‖`
  is capped at `sqrt(n) + 2`.
- **Mean:** `m ← clip(m + σ·wᵀY, 0, 1)`.
- **Step size (CSA):**
  - `c_s = (μ_eff + 2)/(n + μ_eff + 5)`
  - `d_s = 1 + 2·max(0, sqrt((μ_eff − 1)/(n + 1)) − 1) + c_s`
  - `ps ← (1 − c_s)·ps + sqrt(c_s(2 − c_s)μ_eff)·(wᵀY)/sqrt(D2)`
  - `σ ← clip(σ·exp((c_s/d_s)(‖ps‖/chiN − 1)), 1e-3, 0.6)`
- **Shape when B3 does not act (rank-μ):**
  - `c_μ = min(1, (n + 2)/3 · 2(0.25 + μ_eff + 1/μ_eff − 2)/((n + 2)² + μ_eff))`
  - `D2 ← (1 − c_μ)·D2 + c_μ·wᵀ(Y²)`
- **Shape from cheap points (B3),** after the mean and σ update:
  1. Keep the cheap points whose normalized distance `‖(x − m)/(σ·sqrt(D2))‖` is at most `sqrt(n) + 2`.
  2. If fewer than `max(2n, 10)` remain, B3 does nothing, and the rank-μ update runs instead.
  3. Otherwise, take the best half by value as T, and compute the weighted variance `S` of T around its
     weighted mean (same weight formula), plus 1e-12.
  4. Mix in log space and keep the geometric mean of D2:
     `log D2 ← g + (1 − rate)(log D2 − g) + rate·(log S − mean log S)`, where `g = mean log D2`.
- **Clamp** after every shape change: `log D2 − g` is clipped to [−4, 4].
- The reference class `SepES3` also keeps an evolution path `pc`. With the default switches it has no
  effect and draws nothing, so the port may leave it out.

### 5.2 MixedES (default, `cat_handling = mixed`)

- A SepES over the numeric and integer dimensions. If there are none, there is no SepES.
- **Integer floor.** Before every sample, `D2_j ← max(D2_j, (floor_j/σ)²)` for integer dimensions. This
  change persists. `floor_j` is the meta value from section 2.
- **Categorical dimensions:** one probability vector `q`, starting uniform. The point of a sampled
  category k is `(k + 0.5)/K`. To sample `count` points, it draws the numeric block first, then one
  `rng.choice(K, size=count, p=q)` per categorical dimension, in dimension order.
- **Update** with the selected points X, best first:
  1. SepES update on the numeric columns. B3 uses only the numeric columns of the cheap points.
  2. For each categorical dimension:
     - `k = min(int(x·K), K − 1)`
     - `freq = Σ w_i·onehot(k_i)`
     - `q ← q + 0.3(freq − q)`
     - `q ← max(q, 0.02)`, then normalize.

### 5.3 PlainES (`cat_handling = continuous`, round 1)

One SepES over all d dimensions, with categoricals treated as numbers. There is no integer floor and no
probability vector.

### 5.4 H2 recentre

**MixedES (reference):**
- `m ← clip(incumbent's numeric coordinates, 0, 1)`.
- On the first endgame generation only:
  - `σ ← min(σ, h2_cap/exp(0.5·mean log D2))`, which caps the geometric-mean step at `h2_cap`;
  - `ps ← 0`.
- Every endgame generation, for each categorical dimension:
  - `q ← 0.7·q + 0.3·onehot(incumbent's category)`
  - floor at 0.02, then normalize.

**NEW: PlainES.** The same rule applies to all d dimensions. There are no categorical vectors. This
combination (continuous categoricals with H2) was never run in the prototypes. It exists only for the
development grid.

### 5.5 What is left out

The reference function has switches that stay off in the study and must not be ported:
`roles`, `restart`, `b8`, `b6`, `h1`, `e1`, `e1sw`, `e2`, `e3`, `e4`, `b1_fast`, `b1_full`, and
`b1_cap = 3`. Leave out the stream `rng_x` too, which only those switches use.

### 5.6 Constants (fixed; not tuned in the study)

| Constant | Value |
|---|---|
| Levels, reduction factor | 4 levels, η = 3 |
| Start-level candidates `NSTART` | level 0: 27, level 1: 12, level 2: 6 |
| Probes `NPROBE` | level 0: 3, level 1: 1, level 2: 0 |
| Down probes | 4 at start level 1, 2 at start level 2 |
| Random candidates per generation | 1 |
| Particles `K` | 26 with the adaptive split; 6 with the fixed split; 26 when the ES is off; 0 when the swarm is off |
| PSO | inertia 0.729, attraction 1.494 and 1.494, velocity clip ±0.3, initial velocity U(−0.1, 0.1) |
| ES | σ₀ 0.3, σ in [1e-3, 0.6], shape clamp ±4 in log, step-length cap sqrt(n)+2 |
| Categorical ES | learning rate 0.3, floor 0.02 |
| B3 | rate 0.3·trust, at least max(2n, 10) points, last 3 generations |
| B1 new | window 36, at least 12 pairs, raise if τ + SE < `b1_raise`, gate if τ − SE > 0.3, highest start level 2 |
| B1 way down | window 24, at least 12 pairs, if τ − SE > 0.5 |
| B1 old | window 30, at least 9 pairs, raise if τ < 0.3, highest start level 2 |
| Adaptive split | start 0.5, top quarter (at least 2), smoothing 0.7 and 0.3, range [0.15, 0.85] |
| H2 | start at `h2_at`·B, step cap `h2_cap` once, ES share 0.85, categorical pull 0.3 |

## 6. Settings

Every setting goes in `bses/defaults.py` and can be set from `methods.yaml`. The defaults are the
prototype's choice, "R2b core + H2".

| Setting | Default | Allowed | Reference switch |
|---|---|---|---|
| `cat_handling` | `mixed` | `mixed`, `continuous` | `cat=True/False` |
| `b1` | `new` | `new`, `old`, `off` | `b1="new"/"old"/None` |
| `b3` | `gated` | `gated`, `always`, `off` | `b3="gated"/"always"/None` |
| `split` | `adaptive` | `adaptive`, `fixed` | `share="adaptive"/"fixed"` |
| `h2` | `on` | `on`, `off` | `h2=True/False` |
| `h2_at` | 0.75 | 0.60, 0.75, 0.90 | `h2_at` |
| `h2_cap` | 0.05 | fixed | `h2_cap` |
| `b1_raise` | 0.30 | 0.20, 0.30, 0.40 | NEW (0.30 in the reference) |
| `swarm` | `on` | `on`, `off` (ablation only) | `swarm` |
| `es` | `on` | `on`, `off` (ablation only) | `es` |
| `budget` | 50 | from the run config | `run.B` |

Turning the ES off also turns off B3 and H2, because both act on the ES.

## 7. Development grid (development phase)

There are 17 settings, each run on all development tasks with 10 seeds. The prototype gains enter as
switches, and the two least-checked numbers form a small sensitivity grid.

| Id | Setting | Question it answers |
|---|---|---|
| S01 | default | the prototype's choice |
| S02 | `cat_handling=continuous` | does the categorical ES help? (round-2 gain not confirmed) |
| S03 | `b1=old` | is the new B1 better than round 1's? |
| S04 | `b1=off` | is moving the start level worth it? |
| S05 | `b3=off` | does gated B3 help? |
| S06 | `b3=always` | is gating better than always using cheap shapes? |
| S07 | `split=fixed` | does the adaptive split help? |
| S08 | `h2=off` | does the finisher help? (confirmed in round 4) |
| S09 | round-1 design: `continuous`, `b1=old`, `b3=always`, `split=fixed`, `h2=off` | the whole prototype series against its start |
| S10–S17 | `b1_raise` ∈ {0.20, 0.30, 0.40} × `h2_at` ∈ {0.60, 0.75, 0.90}, without (0.30, 0.75) = S01 | sensitivity heatmap for the paper |

The selection rule is in `docs/protocols/development_phase.md` (decision D2-a). No setting outside this table may be run on
development tasks without a written reason.

## 8. Ablation variants (test phase)

Five variants, each relative to the frozen default:

| Id | Variant | Switch |
|---|---|---|
| A1 | without the swarm | `swarm=off` (ES and the random point fill all slots) |
| A2 | without the ES | `es=off` (also removes B3 and H2) |
| A3 | without B1 | `b1=off` (fixed start level, no probes) |
| A4 | without B3 | `b3=off` |
| A5 | without H2 | `h2=off` |

If the development phase freezes a default with one of these components already off, that variant becomes "with the
component" instead, so there are still five variants.

## 9. Behavior logs

Logs are written to the run's result folder. They must never draw random numbers or change the run.

- **Per generation (`gen_log`):** cost spent, start level, swarm count, ES count, random count,
  ES step size (`σ·exp(0.5·mean log D2)`), gate, best full-fidelity value, `share_es`.
- **B1 (`tau_log`):** cost, start level, τ, SE at each check. **`start_log`:** cost and new start level at
  each move.
- **H2 (`h2_log`):** cost when the endgame starts.
- **Diversity:** mean over dimensions of the standard deviation of the generation's candidate points.
- **Budget per level:** cumulative cost spent at each level.
- **Source success:** shares of swarm, ES and random candidates in the top quarter, per generation.
- **CPU time:** BSES's own process time, without evaluation time.
- **Repairs and snaps** (section 2, rules 5 and 6).

## 10. Interface and tests

### 10.1 Interface of `bses/`

```python
class BSES:
    def __init__(self, meta, level_indices, budget, seed, settings): ...
    def ask(self) -> tuple[np.ndarray, int]          # unit-cube point, level index
    def tell(self, value: float, cost: float) -> None
    def full_fidelity_incumbent(self): ...           # (point, value) or None
    logs: dict
```

- `level_indices` are the kept indices from section 3, for example `[0, 1, 2, 3]` or `[1, 2, 3]`.
- **One outstanding trial at a time:** `ask` twice without `tell` raises an error.
- A non-finite value is treated as +∞ and logged (NEW).
- **Recommended structure:** write the generation loop as a Python generator that is a line-by-line port
  of `run_a1z`, where `run.eval(X, level)` yields one row at a time and receives its value. This keeps the
  reference's order of evaluations and random draws, which test T1 needs.
- The carps adapter maps the level index to the fidelity value, and `tell` to the cost from
  `benchmarks/cost.py`.

### 10.2 Tests (all must pass before the development phase)

- **T1. Reference equivalence (the main test).**
  - Scope: every setting in `reference/make_golden.py` (`SETTINGS`), on the three toy tasks in
    `reference/toy_tasks.py` and `bses_prototype.MFHTask`, seeds 0–4.
  - Run the reference `run_a1z` live and the port through a minimal ask/tell driver, in the same
    environment.
  - The sequence of (level, point) must be identical, bit for bit, up to and including the first evaluation
    where cumulative cost reaches B.
  - Report the first difference if there is one.
- **T2. Golden files.** The reference, run in the study environment, reproduces `reference/golden/*.json`
  (made with Python 3.11.18, NumPy 1.26.4, SciPy 1.17.1). If it does not, report the first difference and
  the package versions. That would be an environment difference, not a port bug. T1 still decides.
- **T3. NEW paths:**
  - (a) An integer fidelity range 1..10 gives kept levels 1, 2, 3 (fidelities 1, 3, 10); the run starts at
    index 1 and never evaluates below it.
  - (b) The B1 down rule moves the start level down on synthetic pairs with τ − SE > 0.5, and not otherwise.
    No reference trace contains a down move.
  - (c) `continuous` with H2 re-centres all dimensions and caps the step once.
  - (d) `b1_raise=0.30` gives T1's traces; 0.20 and 0.40 change when B1 raises on mfh6_terrible.
  - (e) A non-finite value does not crash the run.
  - (f) The forbidden-clause repair, if it is implemented.
- **T4. Order invariance.** Replacing every value v by 3v + 7, or by exp(v), gives the same asks.
- **T5.** The study's tests: budget, valid configurations in mixed and conditional spaces, determinism,
  and each ablation switch changing behavior.

### 10.3 Expected behavior on a toy function (quick check)

Default settings, B = 50, seed 0, from the golden traces:

- **mfh6_terrible:** B1 raises the start level to 1 after the first generation (4.39 cost units) and to
  2 at 25.04. H2 starts at 37.64.
- **mixed_toy:** the start level stays 0, B3's gate is open in every generation, and H2 starts at 39.51.
- **B1 off:** 509 evaluations reach B, on every toy task.

## 11. Decisions D1-a, D1-b and D2-a

These points were open when this specification was written. All three were decided before the development phase.

- **D1-a.** The rule for fewer than four distinct levels (section 3, rule 3). It affects the `repl` tasks
  and BoLT's model-size task.
- **D1-b.** Forbidden-clause repair (section 2, rule 5), only if a task has such clauses. None has, so BSES raises an error.
- **D2-a.** The selection rule of the development phase (`docs/protocols/development_phase.md`).
