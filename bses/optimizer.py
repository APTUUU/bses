"""The BSES optimizer and its ask/tell interface (docs/bses_spec.md sections 4 and 10.1).

The generation loop `_run` is a line-by-line port of reference/bses_round4.py::run_a1z with the
switches of spec section 6. It is a Python generator: where the reference calls run.eval(X, level),
the port yields one row at a time (as a (point, level) request) and receives its value. The order of
evaluations and of random draws is therefore the reference's, which test T1 checks bit for bit.

Left out, as spec section 5.5 says: the switches roles, restart, b8, b6, h1, e1, e1sw, e2, e3, e4,
b1_fast, b1_full, b1_cap = 3, and the random stream rng_x that only those switches use.

Differences from the reference, all marked NEW in the spec:
- Fewer than four distinct levels (decision D1-a in spec section 11): `level_indices` may start above 0. The run starts
  at L0 = the lowest kept index; B1 never moves below it, and down probes and the down rule run only
  when start > L0 (reference: start > 0).
- `b1_raise` replaces the constant 0.3 in B1 "new"'s raise rule only (default 0.30 = the reference).
- A non-finite value is treated as +inf and logged (spec 10.1). In the study the ledger stops a run on a
  non-finite value before BSES sees it, so this matters only in tests.
- PlainES (cat_handling=continuous) with H2 re-centres all dimensions (spec section 5.4).
- Behavior logs of spec section 9 (bses/logging.py); they draw no random numbers.
No carps imports here.

logs (all JSON-serializable):
  gen_log        per generation: (cost, start level, swarm count, ES count, random count, ES step size,
                 gate, best full-fidelity value of the generation's races so far, share_es), as the reference
  tau_log        each B1 check: (cost, start level, tau, SE) for B1 "new", (cost, start level, tau) for "old"
  start_log      each B1 move: (cost, new start level)
  h2_log         [cost when the endgame starts]
  diversity_log  per generation: (generation, cost, mean over dimensions of the candidates' std)
  source_log     per generation: (generation, cost, swarm share, ES share, random share) in the top quarter
  cost_per_level {level index: cumulative cost}, every evaluation included
  nonfinite_log  (evaluation number, level, repr of the value) for each non-finite value told
  cpu_time       BSES's own process time in seconds, without evaluation time
"""
from __future__ import annotations

import math
import time

import numpy as np

from bses.components.es import MixedES, PlainES
from bses.components.sepes import reflect
from bses.defaults import resolve
from bses.logging import diversity, source_shares, top_quarter
from bses.schedule import ETA, NPROBE, NSTART, TOP, b1_new_step, check_level_indices, se_tau, tau


def better(s1, s2):
    """Lexicographic score order: higher level first, then lower value."""
    return s1[0] > s2[0] or (s1[0] == s2[0] and s1[1] < s2[1])


class BSES:
    """Ask/tell BSES over the unit cube [0, 1]^d (spec section 10.1).

    meta: one entry per dimension, ("num", None), ("int", minimum step) or ("cat", K) (spec section 2).
    level_indices: the kept level indices, for example [0, 1, 2, 3] or [1, 2, 3].
    budget: B in cost units; used only for H2's start. The ledger outside BSES stops the run.
    seed: integer seed of numpy.random.default_rng.
    settings: overrides of bses.defaults.DEFAULTS.
    """

    def __init__(self, meta, level_indices, budget, seed, settings=None):
        self.meta = [tuple(m) for m in meta]
        self.d = len(self.meta)
        self.level_indices = check_level_indices(level_indices)
        self.L0 = self.level_indices[0]
        self.budget = float(budget)
        self.seed = seed
        self.settings = resolve(settings)
        self.rng = np.random.default_rng(seed)
        self.cost_spent = 0.0
        self.logs: dict = {"tau_log": [], "start_log": [], "gen_log": [], "h2_log": [], "diversity_log": [],
                           "source_log": [], "cost_per_level": {i: 0.0 for i in self.level_indices},
                           "nonfinite_log": [], "cpu_time": 0.0}
        self._pending: tuple[np.ndarray, int] | None = None
        self._incumbent: tuple[np.ndarray, float] | None = None
        self._n_told = 0
        self._loop = self._run()
        self._next = self._advance(None)

    # ------------------------------------------------------------------ interface
    def ask(self) -> tuple[np.ndarray, int]:
        if self._pending is not None:
            raise RuntimeError("ask called twice without tell (spec section 10.1)")
        x, level = self._next
        self._pending = (x, level)
        return x.copy(), level

    def tell(self, value: float, cost: float) -> None:
        if self._pending is None:
            raise RuntimeError("tell called without a pending ask")
        x, level = self._pending
        self._pending = None
        value = float(value)
        if not math.isfinite(value):
            self.logs["nonfinite_log"].append((self._n_told, level, repr(value)))
            value = math.inf
        self.cost_spent += float(cost)
        self.logs["cost_per_level"][level] += float(cost)
        self._n_told += 1
        if level == TOP and math.isfinite(value) and (self._incumbent is None or value < self._incumbent[1]):
            self._incumbent = (x.copy(), value)
        self._next = self._advance(value)

    def full_fidelity_incumbent(self):
        """(point, value) of the best full-fidelity evaluation so far, or None."""
        if self._incumbent is None:
            return None
        return self._incumbent[0].copy(), self._incumbent[1]

    # ------------------------------------------------------------------ internals
    def _advance(self, value):
        t0 = time.process_time()
        req = self._loop.send(value)
        self.logs["cpu_time"] += time.process_time() - t0
        return req

    def _eval(self, X, level):
        """The port of run.eval(X, level): one request per row, in row order."""
        X = np.atleast_2d(X)
        v = np.empty(len(X))
        for i in range(len(X)):
            v[i] = yield (X[i].copy(), int(level))
        return v

    def _run(self):
        st = self.settings
        cat = st["cat_handling"] == "mixed"
        b1 = None if st["b1"] == "off" else st["b1"]
        b3 = None if st["b3"] == "off" else st["b3"]
        share = st["split"]
        h2, swarm, es = st["h2"] == "on", st["swarm"] == "on", st["es"] == "on"
        h2_at, h2_cap, b1_raise = st["h2_at"], st["h2_cap"], st["b1_raise"]
        meta, d, rng, B, L0, info = self.meta, self.d, self.rng, self.budget, self.L0, self.logs

        ES = (MixedES(meta, rng) if cat else PlainES(d, rng)) if es else None
        K = 0 if not swarm else (26 if (share == "adaptive" or not es) else 6)
        pos = rng.random((K, d)); vel = (rng.random((K, d)) - 0.5) * 0.2
        pbx = pos.copy(); pbs = [(-1, np.inf)] * K
        gbx, gbs = None, (-1, np.inf)
        start, gen = L0, 0
        window, down, hist, trust, gate = [], [], [], 1.0, False
        best_full = np.inf
        share_es = 0.5
        endgame_started = False
        while True:
            endgame = bool(h2 and ES is not None and gbx is not None and self.cost_spent >= h2_at * B)
            if endgame:                                                   # H2: finisher around the incumbent
                ES.recentre(gbx, first=not endgame_started, cap=h2_cap)
                if not endgame_started:
                    info["h2_log"].append(round(self.cost_spent, 2))
                endgame_started = True
            n0 = NSTART[start]
            n_rand = 1
            slots = n0 - n_rand
            if endgame:
                n_es = int(round(slots * 0.85)); kk = min(K, slots - n_es); n_es = slots - kk
            elif share == "adaptive" and es and swarm:
                n_es = int(round(slots * share_es)); kk = min(K, slots - n_es); n_es = slots - kk
            else:
                kk = (min(K, slots) if es else slots) if swarm else 0
                n_es = slots - kk
            cands, src = [], []
            for q in range(kk):                                           # swarm
                i = (gen * kk + q) % K
                att = gbx if gbx is not None else pbx[i]
                r1, r2_ = rng.random(d), rng.random(d)
                soc = att - pos[i]
                vel[i] = np.clip(0.729 * vel[i] + 1.494 * r1 * (pbx[i] - pos[i]) + 1.494 * r2_ * soc, -0.3, 0.3)
                pos[i] = reflect(pos[i] + vel[i])
                cands.append(pos[i].copy()); src.append(i)
            if n_es > 0:                                                  # ES
                Xe = ES.sample(n_es, rng)
                for x in Xe:
                    cands.append(x); src.append(-1)
            for _ in range(n_rand):                                       # random
                cands.append(rng.random(d)); src.append(-2)
            C = np.array(cands); n = len(C)
            lev_r = np.full(n, start); val = np.full(n, np.inf); key = np.full(n, np.inf)
            alive, lev, levvals, prev = np.arange(n), start, {}, None
            probes, gpairs = np.array([], int), []
            while True:                                                   # the race
                v = yield from self._eval(C[alive], lev)
                if prev is not None and lev == start + 1:
                    gpairs = [(j, prev[j], float(x)) for j, x in zip(alive, v)]
                    if len(probes):
                        vp = yield from self._eval(C[probes], lev)
                        val[probes] = vp; lev_r[probes] = lev; key[probes] = vp
                        gpairs += [(j, prev[j], float(x)) for j, x in zip(probes, vp)]
                    window.extend((a, b) for _, a, b in gpairs)
                val[alive] = v; lev_r[alive] = lev; key[alive] = v; levvals[lev] = (alive.copy(), v.copy())
                if lev == TOP:
                    break
                if lev == start and b1 == "new" and start > L0:          # down probes
                    m = min(4 if start == 1 else 2, len(alive))
                    dp_ = rng.choice(alive, size=m, replace=False)
                    vd = yield from self._eval(C[dp_], start - 1)
                    down.extend(zip(vd.tolist(), val[dp_].tolist()))
                prev = dict(zip(alive, v))
                nxt = alive[np.argsort(v)[:max(1, len(alive) // ETA)]]
                if lev == start and b1 == "new":                          # probes
                    rest = np.setdiff1d(alive, nxt)
                    m = min(NPROBE[start], len(rest))
                    probes = rng.choice(rest, size=m, replace=False) if m > 0 else np.array([], int)
                alive = nxt; lev += 1
            for j in range(n):                                            # bests
                sc = (int(lev_r[j]), float(val[j]))
                if better(sc, gbs):
                    gbs, gbx = sc, C[j].copy()
                if src[j] >= 0 and better(sc, pbs[src[j]]):
                    pbs[src[j]] = sc; pbx[src[j]] = C[j].copy()
            fv = val[lev_r == TOP]
            if len(fv) and fv.min() < best_full:
                best_full = float(fv.min())
            ia, va = levvals[start]
            hist.append((C[ia], va)); hist = hist[-3:]
            use_b3 = b3 == "always" or (b3 == "gated" and gate)
            if ES is not None:                                            # ES update (B3 inside)
                order = np.lexsort((key, -lev_r))[: n // 2]
                cheap = (np.vstack([h[0] for h in hist]), np.concatenate([h[1] for h in hist])) if use_b3 else None
                ES.update(C[order], cheap, 0.3 * trust if use_b3 else 0.0)
            if share == "adaptive" and ES is not None and K:              # adaptive split
                srcs = np.array(src); top = np.lexsort((key, -lev_r))[: max(2, n // 4)]
                n_sw, n_e = int((srcs >= 0).sum()), int((srcs == -1).sum())
                if n_sw and n_e:
                    e_e = np.mean(srcs[top] == -1) * n / n_e; e_s = np.mean(srcs[top] >= 0) * n / n_sw
                    if e_e + e_s > 0:
                        share_es = float(np.clip(0.7 * share_es + 0.3 * e_e / (e_e + e_s), 0.15, 0.85))
            moved = False                                                 # B1
            if b1 == "old":
                window = window[-30:]
                if len(window) >= 9:
                    t = tau(window); info["tau_log"].append((round(self.cost_spent, 2), start, round(t, 3)))
                    trust = min(1.0, max(0.0, t)); gate = t - se_tau(len(window)) > 0.3
                    if t < 0.3 and start < 2:
                        start += 1; moved = True
            elif b1 == "new":
                start_before = start
                window, down, start, moved, check = b1_new_step(window, down, start, L0, b1_raise)
                if check is not None:
                    t, se = check
                    trust = min(1.0, max(0.0, t)); gate = t - se > 0.3
                    info["tau_log"].append((round(self.cost_spent, 2), start_before, round(t, 3), round(se, 3)))
            if moved:
                window, down, hist = [], [], []
                if b1 == "new":
                    gate = False
                info["start_log"].append((round(self.cost_spent, 2), start))
            info["gen_log"].append((round(self.cost_spent, 2), int(start), int(kk), int(n_es), int(n_rand),
                                    ES.step_size() if ES is not None else float("nan"), bool(gate),
                                    float(best_full), float(share_es)))
            c_now = round(self.cost_spent, 2)
            info["diversity_log"].append((gen, c_now, diversity(C)))
            info["source_log"].append((gen, c_now, *source_shares(src, top_quarter(key, lev_r))))
            gen += 1
