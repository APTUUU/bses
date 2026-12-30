"""BSES prototype, round 2 (first look only; plain NumPy; not the final implementation).

Builds on bses_prototype.py (round 1): same tasks, cost ledger, fidelity ladder and baselines.

run_a1x: A1 (race-in-generation) with switches for the round-2 changes.
  cat      change 1a. Mixed-space ES: sep-CMA on numeric dimensions, a CatCMA-style probability
           vector per categorical dimension, and a minimum step for integer dimensions.
  roles    changes 1b and 4. The swarm explores (20 particles, ring neighbourhood, as A2's scouts),
           the ES refines around the best region; the ES share of each generation grows from 25 %
           to 75 % of the slots as the budget is used.
  b1       None, "old" (round 1) or "new" (change 2). The new B1 adds probe pairs (random
           non-promoted candidates measured at the next level), raises the cheapest level only if
           tau + SE < 0.3, and comes back down if probes one level lower give tau - SE > 0.5.
  b3       None, "gated" (change 3) or "always". Cheap shape for the ES; gated = only while B1
           shows tau - SE > 0.3.
  restart  change 5. After 3 generations without a better full-fidelity result: ES step size
           doubled, categorical probabilities moved 30 % back to uniform, random share 25 % for
           two generations.
  b8       fidelity-bias compass: a ridge model of the rank change (cheapest level -> next) on the
           hyperparameters; used for promotions only while it improves held-out generations by
           at least 0.1 in Kendall's tau.
  b6       model as a virtual particle: a ridge model (linear, squared and one-hot terms) on the
           most reliable affordable level; its best point joins the swarm's social term and the ES
           candidates, weighted by its rank agreement with the newest results (0 below tau 0.3).
  swarm, es   switches for the C1 ablations.
All switches off reproduces round-1 A1 exactly; b1="old" alone reproduces round-1 A1+B1.
  share    "fixed" (round 1: 6 swarm, 20 ES slots) or "adaptive" (round 2b: 26 particles; each
           generation the ES share moves 30 % towards the ES part's share of enrichment in the
           top quarter of the lexicographic ranking; bounds 15-85 %, start 50 %).

run_tpe: model-based baseline. Optuna TPE (multivariate) with successive-halving pruning on the
same four levels (eta = 3); every reported level is a separate, charged evaluation.
"""
import math, time, os
import numpy as np
from scipy.stats import kendalltau, rankdata, norm
import bses_prototype as bp
from bses_prototype import Run, Budget, reflect, SepES, ETA, NLEV, _better, _tau, make_task

ROUND1_TASKS = ["mfh3_good", "mfh3_terrible", "mfh6_good", "mfh6_terrible",
                "iaml_xgboost_40981", "iaml_super_1489", "nb301_cifar10"]
FRESH_SPECS = {                                     # fresh-task check only; outside the study
    "mfh3_bad": ("mfh", 3, 3.5, 4.0), "mfh6_moderate": ("mfh", 6, 3.0, 3.0),
    "iaml_ranger_41146": ("yahpo", "iaml_ranger", "41146", "mmce", False),
    "iaml_xgboost_1067": ("yahpo", "iaml_xgboost", "1067", "mmce", False),
    "iaml_super_41146": ("yahpo", "iaml_super", "41146", "mmce", False),
}
bp.TASK_SPECS.update(FRESH_SPECS)
FRESH_TASKS = list(FRESH_SPECS)

def se_tau(n):                                      # SE of Kendall's tau under independence
    return math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))

def task_meta(task):
    """Kind of each unit-cube dimension: ("num", None), ("int", minimum step) or ("cat", K)."""
    if not hasattr(task, "hps"):
        return [("num", None)] * task.d
    meta = []
    for h in task.hps:
        t = type(h).__name__
        if t == "CategoricalHyperparameter":
            meta.append(("cat", len(h.choices)))
        elif t == "OrdinalHyperparameter":
            meta.append(("int", 0.5 / len(h.sequence)))
        elif t == "UniformIntegerHyperparameter":
            if h.log:
                meta.append(("int", 0.5 * math.log((h.lower + 1) / h.lower) / math.log(h.upper / h.lower)))
            else:
                meta.append(("int", 0.5 / (h.upper - h.lower + 1)))
        else:
            meta.append(("num", None))
    return meta

def _onehot(X, i, K):
    k = np.minimum((X[:, i] * K).astype(int), K - 1)
    oh = np.zeros((len(X), K)); oh[np.arange(len(X)), k] = 1.0
    return oh

class PlainES:
    """Round-1 ES part: one SepES over every dimension (categorical ones binned)."""
    def __init__(self, d, rng, sigma0=0.3):
        self.es = SepES(d, rng.random(d), sigma0); self.cat = []
    def sample(self, n, rng):
        return self.es.sample(n, rng)
    def step_size(self):
        return float(self.es.sigma * math.exp(0.5 * np.mean(np.log(self.es.D2))))
    def update(self, Xsel, cheap=None, rate=0.0):
        Y, w, mueff = self.es.update_mean_sigma(Xsel)
        shaped = bool(cheap is not None and rate > 0 and self.es.shape_from_cheap(cheap[0], cheap[1], rate))
        if not shaped:
            self.es.update_shape_rankmu(Y, w, mueff)
        return shaped
    def widen(self, factor=2.0, mix=0.3):
        self.es.sigma = float(min(0.6, self.es.sigma * factor))

class MixedES:
    """Change 1a: sep-CMA on numeric dimensions, a probability vector per categorical one."""
    ETA_CAT, QMIN = 0.3, 0.02
    def __init__(self, meta, rng, sigma0=0.3):
        self.d = len(meta)
        self.num = np.array([i for i, (k, _) in enumerate(meta) if k != "cat"], int)
        self.cat = [(i, K) for i, (k, K) in enumerate(meta) if k == "cat"]
        self.floor = np.array([meta[i][1] if meta[i][0] == "int" else 0.0 for i in self.num])
        self.es = SepES(len(self.num), rng.random(len(self.num)), sigma0) if len(self.num) else None
        self.q = [np.full(K, 1.0 / K) for _, K in self.cat]
    def step_size(self):
        if self.es is None:
            return float("nan")
        return float(self.es.sigma * math.exp(0.5 * np.mean(np.log(self.es.D2))))
    def _apply_floor(self):                          # integer dimensions keep a minimum step
        if self.es is not None and self.floor.any():
            self.es.D2 = np.maximum(self.es.D2, (self.floor / self.es.sigma) ** 2)
    def sample(self, n, rng):
        X = np.empty((n, self.d))
        if self.es is not None:
            self._apply_floor()
            X[:, self.num] = self.es.sample(n, rng)
        for (i, K), q in zip(self.cat, self.q):
            X[:, i] = (rng.choice(K, size=n, p=q) + 0.5) / K
        return X
    def update(self, Xsel, cheap=None, rate=0.0):
        shaped = False
        if self.es is not None:
            Y, w, mueff = self.es.update_mean_sigma(Xsel[:, self.num])
            if cheap is not None and rate > 0:
                shaped = bool(self.es.shape_from_cheap(cheap[0][:, self.num], cheap[1], rate))
            if not shaped:
                self.es.update_shape_rankmu(Y, w, mueff)
        if self.cat:
            w, _ = SepES.weights(len(Xsel))
            for j, (i, K) in enumerate(self.cat):
                k = np.minimum((Xsel[:, i] * K).astype(int), K - 1)
                freq = np.bincount(k, weights=w, minlength=K)
                q = self.q[j] + self.ETA_CAT * (freq - self.q[j])
                q = np.maximum(q, self.QMIN); self.q[j] = q / q.sum()
        return shaped
    def widen(self, factor=2.0, mix=0.3):
        if self.es is not None:
            self.es.sigma = float(min(0.6, self.es.sigma * factor))
        for j, (_, K) in enumerate(self.cat):
            self.q[j] = (1 - mix) * self.q[j] + mix / K

class Compass:
    """B8: ridge model of the rank change (cheapest level -> next level) on the hyperparameters."""
    LAM, MIN_GAIN, GENS = 2.0, 0.1, 6
    def __init__(self, meta):
        self.meta = meta; self.reset()
    def reset(self):
        self.gens, self.active, self.fit = [], False, None
    def features(self, X):
        cols = [_onehot(X, i, K) if k == "cat" else X[:, i:i + 1] for i, (k, K) in enumerate(self.meta)]
        return np.hstack(cols)
    def add(self, X, vc, vn):
        if len(X) < 4:
            return
        rc = (rankdata(vc) - 1) / (len(vc) - 1); rn = (rankdata(vn) - 1) / (len(vn) - 1)
        self.gens.append((self.features(X), rc, rn)); self.gens = self.gens[-self.GENS:]
    def _fit(self, parts):
        F = np.vstack([p[0] for p in parts]); y = np.concatenate([p[2] - p[1] for p in parts])
        mu = F.mean(0); sd = F.std(0); sd[sd < 1e-9] = 1.0
        Z = (F - mu) / sd
        a = np.linalg.solve(Z @ Z.T + self.LAM * np.eye(len(Z)), y - y.mean())
        return mu, sd, Z.T @ a
    @staticmethod
    def _apply(F, fit):
        mu, sd, beta = fit
        return ((F - mu) / sd) @ beta
    def refit(self):
        """Leave-one-generation-out check; the correction is used only if it helps on held-out pairs."""
        self.active = False
        if len(self.gens) < 3:
            return None
        gains = []
        for g in range(len(self.gens)):
            fit = self._fit([p for h, p in enumerate(self.gens) if h != g])
            F, rc, rn = self.gens[g]
            t0 = kendalltau(rc, rn).statistic; t1 = kendalltau(rc + self._apply(F, fit), rn).statistic
            if np.isfinite(t0) and np.isfinite(t1):
                gains.append(t1 - t0)
        gain = float(np.mean(gains)) if gains else 0.0
        self.fit = self._fit(self.gens)
        self.active = gain >= self.MIN_GAIN
        return gain
    def correction(self, X):
        return self._apply(self.features(X), self.fit)

class ModelParticle:
    """B6: ridge model on normal scores of one level's results; its best point is a virtual particle."""
    LAM, GENS, POOL_ES, POOL_U, MIN_TAU = 1.0, 4, 300, 200, 0.3
    def __init__(self, meta):
        self.meta = meta; self.data = []; self.model = None; self.level = None; self.weight = 0.0
    def features(self, X):
        cols = []
        for i, (k, K) in enumerate(self.meta):
            if k == "cat":
                cols.append(_onehot(X, i, K))
            else:
                x = X[:, i:i + 1] - 0.5; cols += [x, x ** 2]
        return np.hstack(cols)
    def predict(self, X):
        mu, sd, beta, b0 = self.model
        return ((self.features(X) - mu) / sd) @ beta + b0
    def step(self, level, Xnew, vnew):
        """Check the current model on the newest results (its trust), then refit with them."""
        tau = float("nan")
        if self.model is not None and self.level == level and len(vnew) >= 4:
            tau = kendalltau(self.predict(Xnew), vnew).statistic
        self.weight = float(min(1.0, tau)) if np.isfinite(tau) and tau >= self.MIN_TAU else 0.0
        self.data.append((level, Xnew, vnew)); self.data = self.data[-3 * self.GENS:]
        D = [(X, v) for (l, X, v) in self.data if l == level][-self.GENS:]
        if sum(len(v) for _, v in D) >= 8:
            X = np.vstack([a for a, _ in D]); v = np.concatenate([b for _, b in D])
            y = norm.ppf((rankdata(v) - 0.5) / len(v))
            F = self.features(X); mu = F.mean(0); sd = F.std(0); sd[sd < 1e-9] = 1.0
            Z = (F - mu) / sd
            a = np.linalg.solve(Z @ Z.T + self.LAM * np.eye(len(Z)), y - y.mean())
            self.model, self.level = (mu, sd, Z.T @ a, float(y.mean())), level
        return tau
    def propose(self, ES, rng, d):
        P = [rng.random((self.POOL_U, d))]
        if ES is not None:
            P.append(ES.sample(self.POOL_ES, rng))
        P = np.vstack(P)
        return P[int(np.argmin(self.predict(P)))].copy()

def run_a1x(run, cat=False, roles=False, b1=None, b3=None, restart=False, b8=False, b6=False,
            swarm=True, es=True, share="fixed", **kw):
    task, d, rng, B = run.task, run.task.d, run.rng, run.B
    meta = task_meta(task)
    ES = (MixedES(meta, rng) if cat else PlainES(d, rng)) if es else None
    NSTART = {0: 27, 1: 12, 2: 6}
    NPROBE = {0: 3, 1: 1, 2: 0}                      # B1 probes cost at most 0.33 FFE per generation
    K = 0 if not swarm else ((20 if es else 26) if roles else (26 if (share == "adaptive" or not es) else 6))
    pos = rng.random((K, d)); vel = (rng.random((K, d)) - 0.5) * 0.2
    pbx = pos.copy(); pbs = [(-1, np.inf)] * K
    gbx, gbs = None, (-1, np.inf)
    start, gen, offset = 0, 0, 0
    window, down, hist, trust, gate = [], [], [], 1.0, False
    best_full, stall, boost = np.inf, 0, 0
    compass = Compass(meta) if b8 else None
    model = ModelParticle(meta) if b6 else None
    xv, wv = None, 0.0
    share_es = 0.5                                   # adaptive share: ES part of the non-random slots
    info = run.info
    info.update(tau_log=[], start_log=[], gen_log=[], restart_log=[], b8_log=[], b6_log=[])
    while True:
        n0 = NSTART[start]
        n_rand = 1
        if boost > 0:
            n_rand = max(1, int(round(0.25 * n0))); boost -= 1
        slots = n0 - n_rand
        if roles:
            share = (0.25 + 0.5 * min(1.0, run.cost / B)) if (es and swarm) else (1.0 if es else 0.0)
            n_es = int(round(slots * share)); kk = min(K, slots - n_es); n_es = slots - kk
        elif share == "adaptive" and es and swarm:
            n_es = int(round(slots * share_es)); kk = min(K, slots - n_es); n_es = slots - kk
        else:
            kk = (min(K, slots) if es else slots) if swarm else 0
            n_es = slots - kk
        use_v = model is not None and xv is not None and wv > 0
        cands, src = [], []
        for q in range(kk):
            i = (offset + q) % K if roles else (gen * kk + q) % K
            if roles:
                lb = i
                for j in ((i - 1) % K, (i + 1) % K):
                    if _better(pbs[j], pbs[lb]):
                        lb = j
                att = pbx[lb]
            else:
                att = gbx if gbx is not None else pbx[i]
            r1, r2 = rng.random(d), rng.random(d)
            soc = att - pos[i]
            if use_v:
                soc = (1 - wv / 2) * soc + (wv / 2) * (xv - pos[i])
            vel[i] = np.clip(0.729 * vel[i] + 1.494 * r1 * (pbx[i] - pos[i]) + 1.494 * r2 * soc, -0.3, 0.3)
            pos[i] = reflect(pos[i] + vel[i])
            cands.append(pos[i].copy()); src.append(i)
        if roles and K:
            offset = (offset + kk) % K
        if n_es > 0:
            Xe = ES.sample(n_es, rng)
            if use_v:
                Xe[0] = xv
            for x in Xe:
                cands.append(x); src.append(-1)
        for _ in range(n_rand):
            cands.append(rng.random(d)); src.append(-2)              # random share (C9)
        C = np.array(cands); n = len(C)
        lev_r = np.full(n, start); val = np.full(n, np.inf); key = np.full(n, np.inf)
        alive, lev, levvals, prev = np.arange(n), start, {}, None
        probes, gpairs = np.array([], int), []
        while True:
            v = run.eval(C[alive], lev)
            if prev is not None and lev == start + 1:
                gpairs = [(j, prev[j], float(x)) for j, x in zip(alive, v)]
                if len(probes):
                    vp = run.eval(C[probes], lev)                      # B1 probes: measured, not raced
                    val[probes] = vp; lev_r[probes] = lev; key[probes] = vp
                    gpairs += [(j, prev[j], float(x)) for j, x in zip(probes, vp)]
                window.extend((a, b) for _, a, b in gpairs)
            val[alive] = v; lev_r[alive] = lev; key[alive] = v; levvals[lev] = (alive.copy(), v.copy())
            if lev == NLEV - 1:
                break
            score = v
            if lev == start:
                if b1 == "new" and start > 0:                          # probes one level lower (way back down)
                    m = min(4 if start == 1 else 2, len(alive))
                    dp = rng.choice(alive, size=m, replace=False)
                    vd = run.eval(C[dp], start - 1)
                    down.extend(zip(vd.tolist(), val[dp].tolist()))
                if compass is not None and compass.active:
                    score = (rankdata(v) - 1) / max(1, len(v) - 1) + compass.correction(C[alive])
                    key[alive] = score
            prev = dict(zip(alive, v))
            nxt = alive[np.argsort(score)[:max(1, len(alive) // ETA)]]
            if lev == start and b1 == "new":
                rest = np.setdiff1d(alive, nxt)
                m = min(NPROBE[start], len(rest))
                probes = rng.choice(rest, size=m, replace=False) if m > 0 else np.array([], int)
            alive = nxt; lev += 1
        for j in range(n):
            sc = (int(lev_r[j]), float(val[j]))
            if _better(sc, gbs):
                gbs, gbx = sc, C[j].copy()
            if src[j] >= 0 and _better(sc, pbs[src[j]]):
                pbs[src[j]] = sc; pbx[src[j]] = C[j].copy()
        fv = val[lev_r == NLEV - 1]
        if len(fv) and fv.min() < best_full:
            best_full, stall = float(fv.min()), 0
        else:
            stall += 1
        if restart and stall >= 3:                                     # change 5
            if ES is not None:
                ES.widen()
            boost, stall = 2, 0
            info["restart_log"].append(round(run.cost, 2))
        ia, va = levvals[start]
        hist.append((C[ia], va)); hist = hist[-3:]
        use_b3 = b3 == "always" or (b3 == "gated" and gate)
        if ES is not None:
            order = np.lexsort((key, -lev_r))[: n // 2]
            cheap = (np.vstack([h[0] for h in hist]), np.concatenate([h[1] for h in hist])) if use_b3 else None
            ES.update(C[order], cheap, 0.3 * trust if use_b3 else 0.0)
        if share == "adaptive" and ES is not None and K:          # credit: enrichment of each part in the top quarter
            srcs = np.array(src); top = np.lexsort((key, -lev_r))[: max(2, n // 4)]
            n_sw, n_e = int((srcs >= 0).sum()), int((srcs == -1).sum())
            if n_sw and n_e:
                e_e = np.mean(srcs[top] == -1) * n / n_e; e_s = np.mean(srcs[top] >= 0) * n / n_sw
                if e_e + e_s > 0:
                    share_es = float(np.clip(0.7 * share_es + 0.3 * e_e / (e_e + e_s), 0.15, 0.85))
        moved = False
        if b1 == "old":
            window = window[-30:]
            if len(window) >= 9:
                tau = _tau(window); info["tau_log"].append((round(run.cost, 2), start, round(tau, 3)))
                trust = min(1.0, max(0.0, tau)); gate = tau - se_tau(len(window)) > 0.3
                if tau < 0.3 and start < 2:
                    start += 1; moved = True
        elif b1 == "new":
            window = window[-36:]
            if len(window) >= 12:
                tau = _tau(window); se = se_tau(len(window))
                trust = min(1.0, max(0.0, tau)); gate = tau - se > 0.3
                info["tau_log"].append((round(run.cost, 2), start, round(tau, 3), round(se, 3)))
                if tau + se < 0.3 and start < 2:
                    start += 1; moved = True
            if not moved and start > 0:
                down = down[-24:]
                if len(down) >= 12 and _tau(down) - se_tau(len(down)) > 0.5:
                    start -= 1; moved = True
        if moved:
            window, down, hist = [], [], []
            if b1 == "new":
                gate = False
            if compass is not None:
                compass.reset()
            info["start_log"].append((round(run.cost, 2), start))
        if compass is not None and not moved and len(gpairs) >= 4:
            idx = np.array([p[0] for p in gpairs])
            gain = compass.add(C[idx], np.array([p[1] for p in gpairs]), np.array([p[2] for p in gpairs])) or compass.refit()
            info["b8_log"].append((round(run.cost, 2), None if gain is None else round(float(gain), 3), bool(compass.active)))
        if model is not None:
            lm = start if gate else min(start + 1, NLEV - 1)
            if lm in levvals:
                ii, vv = levvals[lm]
                tau_m = model.step(lm, C[ii], vv)
                xv = model.propose(ES, rng, d) if model.model is not None else None
                wv = model.weight
                info["b6_log"].append((round(run.cost, 2), int(lm), None if not np.isfinite(tau_m) else round(float(tau_m), 3), round(wv, 3)))
        info["gen_log"].append((round(run.cost, 2), int(start), int(kk), int(n_es), int(n_rand),
                                ES.step_size() if ES is not None else float("nan"), bool(gate), float(best_full), float(share_es)))
        gen += 1

def run_tpe(run, **kw):
    import optuna, warnings
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    meta, d = task_meta(run.task), run.task.d
    sampler = optuna.samplers.TPESampler(seed=int(run.rng.integers(2 ** 31 - 1)), multivariate=True)
    pruner = optuna.pruners.SuccessiveHalvingPruner(min_resource=1, reduction_factor=ETA, min_early_stopping_rate=0)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    while True:
        trial = study.ask()
        x = np.empty(d)
        for j, (k, K) in enumerate(meta):
            if k == "cat":
                x[j] = (trial.suggest_categorical(f"x{j}", list(range(K))) + 0.5) / K
            else:
                x[j] = trial.suggest_float(f"x{j}", 0.0, 1.0)
        for lev in range(NLEV):
            v = float(run.eval(x[None, :], lev)[0])
            if lev == NLEV - 1:
                study.tell(trial, v); break
            trial.report(v, step=ETA ** lev)
            if trial.should_prune():
                study.tell(trial, state=optuna.trial.TrialState.PRUNED); break

CORE = dict(cat=True, roles=True, b1="new", b3="gated", restart=True)
METHODS2 = {
    "TPE": (run_tpe, {}),
    "L1 mixed ES": (run_a1x, dict(cat=True)),
    "L2 +roles": (run_a1x, dict(cat=True, roles=True)),
    "L3 +new B1": (run_a1x, dict(cat=True, roles=True, b1="new")),
    "L4 +gated B3": (run_a1x, dict(cat=True, roles=True, b1="new", b3="gated")),
    "core": (run_a1x, dict(CORE)),
    "core -mixed ES": (run_a1x, {**CORE, "cat": False}),
    "core -roles": (run_a1x, {**CORE, "roles": False}),
    "core old B1": (run_a1x, {**CORE, "b1": "old"}),
    "core ungated B3": (run_a1x, {**CORE, "b3": "always"}),
    "core +B8": (run_a1x, {**CORE, "b8": True}),
    "core +B6": (run_a1x, {**CORE, "b6": True}),
    "core +B8+B6": (run_a1x, {**CORE, "b8": True, "b6": True}),
    "core -ES": (run_a1x, {**CORE, "es": False}),
    "core -swarm": (run_a1x, {**CORE, "swarm": False}),
}
_CHECKS = {"check A1x off": (run_a1x, {}), "check A1x old B1": (run_a1x, {"b1": "old"})}
ALL_METHODS = dict(bp.METHODS); ALL_METHODS.update(METHODS2); ALL_METHODS.update(_CHECKS)

def _make_task_safe(label, data_path):
    """YAHPO's setup writes a shared config file; serialise it across worker processes and retry."""
    import fcntl
    lock = os.path.join(data_path, ".init.lock")
    for attempt in range(6):
        try:
            with open(lock, "w") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    return make_task(label, data_path)
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(0.5 + attempt)

def run_one2(method, task_label, seed, B, data_path, tmpdir):
    task = _make_task_safe(task_label, data_path)
    fn, kw = ALL_METHODS[method]
    tidx = list(bp.TASK_SPECS).index(task_label)
    run = Run(task, B, seed=1000 * seed + tidx)
    t0 = time.process_time(); w0 = time.perf_counter()
    err = None
    try:
        fn(run, seed=seed, tmpdir=os.path.join(tmpdir, f"{method}_{task_label}_{seed}".replace(" ", "_").replace("+", "p")), **kw)
    except Budget:
        pass
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    return dict(method=method, task=task_label, seed=seed, rows=np.array(run.rows), info=run.info, err=err,
                eval_time=run.eval_time, wall=time.perf_counter() - w0, cpu=time.process_time() - t0)


def run_job(a):
    return run_one2(*a)


# Round 2b: the role split is dropped; the swarm/ES share adapts to which part produces the top results
CORE2 = dict(cat=True, b1="new", b3="gated", share="adaptive")
METHODS2B = {
    "R2b fixed share": (run_a1x, dict(cat=True, b1="new", b3="gated")),
    "R2b core": (run_a1x, dict(CORE2)),
    "R2b core +B6": (run_a1x, {**CORE2, "b6": True}),
    "R2b core -ES": (run_a1x, {**CORE2, "es": False}),
    "R2b core -swarm": (run_a1x, {**CORE2, "swarm": False}),
}
ALL_METHODS.update(METHODS2B)
