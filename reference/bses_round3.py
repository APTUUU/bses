"""BSES prototype, round 3: the ES hypotheses (first look only; plain NumPy; not the final implementation).

run_a1y is run_a1x (round 2b) with new switches. With every new switch off it is the same algorithm as
"R2b core" and gives the same runs (checked against the saved round-2b and fresh-task runs). New random
numbers come from a separate stream (a jumped copy of the run's generator), so the run's own stream is untouched.

  h1    ES inner loop at the cheap level: before each race the ES runs its own generations of
        lam = 4 + floor(3 ln d) samples at the current start level, spending up to 1 full-fidelity
        equivalent per race (about a quarter of a race's cost; 2 in "+H1 strong"). Each inner generation updates the ES
        from its best half. The race's ES slots are then sampled from the updated ES.
  e2    with h1: soft elite weights in the inner loop (PEM-style, Wang and Lu 2026). Each sample's weight
        is its expected log weight over 32 noisy re-rankings z* = rho z + sqrt(1 - rho^2) eps of its normal
        score z, with rho = sin(pi tau / 2) from B1's tau between the start level and the next one.
        Plain weights until B1 has its 12 pairs.
  h2    ES as finisher (h2_at = 0.75, h2_cap = 0.05 by default): from 75 % of the budget, at every generation the ES centre moves to the incumbent
        (best full-fidelity configuration), its categorical probabilities move 30 % towards the incumbent's
        categories, and the ES gets 85 % of the non-random slots. At the first endgame generation the
        step size is capped at 0.05 (unit cube) and the step-size path is reset.
  e1    map maker, ES half: from the second generation, the numeric part of the ES samples from a full
        covariance fitted to the best 10 % (at least 10) of all candidates evaluated at the current start
        level so far (WS-CMA-ES closed form: sample covariance + alpha^2 I, alpha = 0.1), scaled to
        determinant 1; centre and step size keep their CMA updates. Replaces B3's cheap shape.
  e1sw  map maker, swarm half: for half of the particle moves (coin flip), the PSO random factors act
        along the fitted covariance's eigenvectors, B R B^T (ACoS), on the numeric dimensions.
  e3    compass: the ES keeps an evolution path p_c for its centre (CMA-ES rule); each particle's velocity
        gets r3 * sigma * p_c on the numeric dimensions, r3 uniform in [0, 1].
  e4    swarm of small ES (PS-CMA-ES): 4 full-covariance CMA-ES instances replace the particles and the
        ES. Each samples ceil(slots / 4) (at least 2) candidates per race and updates from its best half.
        After every race each instance is rotated towards the global best, C = 0.7 C + 0.3 R C R^T with R
        turning its main axis onto the direction to the global best, and its centre is biased by
        Algorithm 2 of Mueller et al. (t_c = 0.1, b = 0.5). Initial step size 0.2. Categorical
        probabilities move 20 % towards the global best's categories after every race (my addition).
"""
import math, os, time
import numpy as np
from scipy.stats import rankdata, norm
import bses_prototype as bp
import bses_round2 as r2
from bses_prototype import Run, Budget, reflect, SepES, ETA, NLEV, _better, _tau
from bses_round2 import MixedES, Compass, ModelParticle, task_meta, se_tau, _make_task_safe

# confirmation holdout: every iaml task instance not used before (appended, so earlier task indices and seeds are unchanged)
HOLDOUT_SPECS = {f"iaml_{l}_{i}": ("yahpo", f"iaml_{l}", i, "mmce", False)
                 for l, i in [("ranger", "40981"), ("ranger", "1489"), ("ranger", "1067"), ("xgboost", "1489"),
                              ("xgboost", "41146"), ("super", "40981"), ("super", "1067")]}
for _k, _v in HOLDOUT_SPECS.items():
    bp.TASK_SPECS.setdefault(_k, _v)
HOLDOUT_TASKS = list(HOLDOUT_SPECS)


# ------------------------------------------------------------------ ES engines
class SepES3(SepES):
    """SepES plus an evolution path for the centre (E3) and a weighted update (E2); round-2 numerics unchanged."""
    def __init__(self, d, m0, sigma0, D2=None):
        super().__init__(d, m0, sigma0, D2)
        self.pc = np.zeros(d); self.g = 0
    def _path(self, m_old, s_old, mueff):
        d = self.d; self.g += 1
        cs = (mueff + 2) / (d + mueff + 5)
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - cs) ** (2 * self.g)) < (1.4 + 2 / (d + 1)) * self.chiN
        cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
        self.pc = (1 - cc) * self.pc + float(hs) * math.sqrt(cc * (2 - cc) * mueff) * (self.m - m_old) / s_old
    def update_mean_sigma(self, Xsel):
        m_old, s_old = self.m.copy(), self.sigma
        Y, w, mueff = super().update_mean_sigma(Xsel)
        self._path(m_old, s_old, mueff)
        return Y, w, mueff
    def update_mean_sigma_w(self, X, w):                    # same rules, given weights (sum 1)
        m_old, s_old = self.m.copy(), self.sigma
        mueff = 1.0 / float(np.sum(w ** 2))
        Y = self.steps(X); yw = w @ Y
        self.m = np.clip(self.m + self.sigma * yw, 0.0, 1.0)
        cs = (mueff + 2) / (self.d + mueff + 5)
        ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (self.d + 1)) - 1) + cs
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * mueff) * (yw / np.sqrt(self.D2))
        self.sigma = float(np.clip(self.sigma * math.exp((cs / ds) * (np.linalg.norm(self.ps) / self.chiN - 1)), 1e-3, 0.6))
        self._path(m_old, s_old, mueff)
        return Y, w, mueff


def rotation(a, b):
    """Rotation in the plane of unit vectors a and b that maps a onto b."""
    n = len(a); c = float(np.clip(a @ b, -1.0, 1.0))
    if c > 1 - 1e-12:
        return np.eye(n)
    v = b - c * a; v /= np.linalg.norm(v); s = math.sqrt(max(0.0, 1 - c * c))
    return np.eye(n) + (c - 1) * (np.outer(a, a) + np.outer(v, v)) + s * (np.outer(v, a) - np.outer(a, v))


class FullCMA:
    """Full-covariance CMA-ES on the unit cube (tutorial defaults); covariance kept at determinant 1."""
    def __init__(self, n, m0, sigma0, C=None):
        self.n = n; self.m = np.array(m0, float); self.sigma = float(sigma0)
        self.C = np.eye(n) if C is None else np.array(C, float)
        self.ps = np.zeros(n); self.pc = np.zeros(n); self.g = 0
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self._eig()
    def _eig(self):
        ev, B = np.linalg.eigh((self.C + self.C.T) / 2)
        lg = np.log(np.maximum(ev, 1e-300)); g = lg.mean()
        lg = g + np.clip(lg - g, -4.0, 4.0)                 # same conditioning limit as SepES
        lg -= lg.mean()                                      # determinant 1: sigma carries the scale
        ev = np.exp(lg)
        self.B, self.Dv = B, np.sqrt(ev); self.C = (B * ev) @ B.T
    def sample(self, k, rng, floor=None):
        Z = rng.standard_normal((k, self.n))
        if floor is not None and floor.any():
            deficit = np.maximum(0.0, (floor / self.sigma) ** 2 - np.diag(self.C))
            if deficit.any():
                ev, Bm = np.linalg.eigh(self.C + np.diag(deficit))
                return reflect(self.m + self.sigma * (Z * np.sqrt(np.maximum(ev, 0.0))) @ Bm.T)
        return reflect(self.m + self.sigma * (Z * self.Dv) @ self.B.T)
    def _white(self, Y):
        return ((Y @ self.B) / self.Dv) @ self.B.T
    def steps(self, X):
        Y = (X - self.m) / self.sigma
        nz = np.linalg.norm((Y @ self.B) / self.Dv, axis=1)
        cap = math.sqrt(self.n) + 2.0
        return Y * np.minimum(1.0, cap / np.maximum(nz, 1e-12))[:, None]
    def update(self, Xsel, w=None, learn_C=True):
        if w is None:
            w, mueff = SepES.weights(len(Xsel))
        else:
            mueff = 1.0 / float(np.sum(w ** 2))
        n = self.n
        Y = self.steps(Xsel); yw = w @ Y
        m_old, s_old = self.m.copy(), self.sigma
        self.m = np.clip(self.m + self.sigma * yw, 0.0, 1.0)
        cs = (mueff + 2) / (n + mueff + 5)
        ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * mueff) * self._white(yw)
        self.g += 1
        hs = float(np.linalg.norm(self.ps) / math.sqrt(1 - (1 - cs) ** (2 * self.g)) < (1.4 + 2 / (n + 1)) * self.chiN)
        cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
        self.pc = (1 - cc) * self.pc + hs * math.sqrt(cc * (2 - cc) * mueff) * (self.m - m_old) / s_old
        if learn_C:
            c1 = 2 / ((n + 1.3) ** 2 + mueff)
            cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
            self.C = ((1 - c1 - cmu) * self.C + c1 * (np.outer(self.pc, self.pc) + (1 - hs) * cc * (2 - cc) * self.C)
                      + cmu * (Y.T * w) @ Y)
            self._eig()
        self.sigma = float(np.clip(self.sigma * math.exp((cs / ds) * (np.linalg.norm(self.ps) / self.chiN - 1)), 1e-3, 0.6))
    def set_shape(self, C):
        self.C = np.array(C, float); self._eig()
    def rotate_toward(self, direction, cp=0.7):            # PS-CMA-ES, Eqs. 7-8
        L = np.linalg.norm(direction)
        if L < 1e-12 or self.n < 2:
            return
        u = direction / L
        b = self.B[:, int(np.argmax(self.Dv))].copy()
        if b @ u < 0:
            b = -b
        R = rotation(b, u)
        self.C = cp * self.C + (1 - cp) * (R @ self.C @ R.T); self._eig()


class MixedES3(MixedES):
    """Round-2 MixedES (same draws and numerics) with the round-3 hooks: weighted update (E2), recentring
    (H2), a full fitted shape (E1) and the centre's evolution path (E3)."""
    def __init__(self, meta, rng, sigma0=0.3):
        super().__init__(meta, rng, sigma0)
        if self.es is not None:
            self.es = SepES3(len(self.num), self.es.m, sigma0)
        self.full = None
    # numeric engine in use
    def engine(self):
        return self.full if self.full is not None else self.es
    def sigma(self):
        e = self.engine(); return float("nan") if e is None else e.sigma
    def path(self):
        e = self.engine(); return None if e is None else e.pc
    def step_size(self):
        if self.full is not None:
            return float(self.full.sigma)
        return super().step_size()
    def sample(self, n, rng):
        if self.full is None:
            return super().sample(n, rng)
        X = np.empty((n, self.d))
        X[:, self.num] = self.full.sample(n, rng, floor=self.floor)
        for (i, K), q in zip(self.cat, self.q):
            X[:, i] = (rng.choice(K, size=n, p=q) + 0.5) / K
        return X
    def _cat_update(self, Xsel, w):
        for j, (i, K) in enumerate(self.cat):
            k = np.minimum((Xsel[:, i] * K).astype(int), K - 1)
            freq = np.bincount(k, weights=w, minlength=K)
            q = self.q[j] + self.ETA_CAT * (freq - self.q[j])
            q = np.maximum(q, self.QMIN); self.q[j] = q / q.sum()
    def update(self, Xsel, cheap=None, rate=0.0):
        if self.full is None:
            return super().update(Xsel, cheap, rate)
        self.full.update(Xsel[:, self.num], learn_C=False)     # E1: the shape comes from the fit
        if self.cat:
            w, _ = SepES.weights(len(Xsel)); self._cat_update(Xsel, w)
        return False
    def update_weighted(self, X, w):                            # E2
        if self.full is not None:
            self.full.update(X[:, self.num], w=w, learn_C=False)
        elif self.es is not None:
            Y, w_, mueff = self.es.update_mean_sigma_w(X[:, self.num], w)
            self.es.update_shape_rankmu(Y, w, mueff)
        if self.cat:
            self._cat_update(X, w)
    def fit_shape(self, Xa, va, alpha=0.1):                    # E1: WS-CMA-ES closed form on the archive
        n = len(self.num)
        if n < 2 or len(va) < 10:
            return None
        k = max(10, int(math.ceil(0.1 * len(va))))
        T = Xa[np.argsort(va)[:k]][:, self.num]
        S = np.atleast_2d(np.cov(T, rowvar=False))
        Cfit = alpha ** 2 * np.eye(n) + S
        if self.full is None:                                  # switch from the separable engine
            f = FullCMA(n, self.es.m, self.es.sigma)
            f.ps, f.pc, f.g = self.es.ps.copy(), self.es.pc.copy(), self.es.g
            self.full = f
        self.full.set_shape(Cfit)
        return k
    def recentre(self, x, first, cap=0.05):                    # H2
        if self.num.size:
            e = self.engine()
            e.m = np.clip(x[self.num].copy(), 0.0, 1.0)
            if first:
                if self.full is not None:
                    e.sigma = min(e.sigma, cap)
                else:
                    e.sigma = min(e.sigma, cap / math.exp(0.5 * float(np.mean(np.log(e.D2)))))
                e.ps = np.zeros_like(e.ps)
        for j, (i, K) in enumerate(self.cat):
            k = min(int(x[i] * K), K - 1); oh = np.zeros(K); oh[k] = 1.0
            q = 0.7 * self.q[j] + 0.3 * oh; q = np.maximum(q, self.QMIN); self.q[j] = q / q.sum()


class SmallES:
    """E4 instance: full-covariance CMA-ES on the numeric dimensions, probability vectors on the categorical ones."""
    ETA_CAT, QMIN, CP, TC, BIAS, CATPULL = 0.3, 0.02, 0.7, 0.1, 0.5, 0.2
    def __init__(self, meta, rng, sigma0=0.2):
        self.d = len(meta)
        self.num = np.array([i for i, (k, _) in enumerate(meta) if k != "cat"], int)
        self.cat = [(i, K) for i, (k, K) in enumerate(meta) if k == "cat"]
        self.floor = np.array([meta[i][1] if meta[i][0] == "int" else 0.0 for i in self.num])
        self.full = FullCMA(len(self.num), rng.random(len(self.num)), sigma0) if len(self.num) else None
        self.q = [np.full(K, 1.0 / K) for _, K in self.cat]
    def sample(self, n, rng):
        X = np.empty((n, self.d))
        if self.full is not None:
            X[:, self.num] = self.full.sample(n, rng, floor=self.floor)
        for (i, K), q in zip(self.cat, self.q):
            X[:, i] = (rng.choice(K, size=n, p=q) + 0.5) / K
        return X
    def update(self, Xsel):
        if self.full is not None:
            self.full.update(Xsel[:, self.num], learn_C=True)
        if self.cat:
            w, _ = SepES.weights(len(Xsel))
            for j, (i, K) in enumerate(self.cat):
                k = np.minimum((Xsel[:, i] * K).astype(int), K - 1)
                freq = np.bincount(k, weights=w, minlength=K)
                q = self.q[j] + self.ETA_CAT * (freq - self.q[j])
                q = np.maximum(q, self.QMIN); self.q[j] = q / q.sum()
    def communicate(self, gx):
        if self.full is not None:
            f = self.full
            pg = gx[self.num] - f.m; L = float(np.linalg.norm(pg))
            if L > 1e-12:
                f.rotate_toward(pg, self.CP)
                s = f.sigma
                if s >= L:
                    bias = np.zeros_like(pg)
                elif s / L <= self.TC * L:
                    bias = self.BIAS * pg                         # converged far from the global best
                else:
                    bias = (s / L) * pg                           # still exploring
                f.m = np.clip(f.m + bias, 0.0, 1.0)
        for j, (i, K) in enumerate(self.cat):
            k = min(int(gx[i] * K), K - 1); oh = np.zeros(K); oh[k] = 1.0
            q = (1 - self.CATPULL) * self.q[j] + self.CATPULL * oh
            q = np.maximum(q, self.QMIN); self.q[j] = q / q.sum()
    def sigma(self):
        return float("nan") if self.full is None else self.full.sigma


def pem_weights(v, rho, mu, rng, reps=32):
    """Expected log weights of the best-mu selection under re-rankings z* = rho z + sqrt(1 - rho^2) eps."""
    lam = len(v)
    z = norm.ppf((rankdata(v) - 0.5) / lam)
    wb, _ = SepES.weights(mu)
    rho = float(np.clip(rho, 0.0, 1.0)); s = math.sqrt(max(0.0, 1 - rho * rho))
    W = np.zeros(lam)
    for _ in range(reps):
        zs = rho * z + s * rng.standard_normal(lam)
        W[np.argsort(zs)[:mu]] += wb
    return W / reps


# ------------------------------------------------------------------ the algorithm
def run_a1y(run, cat=False, roles=False, b1=None, b3=None, restart=False, b8=False, b6=False,
            swarm=True, es=True, share="fixed", h1=False, e2=False, h2=False, e1=False, e1sw=False,
            e3=False, e4=False, h1_ffe=1.0, h2_at=0.75, h2_cap=0.05, **kw):
    task, d, rng, B = run.task, run.task.d, run.rng, run.B
    rng_x = np.random.default_rng(run.rng.bit_generator.jumped())      # new mechanisms only
    meta = task_meta(task)
    if e4:
        ES, inst = None, [SmallES(meta, rng_x) for _ in range(4)]
    else:
        ES = (MixedES3(meta, rng) if cat else r2.PlainES(d, rng)) if es else None
        inst = None
    numix = np.array([i for i, (k, _) in enumerate(meta) if k != "cat"], int)
    NSTART = {0: 27, 1: 12, 2: 6}
    NPROBE = {0: 3, 1: 1, 2: 0}
    K = 0 if (e4 or not swarm) else ((20 if es else 26) if roles else (26 if (share == "adaptive" or not es) else 6))
    pos = rng.random((K, d)); vel = (rng.random((K, d)) - 0.5) * 0.2
    pbx = pos.copy(); pbs = [(-1, np.inf)] * K
    gbx, gbs = None, (-1, np.inf)
    start, gen, offset = 0, 0, 0
    window, down, hist, trust, gate = [], [], [], 1.0, False
    best_full, stall, boost = np.inf, 0, 0
    compass = Compass(meta) if b8 else None
    model = ModelParticle(meta) if b6 else None
    xv, wv = None, 0.0
    share_es = 0.5
    tau_cur, endgame_started = None, False
    arch_X, arch_v = [], []
    info = run.info
    info.update(tau_log=[], start_log=[], gen_log=[], restart_log=[], b8_log=[], b6_log=[],
                h1_log=[], h2_log=[], e1_log=[], e4_log=[])
    while True:
        endgame = bool(h2 and ES is not None and gbx is not None and run.cost >= h2_at * B)
        if endgame:                                                       # H2: finisher around the incumbent
            ES.recentre(gbx, first=not endgame_started, cap=h2_cap)
            if not endgame_started:
                info["h2_log"].append(round(run.cost, 2))
            endgame_started = True
        if h1 and ES is not None:                                         # H1: ES inner loop at the start level
            lam = 4 + int(3 * math.log(d))
            g_in = int(h1_ffe / task.costs[start] + 1e-9) // lam
            for _ in range(g_in):
                Xi = ES.sample(lam, rng_x)
                vi = run.eval(Xi, start)
                if e2 and tau_cur is not None:
                    ES.update_weighted(Xi, pem_weights(vi, math.sin(math.pi * tau_cur / 2), lam // 2, rng_x))
                else:
                    ES.update(Xi[np.argsort(vi)[: lam // 2]])
            info["h1_log"].append((round(run.cost, 2), int(start), int(g_in), int(lam)))
        n0 = NSTART[start]
        n_rand = 1
        if boost > 0:
            n_rand = max(1, int(round(0.25 * n0))); boost -= 1
        slots = n0 - n_rand
        if e4:
            kk, n_es = 0, 0
        elif endgame:
            n_es = int(round(slots * 0.85)); kk = min(K, slots - n_es); n_es = slots - kk
        elif roles:
            share = (0.25 + 0.5 * min(1.0, run.cost / B)) if (es and swarm) else (1.0 if es else 0.0)
            n_es = int(round(slots * share)); kk = min(K, slots - n_es); n_es = slots - kk
        elif share == "adaptive" and es and swarm:
            n_es = int(round(slots * share_es)); kk = min(K, slots - n_es); n_es = slots - kk
        else:
            kk = (min(K, slots) if es else slots) if swarm else 0
            n_es = slots - kk
        use_v = model is not None and xv is not None and wv > 0
        rot = e1sw and ES is not None and getattr(ES, "full", None) is not None and len(numix) >= 2
        pcx = None
        if e3 and ES is not None and getattr(ES, "path", None) is not None and ES.path() is not None and len(numix):
            pcx = np.zeros(d); pcx[ES.num] = ES.sigma() * ES.path()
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
            r1, r2_ = rng.random(d), rng.random(d)
            soc = att - pos[i]
            if use_v:
                soc = (1 - wv / 2) * soc + (wv / 2) * (xv - pos[i])
            if not rot and pcx is None:                                   # round-2 rule, unchanged
                vel[i] = np.clip(0.729 * vel[i] + 1.494 * r1 * (pbx[i] - pos[i]) + 1.494 * r2_ * soc, -0.3, 0.3)
            else:
                tp = 1.494 * r1 * (pbx[i] - pos[i]); ts = 1.494 * r2_ * soc
                if rot and rng_x.random() < 0.5:                         # E1 swarm half: ACoS rotation
                    Bm, nm = ES.full.B, ES.num
                    dp, dsoc = (pbx[i] - pos[i])[nm], soc[nm]
                    tp[nm] = 1.494 * (Bm @ (r1[nm] * (Bm.T @ dp)))
                    ts[nm] = 1.494 * (Bm @ (r2_[nm] * (Bm.T @ dsoc)))
                v_new = 0.729 * vel[i] + tp + ts
                if pcx is not None:                                       # E3: compass
                    v_new = v_new + rng_x.random(d) * pcx
                vel[i] = np.clip(v_new, -0.3, 0.3)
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
        lam_k = 0
        if e4:
            lam_k = max(2, int(math.ceil(slots / len(inst))))
            for k_, I in enumerate(inst):
                for x in I.sample(lam_k, rng_x):
                    cands.append(x); src.append(-10 - k_)
        for _ in range(n_rand):
            cands.append(rng.random(d)); src.append(-2)
        C = np.array(cands); n = len(C)
        lev_r = np.full(n, start); val = np.full(n, np.inf); key = np.full(n, np.inf)
        alive, lev, levvals, prev = np.arange(n), start, {}, None
        probes, gpairs = np.array([], int), []
        while True:
            v = run.eval(C[alive], lev)
            if prev is not None and lev == start + 1:
                gpairs = [(j, prev[j], float(x)) for j, x in zip(alive, v)]
                if len(probes):
                    vp = run.eval(C[probes], lev)
                    val[probes] = vp; lev_r[probes] = lev; key[probes] = vp
                    gpairs += [(j, prev[j], float(x)) for j, x in zip(probes, vp)]
                window.extend((a, b) for _, a, b in gpairs)
            val[alive] = v; lev_r[alive] = lev; key[alive] = v; levvals[lev] = (alive.copy(), v.copy())
            if lev == NLEV - 1:
                break
            score = v
            if lev == start:
                if b1 == "new" and start > 0:
                    m = min(4 if start == 1 else 2, len(alive))
                    dp_ = rng.choice(alive, size=m, replace=False)
                    vd = run.eval(C[dp_], start - 1)
                    down.extend(zip(vd.tolist(), val[dp_].tolist()))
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
        if restart and stall >= 3:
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
            if e1:                                                         # E1: fit the shape for the next race
                arch_X.append(C[ia]); arch_v.append(va)
                kfit = ES.fit_shape(np.vstack(arch_X), np.concatenate(arch_v))
                if kfit is not None:
                    Dv = ES.full.Dv
                    info["e1_log"].append((round(run.cost, 2), int(kfit), round(float(Dv.max() / Dv.min()) ** 2, 2)))
        if e4:                                                             # E4: update each instance, then talk
            srcs = np.array(src)
            for k_, I in enumerate(inst):
                idx = np.where(srcs == -10 - k_)[0]
                o = idx[np.lexsort((key[idx], -lev_r[idx]))]
                I.update(C[o[: max(1, len(idx) // 2)]])
            for I in inst:
                I.communicate(gbx)
            info["e4_log"].append((round(run.cost, 2), int(lam_k), [round(I.sigma(), 4) for I in inst]))
        if share == "adaptive" and ES is not None and K:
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
                tau_cur = tau
                if tau < 0.3 and start < 2:
                    start += 1; moved = True
        elif b1 == "new":
            window = window[-36:]
            if len(window) >= 12:
                tau = _tau(window); se = se_tau(len(window))
                trust = min(1.0, max(0.0, tau)); gate = tau - se > 0.3
                tau_cur = tau
                info["tau_log"].append((round(run.cost, 2), start, round(tau, 3), round(se, 3)))
                if tau + se < 0.3 and start < 2:
                    start += 1; moved = True
            if not moved and start > 0:
                down = down[-24:]
                if len(down) >= 12 and _tau(down) - se_tau(len(down)) > 0.5:
                    start -= 1; moved = True
        if moved:
            window, down, hist = [], [], []
            tau_cur = None; arch_X, arch_v = [], []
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


CORE2 = dict(r2.CORE2)
METHODS3 = {
    "R2b core (round-3 code)": (run_a1y, dict(CORE2)),
    "R2b core +H1": (run_a1y, {**CORE2, "h1": True}),
    "R2b core +H1 strong": (run_a1y, {**CORE2, "h1": True, "h1_ffe": 2.0}),
    "R2b core +H1+E2": (run_a1y, {**CORE2, "h1": True, "e2": True}),
    "R2b core +H2": (run_a1y, {**CORE2, "h2": True}),
    "R2b core +E1": (run_a1y, {**CORE2, "e1": True, "e1sw": True}),
    "R2b core +E1 ES only": (run_a1y, {**CORE2, "e1": True}),
    "R2b core +E3": (run_a1y, {**CORE2, "e3": True}),
    "R2b core +E1+E3": (run_a1y, {**CORE2, "e1": True, "e1sw": True, "e3": True}),
    "E4 swarm of small ES": (run_a1y, {**CORE2, "e4": True}),
    "R2b core +H2 at 60%": (run_a1y, {**CORE2, "h2": True, "h2_at": 0.60}),
    "R2b core +H2 at 85%": (run_a1y, {**CORE2, "h2": True, "h2_at": 0.85}),
    "R2b core +H2 cap 0.03": (run_a1y, {**CORE2, "h2": True, "h2_cap": 0.03}),
    "R2b core +H2 cap 0.1": (run_a1y, {**CORE2, "h2": True, "h2_cap": 0.10}),
}
ALL3 = dict(r2.ALL_METHODS); ALL3.update(METHODS3)


def run_one3(method, task_label, seed, B, data_path, tmpdir):
    task = _make_task_safe(task_label, data_path)
    fn, kw = ALL3[method]
    tidx = list(bp.TASK_SPECS).index(task_label)
    run = Run(task, B, seed=1000 * seed + tidx)
    t0 = time.process_time(); w0 = time.perf_counter()
    err = None
    try:
        fn(run, seed=seed, tmpdir=os.path.join(tmpdir, f"{method}_{task_label}_{seed}".replace(" ", "_").replace("+", "p")), **kw)
    except Budget:
        pass
    except Exception as e:
        import traceback
        err = f"{type(e).__name__}: {e} | {traceback.format_exc()[-600:]}"
    return dict(method=method, task=task_label, seed=seed, B=B, rows=np.array(run.rows), info=run.info, err=err,
                eval_time=run.eval_time, wall=time.perf_counter() - w0, cpu=time.process_time() - t0)


def run_job3(a):
    return run_one3(*a)
