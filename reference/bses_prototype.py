
"""BSES prototype (first look only). Plain NumPy; not the final implementation.

Tasks: MFHartmann (re-implemented from mf-prior-bench's source) and YAHPO Gym surrogates.
Cost of one evaluation = fidelity / max fidelity. Budget B in full-fidelity equivalents.
Four fidelity levels with eta = 3 (max/27, max/9, max/3, max).
"""
import math, time, os
import numpy as np
from scipy.stats import kendalltau

ETA, NLEV = 3, 4

def reflect(X):
    X = np.mod(X, 2.0)
    return np.where(X > 1.0, 2.0 - X, X)

# ------------------------------------------------------------------ tasks
class MFHTask:
    ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
    A3 = np.array([[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]])
    P3 = np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]], float)
    A6 = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
    P6 = np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                   [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]], float)
    def __init__(self, dims, bias, noise, label):
        self.name, self.d, self.bias, self.noise = label, dims, bias, noise
        self.A = self.A3 if dims == 3 else self.A6
        self.P = self.P3 if dims == 3 else self.P6
        self.zmax = 100
        self.levels = [4, 11, 33, 100]
        self.costs = [z / 100 for z in self.levels]
        self.fstar = -3.86278 if dims == 3 else -3.32237
        self.seed = 1337
    def evaluate(self, X, level):
        z = self.levels[level]
        s = math.log(z) / math.log(self.zmax)
        alpha_p = self.ALPHA - self.bias * (1 - s)
        out = np.empty(len(X))
        for i, x in enumerate(X):
            inner = np.sum(self.A * (x[None, :] - 1e-4 * self.P) ** 2, axis=-1)
            H = -np.sum(alpha_p * np.exp(-inner))
            Xs = tuple(float(v) for v in x)
            rng = np.random.default_rng(seed=abs(self.seed * z * hash(Xs)))
            out[i] = H + abs(rng.normal()) * self.noise * (1 - s)
        return out

class YahpoTask:
    def __init__(self, scenario, instance, target, maximize, label, data_path):
        self.name, self.scenario, self.instance = label, scenario, instance
        self.target, self.maximize, self.data_path = target, maximize, data_path
        import warnings; warnings.filterwarnings("ignore")
        from yahpo_gym import local_config, BenchmarkSet
        local_config.init_config(); local_config.set_data_path(data_path)
        b = BenchmarkSet(scenario); b.set_instance(instance)
        self.b = b
        self.cs = b.get_opt_space(drop_fidelity_params=True)
        self.fid_name = b.config.fidelity_params[0]
        fhp = b.get_opt_space().get_hyperparameter(self.fid_name)
        lo, hi = fhp.lower, fhp.upper
        raw = [hi / 27, hi / 9, hi / 3, hi]
        if type(fhp).__name__.startswith("UniformInteger"):
            self.levels = [int(max(lo, round(r))) for r in raw]
        else:
            self.levels = [float(max(lo, r)) for r in raw]
        self.costs = [l / hi for l in self.levels]
        hps = self.cs.get_hyperparameters()
        self.hps = [h for h in hps if type(h).__name__ != "Constant"]
        self.consts = {h.name: h.value for h in hps if type(h).__name__ == "Constant"}
        self.d = len(self.hps)
        self.fstar = None
    def decode(self, u):
        from ConfigSpace.util import deactivate_inactive_hyperparameters
        cfg = dict(self.consts)
        for h, x in zip(self.hps, u):
            t = type(h).__name__
            if t == "CategoricalHyperparameter":
                ch = h.choices; cfg[h.name] = ch[min(int(x * len(ch)), len(ch) - 1)]
            elif t == "OrdinalHyperparameter":
                sq = h.sequence; cfg[h.name] = sq[min(int(x * len(sq)), len(sq) - 1)]
            else:
                if h.log:
                    v = math.exp(math.log(h.lower) + x * (math.log(h.upper) - math.log(h.lower)))
                else:
                    v = h.lower + x * (h.upper - h.lower)
                if t == "UniformIntegerHyperparameter":
                    cfg[h.name] = int(min(max(round(v), h.lower), h.upper))
                else:
                    cfg[h.name] = float(min(max(v, h.lower), h.upper))
        return deactivate_inactive_hyperparameters(cfg, self.cs).get_dictionary()
    def evaluate(self, X, level):
        f = self.levels[level]
        cfgs = []
        for u in X:
            c = self.decode(u); c[self.fid_name] = f; cfgs.append(c)
        res = self.b.objective_function(cfgs, multithread=False)
        v = np.array([r[self.target] for r in res], float)
        return 100.0 - v if self.maximize else v

TASK_SPECS = {
    "mfh3_good": ("mfh", 3, 2.5, 2.0), "mfh3_terrible": ("mfh", 3, 4.0, 5.0),
    "mfh6_good": ("mfh", 6, 2.5, 2.0), "mfh6_terrible": ("mfh", 6, 4.0, 5.0),
    "iaml_xgboost_40981": ("yahpo", "iaml_xgboost", "40981", "mmce", False),
    "iaml_super_1489": ("yahpo", "iaml_super", "1489", "mmce", False),
    "nb301_cifar10": ("yahpo", "nb301", "CIFAR10", "val_accuracy", True),
}
_TASK_CACHE = {}
def make_task(label, data_path):
    if label not in _TASK_CACHE:
        s = TASK_SPECS[label]
        _TASK_CACHE[label] = MFHTask(s[1], s[2], s[3], label) if s[0] == "mfh" else YahpoTask(s[1], s[2], s[3], s[4], label, data_path)
    return _TASK_CACHE[label]

# ------------------------------------------------------------------ ledger
class Budget(Exception):
    pass

class Run:
    def __init__(self, task, B, seed):
        self.task, self.B = task, B
        self.rng = np.random.default_rng(seed)
        self.cost, self.eval_time = 0.0, 0.0
        self.rows = []      # (cumulative cost after the evaluation, level, value)
        self.info = {}
    def eval(self, X, level):
        X = np.atleast_2d(X)
        if self.cost >= self.B:
            raise Budget
        t = time.perf_counter(); v = self.task.evaluate(X, level); self.eval_time += time.perf_counter() - t
        c = self.task.costs[level]
        for i in range(len(X)):
            self.cost += c
            self.rows.append((self.cost, level, float(v[i])))
        return v

# ------------------------------------------------------------------ baselines
def run_rs(run, **kw):
    while True:
        run.eval(run.rng.random((1, run.task.d)), NLEV - 1)

def run_hb(run, **kw):
    d = run.task.d
    while True:
        for s in range(NLEV - 1, -1, -1):
            n = math.ceil(NLEV / (s + 1) * ETA ** s)
            lev = NLEV - 1 - s
            X = run.rng.random((n, d))
            while True:
                v = run.eval(X, lev)
                if lev == NLEV - 1:
                    break
                X = X[np.argsort(v)[:max(1, len(X) // ETA)]]; lev += 1

def run_dehb(run, seed=0, tmpdir="/tmp", **kw):
    from dehb import DEHB
    import ConfigSpace as CS
    from loguru import logger
    logger.remove()
    d = run.task.d
    cs = CS.ConfigurationSpace(seed=int(seed))
    cs.add_hyperparameters([CS.UniformFloatHyperparameter(f"x{i}", 0.0, 1.0) for i in range(d)])
    opt = DEHB(cs=cs, f=None, dimensions=d, min_fidelity=1 / 27, max_fidelity=1.0, eta=3,
               n_workers=1, seed=int(seed), output_path=tmpdir, save_freq="end", log_level="ERROR")
    while True:
        job = opt.ask()
        cfg = job["config"]
        x = np.asarray(cfg, float) if isinstance(cfg, np.ndarray) else np.array([cfg[f"x{i}"] for i in range(d)])
        lev = int(round(math.log(job["fidelity"] * 27) / math.log(3)))
        lev = min(max(lev, 0), NLEV - 1)
        v = run.eval(x[None, :], lev)[0]
        opt.tell(job, {"fitness": float(v), "cost": float(run.task.costs[lev])})

# ------------------------------------------------------------------ ES part (separable CMA-type)
class SepES:
    def __init__(self, d, m0, sigma0, D2=None):
        self.d = d; self.m = np.array(m0, float); self.sigma = float(sigma0)
        self.D2 = np.ones(d) if D2 is None else np.array(D2, float)
        self.ps = np.zeros(d)
        self.chiN = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        self._clamp()
    @staticmethod
    def weights(mu):
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
        return w, 1.0 / float(np.sum(w ** 2))
    def sample(self, n, rng):
        return reflect(self.m + self.sigma * np.sqrt(self.D2) * rng.standard_normal((n, self.d)))
    def steps(self, X):
        Y = (X - self.m) / self.sigma
        nz = np.linalg.norm(Y / np.sqrt(self.D2), axis=1)
        cap = math.sqrt(self.d) + 2.0                       # length cap, as for injected solutions
        return Y * np.minimum(1.0, cap / np.maximum(nz, 1e-12))[:, None]
    def update_mean_sigma(self, Xsel):                       # Xsel ranked best first
        w, mueff = self.weights(len(Xsel))
        Y = self.steps(Xsel); yw = w @ Y
        self.m = np.clip(self.m + self.sigma * yw, 0.0, 1.0)
        cs = (mueff + 2) / (self.d + mueff + 5)
        ds = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (self.d + 1)) - 1) + cs
        self.ps = (1 - cs) * self.ps + math.sqrt(cs * (2 - cs) * mueff) * (yw / np.sqrt(self.D2))
        self.sigma = float(np.clip(self.sigma * math.exp((cs / ds) * (np.linalg.norm(self.ps) / self.chiN - 1)), 1e-3, 0.6))
        return Y, w, mueff
    def update_shape_rankmu(self, Y, w, mueff):            # standard sep-CMA rank-mu update of the diagonal
        d = self.d
        cmu = min(1.0, (d + 2) / 3 * 2 * (0.25 + mueff + 1 / mueff - 2) / ((d + 2) ** 2 + mueff))
        self.D2 = (1 - cmu) * self.D2 + cmu * (w @ (Y ** 2)); self._clamp()
    def shape_from_cheap(self, Xc, vc, rate):              # B3: shape only (geometric mean of D2 kept)
        d = self.d
        if rate <= 0 or len(Xc) == 0:
            return False
        Z = (Xc - self.m) / (self.sigma * np.sqrt(self.D2))
        inside = np.linalg.norm(Z, axis=1) <= math.sqrt(d) + 2
        n = int(inside.sum())
        if n < max(2 * d, 10):
            return False
        Xs, vs = Xc[inside], vc[inside]
        k = n // 2
        w, _ = self.weights(k)
        T = Xs[np.argsort(vs)[:k]]
        mt = w @ T
        S = w @ ((T - mt) ** 2) + 1e-12
        logS = np.log(S); logS -= logS.mean()
        logD = np.log(self.D2); g = logD.mean()
        self.D2 = np.exp(g + (1 - rate) * (logD - g) + rate * logS); self._clamp()
        return True
    def _clamp(self):
        logD = np.log(self.D2); g = logD.mean()
        self.D2 = np.exp(g + np.clip(logD - g, -4, 4))

def _tau(pairs):
    a, b = zip(*pairs)
    t = kendalltau(a, b).statistic
    return 0.0 if t is None or not np.isfinite(t) else float(t)

def _better(s1, s2):    # lexicographic: higher level, then lower value
    return s1[0] > s2[0] or (s1[0] == s2[0] and s1[1] < s2[1])

# ------------------------------------------------------------------ A1: race-in-generation
def run_a1(run, B1=False, B3=False, swarm=True, es=True, **kw):
    d, rng = run.task.d, run.rng
    ES = SepES(d, rng.random(d), 0.3)
    NSTART = {0: 27, 1: 12, 2: 6}
    K = (6 if es else 26) if swarm else 0
    pos = rng.random((K, d)); vel = (rng.random((K, d)) - 0.5) * 0.2
    pbx = pos.copy(); pbs = [(-1, np.inf)] * K
    gbx, gbs = None, (-1, np.inf)
    start, window, hist, trust, gen = 0, [], [], 1.0, 0
    run.info.update(tau_log=[], start_log=[])
    while True:
        n0 = NSTART[start]
        kk = (min(K, n0 - 1) if es else n0 - 1) if swarm else 0
        cands, src = [], []
        for q in range(kk):
            i = (gen * kk + q) % K
            att = gbx if gbx is not None else pbx[i]
            r1, r2 = rng.random(d), rng.random(d)
            vel[i] = np.clip(0.729 * vel[i] + 1.494 * r1 * (pbx[i] - pos[i]) + 1.494 * r2 * (att - pos[i]), -0.3, 0.3)
            pos[i] = reflect(pos[i] + vel[i])
            cands.append(pos[i].copy()); src.append(i)
        n_es = n0 - 1 - len(cands)
        if n_es > 0:
            for x in ES.sample(n_es, rng):
                cands.append(x); src.append(-1)
        cands.append(rng.random(d)); src.append(-2)          # random share (C9)
        C = np.array(cands)
        lev_r = np.full(len(C), start); val = np.full(len(C), np.inf)
        alive, lev, levvals, prev = np.arange(len(C)), start, {}, None
        while True:
            v = run.eval(C[alive], lev)
            if prev is not None and lev == start + 1:
                window.extend((prev[j], v[q]) for q, j in enumerate(alive))
            val[alive] = v; lev_r[alive] = lev; levvals[lev] = (alive.copy(), v.copy())
            if lev == NLEV - 1:
                break
            prev = dict(zip(alive, v))
            alive = alive[np.argsort(v)[:max(1, len(alive) // ETA)]]; lev += 1
        for j in range(len(C)):
            sc = (int(lev_r[j]), float(val[j]))
            if _better(sc, gbs):
                gbs, gbx = sc, C[j].copy()
            if src[j] >= 0 and _better(sc, pbs[src[j]]):
                pbs[src[j]] = sc; pbx[src[j]] = C[j].copy()
        if es:
            if B3:
                idx2, v2 = levvals[2]
                order = idx2[np.argsort(v2)]
                ES.update_mean_sigma(C[order])                 # centre from expensive evidence only
                ia, va = levvals[start]
                hist.append((C[ia], va)); hist = hist[-3:]
                Xc = np.vstack([h[0] for h in hist]); vc = np.concatenate([h[1] for h in hist])
                ES.shape_from_cheap(Xc, vc, 0.3 * trust)       # shape from cheap evidence
            else:
                order = np.lexsort((val, -lev_r))[:len(C) // 2]
                Y, w, mueff = ES.update_mean_sigma(C[order])
                ES.update_shape_rankmu(Y, w, mueff)
        if B1:
            window = window[-30:]
            if len(window) >= 9:
                tau = _tau(window); run.info["tau_log"].append((round(run.cost, 2), start, round(tau, 3)))
                trust = min(1.0, max(0.0, tau))
                if tau < 0.3 and start < 2:
                    start += 1; window, hist = [], []
                    run.info["start_log"].append((round(run.cost, 2), start))
        gen += 1

# ------------------------------------------------------------------ A2: scouts and settlers
def run_a2(run, B1=False, B3=False, **kw):
    d, rng, B = run.task.d, run.rng, run.B
    Ns, share = 10, 0.35
    pos = rng.random((Ns, d)); vel = (rng.random((Ns, d)) - 0.5) * 0.2
    pbx = pos.copy(); pbv = np.full(Ns, np.inf)
    slev, settler, scost, tcost = 0, None, 0.0, 0.0
    archive, pairs, trust = [], [], 1.0
    lam = max(6, 4 + int(3 * math.log(d)))
    run.info.update(tau_log=[], start_log=[])
    while True:
        if settler is None and run.cost >= 0.15 * B:        # hand-over: start the settlers in the best scout region
            A = [a for a in archive if a[2] == slev]
            X = np.array([a[0] for a in A]); v = np.array([a[1] for a in A])
            top = np.argsort(v)[:max(3, len(v) // 4)]
            sd = X[top].std(axis=0) + 1e-3; g = math.exp(float(np.mean(np.log(sd))))
            settler = SepES(d, X[top[0]], float(np.clip(g, 0.05, 0.3)), (sd / g) ** 2)
        scout_turn = settler is None or scost < share * (scost + tcost)
        if scout_turn:
            if settler is not None:
                sc = np.sqrt(settler.D2); sc = np.clip(sc / math.exp(float(np.mean(np.log(sc)))), 0.2, 3.0)
            else:
                sc = np.ones(d)
            for i in range(Ns):
                nb = [(i - 1) % Ns, i, (i + 1) % Ns]
                lb = nb[int(np.argmin(pbv[nb]))]
                r1, r2 = rng.random(d), rng.random(d)
                vel[i] = np.clip(0.729 * vel[i] + 1.494 * r1 * sc * (pbx[i] - pos[i]) + 1.494 * r2 * sc * (pbx[lb] - pos[i]), -0.3, 0.3)
                pos[i] = reflect(pos[i] + vel[i])
            Xs = np.vstack([pos, rng.random((1, d))])         # + random share (C9)
            c0 = run.cost; v = run.eval(Xs, slev); scost += run.cost - c0
            better = v[:Ns] < pbv
            pbv[better] = v[:Ns][better]; pbx[better] = pos[better]
            archive.extend((Xs[j].copy(), float(v[j]), slev) for j in range(len(Xs))); archive = archive[-300:]
        else:
            c0 = run.cost
            X = settler.sample(lam, rng)
            v2 = run.eval(X, 2)
            order = np.argsort(v2)
            run.eval(X[order[:1]], 3)                        # the generation's best goes to full fidelity
            extra = []
            if B1:                                           # shadow evaluations at the scout level
                vs = run.eval(X, slev)
                extra = list(zip(X, vs))
                pairs.extend(zip(vs, v2)); pairs = pairs[-30:]
                if len(pairs) >= 9:
                    tau = _tau(pairs); run.info["tau_log"].append((round(run.cost, 2), slev, round(tau, 3)))
                    trust = min(1.0, max(0.0, tau))
                    if tau < 0.3 and slev < 1:
                        slev += 1; pairs = []; pbv[:] = np.inf
                        run.info["start_log"].append((round(run.cost, 2), slev))
            Y, w, mueff = settler.update_mean_sigma(X[order[:lam // 2]])   # centre from expensive evidence
            if B3:
                Xp = settler.sample(2 * lam, rng)
                vp = run.eval(Xp, slev)                      # cheap probes around the settlers
                pool = [(a[0], a[1]) for a in archive if a[2] == slev] + list(zip(Xp, vp)) + extra
                settler.shape_from_cheap(np.array([p[0] for p in pool]), np.array([p[1] for p in pool]), 0.3 * trust)
            else:
                settler.update_shape_rankmu(Y, w, mueff)
            tcost += run.cost - c0

METHODS = {
    "RS": (run_rs, {}), "HB": (run_hb, {}), "DEHB": (run_dehb, {}),
    "A1": (run_a1, {}), "A1+B1": (run_a1, {"B1": True}), "A1+B3": (run_a1, {"B3": True}),
    "A1+B1+B3": (run_a1, {"B1": True, "B3": True}),
    "A1 no swarm": (run_a1, {"swarm": False}), "A1 no ES": (run_a1, {"es": False}),
    "A2": (run_a2, {}), "A2+B1": (run_a2, {"B1": True}), "A2+B3": (run_a2, {"B3": True}),
    "A2+B1+B3": (run_a2, {"B1": True, "B3": True}),
}

def run_one(method, task_label, seed, B, data_path, tmpdir):
    task = make_task(task_label, data_path)
    fn, kw = METHODS[method]
    tidx = list(TASK_SPECS).index(task_label)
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
