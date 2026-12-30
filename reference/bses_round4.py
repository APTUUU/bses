"""BSES prototype, round 4: H4, a faster B1 that can reach full fidelity (first look; plain NumPy).

run_a1z is round 3's run_a1y with three new B1 switches, made by exact text patches of its source.
With the new switches off it is the same algorithm as "R2b core +H2" and gives the same runs.
New random numbers come from the separate stream rng_x, as in round 3.
  b1_fast  B1 raises the start level once tau < 0.3 over the last 9 or more pairs (window 30), as round 1's B1 did,
           instead of tau + SE < 0.3 over 12 or more pairs (window 36). Probes and the way back down stay as in the new B1.
  b1_cap   highest start level B1 may reach: 2 (as before) or 3 (= full fidelity). At start level 3 a generation
           evaluates 4 candidates at full fidelity, and 2 of them also at level 2, so that B1 can come back down
           when level 2 agrees with full fidelity (tau - SE > 0.5 over 12 or more pairs, as the new B1's way down).
  b1_full  full-fidelity check: after each race, one random candidate that stayed at the start level is also
           evaluated at full fidelity (1 FFE). Its pair and the pairs of the race's candidates that reached full
           fidelity give tau between the start level and full fidelity (window 30); B1 also raises the start
           level once that tau < 0.3 over 9 or more pairs.
YahpoTask4: scenarios with a second fidelity parameter (rbv2: repl) keep it at its maximum.
"""
import math, os, time, fcntl
import numpy as np
from scipy.stats import rankdata, norm
import bses_prototype as bp
import bses_round2 as r2
import bses_round3 as r3
from bses_prototype import Run, Budget, reflect, SepES, ETA, NLEV, _better, _tau
from bses_round2 import MixedES, Compass, ModelParticle, task_meta, se_tau, _make_task_safe
from bses_round3 import SepES3, rotation, FullCMA, MixedES3, SmallES, pem_weights, HOLDOUT_TASKS

NEW4_SPECS = {'lcbench_3945': ('lcbench', '3945', 'val_accuracy', True), 'lcbench_7593': ('lcbench', '7593', 'val_accuracy', True), 'lcbench_34539': ('lcbench', '34539', 'val_accuracy', True), 'lcbench_126025': ('lcbench', '126025', 'val_accuracy', True), 'lcbench_126026': ('lcbench', '126026', 'val_accuracy', True), 'lcbench_126029': ('lcbench', '126029', 'val_accuracy', True), 'rbv2_xgboost_16': ('rbv2_xgboost', '16', 'acc', True), 'rbv2_xgboost_40923': ('rbv2_xgboost', '40923', 'acc', True), 'rbv2_ranger_4135': ('rbv2_ranger', '4135', 'acc', True), 'rbv2_ranger_4134': ('rbv2_ranger', '4134', 'acc', True), 'rbv2_svm_1220': ('rbv2_svm', '1220', 'acc', True), 'rbv2_svm_40978': ('rbv2_svm', '40978', 'acc', True)}
for _k, _v in NEW4_SPECS.items():                     # appended: earlier task indices and seeds are unchanged
    bp.TASK_SPECS.setdefault(_k, ("yahpo",) + _v)
NEW4_TASKS = list(NEW4_SPECS)


class YahpoTask4(bp.YahpoTask):
    """The first fidelity parameter is the fidelity; any other fidelity parameter is fixed at its maximum."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        full = self.b.get_opt_space()
        self.fixed = {n: full.get_hyperparameter(n).upper for n in self.b.config.fidelity_params[1:]}
    def evaluate(self, X, level):
        f = self.levels[level]
        cfgs = []
        for u in X:
            c = self.decode(u); c[self.fid_name] = f; c.update(self.fixed); cfgs.append(c)
        res = self.b.objective_function(cfgs, multithread=False)
        v = np.array([r[self.target] for r in res], float)
        return 100.0 - v if self.maximize else v


def make_task4(label, data_path):
    if label in bp._TASK_CACHE:
        return bp._TASK_CACHE[label]
    if label not in NEW4_SPECS:
        return _make_task_safe(label, data_path)
    sc, inst, tg, mx = NEW4_SPECS[label]
    lock = os.path.join(data_path, ".init.lock")
    for attempt in range(6):
        try:
            with open(lock, "w") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    bp._TASK_CACHE[label] = YahpoTask4(sc, inst, tg, mx, label, data_path)
                    return bp._TASK_CACHE[label]
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(1.0 + attempt)


def run_a1z(run, cat=False, roles=False, b1=None, b3=None, restart=False, b8=False, b6=False,
            swarm=True, es=True, share="fixed", h1=False, e2=False, h2=False, e1=False, e1sw=False,
            e3=False, e4=False, h1_ffe=1.0, h2_at=0.75, h2_cap=0.05,
            b1_fast=False, b1_cap=2, b1_full=False, **kw):
    task, d, rng, B = run.task, run.task.d, run.rng, run.B
    rng_x = np.random.default_rng(run.rng.bit_generator.jumped())      # new mechanisms only
    meta = task_meta(task)
    if e4:
        ES, inst = None, [SmallES(meta, rng_x) for _ in range(4)]
    else:
        ES = (MixedES3(meta, rng) if cat else r2.PlainES(d, rng)) if es else None
        inst = None
    numix = np.array([i for i, (k, _) in enumerate(meta) if k != "cat"], int)
    NSTART = {0: 27, 1: 12, 2: 6, 3: 4}                               # H4: 4 candidates per generation at full fidelity
    NPROBE = {0: 3, 1: 1, 2: 0, 3: 0}
    K = 0 if (e4 or not swarm) else ((20 if es else 26) if roles else (26 if (share == "adaptive" or not es) else 6))
    pos = rng.random((K, d)); vel = (rng.random((K, d)) - 0.5) * 0.2
    pbx = pos.copy(); pbs = [(-1, np.inf)] * K
    gbx, gbs = None, (-1, np.inf)
    start, gen, offset = 0, 0, 0
    window, down, hist, trust, gate = [], [], [], 1.0, False
    fwin = []                                                          # H4: (start level, full fidelity) pairs
    best_full, stall, boost = np.inf, 0, 0
    compass = Compass(meta) if b8 else None
    model = ModelParticle(meta) if b6 else None
    xv, wv = None, 0.0
    share_es = 0.5
    tau_cur, endgame_started = None, False
    arch_X, arch_v = [], []
    info = run.info
    info.update(tau_log=[], start_log=[], gen_log=[], restart_log=[], b8_log=[], b6_log=[],
                h1_log=[], h2_log=[], e1_log=[], e4_log=[], full_log=[])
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
                if start == NLEV - 1 and b1 == "new":                     # H4: way back down from full fidelity
                    dp_ = rng_x.choice(alive, size=min(2, len(alive)), replace=False)
                    vd = run.eval(C[dp_], start - 1)
                    down.extend(zip(vd.tolist(), val[dp_].tolist()))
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
        if b1_full and b1 == "new" and start < NLEV - 1:                 # H4: full-fidelity check
            ia0, va0 = levvals[start]
            rest = ia0[lev_r[ia0] == start]
            if len(rest):
                jp = int(rng_x.choice(rest))
                vf = run.eval(C[[jp]], NLEV - 1)
                val[jp] = vf[0]; lev_r[jp] = NLEV - 1; key[jp] = vf[0]
            sv = dict(zip(ia0.tolist(), va0.tolist()))
            fwin.extend((sv[j], float(val[j])) for j in range(n) if lev_r[j] == NLEV - 1 and j in sv)
            fwin = fwin[-30:]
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
            window = window[-(30 if b1_fast else 36):]
            if len(window) >= (9 if b1_fast else 12):
                tau = _tau(window); se = se_tau(len(window))
                trust = min(1.0, max(0.0, tau)); gate = tau - se > 0.3
                tau_cur = tau
                info["tau_log"].append((round(run.cost, 2), start, round(tau, 3), round(se, 3)))
                if (tau < 0.3 if b1_fast else tau + se < 0.3) and start < b1_cap:
                    start += 1; moved = True
            if b1_full and not moved and start < b1_cap and len(fwin) >= 9:
                tf = _tau(fwin)
                info["full_log"].append((round(run.cost, 2), start, round(tf, 3)))
                if tf < 0.3:
                    start += 1; moved = True
            if not moved and start > 0:
                down = down[-24:]
                if len(down) >= 12 and _tau(down) - se_tau(len(down)) > 0.5:
                    start -= 1; moved = True
        if moved:
            window, down, hist, fwin = [], [], [], []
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
H2 = {**CORE2, "h2": True}
METHODS4 = {
    "R2b core +H2 (round-4 code)": (run_a1z, dict(H2)),
    "H4a fast B1": (run_a1z, {**H2, "b1_fast": True}),
    "H4b fast B1 to full": (run_a1z, {**H2, "b1_fast": True, "b1_cap": 3}),
    "H4c fast B1 to full + full check": (run_a1z, {**H2, "b1_fast": True, "b1_cap": 3, "b1_full": True}),
    "H4d B1 to full": (run_a1z, {**H2, "b1_cap": 3}),
}
ALL4 = dict(r3.ALL3); ALL4.update(METHODS4)


def run_one4(method, task_label, seed, B, data_path, tmpdir):
    task = make_task4(task_label, data_path)
    fn, kw = ALL4[method]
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


def run_job4(a):
    return run_one4(*a)
