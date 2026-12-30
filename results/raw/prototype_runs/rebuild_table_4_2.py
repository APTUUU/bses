"""Rebuilds the results of Table 4.2 (the five prototype rounds) from the raw runs in this folder.

Usage: python rebuild_table_4_2.py        (needs numpy, pandas, and scipy; takes about ten seconds)

The result of a run is the lowest loss of a full training within the budget of 50 full trainings. Two versions are
compared in pairs of runs with the same task and the same seed. A difference below 1e-12 counts as a tie.
"""
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
BUDGET = 50.0


def final(folder):
    t = pd.read_csv(HERE / folder / "trainings.csv.gz")
    full = t[(t["level"] == t.groupby("task")["level"].transform("max")) & (t["cum_cost"] <= BUDGET + 1e-6)]
    return full.groupby(["method", "task", "seed"])["value"].min()


def compare(a, b, tasks=None, seeds=None, scale=None):
    a, b = a.align(b, join="inner")
    if tasks is not None:
        keep = a.index.get_level_values("task").isin(tasks)
        a, b = a[keep], b[keep]
    if seeds is not None:
        keep = a.index.get_level_values("seed").isin(seeds)
        a, b = a[keep], b[keep]
    d = a - b
    d[d.abs() < 1e-12] = 0.0
    p = None
    if scale is not None:                                  # normalized regret, needed for the ranks of the test
        s = scale.loc[d.index.get_level_values("task")]
        p = wilcoxon(d.to_numpy() / s.to_numpy(), zero_method="zsplit").pvalue
    return int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum()), p


def scale_of(file, best):
    t = pd.read_csv(HERE / "stored_tables" / file).set_index("task")
    return t["median_random"] - t[best]


r1, r2a, r2b, r2f = (final(f) for f in ("round_1/main", "round_2/first_batch", "round_2/second_batch", "round_2/fresh_tasks"))
r3, r4, r5 = final("round_3/budget_50"), final("round_4/confirmation"), final("round_5/confirmation")
first7 = sorted(set(r1.index.get_level_values("task")))
fresh5 = sorted(set(r2f.index.get_level_values("task")))
further7 = sorted(set(r4.index.get_level_values("task")) - set(first7) - set(fresh5))
unused12 = sorted(t for t in set(r5.index.get_level_values("task")) if t.startswith(("lcbench", "rbv2")))
seen12 = sorted(set(r5.index.get_level_values("task")) - set(unused12))
s3 = scale_of("round3_best_known_values.csv", "best_known_round3")
s4, s5 = (scale_of(f"{k}_best_known_values.csv", "best_known_used") for k in ("h2conf", "h4conf"))
FIRST, FINAL, FAST = "A1+B1+B3", "R2b core +H2", "H4a fast B1"
confirm = range(10, 30)

checks = [
    ("Round 2, fixed roles against no roles", compare(r2a["L2 +roles"], r2a["L1 mixed ES"]), (19, 51, 0)),
    ("Round 2, adaptive split against round 1", compare(r2b["R2b core"], r1[FIRST]), (32, 38, 0)),
    ("Round 2, the same on the 5 fresh tasks", compare(r2f["R2b core"], r2f[FIRST]), (22, 28, 0)),
    ("Round 3, finisher, first 7 tasks", compare(r3[FINAL], r2b["R2b core"], first7, scale=s3), (34, 13, 23)),
    ("Round 3, finisher, 5 fresh tasks", compare(r3[FINAL], r2f["R2b core"], fresh5, scale=s3), (27, 15, 8)),
    ("Round 4, finisher, 5 fresh tasks (declared)", compare(r4[FINAL], r4["R2b core (round-3 code)"], fresh5, confirm, s4), (63, 20, 17)),
    ("Round 4, finisher, 7 further tasks", compare(r4[FINAL], r4["R2b core (round-3 code)"], further7, confirm, s4), (58, 44, 38)),
    ("Round 5, fast control against current (declared)", compare(r5[FAST], r5["R2b core +H2 (round-4 code)"], unused12, scale=s5), (66, 66, 108)),
    ("Round 5, fast control against round 1 (declared)", compare(r5[FAST], r5[FIRST], unused12, scale=s5), (108, 112, 20)),
    ("Section 4.2, final version against round 1, unused", compare(r5["R2b core +H2 (round-4 code)"], r5[FIRST], unused12, scale=s5), (107, 113, 20)),
    ("Section 4.2, round 1 against final version, seen", compare(r5[FIRST], r5["R2b core +H2 (round-4 code)"], seen12, scale=s5), (138, 102, 0)),
]
ranks = r1.unstack("method").rank(axis=1).mean()
ok = True
for name, (m, want) in {"best design (A1+B1+B3)": (FIRST, 4.91), "Hyperband": ("HB", 8.51), "DEHB": ("DEHB", 8.93), "random search": ("RS", 9.49)}.items():
    good = round(ranks[m], 2) == want
    ok &= good
    print(f"{'ok ' if good else 'NO '} Round 1, mean rank of {name}: {ranks[m]:.2f}")
for name, (w, l, t, p), want in checks:
    good = (w, l, t) == want
    ok &= good
    print(f"{'ok ' if good else 'NO '} {name}: {w} better, {l} worse, {t} ties" + ("" if p is None else f", raw p = {p:.2g}"))
runs = {f.parent.relative_to(HERE).as_posix(): len(pd.read_csv(f, usecols=["seed"])) for f in sorted(HERE.glob("round_*/*/runs.csv.gz"))}
print(runs, "total", sum(runs.values()))
ok &= sum(runs.values()) == 9520
print("All numbers agree with the thesis." if ok else "SOME NUMBERS DIFFER.")
raise SystemExit(0 if ok else 1)
