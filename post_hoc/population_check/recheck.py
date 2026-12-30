"""Check 5: the two main tests again from the raw files, with separate code (POST HOC).

Only Python's standard library; nothing from analysis/, scipy, numpy or pandas. It reads the run archives (evals.jsonl and meta.json of every run), the stored
best and worst values, and the scoring values of the scored tasks, and works out incumbents, regrets, medians, rank sums, p values and Holm by itself.

Usage: .venv-main/bin/python post_hoc/population_check/recheck.py --bses ARCHIVE --new NAME=ARCHIVE --new NAME=ARCHIVE [--out FILE]
"""
import argparse
import csv
import json
import math
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "results" / "test" / "scores"
NEW_BOLT = ROOT / "results" / "population_check_scores" / "bolt.json"


def key(config):
    return tuple(sorted(config.items()))


def read_archive(path):
    """(task slug, seed) -> (value, configuration) of the best full training with cumulative cost at most 50, or None; and the statuses."""
    best, status = {}, {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if len(parts) != 5 or not parts[3].removeprefix("seed").isdigit():
                continue
            run = (parts[2], int(parts[3].removeprefix("seed")))
            if parts[4] == "meta.json":
                status[run] = json.load(tar.extractfile(member))["status"]
            elif parts[4] == "evals.jsonl":
                found = None
                for line in tar.extractfile(member):
                    e = json.loads(line)
                    if e["is_full_fidelity"] and e["cum_cost"] <= 50 and (found is None or e["value"] < found[0]):
                        found = (e["value"], e["config"])
                best[run] = found
    return {r: (best[r] if status[r] != "failed" else None) for r in status}, status


def scoring_values():
    out = {}
    for f in SCORES.glob("*.json"):
        a = json.loads(f.read_text())
        if f.name.startswith("hpo_rl_bench"):
            out[f.stem] = {key(r["config"]): r["score"] for r in a["rows"]}
        elif f.name.startswith("bolt"):
            out[f.stem] = {key(c): v for c, v in zip(a["configs"], a["values"])}
    if NEW_BOLT.exists():
        a = json.loads(NEW_BOLT.read_text())
        for task, (_, configs) in a["request"].items():
            for c, v in zip(configs, a["answers"][task]["values"]):
                out[task.replace("/", "__")].setdefault(key(c), v)  # a stored value stays
    return out


def task_medians(runs, bounds, scores):
    regrets = {}
    for (task, seed), found in runs.items():
        lo, hi = bounds[task]
        if found is None:
            r = 1.0
        else:
            v = scores[task][key(found[1])] if task in scores else found[0]
            r = (v - lo) / (hi - lo)
        regrets.setdefault(task, {})[seed] = r
    if len(regrets) != 47 or any(sorted(s) != list(range(20)) for s in regrets.values()):
        raise SystemExit("not 47 tasks with seeds 0 to 19")
    return {t: median(s.values()) for t, s in regrets.items()}


def signed_rank(d):
    """Two-sided Wilcoxon signed-rank test, zeros split between both sides: (rank sum better, rank sum worse, p)."""
    n, order = len(d), sorted(range(len(d)), key=lambda i: abs(d[i]))
    rank, ties, i = [0.0] * n, 0, 0
    while i < n:
        j = i
        while j < n and abs(d[order[j]]) == abs(d[order[i]]):
            j += 1
        for k in order[i:j]:
            rank[k] = (i + 1 + j) / 2
        ties += (j - i) ** 3 - (j - i)
        i = j
    zero = sum(r for r, x in zip(rank, d) if x == 0) / 2
    up = sum(r for r, x in zip(rank, d) if x > 0) + zero
    down = sum(r for r, x in zip(rank, d) if x < 0) + zero
    if ties == 0 and 0 not in d:  # exact: count the subsets of 1..n with a sum of at most min(up, down)
        ways = [1] + [0] * (n * (n + 1) // 2)
        for r in range(1, n + 1):
            for s in range(len(ways) - 1, r - 1, -1):
                ways[s] += ways[s - r]
        return up, down, min(1.0, 2 * sum(ways[:int(min(up, down)) + 1]) / 2 ** n)
    sd = math.sqrt((n * (n + 1) * (2 * n + 1) - ties / 2) / 24)
    return up, down, math.erfc(abs(up - n * (n + 1) / 4) / sd / math.sqrt(2))


def compare(bses, other):
    a = {t: round(v, 12) for t, v in bses.items()}
    b = {t: round(v, 12) for t, v in other.items()}
    d = [round(b[t] - a[t], 12) for t in sorted(a)]
    up, down, p = signed_rank(d)
    return {"median_regret_bses": median(a.values()), "median_regret_other": median(b.values()), "median_difference": median(d), "tasks_better": sum(x > 0 for x in d),
            "tasks_worse": sum(x < 0 for x in d), "tasks_equal": d.count(0), "effect_size": (up - down) / (up + down), "p_raw": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bses", required=True)
    ap.add_argument("--new", action="append", required=True, metavar="NAME=ARCHIVE")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    archives = {"bses": args.bses, **dict(x.split("=", 1) for x in args.new)}
    with open(ROOT / "paper_assets" / "test" / "tables" / "regret_bounds.csv", newline="") as f:
        bounds = {r["task_id"].replace("/", "__"): (float(r["best"]), float(r["worst"])) for r in csv.DictReader(f)}
    scores = scoring_values()
    with ProcessPoolExecutor(len(archives)) as pool:
        read = dict(zip(archives, pool.map(read_archive, archives.values())))
    med = {m: task_medians(runs, bounds, scores) for m, (runs, _) in read.items()}
    res = {m: compare(med["bses"], med[m]) for m in archives if m != "bses"}
    running, names = 0.0, sorted(res, key=lambda m: res[m]["p_raw"])
    for i, m in enumerate(names):  # Holm
        running = max(running, min(1.0, (len(names) - i) * res[m]["p_raw"]))
        res[m]["p_holm"] = running
    out = {"tests": res, "runs": {m: len(s) for m, (_, s) in read.items()}, "failed": {m: sum(x == "failed" for x in s.values()) for m, (_, s) in read.items()}}
    print(json.dumps(out, indent=1))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
