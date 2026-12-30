"""After the launch and before any result: is every value there, and do BoLT's stored and repeated values agree?

POST HOC. Usage: .venv-main/bin/python -m post_hoc.short_trainings.verify
Computes no result. build.py calls it first and stops if it fails.
"""
from __future__ import annotations

import gzip
import json
import math

from post_hoc.short_trainings.plan import RESULTS, ROOT, WORK, entries, items_of, noiseless_configs, read_plan, slug

import pandas as pd

from analysis import guard
from analysis.collect import config_key
from post_hoc.short_trainings import rules
from post_hoc.short_trainings.ask import ANSWERS, digest

RECOUNT = {"yahpo": 523750, "pd1": 99561, "jahs_bench_201": 96114, "bolt": 17282, "hpo_rl_bench": 2448}  # an independent count from the archives
BOLT_REGRET_LIMIT = 1e-6


class CheckFailed(RuntimeError):
    """A check of docs/protocols/short_trainings.md failed; nothing is worked around."""


def count_values(asked: list, answers: list[dict]) -> tuple[dict, list]:
    """How many of the questions of one task and kind have a value, and the values in the order of the questions."""
    values, seen, errors = [None] * len(asked), [False] * len(asked), {}
    for a in answers:
        j = a["job"]
        if digest(asked[j["start"]:j["stop"]]) != j["sha256"] or len(a["values"]) != j["stop"] - j["start"]:
            raise CheckFailed(f"{j['task_id']}, {j['start']}: this answer does not belong to the questions of the plan")
        values[j["start"]:j["stop"]] = a["values"]
        seen[j["start"]:j["stop"]] = [True] * (j["stop"] - j["start"])
        errors |= a.get("errors") or {}
    not_finite = sum(v is not None and not math.isfinite(v) for v in values)
    failed = sum(s and v is None for s, v in zip(seen, values))
    return {"asked": len(asked), "returned": sum(v is not None for v in values) - not_finite, "missing": seen.count(False), "failed": failed,
            "not_finite": not_finite, "errors": errors}, values


def bolt_agreement(stored: list[float], again: list[float], best: float, worst: float) -> dict:
    """Stored noiseless values against the same configurations asked again, in the score and in regret."""
    d = max(abs(a - b) for a, b in zip(stored, again, strict=True))
    r = max(abs(rules.regret(a, best, worst) - rules.regret(b, best, worst)) for a, b in zip(stored, again, strict=True))
    return {"n": len(stored), "max_difference": float(d), "max_difference_in_regret": float(r), "limit_in_regret": BOLT_REGRET_LIMIT,
            "passed": bool(r <= BOLT_REGRET_LIMIT)}


def verify() -> dict:
    guard.check("test")
    bounds = pd.read_csv(ROOT / "paper_assets" / "test" / "tables" / "regret_bounds.csv", index_col="task_id", float_precision="round_trip")
    per_benchmark, bolt = {}, {}
    for task, e in entries().items():
        p = read_plan(task)
        for kind, asked in (("search", items_of(p)), ("noiseless", noiseless_configs(p))):
            files = sorted(ANSWERS.glob(f"{kind}__{slug(task)}__*.json.gz"))
            c, values = count_values(asked, [json.loads(gzip.decompress(f.read_bytes())) for f in files])
            b = per_benchmark.setdefault(e["benchmark"], {"asked": 0, "returned": 0, "missing": 0, "failed": 0, "not_finite": 0, "errors": {}})
            for k in ("asked", "returned", "missing", "failed", "not_finite"):
                b[k] += c[k]
            if c["errors"]:
                b["errors"][task] = c["errors"]
            if kind == "noiseless" and asked and not (c["missing"] or c["failed"] or c["not_finite"]):
                s = json.loads((RESULTS / "test" / "scores" / f"{slug(task)}.json").read_text())
                table = {config_key(x): v for x, v in zip(s["configs"], s["values"], strict=True)}
                again = values[len(p["random"]) + len(p["new"]):]
                bolt[task] = bolt_agreement([table[config_key(x)] for x, _ in p["stored_again"]], again, float(bounds.loc[task, "best"]),
                                            float(bounds.loc[task, "worst"]))
    ok = {b: c["asked"] == c["returned"] == RECOUNT[b] for b, c in per_benchmark.items()}
    return {"returned_values": {"passed": all(ok.values()) and set(ok) == set(RECOUNT), "recount": RECOUNT, "per_benchmark": per_benchmark},
            "bolt_stored_against_repeated": {"passed": len(bolt) == 2 and all(x["passed"] for x in bolt.values()), "per_task": bolt}}


def main() -> dict:
    v = verify()
    (WORK / "verify.json").write_text(json.dumps(v, indent=1) + "\n")
    for b, c in v["returned_values"]["per_benchmark"].items():
        print(f"{b:15s} recount {RECOUNT[b]:>8,}  " + "  ".join(f"{k} {c[k]:,}" for k in ("asked", "returned", "missing", "failed", "not_finite")))
    for t, x in v["bolt_stored_against_repeated"]["per_task"].items():
        print(t, x)
    bad = [k for k, x in v.items() if not x["passed"]]
    print("passed" if not bad else f"FAILED: {bad}")
    if bad:
        raise CheckFailed(f"{bad}: no result is computed")
    return v


if __name__ == "__main__":
    main()
