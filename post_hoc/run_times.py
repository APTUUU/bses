"""First start and last end of the runs of the dev and test phases, from the times in their meta.json files, in seconds since the
first start of the phase. The stored runs already hold seconds. The clock times of a new run are changed into seconds here.

Usage: .venv-main/bin/python post_hoc/run_times.py
Reads only job_id, status, start_time, end_time and code_commit; no result value. Writes post_hoc/out/run_times.json."""
from __future__ import annotations

import datetime as dt
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from post_hoc.common import OUT, ROOT


def seconds(t) -> float:
    """A stored time (seconds) as it is, or the clock time that the runner writes as seconds since 1970."""
    return t if isinstance(t, (int, float)) else int(dt.datetime.strptime(t, "%Y-%m-%dT%H:%M:%S%z").timestamp())


def one(p: Path) -> tuple:
    d = json.loads(p.read_text())
    return d["job_id"], d["status"], d.get("start_time"), d.get("end_time"), d["code_commit"]


def main() -> None:
    out = {}
    for phase, n in (("dev", 7750), ("test", 13160)):
        files = list((ROOT / "results" / phase).glob("*/*/seed*/meta.json"))
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(one, files))
        if len({r[0] for r in rows}) != n or len(rows) != n:
            raise RuntimeError(f"{phase}: {len(rows)} runs, expected {n}")
        starts, ends = [seconds(r[2]) for r in rows if r[2] is not None], [seconds(r[3]) for r in rows if r[3] is not None]
        zero = min(starts)
        out[phase] = {"runs": n, "status": dict(Counter(r[1] for r in rows)), "code_commit": dict(Counter(r[4] for r in rows)),
                      "first_start": min(starts) - zero, "last_end": max(ends) - zero, "without_times": n - min(len(starts), len(ends))}
    (OUT / "run_times.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
