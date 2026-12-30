"""JAHS-Bench-201 server: runs in the jahs group (Python 3.10, requirements/jahs.lock), never in main.

Started by benchmarks/jahs.py through benchmarks/server_client.py:
    <jahs python> -I benchmarks/servers/jahs_server.py --task cifar10|fashion_mnist|colorectal_histology \
        --save-dir DIR [--metrics valid-acc[,test-acc]]

Uses the original package, jahs-bench 1.1.0, without changes or model conversion:
jahs_bench.Benchmark(task, kind="surrogate", download=False, save_dir=DIR, metrics=...). DIR holds
assembled_surrogates/ from the package's v1.1.0 archive (experiments/modal_app.py::setup_jahs).
Only the requested metrics' surrogates are loaded. The search side starts the server with valid-acc
only, so a search-mode server cannot compute a test metric (study rule 5).

Request {"op": "evaluate", "config": {full JAHS config, constants included}, "nepochs": int}
Response {"metrics": {metric: value}} = benchmark(config, nepochs=nepochs)[nepochs].
"""
from __future__ import annotations

import argparse
import platform
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _protocol  # noqa: E402

TASKS = ("cifar10", "fashion_mnist", "colorectal_histology")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--metrics", default="valid-acc")
    args = ap.parse_args(argv)
    out = _protocol.protect_stdout()
    try:
        import jahs_bench

        metrics = args.metrics.split(",")
        bench = jahs_bench.Benchmark(task=args.task, kind="surrogate", download=False, save_dir=args.save_dir,
                                     metrics=metrics)
        loaded = sorted(bench._surrogates)
        if loaded != sorted(metrics):
            raise FileNotFoundError(f"surrogates loaded {loaded}, expected {sorted(metrics)} "
                                    f"under {Path(args.save_dir) / 'assembled_surrogates' / args.task}")
        info = {
            "task": args.task,
            "metrics": loaded,
            "save_dir": args.save_dir,
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("jahs-bench", "xgboost", "pandas", "scikit-learn", "numpy",
                                                 "configspace")},
        }
    except Exception as e:
        return _protocol.fail_to_start(out, e)

    def handle(req: dict) -> dict:
        if req.get("op") != "evaluate":
            raise ValueError(f"unknown op {req.get('op')!r}")
        n = req["nepochs"]
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 200:
            raise ValueError(f"nepochs must be an integer in 1..200, got {n!r}")
        res = bench(dict(req["config"]), nepochs=n)
        return {"metrics": {k: float(v) for k, v in res[n].items()}}

    return _protocol.serve(handle, info, out)


if __name__ == "__main__":
    raise SystemExit(main())
