"""Scoring values that exist only on the Modal data Volume (HPO-RL-Bench seeds 6-9, BoLT, JAHS-Bench-201).

These three functions are the only place that opens a benchmark with allow_test=True (study rule 5). No optimizer
runs here. They are called by analysis/scores.py, which first asks analysis/guard.py whether the phase may be read. The images are those of
the runs (experiments/modal_app.py), and the values come from the same benchmark code (benchmarks/).
"""
from __future__ import annotations

from pathlib import Path

import modal

from experiments.modal_app import DATA, TASK_DATA, data_volume, image, jahs_image, llm_image

app = modal.App("your-app-scores", image=image)  # placeholder
_COMMON = dict(volumes={DATA: data_volume}, cpu=1, timeout=2 * 3600)


def _host() -> dict:
    from experiments.runner import hardware_info

    h = hardware_info()
    return {k: h.get(k) for k in ("cpu_id", "cpu_isa")}


@app.function(memory=4096, **_COMMON)
def rl_grid(algo: str, env: str) -> dict:
    """Search value (seeds 0-2) and scoring value (seeds 6-9) at index 100 of every grid configuration of one task."""
    from benchmarks import hporlbench as h

    root = Path(TASK_DATA)
    t = h.HPORLBenchTask(algo, env, root / "hpo_rl_bench", allow_test=True, cache_root=root / h.CACHE_SUBDIR)
    rows = []
    for cfg in h.grid_configs(algo):
        config = dict(zip(t.hyperparameter_names, cfg))
        rows.append({"config": config, "search": t.evaluate(config, h.N_EVAL), "score": t.test_value(config)})
    return {"rows": rows, "host": _host()}


@app.function(image=llm_image, memory=4096, **_COMMON)
def bolt_noiseless(variant: str, configs: list[dict]) -> dict:
    """The noiseless value at full fidelity of each configuration. One container per task: BoLT's values differ in the far
    decimals between CPU vendors, so all values of a task must come from one host."""
    from benchmarks.bolt import BoLTTask

    with BoLTTask(variant, TASK_DATA, allow_test=True) as t:
        return {"values": [t.score(c) for c in configs], "server": t.server.info, "host": _host()}


@app.function(image=jahs_image, memory=8192, **_COMMON)
def jahs_test(task: str, configs: list[dict]) -> dict:
    """The test value (minus the test accuracy, percent) at epoch 200 of each configuration, and its search value again
    (minus the validation accuracy), which analysis/scores.py compares with the runs."""
    from benchmarks.jahs import FIDELITY, JAHSTask

    with JAHSTask(task, TASK_DATA) as t:
        search = [t.evaluate(c, FIDELITY[2]) for c in configs]
    with JAHSTask(task, TASK_DATA, allow_test=True) as t:
        return {"values": [t.test_value(c) for c in configs], "search": search, "server": t.server.info, "host": _host()}


@app.local_entrypoint()
def dry_run():
    """Starts the BoLT and JAHS-Bench-201 scoring servers and asks for no value at all. Neither benchmark has a development
    task, so this is as far as they can be tried before the test results may be read."""
    bolt = {v: bolt_noiseless.spawn(v, []) for v in ("tokens", "model_size")}
    jahs = {t: jahs_test.spawn(t, []) for t in ("cifar10", "fashion_mnist", "colorectal_histology")}
    for name, call in {**bolt, **jahs}.items():
        r = call.get()
        print(name, "values:", r["values"], "server:", r["server"].get("class") or r["server"]["metrics"],
              r["server"]["packages"])
