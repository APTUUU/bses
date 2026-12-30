"""Tests for the subprocess servers' protocol and the BoLT / JAHS-Bench-201 main-side adapters.

The real servers need the llm and jahs environments, which exist only in their Modal images; they are
exercised by the load check on Modal (experiments/load_check.py). Here: the protocol with a fake
server, and the main-side code (search spaces, input encoding, sign, test-metric guards).
"""
from __future__ import annotations

import importlib.util
import sys
import textwrap
import types
from pathlib import Path

import pytest

from benchmarks import bolt, jahs
from benchmarks.server_client import SERVERS, BenchmarkServer, ServerError

FAKE = textwrap.dedent('''
    import sys
    sys.path.insert(0, {servers!r})
    import _protocol

    def main():
        out = _protocol.protect_stdout()
        print("library noise on stdout")  # must not reach the protocol stream
        if "--fail" in sys.argv:
            try:
                raise RuntimeError("cannot load")
            except Exception as e:
                return _protocol.fail_to_start(out, e)

        def handle(req):
            if req["op"] == "evaluate":
                print("more noise")
                return {{"value": sum(req["x"])}}
            if req["op"] == "crash":
                sys.stderr.write("about to die\\n"); sys.stderr.flush()
                import os; os._exit(3)
            raise ValueError("bad op " + req["op"])

        return _protocol.serve(handle, {{"name": "fake"}}, out)

    raise SystemExit(main())
''')


@pytest.fixture
def fake_script(tmp_path):
    p = tmp_path / "fake_server.py"
    p.write_text(FAKE.format(servers=str(SERVERS)))
    return str(p)


def test_protocol_roundtrip_and_errors(fake_script):
    with BenchmarkServer(sys.executable, fake_script, [], call_timeout=30) as s:
        assert s.info == {"name": "fake"}
        assert s.call("evaluate", x=[1, 2, 3.5])["value"] == 6.5
        assert s.call("info") == {"name": "fake"}
        with pytest.raises(ServerError, match="bad op nope"):
            s.call("nope")
        assert s.call("evaluate", x=[1])["value"] == 1  # still alive after an error
        with pytest.raises(ServerError, match="about to die"):
            s.call("crash")
        with pytest.raises(ServerError, match="not running"):
            s.call("evaluate", x=[1])


def test_restart_after_close(fake_script):
    s = BenchmarkServer(sys.executable, fake_script, [], call_timeout=30)
    for _ in range(3):
        s.start()
        assert s.call("evaluate", x=[2, 2])["value"] == 4
        s.close()


def test_start_failure_is_reported(fake_script):
    with pytest.raises(ServerError, match="cannot load"):
        BenchmarkServer(sys.executable, fake_script, ["--fail"]).start()


def test_missing_python_is_reported():
    with pytest.raises(ServerError, match="python not found"):
        BenchmarkServer("/nonexistent/python", "bolt_server.py", []).start()


@pytest.mark.parametrize("name", ["bolt_server.py", "jahs_server.py"])
def test_server_modules_import_without_their_packages(name):
    # the heavy imports (torch, bolt, jahs_bench) happen inside main(), after protect_stdout()
    spec = importlib.util.spec_from_file_location(name[:-3], SERVERS / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)


# -- BoLT --------------------------------------------------------------------------------------

def test_bolt_space_follows_package_order_and_bounds():
    cs = bolt.configspace()
    # ConfigSpace orders by name; the package order is kept by PARAMS and to_vector
    assert sorted(cs.keys()) == sorted(p[0] for p in bolt.PARAMS)
    # bolt-bench 0.2.0, HPO._bounds and the index lists
    assert [(lo, hi) for _, _, lo, hi in bolt.PARAMS] == [(0.0, 1.0), (2, 4), (2, 5), (2, 5), (0.0, 1.0), (1, 30), (0, 3)]
    assert [i for i, p in enumerate(bolt.PARAMS) if p[1] == "float"] == [0, 4]
    assert [i for i, p in enumerate(bolt.PARAMS) if p[1] == "int"] == [1, 2, 3, 5]
    assert [i for i, p in enumerate(bolt.PARAMS) if p[1] == "cat"] == [6]


def test_bolt_vector_and_validation():
    cs = bolt.configspace(seed=1)
    cfg = dict(cs.sample_configuration())
    x = bolt.to_vector(cfg, 0.25)
    assert len(x) == 8 and x[-1] == 0.25 and all(isinstance(v, float) for v in x)
    assert x[:7] == [float(cfg[p[0]]) for p in bolt.PARAMS]
    with pytest.raises(ValueError):
        bolt.to_vector({**cfg, "lora_layers": 31}, 1.0)
    with pytest.raises(ValueError):
        bolt.to_vector({**cfg, "batch_size": 2.5}, 1.0)


def test_bolt_search_value_is_minus_score_and_scoring_is_guarded(monkeypatch):
    task = bolt.BoLTTask("tokens", "/nowhere", python=sys.executable)
    calls = []

    def fake_call(op, **kw):
        calls.append(kw)
        return {"value": 0.3, "cost": 0.5}

    monkeypatch.setattr(task.server, "call", fake_call)
    cfg = dict(task.configspace.sample_configuration())
    assert task.evaluate(cfg, 0.5, noise_seed=7) == -0.3
    assert calls[-1]["noise"] is True and calls[-1]["noise_seed"] == 7
    with pytest.raises(PermissionError):
        task.score(cfg)
    task.allow_test = True
    assert task.score(cfg) == -0.3
    assert calls[-1]["noise"] is False and calls[-1]["x"][-1] == 1.0


def test_bolt_weight_hashes_checked(monkeypatch):
    task = bolt.BoLTTask("model_size", "/nowhere", python=sys.executable)
    monkeypatch.setattr(task.server, "start", lambda: {"weights_sha256": {"chewwt/hpo_qwen8b_emulator@v0.2.0": "0" * 64}})
    monkeypatch.setattr(task.server, "close", lambda: None)
    with pytest.raises(RuntimeError, match="do not match"):
        task.start()


# -- JAHS-Bench-201 ----------------------------------------------------------------------------

def _mfpbench_jahs_space():
    """mfpbench's own JAHS space, with a stand-in for the one jahs_bench module it imports."""
    import enum

    stub = types.ModuleType("jahs_bench.lib.core.constants")

    class Activations(enum.Enum):  # jahs-bench 1.1.0, lib/core/constants.py, same order
        ReLU = enum.auto()
        Hardswish = enum.auto()
        Mish = enum.auto()

    stub.Activations = Activations
    mods = {"jahs_bench": types.ModuleType("jahs_bench"), "jahs_bench.lib": types.ModuleType("jahs_bench.lib"),
            "jahs_bench.lib.core": types.ModuleType("jahs_bench.lib.core"), "jahs_bench.lib.core.constants": stub}
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        from mfpbench.jahs.benchmark import JAHSBenchmark

        return JAHSBenchmark._jahs_configspace(), JAHSBenchmark.JAHS_FIDELITY_RANGE
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_jahs_space_equals_mfpbench_definition():
    theirs, fid_range = _mfpbench_jahs_space()
    ours = jahs.configspace()
    assert list(ours.keys()) == list(theirs.keys())
    for name in ours:
        assert ours[name] == theirs[name], name
    assert fid_range[:2] == jahs.FIDELITY[1:]


def test_jahs_query_types_and_constants():
    cs = jahs.configspace(seed=3)
    cfg = dict(cs.sample_configuration())
    q = jahs.to_query(cfg)
    assert set(q) == set(cs.keys())
    assert {k: type(v) for k, v in q.items()} == {
        "N": int, "W": int, "Resolution": float, "Optimizer": str, "TrivialAugment": bool, "Activation": str,
        "LearningRate": float, "WeightDecay": float, **{f"Op{i}": int for i in range(1, 7)}}
    assert {k: q[k] for k in jahs.CONSTANTS} == jahs.CONSTANTS
    with pytest.raises(ValueError):
        jahs.to_query({**cfg, "N": 3})
    with pytest.raises(ValueError):
        jahs.to_query({k: v for k, v in cfg.items() if k != "Op3"})


def test_jahs_epochs_rounding_matches_ledger():
    from benchmarks.cost import FidelitySpec

    spec = FidelitySpec("epoch", 1, 200, integer=True, benchmark="jahs_bench_201")
    for f in (1, 1.5, 2.5, 3.33, 66.67, 199.5, 200):
        assert jahs.epochs(f) == spec.evaluated(f)
    with pytest.raises(ValueError):
        jahs.epochs(0.4)


def test_jahs_search_value_is_minus_valid_acc_and_test_is_guarded(monkeypatch):
    task = jahs.JAHSTask("cifar10", "/nowhere", python=sys.executable)
    assert task.server.cmd[-1] == "valid-acc"  # search server never loads test-acc
    seen = []
    monkeypatch.setattr(task.server, "call",
                        lambda op, **kw: seen.append(kw) or {"metrics": {"valid-acc": 91.5}})
    cfg = dict(task.configspace.sample_configuration())
    assert task.evaluate(cfg, 12.5) == -91.5
    assert seen[-1]["nepochs"] == 12
    with pytest.raises(PermissionError):
        task.test_value(cfg)
    test_task = jahs.JAHSTask("cifar10", "/nowhere", python=sys.executable, allow_test=True)
    assert test_task.server.cmd[-1] == "test-acc"
    with pytest.raises(PermissionError):
        test_task.evaluate(cfg, 200)
