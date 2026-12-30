"""Tests of the optional GPT case study (case_study/).

- Without data: search space, cost ledger and levels, seeds, schedule, the halves rule, the half-B lock, the runner's
  lookup of the new task kind (existing tasks unchanged), the frozen code.
- On a toy dataset made here (random tokens, a toy-sized model, CPU): train() and a tiny end-to-end run through
  experiments/runner.py for each of the four methods.
- On the local copy of the prepared data (data/o1_tinystories, downloaded from the Volume; skipped if absent):
  frozen hashes, disjoint halves, the tokenizer round trip and the token files.
torch and tokenizers are only in the o1 environment (requirements/o1.lock); tests that need them are skipped in
the main environment.
"""
from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from case_study import data as d
from case_study import task as ct
from case_study.train import TrainSettings, lr_at

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = ROOT / "data" / ct.DATA_SUBDIR
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch is only in the o1 environment")
needs_tokenizers = pytest.mark.skipif(not HAS_TOKENIZERS, reason="tokenizers is only in the o1 environment")
needs_local_data = pytest.mark.skipif(not (LOCAL_DATA / d.TOKEN_FILE["A"]).exists(),
                                      reason=f"no local copy of the data of the GPT case study in {LOCAL_DATA}")

TOY = TrainSettings(n_layer=1, n_head=2, n_embd=16, block_size=16, vocab_size=64, batch_size=4, eval_tokens=64,
                    eval_batch_size=2, amp="none")
CONFIG = {"learning_rate": 3e-3, "weight_decay": 0.01, "warmup_fraction": 0.1, "beta2": 0.99, "dropout": 0.1,
          "lr_floor": 0.1}


# ---------------------------------------------------------------------------------------------------------------
# Toy dataset
# ---------------------------------------------------------------------------------------------------------------
def toy_tokens(rng, n: int) -> np.ndarray:
    """A learnable toy sequence: the next token is (5 x previous + 1) mod 64 with probability 0.9, else random. A model
    gets below ln(64) quickly, so toy trainings are not counted as diverged (review item 8)."""
    t = np.empty(n, dtype=np.int64)
    t[0] = 0
    jump = rng.random(n) < 0.1
    rand = rng.integers(0, TOY.vocab_size, n)
    for i in range(1, n):
        t[i] = rand[i] if jump[i] else (5 * t[i - 1] + 1) % TOY.vocab_size
    return t.astype(d.TOKEN_DTYPE)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """A toy data of the GPT case study directory, its frozen record, and a toy task registered as o1/toy (CPU, S_max = 27)."""
    root = tmp_path / "data_root"
    ddir = root / "toy"
    rng = np.random.default_rng(0)
    sizes = {"train": 5000, "A": 400, "B": 400}
    for split, n in sizes.items():
        p = ddir / d.TOKEN_FILE[split]
        p.parent.mkdir(parents=True, exist_ok=True)
        toy_tokens(rng, n).tofile(p)
    frozen = {"files": {d.TOKEN_FILE[s]: {"sha256": d.sha256_file(ddir / d.TOKEN_FILE[s]),
                                          "bytes": (ddir / d.TOKEN_FILE[s]).stat().st_size} for s in sizes}}
    ff = tmp_path / "frozen_toy.json"
    ff.write_text(json.dumps(frozen))
    entry = ct.task_entry(task_id="o1/toy", s_max=27, settings=TOY, data_subdir="toy", frozen_file=str(ff),
                          device="cpu", expected_gpu=None)
    monkeypatch.setitem(ct.TASKS, "o1/toy", entry)
    return {"root": root, "dir": ddir, "frozen": frozen, "entry": entry}


# ---------------------------------------------------------------------------------------------------------------
# Without data
# ---------------------------------------------------------------------------------------------------------------
def test_search_space():
    cs = ct.configspace()
    assert set(cs.keys()) == set(ct.SPACE) and len(cs) == 6
    want = {"learning_rate": (1e-4, 0.03, True), "weight_decay": (1e-4, 0.3, True), "warmup_fraction": (0, 0.2, False),
            "beta2": (0.9, 0.999, False), "dropout": (0, 0.3, False), "lr_floor": (0, 0.2, False)}
    for name, (lo, hi, log) in want.items():
        hp = cs[name]
        assert (hp.lower, hp.upper, hp.log) == (lo, hi, log), name


def test_task_entry_and_fixed_architecture():
    e = ct.lookup(ct.TASK_ID)
    assert ct.S_MAX == 1296 == 48 * 27 and e["fidelity_min"] == 48 and e["fidelity_max"] == 1296 and e["fidelity_integer"]
    s = TrainSettings(**e["o1"]["train"])
    assert (s.n_layer, s.n_head, s.n_embd, s.block_size, s.vocab_size) == (4, 4, 256, 256, 4096)
    assert s.batch_size * s.block_size == 32768 and s.eval_tokens == 1_048_576
    assert e["o1"]["expected_gpu"] == "NVIDIA A10"
    with pytest.raises(ValueError):
        ct.task_entry(s_max=1000)  # not a multiple of 27


def test_cost_ledger():
    from benchmarks.cost import FidelitySpec, Ledger
    from benchmarks.fidelity_map import OptimizerFidelity
    from bses_carps.encoding import check_no_listed_fidelity, fidelity_levels

    e = ct.lookup(ct.TASK_ID)
    spec = FidelitySpec.from_task(e)
    assert spec.cost(1296) == 1 and spec.cost(48) == Fraction(1, 27) and spec.cost(432) == Fraction(1, 3)
    assert spec.evaluated(144.0) == 144 and spec.evaluated(150.5) == 150 and spec.evaluated(151.5) == 152
    assert spec.is_full(1296) and not spec.is_full(1295)
    with pytest.raises(ValueError):
        spec.evaluated(47)
    opt = OptimizerFidelity(spec)
    assert (opt.min, opt.max, opt.to_benchmark(144.0)) == (48, 1296, 144.0)
    assert fidelity_levels(spec) == {0: 48, 1: 144, 2: 432, 3: 1296}  # BSES's levels = Hyperband's with eta 3
    check_no_listed_fidelity(e)
    led = Ledger(spec, budget=Fraction(7, 5))
    seen = []
    for f in (48, 144, 432, 1296, 48):
        if led.exhausted:
            break
        led.evaluate(lambda c, s: seen.append(s) or 5.0 - s / 1000, {}, f)
    assert seen == [48, 144, 432, 1296] and led.total_cost == pytest.approx(40 / 27)
    assert [r.is_full_fidelity for r in led.records] == [False, False, False, True]
    assert led.incumbent_value == pytest.approx(5.0 - 1.296)


def test_eval_seed():
    s = [ct.eval_seed(0, i) for i in range(50)] + [ct.eval_seed(1, i) for i in range(50)]
    assert len(set(s)) == 100 and all(0 <= x < 2**32 for x in s)
    assert ct.eval_seed(3, 7) == ct.eval_seed(3, 7)


def test_lr_schedule():
    peak = 1e-3
    lrs = [lr_at(t, 100, peak, 0.1, 0.2) for t in range(100)]
    assert lrs[0] == pytest.approx(peak / 10) and lrs[9] == pytest.approx(peak)  # 10 warm-up steps
    assert lrs[10] == pytest.approx(peak)
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))
    assert lrs[-1] > 0.2 * peak and lr_at(100, 100, peak, 0.1, 0.2) == pytest.approx(0.2 * peak)
    assert lr_at(0, 100, peak, 0.0, 0.0) == pytest.approx(peak)  # no warm-up


def test_split_halves_rule():
    a, b = d.split_halves(21990)
    assert len(a) == 10995 and len(b) == 10995 and not set(a) & set(b)
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(21990))
    a2, _ = d.split_halves(21990)
    assert (a == a2).all()
    a3, b3 = d.split_halves(7)
    assert len(a3) == 3 and len(b3) == 4


def test_with_retries_backoff():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "ok"
    assert d.with_retries(flaky, "x", base_s=1, log=lambda s: None, sleep=waits.append) == "ok"
    assert len(waits) == 2 and 1 <= waits[0] <= 1.1 and 2 <= waits[1] <= 2.2
    with pytest.raises(ConnectionError):
        d.with_retries(lambda: (_ for _ in ()).throw(ConnectionError("down")), "x", attempts=2, base_s=0,
                       log=lambda s: None, sleep=lambda s: None)


def test_half_b_locked(toy):
    with pytest.raises(d.TestHalfLocked):
        d.load_tokens(toy["dir"], "B", frozen=toy["frozen"])
    b = d.load_tokens(toy["dir"], "B", allow_test=True, frozen=toy["frozen"])
    assert len(b) == 400
    a = d.load_tokens(toy["dir"], "A", frozen=toy["frozen"])
    assert len(a) == 400


def test_hash_check_refuses_changed_file(toy):
    p = toy["dir"] / d.TOKEN_FILE["A"]
    raw = bytearray(p.read_bytes())
    raw[0] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="frozen"):
        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"])


def test_runner_lookup_keeps_existing_tasks():
    from experiments import runner

    tasks = runner.load_tasks()
    assert not any(t.startswith("o1/") for t in tasks)
    for tid, v in tasks.items():
        assert runner.lookup_task(tid) == v
    assert runner.lookup_task(ct.TASK_ID) == ("o1", ct.lookup(ct.TASK_ID))
    assert runner.image_group("o1_gpt") == "o1"
    assert {runner.image_group(b) for b in ("yahpo", "pd1", "hpo_rl_bench", "bolt", "jahs_bench_201")} == \
        {"main", "llm", "jahs"}
    assert runner.lock_hashes("o1").keys() == {"main.lock", "o1.lock"}
    assert runner.search_space(ct.lookup(ct.TASK_ID)) == ct.configspace()


def test_o1_lock_keeps_main_versions():
    import re

    def parse(p):
        out = {}
        for ln in (ROOT / "requirements" / p).read_text().splitlines():
            m = re.match(r"([A-Za-z0-9_.\-]+)\s*(==|@)\s*(\S+)", ln.split("#")[0].strip())
            if m:
                out[m.group(1).lower()] = m.group(3)
        return out
    main, o1 = parse("main.lock"), parse("o1.lock")
    assert all(o1.get(k) == v for k, v in main.items())
    assert {"torch", "tokenizers", "huggingface-hub"} <= o1.keys() and "+cu128" in o1["torch"]


def test_jobs_and_frozen_code():
    from case_study import jobs

    j = jobs.make_job("bses", 3, 50)
    assert (j["phase"], j["task_id"], j["group"]) == ("o1", ct.TASK_ID, "o1")
    with pytest.raises(ValueError):
        jobs.make_job("tpe", 0, 50)
    from experiments.runner import method_spec
    assert [method_spec(m)["kind"] for m in jobs.METHODS] == ["carps", "carps", "carps", "bses_adapter"]
    assert jobs.frozen_code_changes() == []


# ---------------------------------------------------------------------------------------------------------------
# Toy training and end-to-end runs (CPU)
# ---------------------------------------------------------------------------------------------------------------
@needs_torch
def test_train_toy_deterministic(toy):
    from case_study.train import TokenData, train

    tr = d.load_tokens(toy["dir"], "train", frozen=toy["frozen"])
    a = d.load_tokens(toy["dir"], "A", frozen=toy["frozen"])
    data = TokenData(tr, a, TOY, device="cpu")
    r1 = train(CONFIG, 5, 11, data)
    r2 = train(CONFIG, 5, 11, data)
    r3 = train(CONFIG, 5, 12, data)
    assert r1["loss"] == r2["loss"] and r1["loss"] != r3["loss"]
    assert 0 < r1["loss"] < 2 * np.log(TOY.vocab_size) and r1["steps"] == 5 and r1["warmup_steps"] == 0
    assert r1["wall_s"] >= r1["train_s"] > 0 and r1["device"] == "cpu"


@needs_torch
def test_runs_only_on_the_expected_gpu(toy):
    entry = {**toy["entry"], "o1": {**toy["entry"]["o1"], "expected_gpu": "NVIDIA A10"}}
    with pytest.raises(RuntimeError, match="runs only on NVIDIA A10"):
        ct.O1Task(entry, toy["root"], run_seed=0)  # this test machine has no A10


@needs_torch
def test_test_value_needs_allow_test(toy):
    t = ct.O1Task(toy["entry"], toy["root"], run_seed=0)
    with pytest.raises(d.TestHalfLocked):
        t.test_value(CONFIG, 3, 0)
    tt = ct.O1Task(toy["entry"], toy["root"], run_seed=0, allow_test=True)
    rb = tt.test_value(CONFIG, 3, 0)
    ra = tt.evaluate(CONFIG, 3, 0)
    assert np.isfinite(rb["loss"]) and rb["loss"] != ra  # half B differs from half A


@needs_torch
def test_diverged_training_gets_uniform_loss(toy, monkeypatch):
    """A NaN or infinite loss at any point gives ln(vocabulary size)."""
    import math

    import case_study.train as tr

    data = tr.TokenData(d.load_tokens(toy["dir"], "train", frozen=toy["frozen"]),
                        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"]), TOY, device="cpu")
    r = tr.train({**CONFIG, "learning_rate": float("inf")}, 100, 3, data)  # parameters become non-finite at once
    assert r["diverged"] and r["loss"] == math.log(TOY.vocab_size) == tr.diverged_loss(TOY)
    assert 0 <= r["diverged_step"] < tr.DIVERGENCE_CHECK_EVERY and r["raw_loss"] is None
    assert r["final_train_loss"] is None and r["steps"] == 100
    ok = tr.train(CONFIG, 30, 3, data)
    assert not ok["diverged"] and ok["diverged_step"] is None and ok["loss"] == ok["raw_loss"]
    monkeypatch.setattr(tr, "evaluate_loss", lambda model, data: float("inf"))  # only the evaluation is non-finite
    r2 = tr.train(CONFIG, 30, 3, data)
    assert r2["diverged"] and r2["diverged_step"] == 30 and r2["loss"] == math.log(TOY.vocab_size)


@needs_torch
def test_finite_loss_above_uniform_counts_as_diverged(toy, monkeypatch):
    """Review item 8: a finite final loss above ln(vocabulary size) is treated as diverged."""
    import math

    import case_study.train as tr

    data = tr.TokenData(d.load_tokens(toy["dir"], "train", frozen=toy["frozen"]),
                        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"]), TOY, device="cpu")
    above = math.log(TOY.vocab_size) + 0.5
    monkeypatch.setattr(tr, "evaluate_loss", lambda model, data: above)
    r = tr.train(CONFIG, 10, 3, data)
    assert r["diverged"] and r["loss"] == math.log(TOY.vocab_size) and r["raw_loss"] == above
    assert r["diverged_step"] == 10 and r["diverged_reason"] == "evaluation loss above ln(vocabulary size)"
    monkeypatch.setattr(tr, "evaluate_loss", lambda model, data: math.log(TOY.vocab_size))  # equal is not above
    r2 = tr.train(CONFIG, 10, 3, data)
    assert not r2["diverged"] and r2["diverged_reason"] is None


def test_lr_upper_limit_rule():
    from case_study.pilot import PILOT_LR_LOSSES, lr_upper_limit

    t = {lr: (v, False) for lr, v in PILOT_LR_LOSSES.items()}
    assert lr_upper_limit({**t, 0.02: (2.10, False), 0.03: (2.12, False)})["upper"] == pytest.approx(0.06)
    r = lr_upper_limit({**t, 0.02: (2.10, False), 0.03: (8.3, True), 0.05: (8.3, True)})
    assert r["lr_star"] == 0.02 and r["upper"] == 0.03 and r["diverged_rates"] == [0.03, 0.05]
    assert lr_upper_limit({**t, 0.2: (1.9, False)})["upper"] == 0.3  # 3 x 0.2 capped at 0.3
    assert lr_upper_limit(t) == {"lr_star": 1e-2, "upper": pytest.approx(0.03),
                                 "limits": {"3 x LR*": pytest.approx(0.03), "cap": 0.3}, "diverged_rates": []}


@needs_torch
def test_sampling_same_seed_same_text(toy):
    """The same seed gives the same sample; another seed another one."""
    import torch

    from case_study.model import GPT, GPTConfig
    from case_study.sample import sample_ids

    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=TOY.block_size, vocab_size=TOY.vocab_size, n_layer=1, n_head=2, n_embd=16))
    a = sample_ids(model, [1, 2, 3], n_new=40, seed=2026, amp="none")
    b = sample_ids(model, [1, 2, 3], n_new=40, seed=2026, amp="none")
    c = sample_ids(model, [1, 2, 3], n_new=40, seed=2027, amp="none")
    assert a == b and a != c and len(a) == 43 and a[:3] == [1, 2, 3]  # 40 new tokens; the context crop is used too
    assert all(0 <= t < TOY.vocab_size for t in a)


@needs_torch
@needs_tokenizers
@needs_local_data
def test_sample_text_same_seed_same_text():
    import torch

    from case_study.model import GPT, GPTConfig
    from case_study.sample import PROMPTS, sample_text

    tok = d.load_tokenizer(LOCAL_DATA)
    torch.manual_seed(0)
    model = GPT(GPTConfig(block_size=32, vocab_size=4096, n_layer=1, n_head=2, n_embd=16))
    for p in PROMPTS:
        t1, t2 = (sample_text(model, tok, p, n_new=20, amp="none") for _ in range(2))
        assert t1 == t2 and t1.startswith(p) and len(t1) > len(p)


@needs_torch
def test_divergence_is_charged_and_the_run_goes_on(toy, tmp_path, monkeypatch):
    import math

    import case_study.train as tr
    from case_study.jobs import make_job
    from experiments.runner import run_job_inprocess

    real, calls = tr.train, []

    def every_second_diverges(config, steps, seed, data, settings=None):
        calls.append(1)
        cfg = {**config, "learning_rate": float("inf")} if len(calls) % 2 == 0 else config
        return real(cfg, steps, seed, data, settings)
    monkeypatch.setattr(tr, "train", every_second_diverges)
    meta = run_job_inprocess(make_job("random_search", 0, 4.0, task_id="o1/toy"), tmp_path / "results", toy["root"])
    assert meta["status"] == "ok" and meta["n_evals"] == 4 and meta["total_cost"] == 4.0
    rows = [json.loads(ln) for ln in (tmp_path / "results/o1/random_search/o1__toy/seed0/evals.jsonl").read_text()
            .splitlines()]
    evals = meta["task_info"]["evals"]
    assert [e["diverged"] for e in evals] == [False, True, False, True] and meta["task_info"]["n_diverged"] == 2
    assert [r["value"] for r in rows][1::2] == [math.log(TOY.vocab_size)] * 2
    assert all(r["cost"] == 1.0 for r in rows)  # charged in full
    assert meta["incumbent_value"] == min(r["value"] for r in rows)


@needs_torch
def test_pilot_code_on_toy(toy):
    """The pilot's code path on CPU at toy size (the pilot itself runs on Modal GPUs)."""
    from dataclasses import replace

    from case_study import pilot

    tr = d.load_tokens(toy["dir"], "train", frozen=toy["frozen"])
    a = d.load_tokens(toy["dir"], "A", frozen=toy["frozen"])
    m = pilot.measure(tr, a, TOY, batch_sizes=(2, 4), device="cpu", n_evals=2, short=3, long=6, log=lambda s: None,
                      compile_test=False)
    assert [z["batch_size"] for z in m["sizes"]] == [2, 4] and len(m["sizes"][0]["short"]) == 2
    c = pilot.choose({"L4": m, "A10G": m}, {"L4": 1.0, "A10G": 2.0}, target_s=1.0)
    assert c["chosen"]["gpu"] == "L4" and c["chosen"]["s_max"] % 27 == 0 and len(c["table"]) == 4
    assert pilot.s_max_for(0.02, 5.0) == 2727 and pilot.s_max_for(1.0, 70.0) == 27
    z = pilot.at_size(tr, a, replace(TOY, batch_size=2), 27, device="cpu", learning_rates=(1e-3, 1e-2),
                      log=lambda s: None)
    assert z["same_seed_abs_diff"] == 0.0 and len(z["learning_rates"]) == 2  # CPU: identical trainings are equal
    assert len(pilot.sampled_configs(10)) == 10 and pilot.sampled_configs(3) == pilot.sampled_configs(3)


@needs_torch
@pytest.mark.parametrize("method", ["random_search", "dehb", "smac_mf", "bses"])
def test_end_to_end_tiny_run(toy, tmp_path, method):
    from case_study.jobs import make_job
    from experiments.runner import run_job_inprocess

    budget = 3.0
    job = make_job(method, 0, budget, task_id="o1/toy")
    meta = run_job_inprocess(job, tmp_path / "results", toy["root"])
    assert meta["status"] == "ok", meta.get("traceback")
    assert meta["task_list"] == "o1" and meta["group"] == "o1" and meta["benchmark"] == "o1_gpt"
    assert set(meta["lock_sha256"]) == {"main.lock", "o1.lock"}
    out = tmp_path / "results" / "o1" / method / "o1__toy" / "seed0"
    rows = [json.loads(ln) for ln in (out / "evals.jsonl").read_text().splitlines()]
    assert len(rows) == meta["n_evals"] > 0 and meta["budget_reached"]
    assert rows[-1]["cum_cost"] >= budget and all(r["cum_cost"] < budget for r in rows[:-1])
    for r in rows:
        assert r["fidelity"] in (1, 3, 9, 27) or method != "bses"
        assert 1 <= r["fidelity"] <= 27 and r["cost"] == pytest.approx(r["fidelity"] / 27)
        assert r["is_full_fidelity"] == (r["fidelity"] == 27)
    evals = meta["task_info"]["evals"]
    assert [e["eval_index"] for e in evals] == list(range(len(rows)))
    assert [e["steps"] for e in evals] == [r["fidelity"] for r in rows]
    assert [e["loss"] for e in evals] == [r["value"] for r in rows]
    assert [e["seed"] for e in evals] == [ct.eval_seed(0, i) for i in range(len(rows))]
    full = [r["value"] for r in rows if r["is_full_fidelity"]]
    assert meta["incumbent_value"] == (min(full) if full else None)
    if method == "bses":
        assert (out / "bses_logs.json").exists()
    if method == "random_search":
        assert all(r["fidelity"] == 27 for r in rows)


# ---------------------------------------------------------------------------------------------------------------
# The prepared data (local copy of the Volume's files)
# ---------------------------------------------------------------------------------------------------------------
def test_frozen_record():
    fr = d.load_frozen()
    assert fr["dataset"] == d.REPO and fr["revision"] == d.REVISION and fr["version"] == 2
    names = set(fr["files"])
    assert {d.TOKENIZER_FILE, *d.TOKEN_FILE.values(), *d.LENGTH_FILE.values(), *d.V2_SPLIT_FILES.values(),
            "tokenizer/train_sample_indices.npy"} <= names
    assert {f"raw/{n}" for fs in d.PARQUET.values() for n in fs} <= names
    assert not names & set(d.V1_TOKEN_FILE.values())  # version 1 is no longer part of the record
    assert all(len(v["sha256"]) == 64 for v in fr["files"].values())
    assert fr["tokenizer"]["vocab_size"] == 4096 and fr["tokenizer"]["training_stories"] == 100_000
    # version 2 of the data: 6,601 validation stories that are also in train removed, empty training stories dropped
    r, c = fr["removed"], fr["counts"]
    assert r["half_A_in_train"] + r["half_B_in_train"] == fr["duplicates"]["validation_stories_also_in_train"] == 6601
    assert c["half_A"] == 10995 - r["half_A_in_train"] and c["half_B"] == 10995 - r["half_B_in_train"]
    assert c["train"] == fr["duplicates"]["train_stories"] - r["train_empty"]
    assert fr["v1_crosscheck"] == {"A": True, "B": True, "train": True}
    assert fr["post_checks"]["half_A_stories_in_train"] == fr["post_checks"]["half_B_stories_in_train"] == 0
    assert fr["tokens_per_story"]["train"]["min"] >= 1
    assert fr["tokens_per_story"]["A"]["tokens_in_file"] > TrainSettings().eval_tokens + 1


def test_filter_halves_and_drop_empty():
    train = ["a story", "", "same text", "another", ""]
    val = ["same text", "new one", "another", "fresh", "a story", "unique"]
    kept, dropped = d.drop_empty(train)
    assert kept == [0, 2, 3] and dropped == [1, 4]
    h = d.filter_halves(train, val, np.array([4, 1, 0]), np.array([3, 2, 5]))
    assert h == {"A": [1], "A_removed": [4, 0], "B": [3, 5], "B_removed": [2]}  # each half keeps its own order
    toks = np.array([7, 8, 0, 0, 5, 0, 9, 9, 9, 0], dtype=d.TOKEN_DTYPE)  # stories of 2, 0, 1 and 3 tokens
    lens = np.array([2, 0, 1, 3])
    assert d._segments(toks, lens, np.array([True, False, True, True])).tolist() == [7, 8, 0, 5, 0, 9, 9, 9, 0]
    with pytest.raises(ValueError):
        d._segments(toks, np.array([2, 0, 1]), np.array([True, True, True]))


@needs_local_data
def test_local_data_match_frozen_hashes():
    fr = d.load_frozen()
    present = [n for n in fr["files"] if (LOCAL_DATA / n).exists()]
    assert {d.TOKENIZER_FILE, d.TOKEN_FILE["A"], d.TOKEN_FILE["B"], *d.V2_SPLIT_FILES.values()} <= set(present)
    d.verify(LOCAL_DATA, fr, present)


@needs_local_data
def test_halves_disjoint_and_without_train_duplicates():
    fr = d.load_frozen()
    sp = {k: np.load(LOCAL_DATA / f).tolist() for k, f in d.V2_SPLIT_FILES.items()}
    n = fr["counts"]["validation"]
    a, b = sp["A"], sp["B"]
    assert not set(a) & set(b) and len(a) == fr["counts"]["half_A"] and len(b) == fr["counts"]["half_B"]
    a1, b1 = d.split_halves(n)
    assert a == [i for i in a1.tolist() if i not in set(sp["A_removed"])]
    assert b == [i for i in b1.tolist() if i not in set(sp["B_removed"])]
    assert sorted(a + b + sp["A_removed"] + sp["B_removed"]) == list(range(n))
    la = np.load(LOCAL_DATA / d.LENGTH_FILE["A"])
    lb = np.load(LOCAL_DATA / d.LENGTH_FILE["B"])
    assert len(la) == len(a) and len(lb) == len(b)
    ta = d.load_tokens(LOCAL_DATA, "A", frozen=fr)
    tb = d.load_tokens(LOCAL_DATA, "B", allow_test=True, frozen=fr)
    assert len(ta) == int(la.sum()) + len(la) and len(tb) == int(lb.sum()) + len(lb)
    if (LOCAL_DATA / "raw" / d.PARQUET["validation"][0]).exists():
        val = d.read_stories(LOCAL_DATA / "raw", "validation")
        assert not {val[i] for i in a} & {val[i] for i in b}


@needs_local_data
def test_train_has_no_empty_story():
    fr = d.load_frozen()
    lengths = np.load(LOCAL_DATA / d.LENGTH_FILE["train"])
    assert len(lengths) == fr["counts"]["train"] and lengths.min() >= 1
    if (LOCAL_DATA / d.TOKEN_FILE["train"]).exists():
        t = d.load_tokens(LOCAL_DATA, "train", frozen=fr)
        eot = np.flatnonzero(t == fr["tokenizer"]["eot_id"])
        assert len(eot) == len(lengths) and t[0] != fr["tokenizer"]["eot_id"] and (np.diff(eot) > 1).all()


@needs_local_data
@needs_tokenizers
def test_tokenizer_round_trip():
    fr = d.load_frozen()
    tok = d.load_tokenizer(LOCAL_DATA)
    assert tok.get_vocab_size() == 4096 and tok.token_to_id(d.EOT) == fr["tokenizer"]["eot_id"]
    for s in ["Once upon a time, there was a little girl named Lily.", "  two  spaces\n\nand lines\t",
              "Ünïcödé — “quotes” and emoji 🙂 日本語", f"text with {d.EOT} inside", ""]:
        assert d.decode(tok, d.encode_story(tok, s)) == s
    assert tok.token_to_id(d.EOT) not in d.encode_story(tok, f"a {d.EOT} b")
    raw = LOCAL_DATA / "raw" / d.PARQUET["validation"][0]
    if not raw.exists():
        pytest.skip("no local copy of the validation parquet file")
    val = d.read_stories(LOCAL_DATA / "raw", "validation")
    a = np.load(LOCAL_DATA / d.V2_SPLIT_FILES["A"])
    ta = d.load_tokens(LOCAL_DATA, "A", frozen=fr)
    eot = fr["tokenizer"]["eot_id"]
    pos = 0
    for i in a[:300]:  # the token file holds exactly each story's tokens and an end-of-text token, in order
        ids = d.encode_story(tok, val[i])
        assert d.decode(tok, ids) == val[i]
        assert ta[pos:pos + len(ids)].tolist() == ids and ta[pos + len(ids)] == eot
        pos += len(ids) + 1


# ---------------------------------------------------------------------------------------------------------------
# The reliability set, the launch checks, the status fields
# ---------------------------------------------------------------------------------------------------------------
def test_reliability_design():
    from case_study import reliability as rel

    assert rel.levels() == [48, 144, 432, 1296] and rel.levels(27) == [1, 3, 9, 27]
    a, b = rel.configs(), rel.configs()
    assert len(a) == 40 and a == b and len({json.dumps(c, sort_keys=True) for c in a}) == 40
    assert all(1e-4 <= c["learning_rate"] <= 0.03 for c in a)
    assert [rel.part_indices(k) for k in range(4)] == [list(range(10 * k, 10 * k + 10)) for k in range(4)]
    with pytest.raises(ValueError):
        rel.part_indices(4)
    want = int(np.random.SeedSequence([2026, 7, 1]).generate_state(1)[0])
    assert rel.config_seed(7) == want


@needs_torch
def test_reliability_part_on_toy(toy, tmp_path):
    import case_study.train as tr
    from case_study import reliability as rel

    data = tr.TokenData(d.load_tokens(toy["dir"], "train", frozen=toy["frozen"]),
                        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"]), TOY, device="cpu")
    out = tmp_path / "rel" / "part1"
    m = rel.run_part(1, data, TOY, out, s_max=27, n=4, n_parts=2, log=lambda s: None, extra_meta={"code_commit": "x"})
    assert m["status"] == "ok" and m["n_trainings"] == m["n_trainings_expected"] == 8 and m["code_commit"] == "x"
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [(r["config_index"], r["steps"]) for r in rows] == [(i, s) for i in (2, 3) for s in (1, 3, 9, 27)]
    assert all(r["seed"] == rel.config_seed(r["config_index"]) for r in rows)
    assert (out / "DONE").read_text() == "ok\n" and m["n_diverged"] == sum(r["diverged"] for r in rows)
    r2 = tr.train(rel.configs(4)[3], 27, rel.config_seed(3), data, TOY)  # the same training gives the same loss
    assert r2["loss"] == rows[-1]["loss"]
    assert rel.run_part(1, data, TOY, out, s_max=27, n=4, n_parts=2)["skipped"]  # DONE: skipped
    bad = rel.run_part(0, data, TOY, tmp_path / "rel" / "part0", s_max=27, n=4, n_parts=2, log=lambda s: None,
                       environment={"gpu": "other"}, expected_gpu="NVIDIA A10")
    assert bad["status"] == "failed" and "runs only on NVIDIA A10" in bad["error"] and bad["n_trainings"] == 0
    assert (tmp_path / "rel" / "part0" / "DONE").read_text() == "failed\n"


needs_modal = pytest.mark.skipif(importlib.util.find_spec("modal") is None, reason="modal is not installed")


@needs_modal
def test_o1_launch_jobs_and_status_fields():
    from case_study import modal_gpt as mo

    jobs = mo.tuning_jobs()
    assert len(jobs) == 16 and len({j["job_id"] for j in jobs}) == 16
    assert {(j["method_id"], j["seed"]) for j in jobs} == {(m, s) for m in ("random_search", "dehb", "smac_mf", "bses")
                                                           for s in range(4)}
    assert all(j["budget"] == 50.0 and j["phase"] == "o1" for j in jobs)
    meta = {"job_id": "x", "status": "ok", "n_evals": 3, "total_cost": "50", "incumbent_value": 2.1,
            "task_info": {"environment": {"gpu": "NVIDIA A10"}, "n_diverged": 1,
                          "evals": [{"loss": 2.2, "raw_loss": 2.2}]}}
    f = mo._status_fields(meta)
    assert f == {"job_id": "x", "status": "ok", "n_evals": 3, "total_cost": "50", "gpu": "NVIDIA A10", "n_diverged": 1}
    assert "loss" not in json.dumps(f) and "incumbent" not in json.dumps(f)


@needs_modal
def test_o1_launch_checks_pass_on_this_branch():
    from case_study import modal_gpt as mo

    if mo._git_state()[1]:
        pytest.skip("uncommitted shipped code: the launch would refuse anyway")
    chk = mo.launch_checks()
    assert chk["protocol_commit"] == "5d37f9ab2aae35d1bde05cdae23eb886c7158fad"


# ---------------------------------------------------------------------------------------------------------------
# The T1 retraining and the S1 stories (case_study/t1.py) on the toy model
# ---------------------------------------------------------------------------------------------------------------
class ToyTokenizer:
    """Stands in for the frozen tokenizer on the toy vocabulary of 64 ids."""
    encode_special_tokens = False

    def encode(self, text, add_special_tokens=False):
        class E:
            ids = [ord(c) % 64 for c in text]
        return E()

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(48 + i) for i in ids)


@needs_torch
def test_train_return_model_changes_nothing(toy):
    import case_study.train as tr

    data = tr.TokenData(d.load_tokens(toy["dir"], "train", frozen=toy["frozen"]),
                        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"]), TOY, device="cpu")
    a = tr.train(CONFIG, 9, 5, data, TOY)
    b = tr.train(CONFIG, 9, 5, data, TOY, return_model=True)
    m = b.pop("model")
    assert "model" not in a and {k: v for k, v in a.items() if not k.endswith("_s")} == \
        {k: v for k, v in b.items() if not k.endswith("_s")}
    assert tr.evaluate_loss(m, data) == a["loss"]  # the returned model is the trained one


@needs_torch
def test_t1_run_on_toy(toy, tmp_path):
    import case_study.train as tr
    from case_study import t1

    data = tr.TokenData(d.load_tokens(toy["dir"], "train", frozen=toy["frozen"]),
                        d.load_tokens(toy["dir"], "A", frozen=toy["frozen"]), TOY, device="cpu")
    b = d.load_tokens(toy["dir"], "B", allow_test=True, frozen=toy["frozen"])
    seed_a, seed_b = ct.eval_seed(0, 7), ct.eval_seed(1, 3)
    stored_a = tr.train(CONFIG, 27, seed_a, data, TOY)["loss"]
    stored_b = tr.train(CONFIG, 27, seed_b, data, TOY)["loss"]
    items = [{"method": "bses", "run_seed": 0, "job_id": "j0", "eval_index": 7, "seed": seed_a, "steps": 27,
              "config": CONFIG, "stored_value": stored_a, "cum_cost": 50.0, "changed_after_B": False},
             {"method": "dehb", "run_seed": 1, "job_id": "j1", "eval_index": 3, "seed": seed_b, "steps": 27,
              "config": CONFIG, "stored_value": stored_b + 0.5, "cum_cost": 50.0, "changed_after_B": False}]
    plan = {"items": items, "s1_runs": {"bses": 0}, "failed_runs": [],
            "s1": {"prompts": ["ab", "cde"], "seed": 2026, "temperature": 0.8, "n_new": 12}}
    out = tmp_path / "t1"
    m = t1.run(plan, data, b, TOY, ToyTokenizer(), out, extra_meta={"code_commit": "x"}, log=lambda s: None)
    assert m["status"] == "ok" and m["n_trainings"] == 2 and m["n_stories"] == 2 and m["code_commit"] == "x"
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    # the retraining gives the stored value again; a wrong stored value is recorded, not a reason to stop
    assert rows[0]["half_a_loss"] == stored_a and rows[0]["half_a_equal"] is True
    assert rows[1]["half_a_equal"] is False and rows[1]["half_a_loss"] == stored_b
    want_b = tr.evaluate_loss(tr.train(CONFIG, 27, seed_a, data, TOY, return_model=True)["model"], data.with_eval(b))
    assert rows[0]["half_b_loss"] == want_b != rows[0]["half_a_loss"] and rows[0]["half_b_reason"] is None
    st = [json.loads(x) for x in (out / "s1.jsonl").read_text().splitlines()]
    assert [(s["method"], s["prompt"]) for s in st] == [("bses", "ab"), ("bses", "cde")]
    assert all(len(s["ids"]) == len(s["prompt"]) + 12 for s in st)
    from case_study.sample import sample_ids
    model = tr.train(CONFIG, 27, seed_a, data, TOY, return_model=True)["model"]
    assert st[0]["ids"] == sample_ids(model, [ord(c) % 64 for c in "ab"], n_new=12, seed=2026, amp="none")
    assert (out / "DONE").read_text() == "ok\n" and json.loads((out / "plan.json").read_text()) == plan
    assert t1.run(plan, data, b, TOY, ToyTokenizer(), out)["skipped"]
    bad = t1.run(plan, data, b, TOY, ToyTokenizer(), tmp_path / "t1b", environment={"gpu": "other"},
                 expected_gpu="NVIDIA A10", log=lambda s: None)
    assert bad["status"] == "failed" and "runs only on NVIDIA A10" in bad["error"] and bad["n_trainings"] == 0


@needs_modal
def test_t1_checks_on_this_branch():
    from case_study import modal_gpt as mo

    text = (ROOT / "docs" / "protocols" / "gpt_case_study.md").read_text()
    if "**Commit of the analysis code of the case study:**" not in text:
        pytest.skip("the analysis commit is not recorded yet")
    if mo._git_state()[1]:
        pytest.skip("uncommitted shipped code: the T1 entrypoint would refuse anyway")
    chk = mo.t1_checks()
    assert chk["analysis_commit"] == mo.analysis_commit()
