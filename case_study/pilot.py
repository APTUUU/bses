"""The timing pilot of the GPT case study: design numbers only, never analyzed later. Half A only; half B is never read.

Phase 1, one container per GPU type (L4 and A10G, run at the same time), measure(...):
- one-time container setup: imports, hash check of the token files, copy to the GPU (container start is measured from
  the local computer as the round trip minus the function's own time);
- for each tokens-per-step size (32, 64 and 128 sequences of 256 tokens): one warm-up training of 10 steps, then 10
  consecutive evaluations of 100 steps with 10 different configurations (drawn from the search space with seed 2026,
  as a tuning run would vary them), then 2 trainings of 400 steps at the mid-range configuration. Seconds per step =
  (median training time at 400 steps - median at 100 steps) / 300. Per-evaluation overhead = an evaluation's whole time
  minus its steps x seconds per step (model build, optimizer, the half-A evaluation, synchronisation). Peak GPU memory.
- compiling once per container (torch.compile): only kept if neither a change of dropout on the same model, nor a new
  model of the same shape, nor switching to evaluation mode recompiles (torch._dynamo's error_on_recompile).
choose(...) then gives, per GPU type and size, S_max = the largest multiple of 27 with overhead + S_max x seconds per step
<= 60 s; within a GPU type the size with the most training tokens per full training; across GPU types the lowest cost
per full training (GPU price plus the container's CPU and memory).

Phase 2, on the chosen GPU at the chosen size, at_size(...): two identical full trainings (same configuration and seed),
the same configuration with another seed, and the learning rates 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 with the other settings at
mid-range (the search space's default configuration: log-scale midpoints for learning rate and weight decay).
"""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import replace
from typing import Any, Callable

import numpy as np

from case_study.train import HYPERPARAMETERS, TrainSettings

BATCH_SIZES = (32, 64, 128)
TARGET_S = 60.0
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
PILOT_SEED = 2026


# The pilot's mid-range configuration: the default configuration of the search space as it was in the pilot (log-scale
# midpoints for learning rate and weight decay, as ConfigSpace computed them). Frozen here because the learning-rate
# range changed after the range check, which would move the default.
PILOT_MID_CONFIG = {"beta2": 0.9495, "dropout": 0.15, "learning_rate": 0.001, "lr_floor": 0.1, "warmup_fraction": 0.1,
                    "weight_decay": 0.0054772255751}
PILOT_LOSS_AT_MID = 2.332299  # the pilot's loss at PILOT_MID_CONFIG, seed 2026, 1,296 steps, A10G (rounded to 6 digits)
PILOT_LR_LOSSES = {1e-4: 3.492569, 3e-4: 2.846334, 1e-3: 2.332299, 3e-3: 2.154487, 1e-2: 2.142484}  # none diverged
RANGE_RATES = (0.02, 0.03, 0.05, 0.1)
RANGE_EXTRA = (0.2, 0.3)  # only if the loss at 0.1 is lower than at 0.05
RANGE_CAP = 0.3


def mid_config() -> dict:
    return dict(PILOT_MID_CONFIG)


def sampled_configs(n: int, seed: int = PILOT_SEED) -> list[dict]:
    from case_study.task import configspace

    cs = configspace()
    cs.seed(seed)
    return [{k: float(c[k]) for k in HYPERPARAMETERS} for c in cs.sample_configuration(n)]


def _peak_gpu_mb() -> float | None:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None


def _reset_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _keep(r: dict) -> dict:
    return {k: r[k] for k in ("steps", "seed", "loss", "diverged", "diverged_step", "raw_loss", "final_train_loss",
                              "wall_s", "train_s", "eval_s")}


def time_size(train_tokens: np.ndarray, eval_tokens: np.ndarray, settings: TrainSettings, device: str | None = None,
              n_evals: int = 10, short: int = 100, long: int = 400, log: Callable[[str], None] = print) -> dict:
    """Seconds per step, per-evaluation overhead and peak memory at one size (see the module docstring)."""
    from case_study.train import TokenData, train

    _reset_peak()
    data = TokenData(train_tokens, eval_tokens, settings, device=device)
    warm = train(mid_config(), 10, 0, data)
    shorts = [train(c, short, 100 + i, data) for i, c in enumerate(sampled_configs(n_evals))]
    longs = [train(mid_config(), long, 200 + i, data) for i in range(2)]
    sps = (statistics.median(r["train_s"] for r in longs) - statistics.median(r["train_s"] for r in shorts)) \
        / (long - short)
    overheads = [r["wall_s"] - short * sps for r in shorts]
    out = {"batch_size": settings.batch_size, "tokens_per_step": settings.batch_size * settings.block_size,
           "seconds_per_step": sps, "tokens_per_second": settings.batch_size * settings.block_size / sps,
           "overhead_median_s": statistics.median(overheads), "overhead_min_s": min(overheads),
           "overhead_max_s": max(overheads), "eval_median_s": statistics.median(r["eval_s"] for r in shorts),
           "peak_gpu_mb": _peak_gpu_mb(), "warmup": _keep(warm), "short": [_keep(r) for r in shorts],
           "long": [_keep(r) for r in longs]}
    log(f"batch {settings.batch_size}: {sps * 1000:.1f} ms/step, overhead {out['overhead_median_s']:.2f} s, "
        f"peak {out['peak_gpu_mb']} MB")
    del data
    _reset_peak()
    return out


def compile_check(train_tokens: np.ndarray, eval_tokens: np.ndarray, settings: TrainSettings,
                  device: str | None = None) -> dict:
    """Does torch.compile recompile between configurations? Each case runs with error_on_recompile on."""
    import torch
    import torch._dynamo

    from case_study.model import GPT, GPTConfig
    from case_study.train import TokenData

    data = TokenData(train_tokens, eval_tokens, settings, device=device)
    s = settings
    x = data.train[: s.batch_size * (s.block_size + 1)].view(s.batch_size, s.block_size + 1).long()

    def build(dropout):
        torch.manual_seed(0)
        return GPT(GPTConfig(block_size=s.block_size, vocab_size=s.vocab_size, n_layer=s.n_layer, n_head=s.n_head,
                             n_embd=s.n_embd, dropout=dropout, bias=s.bias)).to(data.device)

    def step(m):
        _, loss = m(x[:, :-1].contiguous(), x[:, 1:].contiguous())
        loss.backward()
        if data.device.startswith("cuda"):
            torch.cuda.synchronize()

    def set_dropout(model, p):
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = p
            if hasattr(mod, "dropout") and isinstance(getattr(mod, "dropout"), float):
                mod.dropout = p

    out: dict[str, Any] = {}
    torch._dynamo.reset()
    torch._dynamo.config.error_on_recompile = True
    try:
        model = build(0.1)
        cm = torch.compile(model)
        t0 = time.perf_counter()
        step(cm)
        out["first_compile_s"] = time.perf_counter() - t0
        cases = {"dropout_changed_same_model": lambda: (set_dropout(model, 0.2), step(cm)),
                 "new_model_same_shape": lambda: step(torch.compile(build(0.1))),
                 "evaluation_mode": lambda: (model.eval(), step(cm))}
        for name, fn in cases.items():
            try:
                fn()
                out[name] = "no recompilation"
            except Exception as e:  # dynamo's RecompileError (or a wrapped form of it)
                out[name] = f"recompiles: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
    except Exception as e:  # compiling itself failed
        out["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
    finally:
        torch._dynamo.config.error_on_recompile = False
        torch._dynamo.reset()
    out["recompiles"] = "error" in out or any(str(v).startswith("recompiles") for k, v in out.items()
                                              if k not in ("first_compile_s",))
    out["decision"] = "left out (recompiles between configurations)" if out["recompiles"] else \
        "no recompilation seen: compiling once per container could be tested further"
    return out


def measure(train_tokens: np.ndarray, eval_tokens: np.ndarray, base: TrainSettings | None = None,
            batch_sizes=BATCH_SIZES, device: str | None = None, n_evals: int = 10, short: int = 100, long: int = 400,
            log: Callable[[str], None] = print, compile_test: bool = True) -> dict:
    base = base or TrainSettings()
    sizes = [time_size(train_tokens, eval_tokens, replace(base, batch_size=b), device, n_evals, short, long, log)
             for b in batch_sizes]
    comp = compile_check(train_tokens, eval_tokens, replace(base, batch_size=batch_sizes[0]), device) \
        if compile_test else {"skipped": True}
    log(f"compile: {comp}")
    return {"sizes": sizes, "compile": comp}


def s_max_for(sps: float, overhead_s: float, target_s: float = TARGET_S) -> int:
    """The largest multiple of 27 with overhead + S_max x sps <= target (at least 27)."""
    return max(27, int((target_s - overhead_s) / sps / 27) * 27)


def choose(phase1: dict[str, dict], hourly_usd: dict[str, float], target_s: float = TARGET_S) -> dict:
    """phase1: GPU type -> measure(...) output. hourly_usd: GPU type -> container price per hour (GPU + CPU + memory).
    Per GPU type the size with the most training tokens per full training; across types the cheapest full training."""
    table, best = [], {}
    for gpu, m in phase1.items():
        for z in m["sizes"]:
            s_max = s_max_for(z["seconds_per_step"], z["overhead_median_s"], target_s)
            full_s = z["overhead_median_s"] + s_max * z["seconds_per_step"]
            row = {"gpu": gpu, "batch_size": z["batch_size"], "tokens_per_step": z["tokens_per_step"],
                   "seconds_per_step": z["seconds_per_step"], "overhead_s": z["overhead_median_s"],
                   "peak_gpu_mb": z["peak_gpu_mb"], "s_max": s_max, "tokens_per_training": s_max * z["tokens_per_step"],
                   "full_training_s": full_s, "usd_per_training": full_s / 3600 * hourly_usd[gpu]}
            table.append(row)
            if gpu not in best or row["tokens_per_training"] > best[gpu]["tokens_per_training"]:
                best[gpu] = row
    gpu = min(best, key=lambda g: best[g]["usd_per_training"])
    return {"table": table, "best_per_gpu": best, "chosen": best[gpu]}


def at_size(train_tokens: np.ndarray, eval_tokens: np.ndarray, settings: TrainSettings, s_max: int,
            device: str | None = None, learning_rates=LEARNING_RATES, log: Callable[[str], None] = print) -> dict:
    """Phase 2: noise (same seed twice, another seed) and the learning-rate check, at full fidelity S_max."""
    from case_study.train import TokenData, train

    _reset_peak()
    data = TokenData(train_tokens, eval_tokens, settings, device=device)
    mid = mid_config()
    same = [train(mid, s_max, PILOT_SEED, data) for _ in range(2)]
    other = train(mid, s_max, PILOT_SEED + 1, data)
    lrs = [train({**mid, "learning_rate": lr}, s_max, PILOT_SEED, data) for lr in learning_rates]
    for lr, r in zip(learning_rates, lrs):
        log(f"lr {lr:g}: loss {r['loss']:.4f} diverged {r['diverged']} wall {r['wall_s']:.1f} s")
    out = {"s_max": s_max, "batch_size": settings.batch_size, "mid_config": mid,
           "same_seed": [_keep(r) for r in same], "other_seed": _keep(other),
           "same_seed_abs_diff": abs(same[0]["loss"] - same[1]["loss"]),
           "other_seed_abs_diff": abs(same[0]["loss"] - other["loss"]),
           "learning_rates": [{"learning_rate": lr, **_keep(r)} for lr, r in zip(learning_rates, lrs)],
           "full_training_wall_s": [r["wall_s"] for r in same + [other] + lrs], "peak_gpu_mb": _peak_gpu_mb()}
    out["full_training_wall_median_s"] = statistics.median(out["full_training_wall_s"])
    return out


def round_floats(v, nd: int = 6):
    if isinstance(v, float):
        return v if not math.isfinite(v) else round(v, nd)
    if isinstance(v, dict):
        return {k: round_floats(x, nd) for k, x in v.items()}
    if isinstance(v, list):
        return [round_floats(x, nd) for x in v]
    return v


# -- learning-rate range check ---------------------------------------------------
def lr_upper_limit(tested: dict[float, tuple[float, bool]]) -> dict:
    """The rule for the upper limit. tested: rate -> (loss, diverged), all rates tested (the pilot's five and the range check's).
    LR* = the rate with the lowest loss; upper limit = 3 x LR*, but not above the smallest diverged rate, nor above 0.3."""
    best = min(sorted(tested), key=lambda r: tested[r][0])
    diverged = sorted(r for r, (_, dv) in tested.items() if dv)
    upper = 3 * best
    limits = {"3 x LR*": upper}
    if diverged:
        limits["smallest diverged rate"] = diverged[0]
    limits["cap"] = RANGE_CAP
    return {"lr_star": best, "upper": min(limits.values()), "limits": limits, "diverged_rates": diverged}


def range_check(train_tokens: np.ndarray, eval_tokens: np.ndarray, settings: TrainSettings, s_max: int,
                device: str | None = None, log: Callable[[str], None] = print) -> dict:
    """First the code check (PILOT_MID_CONFIG, seed 2026, s_max steps must give PILOT_LOSS_AT_MID exactly, to 6 digits);
    it stops there if not. Then the rates of RANGE_RATES (and RANGE_EXTRA if the loss at 0.1 is below the one at 0.05)."""
    from case_study.train import TokenData, train

    data = TokenData(train_tokens, eval_tokens, settings, device=device)
    mid = mid_config()
    check = train(mid, s_max, PILOT_SEED, data)
    out: dict[str, Any] = {"code_check": {**_keep(check), "expected": PILOT_LOSS_AT_MID,
                                          "equal_to_6_digits": round(check["loss"], 6) == PILOT_LOSS_AT_MID}}
    log(f"code check: {check['loss']!r} (pilot {PILOT_LOSS_AT_MID})")
    if not out["code_check"]["equal_to_6_digits"]:
        out["stopped"] = "the code check differs from the pilot's loss"
        return out
    runs = {}
    for lr in RANGE_RATES:
        runs[lr] = train({**mid, "learning_rate": lr}, s_max, PILOT_SEED, data)
        log(f"lr {lr:g}: {runs[lr]['loss']:.6f} diverged {runs[lr]['diverged']}")
    out["extra_tested"] = runs[0.1]["loss"] < runs[0.05]["loss"]
    if out["extra_tested"]:
        for lr in RANGE_EXTRA:
            runs[lr] = train({**mid, "learning_rate": lr}, s_max, PILOT_SEED, data)
            log(f"lr {lr:g}: {runs[lr]['loss']:.6f} diverged {runs[lr]['diverged']}")
    out["rates"] = [{"learning_rate": lr, **_keep(r), "diverged_reason": r["diverged_reason"]} for lr, r in runs.items()]
    tested = {lr: (loss, False) for lr, loss in PILOT_LR_LOSSES.items()}
    tested.update({lr: (r["loss"], r["diverged"]) for lr, r in runs.items()})
    out["rule"] = lr_upper_limit(tested)
    return out
