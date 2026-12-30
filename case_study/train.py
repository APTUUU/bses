"""train(config, steps, seed): train the small GPT from scratch and return its loss on half A (GPT case study).

The fixed parts:
- Model: case_study/model.py (nanoGPT's definition), 4 layers, 4 heads, embedding 256, context 256, vocabulary
  4,096, nanoGPT's defaults otherwise (bias=True, tied input and output embeddings, GPT-2 initialisation).
- Optimizer: AdamW, beta1 0.9, eps 1e-8; weight decay on every parameter with 2 or more dimensions (weight
  matrices and embeddings), none on biases and LayerNorm weights (nanoGPT's grouping); fused on CUDA. Gradient
  norm clipped to 1.0 (nanoGPT's default).
- Fixed tokens per step: batch_size sequences of block_size tokens (128 x 256 = 32,768 tokens; set by the timing pilot).
- Schedule over the given number of steps: linear warm-up over round(warmup_fraction * steps) steps (Python's
  round), then cosine decay from the peak learning rate to lr_floor * peak at the end.
- Mixed precision: bfloat16 autocast on CUDA (TF32 matmuls allowed); float32 on CPU (the tests).
- Training tokens: the whole train split is copied to the device once (TokenData) and batches are cut there.
  Batch start positions are uniform over the train tokens, drawn up front from numpy's default_rng(seed), so
  the batches do not depend on the device.
- No compilation (no torch.compile).
- Seed: the evaluation's seed (case_study/task.py::eval_seed, from the run's seed and the evaluation index)
  seeds the start positions, torch's generators (initialisation on the CPU, then dropout on the device).
- Result: the mean cross-entropy in nats per token over the first eval_tokens target tokens of the evaluation
  split (half A for the search): non-overlapping windows of block_size targets; the loss is computed in float32.
- Divergence: a training whose loss is NaN or infinite at any point (any training step,
  checked on the device and read every DIVERGENCE_CHECK_EVERY steps, or the final evaluation) gets the value
  ln(vocabulary size) = ln 4096, the uniform-guess loss. Its training stops at the check that sees it; the ledger
  charges its cost in full and the tuning run goes on. Crashes and out-of-memory errors stay failures. A training whose
  final evaluation loss is finite but above ln(vocabulary size) counts as diverged too, so a
  broken training never scores worse than a NaN one.
"""
from __future__ import annotations

import copy
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

HYPERPARAMETERS = ("learning_rate", "weight_decay", "warmup_fraction", "beta2", "dropout", "lr_floor")
DIVERGENCE_CHECK_EVERY = 25  # steps between the checks for a non-finite training loss (each check synchronises once)


def diverged_loss(settings: "TrainSettings") -> float:
    """The value of a diverged training: ln(vocabulary size), the loss of a uniform guess (ln 4096 = 8.318 nats).
    the rule for a diverged training."""
    return math.log(settings.vocab_size)


@dataclass(frozen=True)
class TrainSettings:
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    block_size: int = 256
    vocab_size: int = 4096
    bias: bool = True
    batch_size: int = 128         # sequences per step: 128 x 256 = 32,768 tokens per step (timing pilot)
    eval_tokens: int = 1_048_576  # target tokens of the evaluation split
    eval_batch_size: int = 64     # windows per forward pass in the evaluation (no effect on the value's meaning)
    beta1: float = 0.9
    eps: float = 1e-8
    grad_clip: float = 1.0
    amp: str = "bf16"             # bfloat16 autocast on CUDA; "none" = float32 everywhere

    def to_dict(self) -> dict:
        return asdict(self)


def device_name(device: str | None = None) -> str:
    import torch

    if device is not None:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class TokenData:
    """Token arrays moved to the device once per container: train (for batches) and one evaluation split."""

    def __init__(self, train_tokens: np.ndarray, eval_tokens: np.ndarray, settings: TrainSettings,
                 device: str | None = None):
        import torch

        if train_tokens.dtype != np.uint16 or eval_tokens.dtype != np.uint16:
            raise TypeError("token arrays must be uint16")
        if settings.vocab_size > 32768:
            raise ValueError("token ids must fit in int16")
        self.device = device_name(device)
        self.settings = settings
        if settings.eval_tokens % settings.block_size:
            raise ValueError("eval_tokens must be a multiple of block_size")
        if len(train_tokens) < settings.block_size + 2:
            raise ValueError("the train split is too short")
        # ids < 4096, so the int16 view holds the same numbers; torch has full int16 support on every device
        t0 = time.perf_counter()
        self.train = torch.from_numpy(train_tokens.view(np.int16)).to(self.device)
        self.eval = self._eval_tensor(eval_tokens)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.n_train = len(train_tokens)
        self.load_s = time.perf_counter() - t0

    def _eval_tensor(self, eval_tokens: np.ndarray):
        import torch

        if eval_tokens.dtype != np.uint16:
            raise TypeError("token arrays must be uint16")
        need = self.settings.eval_tokens + 1
        if len(eval_tokens) < need:
            raise ValueError(f"the evaluation split has {len(eval_tokens)} tokens, {need} needed")
        return torch.from_numpy(np.ascontiguousarray(eval_tokens[:need]).view(np.int16)).to(self.device)

    def with_eval(self, eval_tokens: np.ndarray) -> "TokenData":
        """The same training tokens (shared, not copied) with another evaluation split."""
        new = copy.copy(self)
        new.eval = self._eval_tensor(eval_tokens)
        return new


def lr_at(step: int, steps: int, peak: float, warmup_fraction: float, floor: float) -> float:
    """Learning rate of step `step` (0-based) of `steps`: linear warm-up, then cosine to floor * peak."""
    w = round(warmup_fraction * steps)
    if step < w:
        return peak * (step + 1) / w
    progress = (step - w) / max(1, steps - w)
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _autocast(device: str, amp: str):
    import torch

    if amp == "bf16" and device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if amp not in ("bf16", "none"):
        raise ValueError(f"unknown amp setting {amp!r}")
    return nullcontext()


def evaluate_loss(model, data: TokenData) -> float:
    """Mean cross-entropy (nats per token) over data.eval: windows of block_size inputs and their next tokens."""
    import torch

    s = data.settings
    n_win = s.eval_tokens // s.block_size
    x = data.eval[:-1].view(n_win, s.block_size)
    y = data.eval[1:].view(n_win, s.block_size)
    total = torch.zeros((), dtype=torch.float64, device=data.device)
    model.eval()
    with torch.no_grad(), _autocast(data.device, s.amp):
        for i in range(0, n_win, s.eval_batch_size):
            xb, yb = x[i:i + s.eval_batch_size].long(), y[i:i + s.eval_batch_size].long()
            _, loss = model(xb, yb)  # mean over the batch's targets, in float32 (autocast runs cross-entropy in fp32)
            total += loss.double() * yb.numel()
    return float(total.item() / (n_win * s.block_size))


def train(config: Mapping[str, Any], steps: int, seed: int, data: TokenData,
          settings: TrainSettings | None = None, *, return_model: bool = False) -> dict:
    """Train from scratch for `steps` steps with the hyperparameters `config`; return the loss on data.eval and
    the times. Keys: loss (ln(vocab) if diverged), diverged, diverged_step (first non-finite step; steps if only the
    evaluation was non-finite or above ln(vocab); None), diverged_reason, raw_loss (the evaluation loss if finite, else None), wall_s (whole call), train_s,
    eval_s, steps, seed, warmup_steps, n_params, final_train_loss (None if non-finite), device.
    return_model=True (T1 retraining) also returns the trained model under "model"; nothing else changes."""
    import torch

    from case_study.model import GPT, GPTConfig

    s = settings or data.settings
    if s != data.settings:
        raise ValueError("settings differ from the ones the token data were prepared for")
    if int(steps) != steps or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps}")
    steps = int(steps)
    missing = [k for k in HYPERPARAMETERS if k not in config]
    if missing:
        raise ValueError(f"config lacks {missing}")
    dev = data.device
    cuda = dev.startswith("cuda")
    t_start = time.perf_counter()
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.synchronize()

    torch.manual_seed(int(seed))  # CPU initialisation below; also seeds the device's generators (dropout)
    gcfg = GPTConfig(block_size=s.block_size, vocab_size=s.vocab_size, n_layer=s.n_layer, n_head=s.n_head,
                     n_embd=s.n_embd, dropout=float(config["dropout"]), bias=s.bias)
    model = GPT(gcfg).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": float(config["weight_decay"])},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    peak = float(config["learning_rate"])
    opt = torch.optim.AdamW(groups, lr=peak, betas=(s.beta1, float(config["beta2"])), eps=s.eps,
                            **({"fused": True} if cuda else {}))

    rng = np.random.default_rng(int(seed))
    starts = torch.from_numpy(rng.integers(0, data.n_train - s.block_size - 1, size=(steps, s.batch_size))).to(dev)
    window = torch.arange(s.block_size + 1, device=dev)
    warm, floor = float(config["warmup_fraction"]), float(config["lr_floor"])

    model.train()
    loss = None
    first_bad = torch.full((), -1, dtype=torch.long, device=dev)  # first step with a non-finite loss, kept on the device
    diverged_step = None
    for step in range(steps):
        lr = lr_at(step, steps, peak, warm, floor)
        for g in opt.param_groups:
            g["lr"] = lr
        chunk = data.train[starts[step][:, None] + window[None, :]].long()
        with _autocast(dev, s.amp):
            _, loss = model(chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous())  # nanoGPT's forward uses .view
        bad = ~torch.isfinite(loss.detach())
        first_bad = torch.where(bad & (first_bad < 0), torch.full_like(first_bad, step), first_bad)
        if (step + 1) % DIVERGENCE_CHECK_EVERY == 0 or step + 1 == steps:
            if int(first_bad.item()) >= 0:  # one device synchronisation per check
                diverged_step = int(first_bad.item())
                break  # the rest would only train on non-finite numbers; the cost is charged in full anyway
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), s.grad_clip)
        opt.step()
    final_train_loss = float(loss.item())  # synchronises the device
    t_train = time.perf_counter() - t_start

    t0 = time.perf_counter()
    raw = float("nan") if diverged_step is not None else evaluate_loss(model, data)
    t_eval = time.perf_counter() - t0
    reason = None if diverged_step is None else "non-finite training loss"
    if diverged_step is None and not math.isfinite(raw):
        diverged_step, reason = steps, "non-finite evaluation loss"
    elif diverged_step is None and raw > diverged_loss(s):
        diverged_step, reason = steps, "evaluation loss above ln(vocabulary size)"
    diverged = diverged_step is not None
    extra = {"model": model} if return_model else {}
    return {**extra, "loss": diverged_loss(s) if diverged else raw, "diverged": diverged, "diverged_step": diverged_step,
            "diverged_reason": reason,
            "raw_loss": raw if math.isfinite(raw) else None,
            "wall_s": time.perf_counter() - t_start, "train_s": t_train, "eval_s": t_eval,
            "steps": steps, "seed": int(seed), "warmup_steps": round(warm * steps),
            "n_params": sum(p.numel() for p in model.parameters()),
            "final_train_loss": final_train_loss if math.isfinite(final_train_loss) else None, "device": dev}
