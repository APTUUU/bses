"""BoLT server: runs in the llm group (Python 3.12, requirements/llm.lock), never in main.

Started by benchmarks/bolt.py through benchmarks/server_client.py:
    <llm python> -I benchmarks/servers/bolt_server.py --problem tokens|model_size --hf-cache DIR [--offline]

Uses the original package, bolt-bench 0.2.0, without changes: HPOMultiFidelityToken or
HPOMultiFidelityModel with the package's default noise (noise_std = the measured _measured_std).
The emulator weights come from the Hugging Face cache DIR (on the data Volume); with --offline
nothing is downloaded (HF_HUB_OFFLINE=1). The first run without --offline (experiments/modal_app.py
::setup_bolt) downloads them through the package itself, at the revisions the package pins.

Request {"op": "evaluate", "x": [8 numbers], "noise": bool, "noise_seed": int or null}
- x is the package's own input vector: the 7 hyperparameters in the package's order and units, then
  the fidelity (tokens in [0, 1]; model size 0 or 1). The main side builds it (benchmarks/bolt.py).
- noise=true: torch.manual_seed(noise_seed), then prob(X), which adds the package's Gaussian noise.
  The same x and noise_seed always give the same value. noise=false: prob(X, noise=False), the
  noiseless emulator mean (used for scoring only).
Response {"value": raw emulator score (higher is better), "cost": prob.cost(X)}.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _protocol  # noqa: E402

PROBLEMS = {"tokens": "HPOMultiFidelityToken", "model_size": "HPOMultiFidelityModel"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=sorted(PROBLEMS), required=True)
    ap.add_argument("--hf-cache", required=True)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    out = _protocol.protect_stdout()
    try:
        os.environ["HF_HUB_CACHE"] = args.hf_cache  # before huggingface_hub is imported
        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch

        import bolt

        torch.set_num_threads(1)
        cls = getattr(bolt, PROBLEMS[args.problem])
        prob = cls()  # package defaults: noise_std = _measured_std, negate=False
        if args.problem == "tokens":
            weights = {f"{cls.hf_repo}@{cls.hf_revision}": prob.model_path}
        else:
            weights = {f"{cls.hf_repo_high_fid}@{cls.hf_revision_high_fid}": prob.model_path_high_fid,
                       f"{cls.hf_repo_low_fid}@{cls.hf_revision_low_fid}": prob.model_path_low_fid}
        info = {
            "problem": args.problem,
            "class": cls.__name__,
            "dim": prob.dim,
            "bounds": [list(b) for b in prob._bounds],
            "continuous_inds": list(prob.continuous_inds),
            "discrete_inds": list(prob.discrete_inds),
            "categorical_inds": list(prob.categorical_inds),
            "noise_std": float(prob.noise_std) if prob.noise_std is not None else None,
            "measured_std": cls._measured_std,
            "optimal_value": cls._optimal_value,
            "weights_sha256": {k: sha256(p) for k, p in weights.items()},
            "offline": args.offline,
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("bolt-bench", "torch", "botorch", "numpy", "huggingface-hub",
                                                 "safetensors")},
        }
    except Exception as e:
        return _protocol.fail_to_start(out, e)

    def handle(req: dict) -> dict:
        if req.get("op") != "evaluate":
            raise ValueError(f"unknown op {req.get('op')!r}")
        x = torch.tensor([req["x"]], dtype=torch.double)
        if x.shape != (1, prob.dim):
            raise ValueError(f"x must have {prob.dim} numbers, got shape {tuple(x.shape)}")
        if req["noise"]:
            if req.get("noise_seed") is None:
                raise ValueError("noise=true needs a noise_seed")
            torch.manual_seed(int(req["noise_seed"]))
            y = prob(x)
        else:
            y = prob(x, noise=False)
        return {"value": float(y.reshape(-1)[0]), "cost": float(prob.cost(x).reshape(-1)[0])}

    return _protocol.serve(handle, info, out)


if __name__ == "__main__":
    raise SystemExit(main())
