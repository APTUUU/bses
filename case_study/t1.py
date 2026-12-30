"""T1 retraining and S1 sample stories (docs/protocols/gpt_case_study.md, sections 3 and 4). Exploratory.

The one place, with case_study/analysis.py, that reads half B (allow_test=True; study rule 5): the optimizers and
the runner never do.

- plan(runs_root): for each of the 16 tuning runs its final recipe (case_study/analysis.py::final_recipe: the incumbent
  configuration at B, the evaluation that made it the incumbent, that evaluation's seed and stored half-A value), and
  for each method its median run (analysis.py::s1_runs). Made on the local computer from the downloaded results and passed
  to the container.
- run(plan, ...) in one container: each recipe is trained once more at 1,296 steps with that seed (case_study/train.py,
  unchanged), evaluated on half A (in train(), as in the tuning runs) and on half B (the first 1,048,576 target tokens of
  half B, the same evaluation). A diverged retraining gets ln(4096) on both halves. The retrained half-A loss is compared
  with the stored value; a difference is recorded, never a reason to stop. For the median run of each method the same
  model then writes from the three fixed prompts (case_study/sample.py; seed 2026 per prompt, 200 new tokens,
  temperature 0.8, full softmax).
- Files under <out_dir> (on Modal: results/o1/t1/ on the results Volume): plan.json, rows.jsonl (one row per
  retraining), s1.jsonl (one row per story), meta.json (status ok or failed with the error and traceback, study
  rule 4; counts, times, environment, code commit), DONE (written last). A folder with DONE is skipped; one without it
  (a container lost to the infrastructure and restarted by Modal) runs again in full.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from case_study import sample
from case_study.analysis import METHODS, final_recipe, load_tuning_runs, s1_runs

ROW_KEYS = ("loss", "raw_loss", "diverged", "diverged_step", "diverged_reason", "final_train_loss", "wall_s", "train_s",
            "eval_s", "steps", "seed", "warmup_steps")


def plan(runs_root: str | Path) -> dict:
    runs = load_tuning_runs(runs_root)
    failed = [(r["method"], r["seed"], r["error"]) for r in runs if r["status"] != "ok"]
    items = [final_recipe(r) for r in runs if r["status"] == "ok"]
    return {"items": items, "s1_runs": s1_runs(runs), "failed_runs": failed,
            "s1": {"prompts": list(sample.PROMPTS), "seed": sample.SEED, "temperature": sample.TEMPERATURE,
                   "n_new": sample.N_NEW}}


def run(the_plan: dict, data, b_tokens, settings, tok, out_dir: str | Path, *, environment: dict | None = None,
        expected_gpu: str | None = None, extra_meta: dict | None = None, log: Callable[[str], None] = print) -> dict:
    """data: TokenData with half A as its evaluation split; b_tokens: the half-B token array (read with allow_test)."""
    from case_study.train import diverged_loss, evaluate_loss, train

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return {"skipped": True, **json.loads((out / "meta.json").read_text())}
    for name in ("meta.json", "rows.jsonl", "s1.jsonl"):
        (out / name).unlink(missing_ok=True)
    (out / "plan.json").write_text(json.dumps(the_plan, indent=1))
    meta: dict[str, Any] = {"kind": "o1_t1", "n_expected": len(the_plan["items"]), "s1_runs": the_plan["s1_runs"],
                            "s1_settings": the_plan["s1"], "environment": environment,
                            "start_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(extra_meta or {})}
    rows: list[dict] = []
    stories: list[dict] = []
    t0 = time.perf_counter()
    try:
        if expected_gpu is not None and (environment or {}).get("gpu") != expected_gpu:
            raise RuntimeError(f"the T1 retraining runs only on {expected_gpu}, not on {(environment or {}).get('gpu')!r}")
        data_b = data.with_eval(b_tokens)
        bad = diverged_loss(settings)
        s1 = the_plan["s1"]
        for it in the_plan["items"]:
            r = train(it["config"], int(it["steps"]), int(it["seed"]), data, settings, return_model=True)
            model = r.pop("model")
            tb = time.perf_counter()
            if r["diverged"]:
                b_raw, b_loss, b_reason = None, bad, "the retraining diverged"
            else:
                b_raw = evaluate_loss(model, data_b)
                b_ok = b_raw == b_raw and b_raw not in (float("inf"), float("-inf")) and b_raw <= bad
                b_loss, b_reason = (b_raw, None) if b_ok else (bad, "half-B loss non-finite or above ln(vocabulary size)")
            row = {"method": it["method"], "run_seed": it["run_seed"], "job_id": it["job_id"],
                   "eval_index": it["eval_index"], "seed": it["seed"], "config": it["config"],
                   "stored_value": it["stored_value"], "half_a_loss": r["loss"], "half_b_loss": b_loss,
                   "half_b_raw_loss": b_raw, "half_b_reason": b_reason, "half_b_eval_s": time.perf_counter() - tb,
                   "half_a_equal": r["loss"] == it["stored_value"], **{f"train_{k}": r[k] for k in ROW_KEYS},
                   "diverged": r["diverged"]}
            rows.append(row)
            log(f"T1 {it['method']} seed {it['run_seed']} done (half-A equal to the stored value: {row['half_a_equal']})")
            if the_plan["s1_runs"].get(it["method"]) == it["run_seed"]:
                for p in s1["prompts"]:
                    ids = sample.sample_ids(model, sample_prompt_ids(tok, p), n_new=int(s1["n_new"]),
                                            temperature=float(s1["temperature"]), seed=int(s1["seed"]), amp=settings.amp)
                    stories.append({"method": it["method"], "run_seed": it["run_seed"], "prompt": p, "ids": ids,
                                    "text": decode(tok, ids)})
                log(f"S1 {it['method']} seed {it['run_seed']}: {len(s1['prompts'])} stories")
            del model
        missing = [m for m in METHODS if m in the_plan["s1_runs"] and not any(s["method"] == m for s in stories)]
        if missing:
            raise RuntimeError(f"no S1 stories for {missing}")
        meta["status"], meta["error"] = "ok", None
    except Exception as e:  # saved, never hidden (study rule 4)
        meta["status"], meta["error"] = "failed", f"{type(e).__name__}: {e}"
        meta["traceback"] = traceback.format_exc()
        log(meta["traceback"])
    meta["n_trainings"] = len(rows)
    meta["n_diverged"] = sum(int(r["diverged"]) for r in rows)
    meta["n_half_a_equal"] = sum(int(r["half_a_equal"]) for r in rows)
    meta["n_stories"] = len(stories)
    meta["training_s"] = sum(r["train_wall_s"] for r in rows)
    meta["wall_time_s"] = time.perf_counter() - t0
    meta["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "s1.jsonl", "w") as f:
        for s in stories:
            f.write(json.dumps(s) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(meta["status"] + "\n")
    return meta


def sample_prompt_ids(tok, prompt: str) -> list[int]:
    from case_study.data import encode_story

    return encode_story(tok, prompt)


def decode(tok, ids) -> str:
    from case_study.data import decode as _decode

    return _decode(tok, ids)
