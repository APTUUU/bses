"""Tests of exploratory/gpt_post_hoc.py (exploratory, post hoc) on constructed data with known answers: the evaluation counts
and cost shares per level, the ranks and rank changes with ties, Spearman of the rank change with log10(learning rate),
the mojibake count, the hash check of the train files, and a whole run that has no half-B file to read."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from case_study import analysis as A
from case_study import data as D
from exploratory import gpt_post_hoc as P

S = A.S_MAX
LR = [1e-4, 1e-3, 1e-2, 1e-1, 3e-2]


def ev(i: int, steps: int) -> dict:
    return {"eval_index": i, "fidelity": float(steps), "cost": steps / S}


# ---- (a) -----------------------------------------------------------------------------------------------------------

def test_level_use_known_counts_and_shares():
    rows = [ev(i, s) for i, s in enumerate([48] * 27 + [144] * 9 + [432] * 3 + [S] * 2)]
    u = P.level_use(rows)
    assert (u["n_48"], u["n_144"], u["n_432"], u["n_1296"], u["n_evals"]) == (27, 9, 3, 2, 41)
    assert u["total_cost"] == pytest.approx(5.0)  # 1 + 1 + 1 + 2
    assert [u[f"share_{lv}"] for lv in A.LEVELS] == pytest.approx([0.2, 0.2, 0.2, 0.4])
    assert sum(u[f"share_{lv}"] for lv in A.LEVELS) == pytest.approx(1.0)


def test_level_use_unknown_level_is_an_error():
    with pytest.raises(P.PostHocError, match="not one of the levels"):
        P.level_use([ev(0, 48), ev(1, 100)])


def test_level_use_per_method_median_min_max():
    per_run = pd.DataFrame([{"method": "M", "seed": s, "status": "ok", **P.level_use([ev(0, S)] * n + [ev(1, 48)] * 27)}
                            for s, n in enumerate([1, 2, 3, 6])])
    t = P.level_use_per_method(per_run, ["M"]).iloc[0]
    assert t["n"] == 4 and t["n_1296_median"] == 2.5 and t["n_1296_min"] == 1 and t["n_1296_max"] == 6
    assert t["n_48_median"] == 27 and t["share_1296_min"] == pytest.approx(0.5) and t["share_1296_max"] == pytest.approx(6 / 7)


# ---- (b) -----------------------------------------------------------------------------------------------------------

# five configurations; losses at 48, 144, 432, 1296 steps
LOSSES = {0: [1.0, 3.0, 5.0, 3.0], 1: [1.0, 2.0, 4.0, 2.0], 2: [5.0, 1.0, 3.0, 1.0], 3: [2.0, 4.0, 1.0, 4.0],
          4: [3.0, 2.0, 2.0, 2.0]}


def rel_frame(losses=LOSSES) -> pd.DataFrame:
    return pd.DataFrame([{"config_index": i, "steps": lv, "loss": v[j], "diverged": False}
                         for i, v in losses.items() for j, lv in enumerate(A.LEVELS)])


def config(i: int) -> dict:
    return {"learning_rate": LR[i], "weight_decay": 0.01 * (i + 1), "warmup_fraction": 0.05, "beta2": 0.95,
            "dropout": 0.1, "lr_floor": 0.02 * i}


def test_ranks_and_rank_changes_with_ties():
    configs = pd.DataFrame([{"config_index": i, **config(i)} for i in range(5)])
    ch = P.rank_changes(rel_frame(), configs).set_index("config_index")
    # 1296: [3, 2, 1, 4, 2] -> ranks [4, 2.5, 1, 5, 2.5]; 48: [1, 1, 5, 2, 3] -> [1.5, 1.5, 5, 3, 4]
    assert list(ch["rank_1296"]) == [4, 2.5, 1, 5, 2.5]
    assert list(ch["rank_48"]) == [1.5, 1.5, 5, 3, 4]
    assert list(ch["rank_change_48"]) == [-2.5, -1.0, 4.0, -2.0, 1.5]
    assert list(ch["rank_change_144"]) == [0.0] * 5  # 144 steps = 1296 steps
    # 432: [5, 4, 3, 1, 2] -> ranks [5, 4, 3, 1, 2]; change [1, 1.5, 2, -4, -0.5]
    assert list(ch["rank_change_432"]) == [1.0, 1.5, 2.0, -4.0, -0.5]
    assert list(ch["learning_rate"]) == LR and list(ch["lr_floor"]) == [0.0, 0.02, 0.04, 0.06, 0.08]
    sp = P.rank_change_spearman(ch.reset_index()).set_index("steps")["spearman_rank_change_log10_lr"]
    # log10(lr) ranks [1, 2, 3, 5, 4]; 48: change ranks [1, 3, 5, 2, 4], sum d^2 = 14 -> 1 - 6*14/120 = 0.3
    assert sp[48] == pytest.approx(0.3)
    assert math.isnan(sp[144])  # a constant rank change has no correlation
    # 432: change ranks [3, 4, 5, 1, 2], sum d^2 = 32 -> 1 - 6*32/120 = -0.6
    assert sp[432] == pytest.approx(-0.6)


def write_reliability(root: Path, n: int = 40, change_config: int | None = None):
    for k in range(4):
        d = root / f"part{k}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(10 * k, 10 * k + 10):
            for j, lv in enumerate(A.LEVELS):
                c = {"learning_rate": 1e-4 * (i + 1), "weight_decay": 0.01, "warmup_fraction": 0.1, "beta2": 0.95,
                     "dropout": 0.1, "lr_floor": 0.1}
                if i == change_config and lv == S:
                    c["dropout"] = 0.2
                # loss at 1296 = i; at the lower levels the order is reversed for even and kept for odd configurations
                loss = float(i) if lv == S else float(i if i % 2 else 100 - i) + j
                rows.append({"config_index": i, "config": c, "steps": lv, "loss": loss, "diverged": False, "seed": i})
        (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "meta.json").write_text(json.dumps({"status": "ok", "n_trainings": 40, "n_trainings_expected": 40}))
        (d / "DONE").write_text("ok\n")


def test_configuration_that_changes_between_levels_is_an_error(tmp_path):
    write_reliability(tmp_path, change_config=7)
    with pytest.raises(P.PostHocError, match="configuration 7"):
        P.load_reliability_configs(tmp_path)


def test_figure_is_written(tmp_path):
    configs = pd.DataFrame([{"config_index": i, **config(i)} for i in range(5)])
    ch = P.rank_changes(rel_frame(), configs)
    paths = P.figure_rank_change(ch, P.rank_change_spearman(ch), tmp_path / "f")
    assert [p.name for p in paths] == ["f.png", "f.pdf"] and all(p.stat().st_size > 0 for p in paths)


# ---- (c) -----------------------------------------------------------------------------------------------------------

MB = "\u00e2\u20ac"
TEXTS = ["", f"He said {MB}\u0153hi{MB}\u009d.", "plain story", f"{MB}{MB} twice", "\u00e2 alone", "\u20ac alone",
         "\u00e2 \u20ac apart", f"end {MB}", "\u201cproper quotes\u201d", ""]


def test_count_mojibake_known():
    c = P.count_mojibake(TEXTS)
    assert c == {"rows": 10, "stories": 8, "with_pattern": 3}  # empty texts are not stories; each story counted once
    assert c["with_pattern"] == sum(MB in t for t in TEXTS if t)  # the plain Python count


def write_train(data_dir: Path, parts: list[list[str]], monkeypatch) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = [f"data/train-0000{k}-of-0000{len(parts)}-x.parquet" for k in range(len(parts))]
    files = {}
    for n, texts in zip(names, parts):
        p = data_dir / "raw" / n
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"text": texts}), p)
        files["raw/" + n] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
    monkeypatch.setitem(D.PARQUET, "train", names)
    monkeypatch.setattr(D, "load_frozen", lambda path=None: {"files": files})


def test_mojibake_in_train_files(tmp_path, monkeypatch):
    write_train(tmp_path, [TEXTS[:5], TEXTS[5:], [f"x{MB}y", "y"]], monkeypatch)
    t = P.mojibake_in_train(tmp_path).set_index("file")
    assert list(t["with_pattern"]) == [2, 1, 1, 4] and list(t["stories"]) == [4, 4, 2, 10] and list(t["rows"]) == [5, 5, 2, 12]
    assert t.loc["all train files", "share"] == pytest.approx(0.4)


def test_mojibake_refuses_a_changed_train_file(tmp_path, monkeypatch):
    write_train(tmp_path, [TEXTS[:5], TEXTS[5:]], monkeypatch)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"text": ["changed"]}), tmp_path / "raw" / D.PARQUET["train"][1])
    with pytest.raises(ValueError, match="differ from the frozen record"):
        P.mojibake_in_train(tmp_path)


# ---- the whole run -------------------------------------------------------------------------------------------------

def write_run(root: Path, method: str, seed: int, steps: list[int]):
    d = root / method / A.TASK_SLUG / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{**ev(i, s), "value": 3.0} for i, s in enumerate(steps)]
    meta = {"method_id": method, "seed": seed, "status": "ok", "error": None, "total_cost": sum(s / S for s in steps)}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "DONE").write_text("ok\n")


def test_whole_run_without_any_half_b_file(tmp_path, monkeypatch):
    runs = tmp_path / "o1"  # no t1 folder and no validation data exist: the run must not need them
    for m in A.METHODS:
        for s in range(A.N_SEEDS):
            write_run(runs, m, s, [S] * 2 if m == "random_search" else [48] * (27 * (s + 1)) + [S])
    write_reliability(runs / "reliability")
    data = tmp_path / "data"
    write_train(data, [TEXTS], monkeypatch)
    r = P.run(runs, data, tmp_path / "out")
    t = r["tables"]
    pm = t["per_method"].set_index("method")
    labels = A._labels()
    bses = pm.loc[labels["bses"]]
    assert bses["n_48_median"] == 67.5 and bses["n_48_min"] == 27 and bses["n_48_max"] == 108 and bses["n_1296_median"] == 1
    assert bses["share_48_min"] == pytest.approx(0.5) and bses["share_48_max"] == pytest.approx(0.8)
    assert pm.loc[labels["random_search"], "share_1296_median"] == 1.0
    # odd configurations keep their order and even ones are reversed at every lower level: the rank change is not monotone
    # in the learning rate, so only its range is checked here; the exact values are checked above
    assert len(t["rank_change"]) == 40 and set(t["spearman"]["steps"]) == {48, 144, 432}
    assert t["mojibake"].set_index("file").loc["all train files", "with_pattern"] == 3
    names = {p.name for p in (tmp_path / "out").iterdir()}
    for stem in ("level_use_per_run", "level_use_per_method", "rank_change_configurations", "rank_change_spearman",
                 "mojibake_count"):
        assert {f"{stem}.csv", f"{stem}.tex"} <= names
    assert {"f_rank_change_lr.png", "f_rank_change_lr.pdf", "report_o1_post_hoc.md"} <= names
    assert "Exploratory, post hoc" in (tmp_path / "out" / "report_o1_post_hoc.md").read_text()
