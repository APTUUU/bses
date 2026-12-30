"""The data set behind every prototype, development and test task, and the test tasks whose data set is not new.

Usage: .venv-main/bin/python post_hoc/dataset_map.py   (after openml_fetch.py)
Writes out/dataset_map.csv, out/shared_datasets.csv and out/dataset_differences.md.

How an instance is read: YAHPO Gym's README, "A note on OpenML Task IDs": rbv2_* and iaml_* instances are OpenML data set
ids, lcbench instances are OpenML task ids. Each number was asked both ways; the script stops if a record contradicts this.
Two tasks share a data set if they have the same OpenML data set id, or the same image data set outside OpenML.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from post_hoc.common import OUT, task_rows

README = "YAHPO Gym README, 'A note on OpenML Task IDs'"
IMAGE = {  # scenario -> (name, the same data on OpenML or None, source)
    "cifar100_wideresnet_2048": ("CIFAR-100", None, "PD1 benchmark name in mf-prior-bench 1.10.0 (cifar100)"),
    "imagenet_resnet_512": ("ImageNet", None, "PD1 benchmark name in mf-prior-bench 1.10.0 (imagenet)"),
    "lm1b_transformer_2048": ("LM1B (One Billion Word)", None, "PD1 benchmark name in mf-prior-bench 1.10.0 (lm1b)"),
    "translatewmt_xformer_64": ("WMT translation", None, "PD1 benchmark name in mf-prior-bench 1.10.0 (translate_wmt)"),
    "cifar10": ("CIFAR-10", None, "JAHS-Bench-201 task name; not taken from OpenML"),
    "fashion_mnist": ("Fashion-MNIST", "40996", "JAHS-Bench-201 task name; not taken from OpenML. Same images as OpenML data set 40996"),
    "colorectal_histology": ("Colorectal histology", None, "JAHS-Bench-201 task name; not taken from OpenML"),
}
EXPECTED_PROTOTYPE = ["yahpo/rbv2_ranger/40923/trainsize", "yahpo/rbv2_svm/40981/repl", "yahpo/lcbench/189865/epoch",
                      "yahpo/lcbench/167190/epoch", "yahpo/rbv2_aknn/1590/repl", "jahs_bench_201/cifar10"]
EXPECTED_DEVELOPMENT = ["yahpo/rbv2_rpart/18/repl", "yahpo/rbv2_super/1479/repl", "yahpo/rbv2_super/458/repl",
                        "yahpo/rbv2_aknn/24/repl", "yahpo/rbv2_aknn/24/trainsize", "yahpo/rbv2_glmnet/54/repl",
                        "yahpo/rbv2_aknn/40996/trainsize", "jahs_bench_201/fashion_mnist"]


def resolve(r: dict, rec: dict) -> tuple[str, str, str, str | None]:
    """(data set id, name, source of the mapping, key used to compare data sets)"""
    b, s, i = r["benchmark"], r["scenario"], r["instance"]
    if b == "yahpo" and s == "lcbench":
        t = rec["task"][i]
        if "error" in t:
            raise RuntimeError(f"lcbench/{i} is not an OpenML task")
        d = t["dataset_id"]
        return d, rec["data"][d]["name"], f"OpenML task {i} -> data set {d} ({t['url']}); lcbench ids are task ids: {README}", f"openml:{d}"
    if b == "yahpo" and s.startswith(("rbv2_", "iaml_")):
        d = rec["data"][i]
        if "error" in d:
            raise RuntimeError(f"{s}/{i} is not an OpenML data set")
        return i, d["name"], f"the instance is the OpenML data set id ({d['url']}): {README}", f"openml:{i}"
    if b == "yahpo" and s == "nb301":
        return "", "CIFAR-10", "NAS-Bench-301 is a benchmark on CIFAR-10; not an OpenML instance", "image:CIFAR-10"
    if s in IMAGE:
        name, same, src = IMAGE[s]
        return "", name, src, f"openml:{same}" if same else f"image:{name}"
    if b == "synthetic":
        return "", "none (synthetic function)", "MF-Hartmann function, no data set", None
    if b == "hpo_rl_bench":
        return "", f"none (RL environment {i})", "HPO-RL-Bench: agents are trained in the environment, no data set", None
    if b == "bolt":
        return "", "not found (fine-tuning data of Qwen3 LoRA)", "bolt-bench 0.2.0 documentation of the HPO problems names no data set", None
    raise RuntimeError(f"no rule for {r}")


def main() -> None:
    rec = json.loads((OUT / "openml_records.json").read_text())
    rows = []
    for r in task_rows():
        d, name, src, key = resolve(r, rec)
        rows.append({"list": r["list"], "task": r["task"], "instance": r["instance"], "dataset_id": d, "dataset_name": name,
                     "source of the mapping": src, "key": key})
    m = pd.DataFrame(rows)
    ids = m[m["dataset_id"] != ""].drop_duplicates("dataset_id")
    twice = ids[ids["dataset_name"].str.lower().duplicated(keep=False)]
    if len(twice):
        raise RuntimeError(f"one name under two OpenML ids, look at these by hand:\n{twice}")
    m.drop(columns="key").to_csv(OUT / "dataset_map.csv", index=False)

    shared = []
    for _, t in m[(m["list"] == "test") & m["key"].notna()].iterrows():
        hit = {k: m.loc[(m["list"] == k) & (m["key"] == t["key"]), "task"].tolist() for k in ("prototype", "development")}
        if hit["prototype"] or hit["development"]:
            shared.append({"test_task": t["task"], "dataset_id": t["key"].split(":")[1] if t["key"].startswith("openml") else "",
                           "dataset_name": t["dataset_name"], "shared_with_prototype": "yes" if hit["prototype"] else "no",
                           "shared_with_development": "yes" if hit["development"] else "no",
                           "prototype_tasks": "; ".join(hit["prototype"]), "development_tasks": "; ".join(hit["development"])})
    s = pd.DataFrame(shared)
    s.to_csv(OUT / "shared_datasets.csv", index=False)

    proto = s.loc[s["shared_with_prototype"] == "yes", "test_task"].tolist()
    dev = s.loc[s["shared_with_prototype"] == "no", "test_task"].tolist()
    lines = ["# Shared data sets: found against expected", ""]
    for title, found, exp in (("Shared with a prototype task", proto, EXPECTED_PROTOTYPE),
                              ("In addition, shared with a development task", dev, EXPECTED_DEVELOPMENT)):
        extra, missing = sorted(set(found) - set(exp)), sorted(set(exp) - set(found))
        lines += [f"## {title}: {len(found)} found, {len(exp)} expected", "",
                  f"- Found but not expected: {', '.join(extra) or 'none'}", f"- Expected but not found: {', '.join(missing) or 'none'}", ""]
    t = m[(m["list"] == "test") & m["key"].notna()]
    inside = t[t["key"].duplicated(keep=False)].groupby("key")["task"].agg("; ".join)
    lines += ["## Test tasks that share a data set with each other (not asked for, not used in any check)", ""]
    lines += [f"- {k}: {v}" for k, v in inside.items()]
    lines += ["", "## Related data under another OpenML id (not counted as shared: the rule compares data set ids)", "",
              "- mfeat-factors (12), mfeat-karhunen (16) and mfeat-morphological (18) are \"one of a set of 6 datasets describing features of "
              "handwritten numerals\", from the same 2,000 digits (OpenML descriptions). 16 is a prototype task (rbv2_xgboost/16), 18 is a "
              "development and a test task, 12 is the test task yahpo/lcbench/167152/epoch, which is in neither list.",
              "- Australian (40981) \"is derived from credit-approval\" (29), the development task rbv2_super/29. The test task "
              "rbv2_svm/40981 is already in the list, through the prototypes."]
    (OUT / "dataset_differences.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(s[["test_task", "dataset_id", "dataset_name", "prototype_tasks", "development_tasks"]].to_string())
    print(m.groupby("list").size().to_dict())


if __name__ == "__main__":
    main()
