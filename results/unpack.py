"""Put the stored results where the programs of the study look for them.

Usage:  python results/unpack.py [test] [dev] [population_check] [other] [gpt] [short_trainings] [inputs]
        (no name: everything)

  test, dev, population_check   the archives results/raw/<group>__<method>.tar.gz, unpacked to results/<group>/<method>/
  other                         the small archives: pilot, reuse_check, bses_check and smoke
  gpt                           results/raw/gpt, copied to results/o1_volume/o1 and results/o1_t1/t1
  short_trainings               the questions and raw answers of the short trainings, unpacked to post_hoc/short_trainings/work/
  inputs                        results/inputs, copied to results/<phase>/scores, results/dev/selection, results/setup_data,
                                results/population_check_scores and paper_assets/

Nothing is computed here. A folder or a file that is already there stays as it is. The unpacked files are copies and are
listed in .gitignore.
"""
from __future__ import annotations

import shutil
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
ROOT, RAW, INPUTS = RESULTS.parent, RESULTS / "raw", RESULTS / "inputs"
WORK = ROOT / "post_hoc" / "short_trainings" / "work"
GROUPS = ("test", "dev", "population_check", "other", "gpt", "short_trainings", "inputs")
COPIES = {
    "gpt": [(RAW / "gpt" / "o1", RESULTS / "o1_volume" / "o1"), (RAW / "gpt" / "t1", RESULTS / "o1_t1" / "t1")],
    "inputs": [(INPUTS / "scores" / "test", RESULTS / "test" / "scores"),
               (INPUTS / "scores" / "dev", RESULTS / "dev" / "scores"),
               (INPUTS / "development_selection", RESULTS / "dev" / "selection"),
               (INPUTS / "setup_data", RESULTS / "setup_data"),
               (INPUTS / "population_check_scores", RESULTS / "population_check_scores"),
               (INPUTS / "test", ROOT / "paper_assets" / "test"),
               (INPUTS / "gpt", ROOT / "paper_assets" / "o1"),
               (INPUTS / "parallel", ROOT / "paper_assets" / "parallel")]}


def archives(group: str) -> list[Path]:
    known = ("test", "dev", "population_check", "short_trainings")
    files = sorted(RAW.glob("*.tar.gz"))
    if group == "other":
        return [f for f in files if f.name.split("__")[0] not in known]
    return [f for f in files if f.name.split("__")[0] == group]


def unpack(archive: Path) -> str:
    phase, method = archive.name.removesuffix(".tar.gz").split("__", 1)
    target = WORK if phase == "short_trainings" else RESULTS / phase / method
    if target.exists():
        return f"{target.relative_to(ROOT)}: already there"
    with tarfile.open(archive, "r:gz") as t:
        t.extractall(WORK.parent if target == WORK else RESULTS, filter="data")
    return f"{target.relative_to(ROOT)}: unpacked"


def copy(source: Path, target: Path) -> str:
    n = 0
    for f in sorted(source.rglob("*")):
        t = target / f.relative_to(source)
        if f.is_file() and not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, t)
            n += 1
    return f"{target.relative_to(ROOT)}: {n} files copied"


def main(names: list[str]) -> None:
    unknown = set(names) - set(GROUPS)
    if unknown:
        raise SystemExit(f"unknown: {sorted(unknown)}. Choose from {', '.join(GROUPS)}")
    names = names or list(GROUPS)
    todo = [a for g in names if g not in COPIES for a in archives(g)]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(unpack, todo):
            print(line, flush=True)
    for g in names:
        for source, target in COPIES.get(g, []):
            print(copy(source, target), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
