"""Check 4: the counts of part B from the result archives, with code of its own (nothing is imported from this repository).

Usage: .venv-main/bin/python -I post_hoc/short_trainings/count_archives.py <archive folder> <output.json>
Reads test__<method>.tar.gz as a stream; nothing is unpacked and the archives are not changed. The SHA-256 of each archive is compared
with SHA256SUMS_archives.txt of the same folder.
"""
import hashlib
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    sums = {}
    for line in (folder / "SHA256SUMS_archives.txt").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[Path(name.lstrip("*")).name] = digest
    per_method, runs, pairs, shas = {}, {}, set(), {}
    for method in ("bses", "hyperband", "dehb", "smac_mf"):
        path = folder / f"test__{method}.tar.gz"
        with open(path, "rb") as f:
            shas[method] = hashlib.file_digest(f, "sha256").hexdigest() == sums[path.name]
        total, n_runs, seen_runs = 0, 0, defaultdict(set)
        with tarfile.open(path, "r|gz") as tar:
            for m in tar:
                parts = Path(m.name).parts
                if parts[-1] != "evals.jsonl":
                    continue
                task, seed = parts[-3], parts[-2]
                if not seed.removeprefix("seed").isdigit():
                    continue
                configs = set()
                for raw in tar.extractfile(m).read().splitlines():
                    row = json.loads(raw)
                    if row["cum_cost"] <= 50:
                        configs.add(tuple(sorted((k, repr(v)) for k, v in row["config"].items())))
                if seed in seen_runs[task]:
                    raise SystemExit(f"{method} {task} {seed} appears twice")
                seen_runs[task].add(seed)
                n_runs += 1
                total += len(configs)
                pairs.update((task, c) for c in map(hash_config, configs))
        per_method[method], runs[method] = total, {"runs": n_runs, "tasks": len(seen_runs)}
        print(method, total, runs[method], "archive hash ok:", shas[method], flush=True)
    result = {"candidates_per_method": per_method, "different_task_configuration_pairs": len(pairs), "runs": runs,
              "archive_sha256_ok": shas}
    print("pairs", len(pairs))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


def hash_config(items):
    return hashlib.sha256(repr(items).encode()).digest()


if __name__ == "__main__":
    main()
