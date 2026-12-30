"""Version, source and license of every benchmark the study uses.

Usage: .venv-main/bin/python post_hoc/licences.py
Writes out/benchmarks_licences.csv. Every license statement is read again at its source (CHECKS): the script stops if the
words are not there. "not found" means that the places named in the row were looked at and state no license.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from post_hoc.common import OUT, ROOT

SITE = ROOT / ".venv-main/lib/python3.12/site-packages"
RAW = "https://raw.githubusercontent.com"
GYM = "93f5b151d4e2f44daa5314cd10533aafec37d630"
D10, D102 = "802d01c653e6aca6427e9f29b74b6194cb83f3c6", "e1a472a061fec6df2e090b3c72fe560d858c2062"
RL = "82be25c97b2fe7f4af4557cb13f7cceee4b96413"

CHECKS = [  # (URL or installed file, words that must be there)
    (f"{RAW}/automl/yahpo_gym/{GYM}/yahpo_gym/LICENSE", ["Apache License, Version 2.0"]),
    (f"{RAW}/slds-lmu/yahpo_data/{D10}/LICENSE", ["licensed under the following GPL-v3 license", "GNU AFFERO GENERAL PUBLIC LICENSE"]),
    (f"{RAW}/slds-lmu/yahpo_data/{D102}/LICENSE", ["Apache License, Version 2.0"]),
    (ROOT / "data/carps_task_data/yahpo_data/lcbench/README.txt", ["released under the Apache 2.0 license"]),
    (f"{RAW}/automl/LCBench/master/LICENSE", ["Apache License"]),
    (f"{RAW}/slds-lmu/yahpo_gym/main/README.md", ["10.6084/m9.figshare.11662422.v1, Apache License, Version 2.0"]),
    (f"{RAW}/google-research/hyperbo/main/README.md", ["The data is licensed under the CC-BY 4.0 license"]),
    (SITE / "mf_prior_bench-1.10.0.dist-info/licenses/LICENSE.txt", ["Apache License", "Version 2.0"]),
    ("https://pypi.org/pypi/jahs-bench/1.1.0/json", ["License :: OSI Approved :: MIT License"]),
    (f"{RAW}/automl/jahs_bench_201/main/LICENSE", ["MIT License"]),
    ("https://pypi.org/pypi/bolt-bench/0.2.0/json", ["License :: OSI Approved :: MIT License"]),
    ("https://huggingface.co/chewwt/hpo_qwen8b_emulator/raw/v0.2.0/README.md", ["license: mit"]),
    ("https://huggingface.co/chewwt/hpo_qwen4b_emulator/raw/v0.2.0/README.md", ["license: mit"]),
    (SITE / "carps-1.1.0.dist-info/licenses/LICENSE", ["BSD License", "Neither the name of the copyright holder"]),
]

ROWS = [  # benchmark, part, version or commit used, source, license, where it is stated
    ("YAHPO Gym", "code (yahpo-gym)", f"1.0.2, automl's fork at commit {GYM}", "https://github.com/automl/yahpo_gym", "Apache-2.0",
     "yahpo_gym/LICENSE at that commit"),
    ("YAHPO Gym", "surrogates and spaces of iaml_glmnet, iaml_ranger, lcbench, rbv2_glmnet, rbv2_rpart, rbv2_svm, rbv2_xgboost",
     f"yahpo_data tag v1.0 (commit {D10})", "https://github.com/slds-lmu/yahpo_data/tree/v1.0",
     "GPL-type: the file says \"GPL-v3\" and then gives the text of the GNU Affero GPL v3 (AGPL-3.0)",
     "LICENSE of yahpo_data at tag v1.0. For lcbench see the LCBench rows. Later tags are Apache-2.0"),
    ("YAHPO Gym", "surrogates and spaces of rbv2_aknn, rbv2_ranger, rbv2_super", f"yahpo_data tag v1.0.2 (commit {D102})",
     "https://github.com/slds-lmu/yahpo_data/tree/v1.0.2", "Apache-2.0", "LICENSE of yahpo_data at tag v1.0.2"),
    ("LCBench", "surrogate used (through YAHPO Gym)", f"yahpo_data tag v1.0 (commit {D10}), folder lcbench",
     "https://github.com/slds-lmu/yahpo_data/tree/v1.0/lcbench", "Apache-2.0",
     "README.txt and LICENSE-2.0.txt in the lcbench folder (its README.txt names the DOI 10.6084/m9.figshare.13286105, which is "
     "NAS-Bench-301's, not LCBench's)"),
    ("LCBench", "original data behind the surrogate (data_2k_lw.zip)", "figshare version 1, DOI 10.6084/m9.figshare.11662422.v1",
     "https://doi.org/10.6084/m9.figshare.11662422.v1", "Apache-2.0, according to YAHPO Gym",
     "YAHPO Gym's README, list of sources. The figshare record itself shows no licence; the code repository automl/LCBench is Apache-2.0 (LICENSE)"),
    ("PD1", "original data behind the surrogates", "pd1.tar.gz (no version number)", "https://github.com/google-research/hyperbo#pd1-benchmark",
     "CC BY 4.0", "README of google-research/hyperbo, section PD1 benchmark"),
    ("PD1", "surrogates used", "mf-prior-bench surrogates vPaper-Arxiv", "https://ml.informatik.uni-freiburg.de/research-artifacts/mfp-bench/vPaper-Arxiv/surrogates.zip",
     "not found", "mf-prior-bench's README and package state no licence for the archive; its web folder cannot be listed (HTTP 403)"),
    ("PD1", "code that queries them (mf-prior-bench)", "1.10.0", "https://github.com/automl/mf-prior-bench", "Apache-2.0",
     "LICENSE.txt in the installed package"),
    ("JAHS-Bench-201", "code (jahs-bench)", "1.1.0", "https://github.com/automl/jahs_bench_201", "MIT",
     "PyPI metadata of jahs-bench 1.1.0; LICENSE in the repository"),
    ("JAHS-Bench-201", "surrogates used", "v1.1.0, assembled_surrogates.tar",
     "https://ml.informatik.uni-freiburg.de/research-artifacts/jahs_bench_201/v1.1.0/assembled_surrogates.tar", "not found (for the archive itself)",
     "the repository's README gives the download command but no licence for the archive (the repository's LICENSE is MIT); its web "
     "folder cannot be listed (HTTP 403)"),
    ("BoLT", "code (bolt-bench)", "0.2.0", "https://github.com/chewwt/bolt", "MIT", "PyPI metadata of bolt-bench 0.2.0"),
    ("BoLT", "emulators used", "revision v0.2.0", "https://huggingface.co/chewwt/hpo_qwen8b_emulator ; https://huggingface.co/chewwt/hpo_qwen4b_emulator",
     "MIT", "model cards at revision v0.2.0 (license: mit)"),
    ("HPO-RL-Bench", "data used", f"Hugging Face revision {RL}", "https://huggingface.co/datasets/gresashala/HPO-RL-Bench-data", "not found",
     "the dataset has no card, no licence tag and no LICENSE file"),
    ("HPO-RL-Bench", "official code (not used; our loader follows it)", "-", "https://github.com/releaunifreiburg/HPO-RL-Bench", "not found",
     "no LICENSE file, and the README names no licence"),
    ("carps", "framework, task definitions and optimizer wrappers", "1.1.0", "https://github.com/automl/CARP-S", "BSD, 3 clauses",
     "LICENSE in the installed package"),
]


def get(src) -> str:
    if isinstance(src, Path):
        return src.read_text()
    with urllib.request.urlopen(src, timeout=20) as r:
        return r.read().decode()


def no_licence() -> None:
    """The three places behind HPO-RL-Bench's "not found"."""
    files = [f["path"] for f in json.loads(get(f"https://huggingface.co/api/datasets/gresashala/HPO-RL-Bench-data/tree/{RL}"))]
    code = [f["name"] for f in json.loads(get("https://api.github.com/repos/releaunifreiburg/HPO-RL-Bench/contents"))]
    readme = get(f"{RAW}/releaunifreiburg/HPO-RL-Bench/main/README.md").lower()
    if any("licen" in f.lower() or "readme" in f.lower() for f in files) or any("licen" in f.lower() for f in code) or "licen" in readme:
        raise RuntimeError("HPO-RL-Bench: there is a licence statement after all")


def main() -> None:
    with ThreadPoolExecutor(8) as ex:
        extra = ex.submit(no_licence)
        for (src, words), text in zip(CHECKS, ex.map(lambda c: get(c[0]), CHECKS)):
            flat = " ".join(text.split())
            for w in words:
                if w not in flat:
                    raise RuntimeError(f"{src}: {w!r} is not there")
        extra.result()
    t = pd.DataFrame(ROWS, columns=["benchmark", "part", "version or commit used", "source link", "licence", "where the licence is stated"])
    t.to_csv(OUT / "benchmarks_licences.csv", index=False)
    print(len(CHECKS), "statements confirmed at their source")
    print(t[["benchmark", "part", "licence"]].to_string())


if __name__ == "__main__":
    main()
