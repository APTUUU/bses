# Environments

How the environments of the study are built, and why there are four of them.

The benchmarks need package versions that exclude each other. So the main programs run in one environment, and JAHS-Bench-201 and BoLT
run in small servers with environments of their own. The GPT case study has a fourth environment with GPU packages.

## Groups

| Group | Python | Lock file | Use |
|---|---|---|---|
| main | 3.12.16 (uv-managed CPython) | `requirements/main.lock` (from `requirements/main.in`) | `.venv-main`: BSES, the baselines, carps, YAHPO Gym, PD1, HPO-RL-Bench, the analysis |
| llm (bolt-bench) | 3.12.16 | `requirements/llm.lock` (from `requirements/llm.in`) | BoLT server. In the study at /opt/llm in the Modal image `llm_image` |
| jahs | 3.10.22 (uv-managed CPython) | `requirements/jahs.lock` (from `requirements/jahs.in`) | JAHS-Bench-201 server. In the study at /opt/jahs in the Modal image `jahs_image` |
| o1 | 3.12 | `requirements/o1.lock` (from `requirements/o1.in`) | GPT case study: the packages of main plus CUDA 12.8 torch, tokenizers and huggingface-hub |

The Modal image for main is built from the same `requirements/main.lock`.

To run a JAHS-Bench-201 or BoLT task on your own computer, build the server environment with the commands below and give its
Python in `BSES_JAHS_PYTHON` or `BSES_LLM_PYTHON`.

## llm and jahs groups

In the study both existed only inside Modal images. Each image is
the main image plus a second environment, so the main environment can start the benchmark server
(`benchmarks/servers/`) as a subprocess in the same container (`benchmarks/server_client.py`).

```
uv pip compile requirements/llm.in  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
    --torch-backend cpu --annotation-style line -o requirements/llm.lock
uv pip compile requirements/jahs.in --python-version 3.10 --python-platform x86_64-manylinux_2_28 \
    --annotation-style line -o requirements/jahs.lock
# in the image (experiments/modal_app.py::_group), with uv 0.14.0:
uv venv /opt/<group> --python <3.12|3.10>
uv pip sync requirements/<group>.lock --python /opt/<group>/bin/python [--torch-backend cpu]
```

- **llm** (47 packages): bolt-bench 0.2.0, torch 2.16.0+cpu (CPU-only build from the PyTorch index,
  no CUDA), botorch 0.18.1, gpytorch 1.15.2, numpy 2.5.5, pandas 3.1.2, huggingface-hub 2.8.0,
  safetensors 0.8.0. `uv pip check` is clean. Separate from main because bolt-bench needs numpy>=2.2.
- **jahs** (23 packages): jahs-bench 1.1.0, ConfigSpace 0.4.21, pandas 1.3.5, scikit-learn 1.0.2,
  xgboost 1.5.2, numpy 1.26.4 (bound `numpy<2`), scipy 1.15.3, setuptools 81.0.0 (bound
  `setuptools<82`). All have cp310 manylinux wheels, so nothing is compiled.
  - `setuptools<82`: xgboost 1.5.2 imports `pkg_resources` without
    declaring setuptools, and uv environments contain none, so `import jahs_bench` failed. setuptools
    81.0.0 is the last release with `pkg_resources` (absent from 82.0.0, 83.0.0 and 84.2.1).
  - `uv pip check` reports one finding, "xgboost was built for a different platform". The installed
    file is the 165.5 MiB `xgboost-1.5.2-py3-none-manylinux2014_x86_64.whl`, but its WHEEL metadata says
    `cp39-cp39-manylinux_2_17_x86_64`. xgboost loads its C library through ctypes, so the Python tag
    does not matter. The image build keeps the check's output in its log, prints the WHEEL file, and
    gates on `import jahs_bench, xgboost, ConfigSpace, pandas, sklearn, numpy` instead.
- Server data on the data Volume (under `/data/carps_task_data`): `bolt/hf_hub` (Hugging Face cache, used
  offline at run time) and `jahs_bench_201/assembled_surrogates`.

## main: how it is built

```
uv venv .venv-main --python 3.12
uv pip compile requirements/main.in --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
    --annotation-style line -o requirements/main.lock
uv pip sync requirements/main.lock --python .venv-main
uv pip check --python .venv-main
```

The lock is compiled for linux x86_64 (WSL and Modal). `uv pip check` reports
"All installed packages are compatible" (149 packages).

## main: pinned versions

148 packages from PyPI plus yahpo-gym from git. The full list is `requirements/main.lock`.
Direct dependencies and the pins that matter most:

| Role | Packages |
|---|---|
| Framework | carps 1.1.0, configspace 1.2.2, hydra-core 1.3.8 |
| YAHPO Gym | yahpo-gym 1.0.2 from `git+https://github.com/automl/yahpo_gym@93f5b151d4e2f44daa5314cd10533aafec37d630#subdirectory=yahpo_gym` (automl's fork, commit of 2025-03-26); onnxruntime 1.32.0 |
| MFPBench | mf-prior-bench 1.10.0, xgboost-cpu 3.4.1, scikit-learn 1.10.0 |
| Optimizers | smac 2.4.1, dehb 0.1.2, optuna 5.1.0, nevergrad 1.0.12 (brings cma 4.6.0) |
| Analysis | autorank 1.3.0, rliable 1.2.0 (with arch 7.2.0), scipy 1.17.1, statsmodels 0.15.0, matplotlib 3.11.2 |
| Cloud | modal 1.7.1 |
| Tests | pytest 9.2.0 |
| Held back | numpy 1.26.4 (dehb, mf-prior-bench and yahpo-gym need numpy<2); pandas 2.3.3 and pyarrow 25.0.1 (runtime bounds below) |

## main: sizes

- Download: about 306 MB of wheels, plus the 30 MB Python 3.12.16 build. The largest wheels are
  polars-runtime 52 MB, pyarrow 50 MB, scipy 35 MB, onnxruntime 28 MB and numpy 18 MB.
- Installed: 1.3 GB for `.venv-main`.

## main: choices that differ from the carps installer

1. **yahpo-gym from automl's fork, pinned to a commit.** PyPI's yahpo-gym 1.0.2 requires
   ConfigSpace<=0.6.1, but carps 1.1.0 and SMAC 2.4 need ConfigSpace>=1.0. carps's own installer
   (`install_yahpo.sh`) also uses automl's fork, but unpinned. The fork requires configspace>=1.0.0
   and numpy<2.
2. **xgboost-cpu instead of xgboost.** It is the same library without GPU support. xgboost 3.4.1 on Linux
   pulls nvidia-nccl-cu13 (over 200 MB), and we run only on CPU. MFPBench's PD1 surrogates need xgboost,
   but mf-prior-bench does not declare it outside its `pd1` extra, so nothing requires the `xgboost` name.
3. **Fewer Nevergrad packages.** carps's Nevergrad recipe also installs hyperopt, bayesian-optimization,
   ioh and fcmaes, for other Nevergrad optimizers. Our baselines (CMA-ES, PSO, DE) need only nevergrad.
   bayesian-optimization 1.4.0 still comes in, as a dependency of nevergrad itself.
4. **No pyrfr and no swig.** SMAC 2.4 uses a scikit-learn random forest by default, and pyrfr is an
   optional extra. carps's SMAC recipe still installs swig, but it is only needed to build pyrfr.
5. **Runtime bounds `pyarrow<26` and `pandas<3`.** Two runtime breaks that `uv pip check` did not
   report, because the packages do not declare them:
   - pyarrow 26.0.1 fails on import with "pyarrow requires NumPy 2.0 or newer, found 1.26.4". As a
     result, no parquet file can be read or written, and DEHB logged "History not saved" after each of
     its brackets.
   - arch 7.2.0 fails on import under pandas 3.0.6 (`deprecate_kwarg()` signature), so
     `rliable.library` fails. rliable requires arch<8.

   Tested first in a scratch environment. With the bounds, every top-level module of the environment
   imports (230), and a pandas parquet round trip returns an identical frame. The lock then differs in
   three pins only: pandas 3.0.6 → 2.3.3, pyarrow 26.0.1 → 25.0.1, and pytz 2026.6 (new).
6. **jahs-bench left out.** jahs-bench 1.1.0 requires Python <3.11, ConfigSpace<0.5,
   scikit-learn<1.1, pandas<1.4 and xgboost<1.6. It cannot share an environment with carps on
   Python 3.12. The 3 JAHS-Bench-201 test tasks need another route: a server in an environment of its own.

## Benchmark data

- Root: `data/carps_task_data` (not part of this release). Set `CARPS_TASK_DATA_DIR` to its absolute path, as carps
  requires. carps sets the yahpo_gym data path in memory, so no `~/.config/yahpo_gym` file is needed.
- YAHPO, one scenario: `yahpo_data/rbv2_rpart`. The five files come from slds-lmu/yahpo_data, tag v1.0
  (commit 802d01c653e6aca6427e9f29b74b6194cb83f3c6), and use 1.8 MB (model.onnx is 1,827,105 bytes).
  Each file matches its git blob hash at that tag; the blobs are the same at v1.0.2.
  For comparison: all scenarios take 317 MB at v1.0 (275 MB at v1.0.2), and the full git clone that
  carps's installer makes is 1.6 GB.
- ConfigSpace patch: carps's `patch_yahpo_configspace.py` (adds `q`, renames `default` to
  `default_value`) has been run on this scenario. config_space.json sha256 before:
  86de5b9c8f9bc2f82eaafa099b9920445ce6edbe56509c9736af71d53ef4a630; after: b8e40e8fa5ef969ca5bef0fdfd039217ed753aa7752828bedf2e691149c2d5a2.
- The remaining 9 scenarios the task lists need were downloaded from slds-lmu/yahpo_data
  tag v1.0 (125.7 MB, 48 files; every file matches its git blob hash at the tag).
  - In `yahpo_data/`: iaml_glmnet, iaml_ranger, lcbench, rbv2_glmnet, rbv2_svm, rbv2_xgboost (plus
    rbv2_rpart). For these, every file yahpo-gym reads is identical at v1.0, v1.0.2 and the
    current main branch. lcbench differs only in `param_set.R` (R only) and `model_noisy.onnx` (absent
    at v1.0.2; carps does not use the noisy model).
  - rbv2_aknn, rbv2_ranger, rbv2_super: their `config_space.json` differs between v1.0 and v1.0.2 (the
    models are identical). Used here: v1.0.2 (tag commit e1a472a0), now in `yahpo_data/`; every
    unpatched file matches its blob hash at v1.0.2. The v1.0 copy was deleted. All 10 scenarios take
    122 MB.
  - carps's ConfigSpace patch was run on all scenarios. It is idempotent: rbv2_rpart's hash did not
    change. config_space.json sha256 after the patch:
    - `iaml_glmnet`: ff374a2fa123df443670ba6778b68eaa73dfd05ff146230abc69d9ccded96e0e
    - `iaml_ranger`: 0bdf90d18e87b7056c5807da524ff4d85a55129e42061c704e14461caa1d0df9
    - `lcbench`: 197a726cf22488bd4ebef5b4a1ba8d7bb49ac06aa44e11b863f8ffa31ba32a7b
    - `rbv2_glmnet`: 7a347cb7b659fef93736705cabbfbe863dda51f7a1a186ca8f31c27d005c3df3
    - `rbv2_rpart`: b8e40e8fa5ef969ca5bef0fdfd039217ed753aa7752828bedf2e691149c2d5a2
    - `rbv2_svm`: 35f5559f5e2dc32b8a2d3133598e0a9e8774e72fbbba7bb746be5a24d7e921aa
    - `rbv2_xgboost`: cb9c06d16e5042b5f5b3eb110f368fcf947a5ec151d0922883557eea0da597b9
    - `rbv2_aknn` (v1.0.2): 76b1239d281ff4e67a5a8120c73f551b8761ef050b9ad66419a8162adb36902d
    - `rbv2_ranger` (v1.0.2): bf6f09960a5e7d8dde4d8dfc78c21ae6de330ec8badaaa7adb3f3cc9303c3dfe
    - `rbv2_super` (v1.0.2): 3a9c2c9d79d16d836ad08ccfd3d055ad5f62ec82b6f00dfc0e3b5cd4129feee3

## First small runs

Task `yahpo/rbv2_rpart/1468/repl` from the carps 1.1.0 multi-fidelity dev subset (fidelity repl 1..10,
metric: accuracy, reported negated). carps configs with package defaults, `n_trials=25`, seed 1.
Command, per optimizer:

```
CARPS_TASK_DATA_DIR=$PWD/data/carps_task_data .venv-main/bin/python -m carps.run \
  +optimizer/<randomsearch=config | dehb=multifidelity | smac20=multifidelity> \
  +task/subselection/multifidelity/dev=subset_yahpo_rbv2_rpart_1468_repl \
  seed=1 task.optimization_resources.n_trials=25 baserundir=$PWD/results/smoke
```

| Method | Evaluations | Fidelities | Best (−acc) | Wall time | Peak memory |
|---|---|---|---|---|---|
| Random search | 25 | 10 | −0.6869 | 2.3 s | 250 MB |
| DEHB | 70 | 1.11 / 3.33 / 10 | −0.7885 | 2.8 s | 277 MB |
| SMAC multi-fidelity facade | 63 | 1.11 / 3.33 / 10 | −0.7719 | 17.9 s | 516 MB |

The log of the last run is in `results/raw/smoke__smac_mf.tar.gz`. The DEHB run was repeated after the runtime bounds. It gave
the same 70 evaluations and the same best value, and it saved `history.parquet.gzip`.

## Modal

modal 1.7.1 is in the main lock. To use it, make an account of your own, run `modal setup`, and put the names of your app and Volumes into
`experiments/modal_app.py`. No part of the study needs Modal: every run can also be made locally (see the main README).

### Modal image and data Volume

- Image (`experiments/modal_app.py`): `debian_slim`, Python 3.12, git, then `uv pip install` of
  `requirements/main.lock` (the same lock as on the local computer), `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`,
  `CARPS_TASK_DATA_DIR=/data/carps_task_data`; the repository folders `benchmarks`, `experiments`,
  `bses`, `bses_carps` are added under `/root/proj`. The load check records the versions it ran with
  (carps 1.1.0, yahpo-gym 1.0.2, ConfigSpace 1.2.2, onnxruntime 1.32.0, numpy 1.26.4,
  mf-prior-bench 1.10.0, xgboost-cpu 3.4.1).
- Data Volume, mounted at `/data`, everything under `/data/carps_task_data` (4.47 GB):
  `yahpo_data` 127.5 MB (local copy, sha256 checked), `MFPBench/pd1/surrogates` 2.29 GB (PD1
  surrogates vPaper-Arxiv: 4 benchmarks x {valid_error_rate, train_cost}; no UniRef50 file),
  `hpo_rl_bench` 2.06 GB (9 tasks' grid files 1.917 GB, each checked against its LFS sha256, plus the
  dataset listing at the pinned revision).
- Hugging Face rate limit: the first `setup_data` run stopped with HTTP 429 while fetching the seed 6-9
  files (16 threads). The downloader now honours Retry-After, backs off up to 5 minutes and uses 4
  threads; the rerun skipped the files already present (size and sha256 checked) and finished.
