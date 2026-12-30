> [!NOTE]
> **Repository Notice:** The original repository for this project was lost and is not public. This repository is a clean recreation of the codebase, reflecting the final state of the BSES algorithm as used in the TDK thesis (**November 2025**), along with all experiments and results.


# BSES: Bio-Swarm-Evolution Strategy Optimizer

Code and results of the thesis "Bio-Swarm-Evolution Strategy Optimizer: A Hybrid Approach for Hyperparameter Optimization in
Deep Learning" by Mouhamed Aziz Laabidi, University of Debrecen, Faculty of Informatics.

BSES tunes the hyperparameters of a model when a full training is expensive and a shorter training is possible. A particle swarm, an
evolution strategy, and one random draw propose candidates for the same race. Every candidate gets a short training. The best third
gets a training that is three times as long, and this repeats until one or two candidates have a full training. Both search methods
learn from the results. BSES also measures how well the short trainings rank the candidates. With this measurement it chooses the
length of the next first training, and it decides whether the evolution strategy may learn from short trainings. In the last quarter
of the budget, the search moves close to the best configuration found so far.

![One generation of BSES: propose, race, learn, check](figures/fig_generation.png)

*Figure 3.1 of the thesis: one generation of BSES.*

## Main results

BSES and eight baselines ran on 47 test tasks with 20 seeds and a budget of 50 full trainings (50 FFE) per run. The table is Table 5.2
of the thesis. The first three numbers count the tasks on which BSES has the lower, the higher, or the same median regret.

| Baseline | lower | higher | same | corrected p | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Random search | 37 | 8 | 2 | 0.0003 | BSES is better |
| Hyperband | 36 | 7 | 4 | 0.0010 | BSES is better |
| DEHB | 36 | 8 | 3 | 0.0002 | BSES is better |
| CMA-ES | 37 | 9 | 1 | 0.0007 | BSES is better |
| PSO | 37 | 8 | 2 | 0.0003 | BSES is better |
| DE | 37 | 8 | 2 | 0.0009 | BSES is better |
| TPE | 22 | 22 | 3 | 0.8822 | **no difference was shown** |
| SMAC with Hyperband | 15 | 22 | 10 | 0.3673 | **no difference was shown** |

The limits:

- No difference was shown to TPE and to SMAC with Hyperband. SMAC with Hyperband is probably slightly better than BSES, by less than
  0.005 in regret (Section 5.7, exploratory).
- No difference was shown for any single part of BSES (Table 5.5). The results hold for BSES as a whole, not for its parts.
- At 50 FFE, BSES has only the third best mean rank (3.24), after TPE (2.97) and SMAC with Hyperband (2.99). At 10 FFE it has the best
  mean rank (3.16).
- On 8 of the 47 tasks, random search has the lower regret. On four tasks, the shortest trainings reject more than half of the good
  configurations (Section 5.10, post hoc).
- The case study with a small GPT (Chapter 6) and the simulation with several GPUs (Chapter 7) are exploratory.

## Installation

You need Linux on x86-64 (or WSL on Windows), Git, and [uv](https://docs.astral.sh/uv/). The study used Python 3.12.16 and uv 0.14.0.
Run all commands in the main folder of this repository.

```bash
uv venv .venv-main --python 3.12
uv pip sync requirements/main.lock --python .venv-main/bin/python
source .venv-main/bin/activate
```

This environment is enough for BSES, the baselines, the analysis, the figures, and most benchmarks. There are three more environments,
because some packages exclude each other:

| Environment | Python | Lock file | Needed for | Reason |
| --- | --- | --- | --- | --- |
| main | 3.12.16 | `requirements/main.lock` | everything except the rows below | |
| jahs | 3.10.22 | `requirements/jahs.lock` | the 3 JAHS-Bench-201 tasks | jahs-bench needs Python below 3.11 and old versions of ConfigSpace and scikit-learn |
| llm | 3.12.16 | `requirements/llm.lock` | the 2 BoLT tasks | bolt-bench needs numpy 2.2 or newer, and the main environment needs numpy below 2 |
| o1 | 3.12 | `requirements/o1.lock` | training the small GPT | needs PyTorch with CUDA 12.8 |

```bash
uv venv .venv-jahs --python 3.10
uv pip sync requirements/jahs.lock --python .venv-jahs/bin/python
uv venv .venv-llm --python 3.12
uv pip sync requirements/llm.lock --python .venv-llm/bin/python --torch-backend cpu
uv venv .venv-o1 --python 3.12
uv pip sync requirements/o1.lock --python .venv-o1/bin/python --torch-backend cu128
export BSES_JAHS_PYTHON=$PWD/.venv-jahs/bin/python BSES_LLM_PYTHON=$PWD/.venv-llm/bin/python
```

The main program starts JAHS-Bench-201 and BoLT as small servers in their own environments. More details are in
[docs/environments.md](docs/environments.md).

**Settings for exact numbers.** The study fixed three settings of the numerical libraries, so that the results do not depend on the
processor. The cloud launcher sets them itself. Set them in every shell in which you run a job:

```bash
export OPENBLAS_CORETYPE=Prescott OPENBLAS_NUM_THREADS=1
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR X86_V4"
```

Without them, a run is still valid, but it can take another path than the stored run. The values of BoLT
differ in the eighth decimal between processors even with these settings, and a search with SMAC can then take another path.

## Quick start

This repeats one stored run of the study: BSES tunes a decision tree on dataset 1468 (a surrogate of YAHPO Gym) with a budget of 50 full
trainings. The first commands load the surrogate, about 2 MB.

```bash
git clone --depth 1 --branch v1.0 --filter=blob:none --sparse https://github.com/slds-lmu/yahpo_data.git data/carps_task_data/yahpo_data
git -C data/carps_task_data/yahpo_data sparse-checkout set rbv2_rpart
export CARPS_TASK_DATA_DIR=$PWD/data/carps_task_data
python -m carps.container.recipes.benchmarks.YAHPO.patch_yahpo_configspace

JOB=$(grep '"bses_S01"' experiments/jobs/dev.jsonl | grep 'rbv2_rpart/1468/repl' | head -1)
PYTHONHASHSEED=0 python -m experiments.runner --job "$JOB" --results-root results/quick_start --data-root data/carps_task_data
```

The run took 24 seconds in a new environment and 7 seconds after that. The last line of the output is:

```text
{"status": "ok", "error": null, "n_evals": 249, "total_cost": 50.2, "incumbent_value": -0.780403733253479, "wall_time_s": ...}
```

The value is the negative accuracy, so BSES found a setting with an accuracy of 0.780. Every training is listed in
`results/quick_start/dev/bses_S01/yahpo__rbv2_rpart__1468__repl/seed0/evals.jsonl`. The rows are the same as in the stored archive
`results/raw/dev__bses_S01.tar.gz`, apart from the times. `bses_S01` is BSES with its default setting.

## BSES on your own problem

You need a search space, a training function with a fidelity, and a budget. This example tunes a small neural network on the digits data
of scikit-learn. The fidelity is the number of epochs. Save it as `own_problem.py` in the main folder and run `python own_problem.py`.

```python
"""Tune a small neural network on the digits data of scikit-learn with BSES."""
from ConfigSpace import Categorical, ConfigurationSpace, Float, Integer
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from benchmarks.cost import FidelitySpec, Ledger
from bses.optimizer import BSES
from bses_carps.encoding import Encoder, fidelity_levels

# 1. The search space
space = ConfigurationSpace()
space.add(Float("learning_rate", (1e-4, 1e-1), log=True), Integer("units", (8, 128), log=True),
          Float("alpha", (1e-6, 1e-1), log=True), Categorical("activation", ["relu", "tanh"]))

# 2. The training function: a configuration and a fidelity go in, a loss comes out (lower is better)
X, y = load_digits(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X / 16, y, test_size=0.3, random_state=0)


def train(config, epochs):
    model = MLPClassifier((config["units"],), activation=config["activation"], alpha=config["alpha"],
                          learning_rate_init=config["learning_rate"], random_state=0)
    for _ in range(epochs):
        model.partial_fit(X_train, y_train, classes=range(10))
    return 1 - model.score(X_val, y_val)


# 3. The fidelity (1 to 27 epochs) and the budget (the cost of 20 full trainings)
epochs = FidelitySpec("epochs", min=1, max=27, integer=True)
ledger = Ledger(epochs, budget=20)

# 4. The loop
encoder, levels = Encoder(space), fidelity_levels(epochs)          # levels: {0: 1, 1: 3, 2: 9, 3: 27} epochs
bses = BSES(encoder.meta, sorted(levels), ledger.budget, seed=0)
while not ledger.exhausted:
    x, level = bses.ask()
    result = ledger.evaluate(train, encoder.decode(x), levels[level])
    bses.tell(result.value, result.cost)

print(f"{len(ledger.records)} trainings, cost {ledger.total_cost:.2f} full trainings")
print("best validation error:", round(ledger.incumbent_value, 4))
print("best configuration:", dict(ledger.incumbent_config))
```

Output after about 12 seconds (the last digits can differ on another computer):

```text
212 trainings, cost 20.00 full trainings
best validation error: 0.0241
best configuration: {'activation': 'relu', 'alpha': 0.0053874531246, 'learning_rate': 0.0691426852283, 'units': 45}
```

- The fidelity needs a smallest and a largest value. BSES uses up to four levels: 1/27, 1/9, 1/3, and all of the largest value.
- The loss must be a finite number, and lower is better.
- BSES needs 3.7 to 6.3 FFE for its first full training on the test tasks. A smaller budget gives no result.
- The settings in `bses/defaults.py` are the ones of the thesis. You do not have to change them.
- The best validation error is optimistic. Measure the final model on test data that BSES did not see.

## Reproduction

**All result tables from the stored results:**

```bash
python results/rebuild_tables.py --figures
```

It reads the archives of the 13,160 test runs, builds the result tables and compares them with `results/tables/`, writes the rows of the
appendix tables, prints the numbers of Chapter 5, and draws the figures again. It took 46 to 60 seconds on a laptop with 8 cores.

Table 4.2 has its own command. It takes about ten seconds and compares the raw prototype runs with the numbers of the thesis:

```bash
python results/raw/prototype_runs/rebuild_table_4_2.py
```

**The analysis programs of the study.** They read unpacked results. The times are from the same laptop, with several programs running at
the same time.

| Part of the thesis | Command | Time |
| --- | --- | --- |
| first step for all rows below | `python results/unpack.py` | 131 s |
| Main analysis, Chapter 5 | `python -m analysis.run --phase test` | 223 s |
| Development phase, Appendix B | `python -m analysis.selection` | 109 s |
| Bayesian test and fixed targets, Appendix D | `python -m exploratory.bayes_and_targets` | 291 s |
| Tasks without shared datasets, Section 5.6 | `python post_hoc/posthoc_shared.py` | 11 s |
| Short trainings, Sections 5.9 and 5.10 | `python -m post_hoc.short_trainings.build` | 116 s |
| GPT case study, Chapter 6 | `python -m case_study.analysis --runs results/o1_volume/o1 --t1 results/o1_t1/t1` | 20 s |
| Parallel evaluation, Chapter 7 | `python -m exploratory.parallel_check` | 33 s |

**The runs themselves.** One job is one method on one task with one seed. `experiments/jobs/` lists all jobs of the development and the
test phase, and the runner of the quick start runs any of them. Set `PYTHONHASHSEED` to the seed of the job, because the search of SMAC
depends on it. Set the three processor settings of the installation too. A test task needs one more variable. It is a lock from the time of
the study: no method was allowed to touch a test task before the code was frozen.

```bash
JOB=$(grep '"bses"' experiments/jobs/test.jsonl | grep 'rbv2_rpart/' | head -1)
BSES_TEST_PHASE_ALLOWED=1 PYTHONHASHSEED=0 python -m experiments.runner --job "$JOB" --results-root results/quick_start --data-root data/carps_task_data
```

[experiments/README.md](experiments/README.md) explains how to get the data of the other benchmarks. The study ran all jobs on the cloud
service [Modal](https://modal.com). These commands need an account and your own names at the top of the launcher files:

| Experiment | Command | Time in the study |
| --- | --- | --- |
| Development phase, 7,750 runs | `modal run --detach experiments/modal_app.py::launch --phase dev` | 10 minutes |
| Test phase, 13,160 runs | `modal run --detach experiments/modal_app.py::launch --phase test` | 16 minutes |
| GPT case study, 16 runs | `modal run --detach case_study/modal_gpt.py::launch` | see Table F.3 of the thesis |
| Short trainings, Sections 5.9 and 5.10 | `python -m post_hoc.short_trainings.ask --launch` | not measured here |
| PSO and DE with a population of 10 | `python -m post_hoc.population_check.launch --launch` | not measured here |

The two times are the first start and the last end in `post_hoc/out/run_times.json`. The parallel evaluation is a simulation from the logs
of the GPT runs and needs no new training.

**Tests:** `pytest -q` runs the tests of the main folder. The two later checks have their own tests:
`pytest -q post_hoc/short_trainings/tests` and `pytest -q post_hoc/population_check/tests`. Tests that need benchmark data, PyTorch, or the
Git history of the study are skipped, and the output names the reason.

## From the thesis to the files

`R` stands for `python results/rebuild_tables.py --figures`. All tables of `results/tables/tables/` are named without their folder.
"Text" means that the table holds no computed result.

| Thesis | Script | Result file |
| --- | --- | --- |
| Figure 1.1 | `figures/fig_intro.py` (R) | `results/raw/gpt/o1/reliability/` |
| Figure 2.1 | `figures/fig_background.py` (R) | none, a drawing |
| Figures 3.1, 3.2, 4.1 | `figures/fig_generation.tex`, `fig_race.tex`, `fig_phases.tex` | none, drawings |
| Figure 3.3 | `figures/fig_run.py` (R) | `results/raw/gpt/o1/bses/o1__tinystories_gpt/seed1/` |
| Tables 1.1, 2.1, 2.2, 3.1 to 3.6, 4.1, 4.3, 4.4, 5.1, 8.1, 8.2 | text | settings: `docs/bses_spec.md`, `experiments/methods.yaml`, `experiments/tasks/` |
| Section 3.8, two implementations with the same candidates | `tests/test_bses_t1_reference.py` | `reference/` |
| Table 4.2, prototype rounds | `results/raw/prototype_runs/rebuild_table_4_2.py` | `results/raw/prototype_runs/`, reports in `prototype_rounds/` |
| Table 5.2, main tests; Figure 5.1 | `figures/results_data.py`, `fig_results.py` (R); in the study `analysis/run.py` | `wilcoxon_tests_50_FFE.csv` |
| Figures 5.2 and 5.3, ranks | `figures/fig_results.py` (R); `analysis/run.py` | `regret_of_every_run.csv.gz`, `median_regret_10_FFE.csv`, `median_regret_50_FFE.csv` |
| Table 5.3, cost of the same result | `figures/results_data.py` (R) | `regret_of_every_run.csv.gz` |
| Table 5.4, Figure 5.4, domains | `figures/fig_results.py` (R) | `median_regret_50_FFE.csv`, `tasks.csv` |
| Figure 5.5, reinforcement learning | `figures/fig_results.py` (R) | `results/inputs/test/tables/rl_interquartile_mean.csv` |
| Table 5.5, Figure 5.6, versions without one part | `figures/results_data.py`, `fig_results.py` (R) | `wilcoxon_tests_50_FFE.csv` |
| Table 5.6, activity of the parts | `figures/results_data.py` (R) | `results/raw/test__bses.tar.gz` |
| Tables 5.7, C.1, C.2, robustness checks | `figures/make_appendix.py` (R); `post_hoc/posthoc_shared.py` | `wilcoxon_tests_50_FFE.csv`, `post_hoc/out/` |
| Figure 5.7, Table D.1, Bayesian test | `exploratory/bayes_and_targets.py`; drawn by R | `bayes_all_widths.csv` |
| Table D.2, fixed targets | `exploratory/bayes_and_targets.py`; rows by R | `fixed_targets.csv` |
| Table 5.8, optimizer time | `figures/results_data.py` (R) | `meta.json` of the runs in `results/raw/` |
| Tables 5.9, 5.10, C.7, Figure 5.8, the 699,509 candidates | `post_hoc/short_trainings/`; `figures/short_trainings.py`, `fig_discussion.py` (R) | `short_trainings.csv`, `post_hoc/short_trainings/out/candidates.csv.gz` |
| Table C.6, PSO and DE with a population of 10 | `post_hoc/population_check/`; `post_hoc/population_tables.py` (R) | `population_10_*.csv`, `post_hoc/population_check/out/` |
| Table E.1, published results | `analysis/published_results.py` reads the values from the carps paper; rows by `figures/make_appendix.py` (R) | `published_results.csv` |
| Figure 6.1, 6.2, 6.3, Tables 6.1 to 6.3, F.1 to F.4, GPT case study | `case_study/analysis.py`, `exploratory/gpt_post_hoc.py`; `figures/fig_gpt.py`, `make_appendix.py` (R) | `gpt_*.csv`, `results/raw/gpt/` |
| Figures 7.1, 7.2, Tables 7.1, 7.2, G.1, G.2, parallel evaluation | `exploratory/parallel_check.py`; `figures/fig_par.py`, `make_appendix.py` (R) | `parallel_*.csv` |
| Tables A.1, A.3, A.4, Figure A.1 | `figures/make_appendix.py` (R) | `tasks.csv`, `median_regret_*.csv` |
| Table A.2, search spaces | text | `post_hoc/out/task_details.csv` |
| Tables B.1 to B.4 | `figures/make_appendix.py` (R); `analysis/selection.py` | `development_settings.csv`, `post_hoc/out/` |
| Tables C.3, C.4, C.5 | `figures/make_appendix.py` (R) | `median_regret_50_FFE.csv`, `test_metric.csv`, `runs_that_ended_early.csv` |
| Tables H.1, H.2 | `figures/make_appendix.py` (R) | `requirements/*.lock`, `post_hoc/out/benchmarks_licences.csv` |

The tables in the chapters of the thesis were typed by hand from these files. The tables of the appendix were written by the scripts,
apart from Tables A.2 and C.6.

## Folders

| Folder | Content |
| --- | --- |
| [bses/](bses/README.md) | the optimizer. It needs only NumPy and SciPy |
| [bses_carps/](bses_carps/README.md) | connects BSES with search spaces of ConfigSpace and with the carps framework |
| [benchmarks/](benchmarks/README.md) | benchmark code and servers, and the cost model that all methods share |
| [experiments/](experiments/README.md) | task lists, method settings, job lists, the runner, the cloud launcher |
| [analysis/](analysis/README.md) | the main analysis of the study |
| [case_study/](case_study/README.md) | the case study with a small GPT (Chapter 6) |
| [exploratory/](exploratory/README.md) | Bayesian test, fixed targets, parallel simulation (Chapter 7) |
| [post_hoc/](post_hoc/README.md) | work after the test results were known: short trainings, population of 10, shared datasets |
| [prototype_rounds/](prototype_rounds/README.md), [reference/](reference/README.md) | the five prototype rounds with the ideas that failed, and the prototype code |
| [docs/](docs/README.md) | specification of BSES, the protocols, the choice of the tasks, environments, names |
| [figures/](figures/README.md) | figures of the thesis and the scripts that draw them and write the appendix tables |
| [results/](results/README.md) | result tables, inputs of the analysis, raw results of every run |
| [requirements/](requirements/README.md), [tests/](tests/README.md) | lock files, tests |
| [paper_assets/](paper_assets/README.md) | empty; the analysis programs write here |

Some file names and stored results use short labels of the study, such as `o1` for the GPT case study or `bses_A1` for BSES without the
swarm. [docs/names.md](docs/names.md) explains all of them.

Stored results and protocols name commit ids such as `540508c`. They are internal version ids of the code. Some checks compare the code
with the Git history of the study. Here they are skipped, and one line in the output says so.

## Sources of the benchmarks and the data

No benchmark data is part of this repository, with one exception. The results on HPO-RL-Bench tasks contain values from that benchmark: the complete result grids in `results/inputs/scores/`, and single values
in the run logs and in the short trainings. We found no license for this data, and our licenses do not cover these values. Ask the
authors of HPO-RL-Bench for their permission before you publish them again.

The table is Table H.2 of the thesis.

| Benchmark | Part | Version | Address |
| --- | --- | --- | --- |
| YAHPO Gym | Package yahpo-gym | 1.0.2, fork of automl at commit 93f5b151d4e2f44daa5314cd10533aafec37d630 | <https://github.com/automl/yahpo_gym> |
|  | Surrogates of iaml_glmnet, iaml_ranger, lcbench, rbv2_glmnet, rbv2_rpart, rbv2_svm, rbv2_xgboost | yahpo_data tag v1.0 (commit 802d01c653e6aca6427e9f29b74b6194cb83f3c6) | <https://github.com/slds-lmu/yahpo_data/tree/v1.0> |
|  | Surrogates of rbv2_aknn, rbv2_ranger, rbv2_super | yahpo_data tag v1.0.2 (commit e1a472a061fec6df2e090b3c72fe560d858c2062) | <https://github.com/slds-lmu/yahpo_data/tree/v1.0.2> |
| LCBench | Learning curves behind the surrogate | figshare version 1, DOI 10.6084/m9.figshare.11662422.v1 | <https://doi.org/10.6084/m9.figshare.11662422.v1> |
| PD1 | Results behind the surrogates | pd1.tar.gz without a version number | <https://github.com/google-research/hyperbo#pd1-benchmark> |
|  | Surrogates | mf-prior-bench surrogates vPaper-Arxiv | <https://ml.informatik.uni-freiburg.de/research-artifacts/mfp-bench/vPaper-Arxiv/surrogates.zip> |
|  | Package mf-prior-bench | 1.10.0 | <https://github.com/automl/mf-prior-bench> |
| JAHS-Bench-201 | Package jahs-bench | 1.1.0 | <https://github.com/automl/jahs_bench_201> |
|  | Surrogates | v1.1.0, assembled_surrogates.tar | <https://ml.informatik.uni-freiburg.de/research-artifacts/jahs_bench_201/v1.1.0/assembled_surrogates.tar> |
| BoLT | Package bolt-bench | 0.2.0 | <https://github.com/chewwt/bolt> |
|  | Emulators of the 4B and the 8B model | revision v0.2.0 | <https://huggingface.co/chewwt/hpo_qwen8b_emulator>, <https://huggingface.co/chewwt/hpo_qwen4b_emulator> |
| HPO-RL-Bench | Stored learning curves | revision 82be25c97b2fe7f4af4557cb13f7cceee4b96413 | <https://huggingface.co/datasets/gresashala/HPO-RL-Bench-data> |
|  | Code of the authors; our loader follows it |  | <https://github.com/releaunifreiburg/HPO-RL-Bench> |
| carps | Framework, tasks, and optimizers | 1.1.0 | <https://github.com/automl/CARP-S> |
| TinyStories | Stories of the GPT study | revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64 | <https://huggingface.co/datasets/roneneldan/TinyStories> |
| nanoGPT | Model code of the GPT study | commit 3adf61e | <https://github.com/karpathy/nanoGPT> |

`post_hoc/out/benchmarks_licences.csv` lists the licenses that we found.

## License

The code is under the MIT license ([LICENSE](LICENSE)). The results, figures and documents are under CC BY 4.0
([LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt)): you may use them if you name the author. Code means all programs, settings and lock
files in every folder. Exceptions:

- `case_study/model.py` contains the model code of nanoGPT, Copyright (c) 2022 Andrej Karpathy, under the MIT license. The notice is in
  the file.
- The results on HPO-RL-Bench tasks contain values from that benchmark: the complete result grids in `results/inputs/scores/`, and
  single values in the run logs and in the short trainings. We found no license for this data, and our licenses do not cover these
  values. Ask the authors of HPO-RL-Bench for their permission before you publish them again.
- Benchmarks and packages are not part of this repository and keep their own licenses.

## Citation

See [CITATION.cff](CITATION.cff).

> Mouhamed Aziz Laabidi. *Bio-Swarm-Evolution Strategy Optimizer: A Hybrid Approach for Hyperparameter Optimization in Deep Learning.*
> TDK thesis, University of Debrecen, Faculty of Informatics, 2025.

## Note

This repository holds the final version of the code and all results.
