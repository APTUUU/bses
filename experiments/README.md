# experiments: tasks, methods, jobs, runner

| File | Content |
| --- | --- |
| `tasks/` | the lists of the 31 development tasks and the 47 test tasks |
| `methods.yaml`, `sensitivity.yaml` | the settings of all methods, and the 17 settings of BSES in the development phase |
| `manifest.py`, `jobs/` | builds the job lists, and the lists themselves |
| `runner.py` | runs one job and writes its result files |
| `modal_app.py` | the cloud launcher |
| `history.py` | asks whether the Git history of the study is here |
| `cpu_env.py` | settings that make the numbers independent of the processor |
| `load_check.py`, `pipeline_check.py`, `reuse_check.py`, `cross_cpu.py` | checks from the time before the test phase |
| `copy_results.py` | copies results from the cloud and checks their SHA-256 |

Main command, one job on your own computer:

```bash
PYTHONHASHSEED=0 python -m experiments.runner --job "$JOB" --results-root results/quick_start --data-root data/carps_task_data
```

`$JOB` is one line of `jobs/dev.jsonl` or `jobs/test.jsonl`. `PYTHONHASHSEED` has to be the seed of the job. A test task also needs
`BSES_TEST_PHASE_ALLOWED=1`. Set the three processor settings of the [main README](../README.md) first, or the run can differ from the
stored one.

## Data of the benchmarks

The runner looks for the data in `data/carps_task_data`. Set `CARPS_TASK_DATA_DIR` to the full path of this folder. The cloud launcher
fills the same folders with `setup_data`, `setup_jahs`, `setup_bolt` and `build_rl_cache`. Without the cloud:

| Benchmark | Folder in `data/carps_task_data` | How |
| --- | --- | --- |
| YAHPO Gym | `yahpo_data/<scenario>/` | the commands of the quick start in the main README. Use tag v1.0 of yahpo_data, and tag v1.0.2 for rbv2_aknn, rbv2_ranger and rbv2_super. Then run the patch program |
| PD1 | `MFPBench/pd1/surrogates/` | unpack [surrogates.zip](https://ml.informatik.uni-freiburg.de/research-artifacts/mfp-bench/vPaper-Arxiv/surrogates.zip) there |
| JAHS-Bench-201 | `jahs_bench_201/assembled_surrogates/` | unpack [assembled_surrogates.tar](https://ml.informatik.uni-freiburg.de/research-artifacts/jahs_bench_201/v1.1.0/assembled_surrogates.tar) into `jahs_bench_201/` |
| BoLT | `bolt/` | the server loads it on its first start: `python -c "from benchmarks.bolt import BoLTTask; BoLTTask('tokens', 'data/carps_task_data', offline=False).start()"`, and the same with `'model_size'` |
| HPO-RL-Bench | `hpo_rl_bench/` and a cache | the commands below, for one task |

```python
from pathlib import Path
from benchmarks import hporlbench as h

root, algo, env = Path("data/carps_task_data"), "DQN", "CartPole-v1"
seeds = h.SEARCH_SEEDS                      # the scoring values also need h.SCORE_SEEDS
files = {}
for s in seeds:
    for e in h.list_dir(h.folder(algo, env, s)):
        files[(h.folder(algo, env, s), e["path"].split("/")[-1])] = e
for _, _, folder, name in h.grid_files(algo, env, seeds):
    h.download_file(files[(folder, name)], root / "hpo_rl_bench")
h.build_cache(root / "hpo_rl_bench", root / h.CACHE_SUBDIR, algo, env)
```

## Files of one run

`results/<phase>/<method>/<task>/seed<n>/` holds `evals.jsonl`, `meta.json`, `log.txt`, `DONE`, and for BSES `bses_logs.json`.
[results/README.md](../results/README.md) explains every field.
