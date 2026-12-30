# requirements: lock files

Each `.lock` file names the exact version of every package. The `.in` file next to it holds the direct requirements.

| Files | Environment | Python |
| --- | --- | --- |
| `main.in`, `main.lock` | BSES, baselines, most benchmarks, analysis | 3.12.16 |
| `jahs.in`, `jahs.lock` | server of JAHS-Bench-201 | 3.10.22 |
| `llm.in`, `llm.lock` | server of BoLT | 3.12.16 |
| `o1.in`, `o1.lock` | GPT case study, with CUDA 12.8 | 3.12 |

Main command: `uv pip sync requirements/main.lock --python .venv-main/bin/python`. The reasons for the four environments are in
[docs/environments.md](../docs/environments.md).
