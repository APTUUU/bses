# benchmarks: benchmark code and cost model

| File | Content |
| --- | --- |
| `cost.py` | the cost model, the budget and the best value so far. All methods use this file |
| `fidelity_map.py` | the fidelity range that the baselines see, and the way back to the units of the benchmark |
| `hporlbench.py` | HPO-RL-Bench: list of the files, the draw of the tasks, download, cache, task |
| `jahs.py`, `bolt.py` | JAHS-Bench-201 and BoLT. They ask a server in another environment |
| `server_client.py`, `servers/` | the client and the two servers |

YAHPO Gym and PD1 come through the package carps and need no file here.

Main command: none. [experiments/README.md](../experiments/README.md) explains how to get the data and run a job.
