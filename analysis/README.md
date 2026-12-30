# analysis: the main analysis

Reads the raw results of a phase and writes every planned table and figure. The rules are in
[docs/protocols/test_phase.md](../docs/protocols/test_phase.md).

| File | Content |
| --- | --- |
| `run.py` | the main program |
| `phases.py`, `guard.py` | what belongs to a phase, and the lock on the test results |
| `collect.py`, `checks.py` | read the runs and check them before any comparison |
| `scores.py`, `modal_scores.py` | scoring values and test metrics of the best configurations |
| `metrics.py`, `stats.py` | regret, tests, ranks, interquartile means |
| `tables.py`, `figures.py` | output |
| `selection.py`, `development_check.py` | the choice of the default setting, and its repetition by this analysis |
| `published_results.py` | reads the published values of Table E.1 from the PDF of the carps paper and writes `published_results.csv`. It needs pdfplumber, which is not in the lock files |
| `parallel.py`, `job_cost.py` | several processes, and the list price of a cloud job for the launchers |

Main command, after `python results/unpack.py`:

```bash
python -m analysis.run --phase test
```

It writes `paper_assets/test/`. The figures and tables of the thesis were drawn again from the raw results by the separate scripts in
[figures/](../figures/README.md). Both ways give the same numbers.
