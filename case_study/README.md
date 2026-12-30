# case_study: tuning a small GPT (Chapter 6)

BSES, random search, DEHB, and SMAC with Hyperband tune six training settings of a small GPT on the TinyStories data. The study is
exploratory. The rules are in [docs/protocols/gpt_case_study.md](../docs/protocols/gpt_case_study.md). In the code and in the results,
the case study is called `o1`.

| File | Content |
| --- | --- |
| `data.py`, `frozen_data.json` | download, the two validation halves, the tokenizer, and the SHA-256 of every data file |
| `model.py` | the model, from nanoGPT. The notice of its author is in the file |
| `train.py`, `task.py` | one training, and the tuning task |
| `jobs.py`, `modal_gpt.py` | the jobs and the cloud launcher |
| `pilot.py` | timing runs that set the size of a training |
| `reliability.py` | 40 random configurations at every length of training |
| `t1.py`, `sample.py` | the final trainings with the test loss, and the sample stories |
| `analysis.py` | tables and figures |
| `standin.py` | a function for tests that needs no training |

Main command, after `python results/unpack.py`:

```bash
python -m case_study.analysis --runs results/o1_volume/o1 --t1 results/o1_t1/t1
```

It writes `paper_assets/o1/`. New trainings need a GPU and the environment of `requirements/o1.lock`.
