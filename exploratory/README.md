# exploratory: further views of the results

These programs were written after the test results were known, or for the exploratory Chapters 6 and 7. They change no planned result.

| File | Content | Thesis |
| --- | --- | --- |
| `bayes_and_targets.py` | Bayesian signed-rank test and fixed targets | Section 5.7, Appendix D |
| `parallel_check.py`, `bses_batched.py` | simulation of BSES with several GPUs, and BSES that proposes a whole rung at once | Chapter 7, Appendix G |
| `gpt_post_hoc.py` | use of the short trainings and rank changes in the GPT case study | Chapter 6 |

Main commands, after `python results/unpack.py`:

```bash
python -m exploratory.bayes_and_targets
python -m exploratory.parallel_check
```

`gpt_post_hoc.py` also reads the tokenized TinyStories files, which are not part of this repository.
