"""The small-GPT case study (exploratory). Its short name in code, task ids and result folders is "o1".

Real training of a small nanoGPT-style decoder on TinyStories, tuned by random search, DEHB, SMAC with
Hyperband and the frozen BSES through experiments/runner.py. It changes no result of the main study.

- case_study/data.py: TinyStories download, the two validation halves, the tokenizer, the token files, hashes.
- case_study/model.py: nanoGPT's model definition (MIT license notice in the file).
- case_study/train.py: train(config, steps, seed) on token arrays.
- case_study/task.py: the task kind "o1_gpt" (search space, fidelity = training steps, objective).
- case_study/modal_gpt.py: the Modal app (its own GPU image from requirements/o1.lock).
"""
