Short names such as `o1`, T1, and half A are explained in [docs/names.md](../names.md). Commit ids are internal version ids of the code. `[removed]` marks a volume name or a price.


# Protocol of the case study with a small GPT

**Commit of this protocol:** `5d37f9ab2aae35d1bde05cdae23eb886c7158fad`. SHA-256 of this file as committed there: `0e3c4c541e09fe0dfe831b29e27a7033c6b5b21130b484e05898ea5cd4a5c900`. Both refer to the protocol as originally committed. Nothing in it changes without a written decision, and anything added later is labelled exploratory.

**Commit of the analysis code of the case study:** `14c9cb2a652b8241836b6786b3b06bca504b13dd` (case_study/analysis.py, case_study/t1.py, case_study/modal_gpt.py::t1, train()'s return_model). Committed before any result of the case study was read; case_study/ does not change after it (the T1 entrypoint checks this), and any later change is written down with the numbers before and after.

Written before any tuning run of the case study. The case study is **exploratory**: it was added after the test results of the main study had
been read. It changes no result of the main study, and the paper calls it exploratory.

**Rule:** no tuning result and no half-B value is read before this protocol is committed. Only the analysis code of the case study reads half B
(`allow_test=True`); the optimizers and the runner never do. Anything added after the commit of this protocol is labelled exploratory.
No statistical test is made: every output is descriptive (medians, ranges, counts).

## 1. Task

- **Data:** roneneldan/TinyStories, default configuration (parquet), revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, version 2 of the token
  files. Train: 2,119,489 stories (230 empty stories dropped), 485,908,455 tokens. Validation shuffled once
  with seed 2026 and cut into two halves; from each half the stories that appear word for word in train are removed (6,601 in all).
  **Half A** (search objective): 7,713 stories, 1,651,093 tokens. **Half B** (test): 7,676 stories, 1,621,000 tokens. No text is in both halves.
- **Tokenizer:** byte-level BPE, 4,096 tokens including `<|endoftext|>` (id 0), trained on 100,000 training stories drawn with seed 2026; frozen.
  Token files: uint16, each story's tokens followed by the end-of-text id.
- **Model:** nanoGPT's model definition (commit 3adf61e, MIT licence), 4 layers, 4 heads, embedding 256, context 256, bias, tied embeddings;
  4.21 M parameters (nanoGPT's count, without the position embeddings).
- **Training of one evaluation** (`case_study/train.py::train`), from scratch: AdamW (beta1 0.9, eps 1e-8; weight decay on weight matrices and
  embeddings only), gradient norm clipped at 1.0, **128 x 256 = 32,768 tokens per step**, linear warm-up over round(warm-up fraction x steps)
  steps then cosine decay to floor x peak learning rate, bfloat16 autocast with TF32, no compilation, all training tokens in GPU memory, batch
  start positions uniform over the train tokens. Seed = `SeedSequence([run seed, evaluation index, 1])`; it seeds the start positions, the
  initialisation and dropout.
- **Value:** mean cross-entropy in nats per token over the first **1,048,576** target tokens of half A (4,096 non-overlapping windows of 256).
- **Divergence:** a training whose loss is NaN or infinite at any point, or whose final half-A loss is finite but above ln(4096), gets
  **ln(4096) = 8.318**, so a broken training never scores worse than a NaN one; its cost is charged in full and the run goes on. Each evaluation
  records whether and why it counted as diverged. Crashes and out-of-memory errors are failures.
- **Search space:** learning rate **[1e-4, 0.03]** log (section 1a); weight decay [1e-4, 0.3] log; warm-up fraction [0, 0.2];
  Adam beta2 [0.9, 0.999]; dropout [0, 0.3]; final learning-rate floor [0, 0.2] (fraction of the peak).
- **Fidelity:** training steps, **S_max = 1,296**; levels 48, 144, 432 and 1,296 steps (S_max/27, /9, /3, S_max). Cost = steps / S_max
  (benchmarks/cost.py). Incumbent = best half-A value among full-fidelity (1,296-step) evaluations so far.
- **GPU:** every run of the case study on one **A10G** (Modal; torch reports "NVIDIA A10"), 4 CPU cores and 16 GiB; a run on another GPU fails. Each run records
  its GPU, driver, torch and CUDA versions.
- **Tokenizer and data stay frozen** as in section 2 (the tokenizer of version 1 is kept).
- **Failures and restarts:** Modal restarts a container lost to the infrastructure up to 2 times, with identical settings; the restarted job
  starts again from the beginning (a job without its DONE marker is run in full). A job's own errors are caught by the runner, saved with
  status failed and the error, and never retried.

## 1a. Learning-rate range (rule fixed before the check)

In the timing pilot the best of the rates 1e-4, 3e-4, 1e-3, 3e-3 and 1e-2 was the top of the old range, 1e-2. Rule: at the pilot's mid-range
configuration (weight decay 0.0054772255751, warm-up 0.1, beta2 0.9495, dropout 0.15, floor 0.1) and seed 2026, train at 1,296 steps with the
rates 0.02, 0.03, 0.05 and 0.1, and also 0.2 and 0.3 if the loss at 0.1 is lower than at 0.05. LR* = the best of all tested rates. Upper limit
= 3 x LR*, but not above the smallest tested rate that diverged and not above 0.3; the lower limit stays 1e-4. Results (A10G, commit 84daafb;
design numbers, not analysed later):

| learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 0.02 | 0.03 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| half-A loss | 3.492569 | 2.846334 | 2.332299 | 2.154487 | **2.142484** | 3.796130 | 4.030636 | 5.439786 | 6.037658 |

No rate diverged. The loss at 0.1 is not lower than at 0.05, so 0.2 and 0.3 were not tested. **LR* = 0.01; upper limit 3 x 0.01 = 0.03.**

## 2. Frozen data (SHA-256)

Checked by every run before training (`case_study/frozen_data.json`):

```
77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b  raw/data/train-00000-of-00004-2d5a1467fff1081b.parquet
e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f  raw/data/train-00001-of-00004-5852b56a2bd28fd9.parquet
cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef  raw/data/train-00002-of-00004-a26307300439e943.parquet
862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891  raw/data/train-00003-of-00004-d243063613e5a057.parquet
33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab  raw/data/validation-00000-of-00001-869c898b519ad725.parquet
3d9707cda6e5bdf170286dc5cd93eacae211dd15d73bfaab0f992a011f61ec4e  tokenizer/tokenizer.json
4df69fd196fa92e2546caa37e99de87eeaf90ead2d73155a3c27746713f37af3  tokenizer/train_sample_indices.npy
2c17685ee88fe68975549074f9ae978d33247f311a8029d85749746af20d9a81  v2/splits/train_dropped_indices.npy
5a96d7da66e6e66bae84477206b8222648e4a0ccd806de0ff657fe870f5051e4  v2/splits/val_a_indices.npy
e7adfc7d0502c0c2096fb582fa764afc89c9046ff2db07854b0cca873586d7d0  v2/splits/val_a_removed_indices.npy
7bb72210f683ab71950c6b6d58227964157c7e5731fc785b510d3cfac21b4372  v2/splits/val_b_indices.npy
6567b6ab7448fc50850e5a0bc81d6f5fe622d363471991c70dd6ed33f8033249  v2/splits/val_b_removed_indices.npy
efb148e0e17ce71e77c9c8debc87b4337a5894870cdb8f9b520bba6a96cae450  v2/tokens/train.bin
85abcbcef4d6cf70ba3ed2a26afee30c4266103db06f87142e33a4f30d3b7c23  v2/tokens/train_lengths.npy
6e5b448404195551718448423e1b515fd3c464ac61ca7c7b41036335328300ef  v2/tokens/val_a.bin
6457d9491654286db43a773862436930740c4ac7ce91ee0485177834e41a043e  v2/tokens/val_a_lengths.npy
a1c4bc0d5aeeaa90fb1aef27713e9eef696f8ba30d960993b117af01920cca60  v2/tokens/val_b.bin
0b6611d9b0337096e82d54b574226ed8f4f3dc104da7e0a0ae9470122b52de87  v2/tokens/val_b_lengths.npy
```

## 3. Runs

- **Methods:** random search, DEHB, SMAC with Hyperband (`smac_mf`) and BSES, with their experiments/methods.yaml configurations unchanged;
  BSES is the frozen code of the tag v1.0-freeze (the launch refuses if bses/, bses_carps/, benchmarks/ or
  methods.yaml differ from it; `case_study/jobs.py::frozen_code_changes`).
- **Tuning runs:** each method x **seeds 0 to 3** (4 seeds), budget **B = 50** cost units, through experiments/runner.py in phase `o1`, one
  A10G container per run (16 runs), results under `results/o1/` on the Volume [removed].
- **Projection** (evaluation counts from the four methods on a stand-in objective at S_max 1,296 and
  B = 50, priced with the pilot's 45.34 ms per step, 0.50 s per evaluation and 20 s per container, A10G container [removed] per hour, at most
  10 GPUs at once): tuning runs 13.8 GPU hours, reliability set 1.0, T1 retraining 0.3; **15.1 GPU hours, [removed], about 2.0 h wall-clock.**
- **Reliability set:** 40 configurations drawn from the search space with ConfigSpace seed 2026, each trained at all four levels (48, 144, 432,
  1,296 steps) with the seed `SeedSequence([2026, configuration index, 1])` at every level, on half A; 4 containers of 10 configurations.
- **T1 retraining:** each tuning run's final recipe (its incumbent configuration at B) is trained once more at 1,296 steps with **the seed of
  the evaluation that made it the incumbent**, and that model is evaluated on half A and on half B. One container. The retrained half-A loss
  must equal the stored value (the A10 training is deterministic: the pilot's same-seed trainings were identical, and the code check with the learning-rate
  check gave the pilot's loss again); every difference is reported.

## 4. Outputs (all in `paper_assets/o1/`, made by the analysis code of the case study)

- **F1:** half-A validation loss of the incumbent over the budget (cost 0 to 50), per method: median and range (min to max) over seeds; a curve
  starts at the method's first full-fidelity evaluation.
- **T1:** half-B test loss of each method's final recipe at B (the T1 retraining): median and range over seeds per method; with the half-A loss
  of the same retraining next to it.
- **T2:** per run, the wall-clock time (the job's process time), the training time (sum over evaluations) and the optimizer's own time, with
  BSES's own CPU time from its logs; median and range per method.
- **F2/T3 (fidelity reliability):** on the reliability set, for each lower level (48, 144, 432) against 1,296 steps: Spearman's rank correlation
  (average ranks for ties) and the top-5 overlap (how many of the 5 lowest losses at the lower level are among the 5 lowest at 1,296 steps;
  ties broken by configuration index).
- **Diverged trainings:** the count per method over its tuning runs, and the counts in the reliability set and the T1 retraining.
- **S1 sample stories:** for each method, the run with the median final validation loss (the incumbent's half-A value at B; with an even number of
  seeds the lower of the two middle runs) writes from three fixed prompts: "Once upon a time,", "One day, a little girl named Lily" and
  "The dog was very sad because". The model is that run's T1 retraining. Sampling: the prompt encoded with the frozen tokenizer, 200 new tokens,
  temperature 0.8, sampling from the full softmax (no top-k), context cropped to the last 256 tokens, a generator seeded with 2026 for each prompt
  (`case_study/sample.py`; a test checks that the same seed gives the same text). The stories are shown as written, without selection.

## 5. Order

1. This protocol is committed. 2. Tuning runs and the reliability set.
3. T1 retraining and S1 samples. 4. The analysis code of the case study is committed before it is run.

## 6. Fixed settings

4 seeds (0 to 3); A10G; the T1 seed is the incumbent's own evaluation seed; the sampling loop as written, without top-k; the learning-rate range
by the rule of section 1a; containers of 4 cores and 16 GiB; the frozen tokenizer kept. From a second check of this protocol before the tuning runs: a finite final loss
above ln(4096) counts as diverged; the restart rule of section 1.

## 7. The timing runs that set the size of a training


**Timing pilot** (`case_study/pilot.py`, `case_study/modal_gpt.py::pilot_phase1` and `pilot_phase2`; half A only; design numbers only, never analysed later;
raw files in `results/raw/gpt/o1/pilot/`). It ran from the working tree on top of commit fa7880f, with changes that were not committed yet.
- **L4 got no GPU within 45 minutes and was cancelled**. A10G (reported as
  "NVIDIA A10", 24 GB) started at once. So only A10G was measured.
- A10G, mid-range configuration, 10 consecutive evaluations of 100 steps per size, then 2 of 400 steps:

  | tokens per step | ms per step | tokens per s | per-evaluation overhead | peak GPU memory | S_max for 60 s | tokens per full training |
  |---|---|---|---|---|---|---|
  | 32 x 256 = 8,192 | 12.55 | 652,000 | 0.51 s | 1,756 MB | 4,725 | 38.7 M |
  | 64 x 256 = 16,384 | 23.82 | 688,000 | 0.50 s | 2,410 MB | 2,484 | 40.7 M |
  | 128 x 256 = 32,768 | 45.34 | 723,000 | 0.50 s | 3,816 MB | 1,296 | 42.5 M |

  The overhead (model build, optimizer, synchronisation, and 0.47 s for the half-A evaluation) varied from 0.48 to 0.52 s over the evaluations.

- **Chosen: 128 x 256 = 32,768 tokens per step, S_max = 1,296 (48 x 27; levels 48, 144, 432, 1,296 steps), A10G.** It gives the most training
  tokens per full training within 60 s; A10G is the only type measured. Full training at that size: 59.5 s median (8 trainings).
