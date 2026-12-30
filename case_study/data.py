"""TinyStories for the GPT case study: download, validation halves, tokenizer, token files and their hashes.

Steps, all done once by `prepare(data_dir)` on Modal
(case_study/modal_gpt.py::prepare_data), into the data Volume:

1. Download the default configuration of roneneldan/TinyStories (the parquet files under data/: the train and
   validation splits) at the pinned revision REVISION, with retries and exponential backoff. Each file's SHA-256
   is checked against the LFS SHA-256 the Hub reports for that revision.
2. Shuffle the validation stories once with seed 2026 (numpy default_rng(2026).permutation) and cut them into two
   fixed halves: half A = the first floor(n/2) of the permutation (the search objective), half B = the rest (test).
   Each half keeps the permuted order.
3. Count exact duplicate stories (byte-identical text) between train and validation, also per half, and the
   duplicates inside validation and across the two halves.
4. Train a byte-level BPE tokenizer (Hugging Face tokenizers; GPT-2's byte-level pre-tokenizer, no normalizer)
   with VOCAB_SIZE = 4,096 tokens, the end-of-text token included, on 100,000 training stories drawn with seed
   2026 (default_rng(2026).choice(n_train, 100_000, replace=False)). Frozen from then on.
5. Tokenize the train split, half A and half B into uint16 files (little-endian): each story's tokens followed by
   the end-of-text token. A story's own text is encoded with special tokens treated as plain text, so the
   end-of-text id appears only between stories. Tokens per story (without the end-of-text token) are kept too.
6. Write MANIFEST.json: revision, counts, duplicates, tokens per story, settings, package versions, and the
   SHA-256 and size of every data and tokenizer file (the downloaded parquet files included).

The hashes are frozen in case_study/frozen_data.json (copied from the manifest once). Everything that reads the
token files checks their hashes first (load_tokens). Half B is the test half: load_tokens refuses it unless
allow_test=True, as the other benchmarks do (study rule 5).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"  # the Hub's main when the data were prepared (last change 2024-08-12)
PARQUET = {
    "train": ["data/train-00000-of-00004-2d5a1467fff1081b.parquet", "data/train-00001-of-00004-5852b56a2bd28fd9.parquet",
              "data/train-00002-of-00004-a26307300439e943.parquet", "data/train-00003-of-00004-d243063613e5a057.parquet"],
    "validation": ["data/validation-00000-of-00001-869c898b519ad725.parquet"],
}
SEED = 2026
VOCAB_SIZE = 4096
TOKENIZER_STORIES = 100_000
EOT = "<|endoftext|>"
TOKEN_DTYPE = np.dtype("<u2")
SPLITS = ("train", "A", "B")
# Version 1: all stories. Kept on the Volume as a record; nothing reads it for training.
V1_TOKEN_FILE = {"train": "tokens/train.bin", "A": "tokens/val_a.bin", "B": "tokens/val_b.bin"}
V1_LENGTH_FILE = {"train": "tokens/train_lengths.npy", "A": "tokens/val_a_lengths.npy", "B": "tokens/val_b_lengths.npy"}
# Version 2: validation stories that are also in train removed from both halves, empty
# training stories dropped. These are the files the case study uses.
TOKEN_FILE = {"train": "v2/tokens/train.bin", "A": "v2/tokens/val_a.bin", "B": "v2/tokens/val_b.bin"}
LENGTH_FILE = {"train": "v2/tokens/train_lengths.npy", "A": "v2/tokens/val_a_lengths.npy",
               "B": "v2/tokens/val_b_lengths.npy"}
V2_SPLIT_FILES = {"A": "v2/splits/val_a_indices.npy", "B": "v2/splits/val_b_indices.npy",
                  "A_removed": "v2/splits/val_a_removed_indices.npy", "B_removed": "v2/splits/val_b_removed_indices.npy",
                  "train_dropped": "v2/splits/train_dropped_indices.npy"}
TOKENIZER_FILE = "tokenizer/tokenizer.json"
FROZEN_FILE = Path(__file__).resolve().parent / "frozen_data.json"
MANIFEST = "MANIFEST.json"
V2_MANIFEST = "v2/MANIFEST.json"


class TestHalfLocked(PermissionError):
    """Half B (the test half) was asked for without allow_test=True."""

    __test__ = False  # not a pytest class


# ---------------------------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------------------------
def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_frozen(path: str | Path = FROZEN_FILE) -> dict:
    """The frozen record: {"files": {relative path: {"sha256", "bytes"}}, ...}."""
    return json.loads(Path(path).read_text())


def verify(data_dir: str | Path, frozen: dict, names: Iterable[str] | None = None) -> dict[str, str]:
    """Check the SHA-256 of the files `names` (default: every file of the frozen record) under data_dir.
    Raises ValueError on any mismatch or missing file. Returns {name: sha256}."""
    data_dir = Path(data_dir)
    files = frozen["files"]
    names = list(files) if names is None else list(names)
    out, bad = {}, []
    for n in names:
        if n not in files:
            raise ValueError(f"{n} is not in the frozen record")
        p = data_dir / n
        if not p.exists():
            bad.append(f"{n}: missing")
            continue
        h = sha256_file(p)
        out[n] = h
        if h != files[n]["sha256"]:
            bad.append(f"{n}: sha256 {h} != frozen {files[n]['sha256']}")
    if bad:
        raise ValueError("the data of the GPT case study differ from the frozen record: " + "; ".join(bad))
    return out


# ---------------------------------------------------------------------------------------------
# Reading the prepared data
# ---------------------------------------------------------------------------------------------
def load_tokens(data_dir: str | Path, split: str, *, allow_test: bool = False, frozen: dict | None = None,
                check: bool = True) -> np.ndarray:
    """The token array of a split ("train", "A" or "B"), after checking its hash against the frozen record.
    Half B only with allow_test=True (the optimizer never reads it; study rule 5)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    if split == "B" and not allow_test:
        raise TestHalfLocked("half B is the test half: it is read only with allow_test=True (study rule 5)")
    if check:
        verify(data_dir, frozen if frozen is not None else load_frozen(), [TOKEN_FILE[split]])
    return np.fromfile(Path(data_dir) / TOKEN_FILE[split], dtype=TOKEN_DTYPE)


def load_tokenizer(data_dir: str | Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(data_dir) / TOKENIZER_FILE))


def encode_story(tok, text: str) -> list[int]:
    """A story's tokens, with any special-token text in it encoded as plain text."""
    tok.encode_special_tokens = True
    return tok.encode(text, add_special_tokens=False).ids


def decode(tok, ids) -> str:
    return tok.decode(list(ids), skip_special_tokens=False)


# ---------------------------------------------------------------------------------------------
# Preparation (once, on Modal)
# ---------------------------------------------------------------------------------------------
def with_retries(fn: Callable[[], object], what: str, attempts: int = 8, base_s: float = 5.0, max_s: float = 300.0,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep):
    """fn() with up to `attempts` tries; waits base_s * 2**k (at most max_s), plus up to 10% jitter, between tries."""
    for k in range(attempts):
        try:
            return fn()
        except Exception as e:  # network errors of any kind
            if k == attempts - 1:
                raise
            wait = min(max_s, base_s * 2 ** k) * (1 + 0.1 * random.random())
            log(f"{what}: attempt {k + 1} of {attempts} failed ({type(e).__name__}: {e}); retrying in {wait:.0f} s")
            sleep(wait)


def download(raw_dir: str | Path, log: Callable[[str], None] = print) -> dict:
    """The parquet files of REVISION into raw_dir (same relative paths), each checked against the Hub's LFS SHA-256."""
    from huggingface_hub import HfApi, hf_hub_download

    raw_dir = Path(raw_dir)
    api = HfApi()
    names = [n for files in PARQUET.values() for n in files]
    info = with_retries(lambda: api.get_paths_info(REPO, names, repo_type="dataset", revision=REVISION),
                        "file list", log=log)
    lfs = {i.path: i.lfs.sha256 for i in info}
    out = {}
    for n in names:
        t0 = time.time()
        with_retries(lambda n=n: hf_hub_download(REPO, n, repo_type="dataset", revision=REVISION, local_dir=raw_dir),
                     n, log=log)
        h = sha256_file(raw_dir / n)
        if h != lfs[n]:
            raise ValueError(f"{n}: sha256 {h} differs from the Hub's LFS sha256 {lfs[n]}")
        out[n] = {"sha256": h, "bytes": (raw_dir / n).stat().st_size, "seconds": round(time.time() - t0, 1)}
        log(f"downloaded {n}: {out[n]['bytes']} bytes, sha256 matches the Hub")
    return out


def read_stories(raw_dir: str | Path, split: str) -> list[str]:
    """The `text` column of a split, in file order (the order of the Hub's dataset)."""
    import pyarrow.parquet as pq

    out: list[str] = []
    for n in PARQUET[split]:
        out.extend(pq.read_table(Path(raw_dir) / n, columns=["text"]).column("text").to_pylist())
    return out


def split_halves(n_val: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Validation indices of half A (search objective) and half B (test), from one shuffle with `seed`."""
    perm = np.random.default_rng(seed).permutation(n_val)
    return perm[: n_val // 2], perm[n_val // 2:]


def tokenizer_sample(n_train: int, seed: int = SEED, k: int = TOKENIZER_STORIES) -> np.ndarray:
    """Indices of the training stories the tokenizer is trained on (in the order drawn)."""
    return np.random.default_rng(seed).choice(n_train, k, replace=False)


def _digest(s: str) -> bytes:
    return hashlib.sha1(s.encode("utf-8")).digest()


def duplicates(train: list[str], val: list[str], a_idx: np.ndarray, b_idx: np.ndarray) -> dict:
    """Exact duplicate stories (byte-identical text, compared through SHA-1 digests)."""
    train_set = {_digest(s) for s in train}
    val_d = [_digest(s) for s in val]
    in_train = [d in train_set for d in val_d]
    a_set = {val_d[i] for i in a_idx}
    b_set = {val_d[i] for i in b_idx}
    stripped_train = {_digest(s.strip()) for s in train}
    return {
        "rule": "exact: byte-identical text (UTF-8), compared through SHA-1 digests",
        "validation_stories_also_in_train": int(sum(in_train)),
        "half_A_stories_also_in_train": int(sum(in_train[i] for i in a_idx)),
        "half_B_stories_also_in_train": int(sum(in_train[i] for i in b_idx)),
        "validation_stories_also_in_train_after_strip": int(sum(_digest(s.strip()) in stripped_train for s in val)),
        "distinct_train_texts": len(train_set),
        "train_stories": len(train),
        "distinct_validation_texts": len(set(val_d)),
        "validation_stories": len(val),
        "texts_in_both_halves": len(a_set & b_set),
    }


def train_tokenizer(texts: list[str]):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=[EOT], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    if tok.get_vocab_size() != VOCAB_SIZE:
        raise ValueError(f"tokenizer has {tok.get_vocab_size()} tokens, expected {VOCAB_SIZE}")
    return tok


def tokenize_to_file(tok, texts: list[str], order: Iterable[int] | None, bin_path: Path, len_path: Path,
                     chunk: int = 20_000) -> np.ndarray:
    """Write the stories (in `order`, or as given) as uint16 tokens, each followed by the end-of-text id."""
    eot = tok.token_to_id(EOT)
    tok.encode_special_tokens = True
    idx = list(range(len(texts))) if order is None else [int(i) for i in order]
    lengths = np.empty(len(idx), dtype=np.uint32)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bin_path, "wb") as f:
        for s in range(0, len(idx), chunk):
            batch = [texts[i] for i in idx[s:s + chunk]]
            enc = tok.encode_batch_fast(batch, add_special_tokens=False) if hasattr(tok, "encode_batch_fast") \
                else tok.encode_batch(batch, add_special_tokens=False)
            parts = []
            for j, e in enumerate(enc):
                lengths[s + j] = len(e.ids)
                parts.append(np.asarray(e.ids + [eot], dtype=np.int64))
            arr = np.concatenate(parts)
            if arr.max() >= VOCAB_SIZE or arr.min() < 0:
                raise ValueError("token id outside the vocabulary")
            f.write(arr.astype(TOKEN_DTYPE).tobytes())
    np.save(len_path, lengths)
    return lengths


def length_stats(lengths: np.ndarray) -> dict:
    x = lengths.astype(np.float64)
    return {"stories": int(len(x)), "tokens_without_eot": int(x.sum()), "tokens_in_file": int(x.sum() + len(x)),
            "mean": float(x.mean()), "median": float(np.median(x)), "p5": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)), "min": int(x.min()), "max": int(x.max())}


def prepare(data_dir: str | Path, log: Callable[[str], None] = print) -> dict:
    """Steps 1 to 6 of the module docstring. Writes MANIFEST.json last; refuses to run if it exists."""
    data_dir = Path(data_dir)
    if (data_dir / MANIFEST).exists():
        raise FileExistsError(f"{data_dir / MANIFEST} exists: the data are prepared once and then frozen")
    t_all = time.time()
    raw = data_dir / "raw"
    downloads = download(raw, log=log)
    train = read_stories(raw, "train")
    val = read_stories(raw, "validation")
    log(f"{len(train)} train stories, {len(val)} validation stories")

    a_idx, b_idx = split_halves(len(val))
    (data_dir / "splits").mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "splits/val_a_indices.npy", a_idx)
    np.save(data_dir / "splits/val_b_indices.npy", b_idx)
    dup = duplicates(train, val, a_idx, b_idx)
    log(f"duplicates: {dup}")
    eot_in_text = {"train": sum(EOT in s for s in train), "validation": sum(EOT in s for s in val)}

    t0 = time.time()
    sample = tokenizer_sample(len(train))
    (data_dir / "tokenizer").mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "tokenizer/train_sample_indices.npy", sample)
    tok = train_tokenizer([train[i] for i in sample])
    tok.save(str(data_dir / TOKENIZER_FILE))
    tok_s = time.time() - t0
    log(f"tokenizer trained in {tok_s:.0f} s")
    tok = load_tokenizer(data_dir)  # tokenize with the file as saved (the frozen tokenizer)

    t0 = time.time()
    stats = {}
    for split, texts, order in (("A", val, a_idx), ("B", val, b_idx), ("train", train, None)):
        lengths = tokenize_to_file(tok, texts, order, data_dir / V1_TOKEN_FILE[split], data_dir / V1_LENGTH_FILE[split])
        stats[split] = length_stats(lengths)
        log(f"tokenized {split}: {stats[split]}")
    tokenize_s = time.time() - t0

    rel = sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*")
                 if p.is_file() and ".cache" not in p.parts and p.name != MANIFEST and p.parts[len(data_dir.parts)] != "v2")
    files = {}
    for n in rel:
        files[n] = {"sha256": downloads[n.removeprefix("raw/")]["sha256"] if n.startswith("raw/") else
                    sha256_file(data_dir / n), "bytes": (data_dir / n).stat().st_size}
    manifest = {
        "dataset": REPO, "revision": REVISION, "config": "default (parquet files under data/)",
        "downloads": downloads,
        "counts": {"train": len(train), "validation": len(val), "half_A": int(len(a_idx)), "half_B": int(len(b_idx))},
        "split_rule": f"default_rng({SEED}).permutation(n_validation); half A = first n//2, half B = the rest",
        "duplicates": dup, "eot_text_in_stories": eot_in_text,
        "tokenizer": {"kind": "byte-level BPE (Hugging Face tokenizers; ByteLevel pre-tokenizer and decoder, "
                              "no normalizer, add_prefix_space=False)",
                      "vocab_size": VOCAB_SIZE, "special_tokens": [EOT], "eot_id": tok.token_to_id(EOT),
                      "training_stories": TOKENIZER_STORIES,
                      "sample_rule": f"default_rng({SEED}).choice(n_train, {TOKENIZER_STORIES}, replace=False)",
                      "seconds": round(tok_s, 1)},
        "token_files": {"dtype": "uint16 little-endian", "layout": "each story's tokens, then the end-of-text id",
                        "order": "train: dataset order; halves: the permuted order of the split",
                        "seconds": round(tokenize_s, 1)},
        "tokens_per_story": stats,
        "files": files,
        "packages": {p: version(p) for p in ("tokenizers", "huggingface-hub", "pyarrow", "numpy")},
        "seconds": round(time.time() - t_all, 1),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (data_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


def frozen_from_manifest(manifest: dict) -> dict:
    """The record frozen in case_study/frozen_data.json: identity, counts, duplicates, tokens per story, hashes."""
    keys = ("dataset", "revision", "config", "counts", "split_rule", "duplicates", "eot_text_in_stories", "tokenizer",
            "token_files", "tokens_per_story", "files", "packages", "finished")
    return {k: manifest[k] for k in keys if k in manifest} | {k: manifest[k] for k in V2_KEYS if k in manifest}


# ---------------------------------------------------------------------------------------------
# Version 2
# ---------------------------------------------------------------------------------------------
V2_KEYS = ("version", "rules", "removed", "v1_crosscheck", "post_checks")


def drop_empty(train: list[str]) -> tuple[list[int], list[int]]:
    """(kept, dropped) training story indices: a story is empty if its text is "" (it has 0 tokens)."""
    kept = [i for i, t in enumerate(train) if t != ""]
    dropped = [i for i, t in enumerate(train) if t == ""]
    return kept, dropped


def filter_halves(train: list[str], val: list[str], a_idx, b_idx) -> dict[str, list[int]]:
    """Each half without the validation stories whose exact text is in train (any training story), in the half's own
    order; plus the removed indices of each half."""
    train_set = {_digest(t) for t in train}
    in_train = [_digest(v) in train_set for v in val]
    out: dict[str, list[int]] = {}
    for name, idx in (("A", a_idx), ("B", b_idx)):
        out[name] = [int(i) for i in idx if not in_train[i]]
        out[f"{name}_removed"] = [int(i) for i in idx if in_train[i]]
    return out


def _segments(tokens: np.ndarray, lengths: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The token array without the stories where keep is False (each story = its tokens plus one end-of-text token)."""
    sizes = lengths.astype(np.int64) + 1
    if int(sizes.sum()) != len(tokens):
        raise ValueError("lengths do not add up to the token file")
    return tokens[np.repeat(keep, sizes)]


def prepare_v2(data_dir: str | Path, frozen_v1: dict, log: Callable[[str], None] = print) -> dict:
    """Version 2 of the token files from the frozen version-1 inputs (raw parquet files and the frozen tokenizer, both
    checked against frozen_v1 first). Writes under data_dir/v2/ and the manifest v2/MANIFEST.json last."""
    data_dir = Path(data_dir)
    if (data_dir / V2_MANIFEST).exists():
        raise FileExistsError(f"{data_dir / V2_MANIFEST} exists: version 2 is prepared once and then frozen")
    t_all = time.time()
    v1_inputs = [n for n in frozen_v1["files"] if n.startswith(("raw/", "tokenizer/"))] + \
        list(V1_TOKEN_FILE.values()) + list(V1_LENGTH_FILE.values())
    verify(data_dir, frozen_v1, v1_inputs)
    raw = data_dir / "raw"
    train = read_stories(raw, "train")
    val = read_stories(raw, "validation")
    kept_train, dropped_train = drop_empty(train)
    a_idx, b_idx = split_halves(len(val))
    halves = filter_halves(train, val, a_idx, b_idx)
    log(f"train: {len(dropped_train)} empty stories dropped; half A {len(a_idx)} -> {len(halves['A'])}, "
        f"half B {len(b_idx)} -> {len(halves['B'])}")
    (data_dir / "v2/splits").mkdir(parents=True, exist_ok=True)
    for key, vals in (("A", halves["A"]), ("B", halves["B"]), ("A_removed", halves["A_removed"]),
                      ("B_removed", halves["B_removed"]), ("train_dropped", dropped_train)):
        np.save(data_dir / V2_SPLIT_FILES[key], np.asarray(vals, dtype=np.int64))

    tok = load_tokenizer(data_dir)
    stats = {}
    for split, texts, order in (("A", val, halves["A"]), ("B", val, halves["B"]), ("train", train, kept_train)):
        lengths = tokenize_to_file(tok, texts, order, data_dir / TOKEN_FILE[split], data_dir / LENGTH_FILE[split])
        stats[split] = length_stats(lengths)
        log(f"tokenized {split}: {stats[split]}")

    # cross-check: each version-2 file is exactly its version-1 file with the removed stories cut out
    cross = {}
    for split, keep in (("A", np.isin(a_idx, halves["A"])), ("B", np.isin(b_idx, halves["B"])),
                        ("train", np.asarray([t != "" for t in train]))):
        v1 = np.fromfile(data_dir / V1_TOKEN_FILE[split], dtype=TOKEN_DTYPE)
        v1_len = np.load(data_dir / V1_LENGTH_FILE[split])
        v2 = np.fromfile(data_dir / TOKEN_FILE[split], dtype=TOKEN_DTYPE)
        cross[split] = bool(np.array_equal(_segments(v1, v1_len, keep), v2))
    if not all(cross.values()):
        raise ValueError(f"version 2 differs from version 1 with the stories cut out: {cross}")

    train_set = {_digest(t) for t in train}
    post = {"half_A_stories_in_train": sum(_digest(val[i]) in train_set for i in halves["A"]),
            "half_B_stories_in_train": sum(_digest(val[i]) in train_set for i in halves["B"]),
            "halves_overlap": len(set(halves["A"]) & set(halves["B"])),
            "train_min_tokens": stats["train"]["min"]}
    if post["half_A_stories_in_train"] or post["half_B_stories_in_train"] or post["halves_overlap"] \
            or post["train_min_tokens"] < 1:
        raise ValueError(f"version 2 post-checks failed: {post}")

    sample = np.load(data_dir / "tokenizer/train_sample_indices.npy")
    files = {n: frozen_v1["files"][n] for n in frozen_v1["files"] if n.startswith(("raw/", "tokenizer/"))}
    for n in sorted(list(V2_SPLIT_FILES.values()) + list(TOKEN_FILE.values()) + list(LENGTH_FILE.values())):
        files[n] = {"sha256": sha256_file(data_dir / n), "bytes": (data_dir / n).stat().st_size}
    manifest = {k: frozen_v1[k] for k in ("dataset", "revision", "config", "split_rule", "eot_text_in_stories",
                                          "tokenizer")}
    manifest.update({
        "version": 2,
        "rules": {"validation": "half A and half B of version 1 (same shuffle), each without the stories whose exact "
                                "text is in train (byte-identical, any training story); the half keeps its order",
                  "train": "empty stories (text \"\", 0 tokens) dropped; the others in dataset order",
                  "tokenizer": "unchanged: the version-1 tokenizer, trained on 100,000 stories drawn from the original "
                               "train split (empty stories in that sample add nothing to BPE training)"},
        "counts": {"train": len(kept_train), "validation": len(val), "half_A": len(halves["A"]),
                   "half_B": len(halves["B"])},
        "removed": {"train_empty": len(dropped_train),
                    "train_whitespace_only_kept": sum(1 for t in train if t != "" and t.strip() == ""),
                    "half_A_in_train": len(halves["A_removed"]), "half_B_in_train": len(halves["B_removed"]),
                    "empty_stories_in_tokenizer_sample": int(sum(train[int(i)] == "" for i in sample))},
        "duplicates": frozen_v1["duplicates"],
        "token_files": {**frozen_v1["token_files"], "order": "train: dataset order without the empty stories; halves: "
                                                             "the permuted order of version 1 without the removed stories"},
        "tokens_per_story": stats,
        "v1_crosscheck": cross,
        "post_checks": post,
        "files": files,
        "packages": {p: version(p) for p in ("tokenizers", "huggingface-hub", "pyarrow", "numpy")},
        "seconds": round(time.time() - t_all, 1),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    (data_dir / V2_MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":  # local use: python -m case_study.data DATA_DIR  (checks a local copy)
    import sys

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    print(json.dumps(verify(sys.argv[1], load_frozen()), indent=1))
