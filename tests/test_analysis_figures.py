"""analysis/figures.py: one fixed style per method, and colors that color-blind readers can tell apart."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from analysis import figures
from analysis.phases import ABLATIONS, ALL, BSES, MAIN

# Machado, Oliveira and Fernandes (2009), severity 1, linear RGB
SIMULATE = {
    "none": np.eye(3),
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])}


def linear(hex_):
    c = np.array([int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    lms = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                            [0.0883024619, 0.2817188376, 0.6299787005]]) @ np.clip(rgb, 0, 1))
    return 100 * np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                           [0.0259040371, 0.7827717662, -0.8086757660]]) @ lms


def distance(a, b, vision):
    m = SIMULATE[vision]
    return np.linalg.norm(oklab(m @ linear(figures.COLORS[a])) - oklab(m @ linear(figures.COLORS[b])))


def test_every_pair_in_a_figure_stays_apart():
    """The 9 main methods share figures, and so do BSES and its ablations. 8 is the usual target under color blindness."""
    for group in (MAIN, (BSES,) + ABLATIONS):
        for a, b in combinations(group, 2):
            assert distance(a, b, "none") > 15, (a, b)
            assert min(distance(a, b, "protan"), distance(a, b, "deutan")) > 8, (a, b)


def test_one_style_per_method_and_bses_is_the_strongest():
    assert set(figures.COLORS) == set(ALL) and len(set(figures.COLORS.values())) == len(ALL)
    contrast = {m: 1.05 / (linear(c) @ [0.2126, 0.7152, 0.0722] + 0.05) for m, c in figures.COLORS.items()}
    assert max(contrast, key=contrast.get) == BSES and min(contrast.values()) > 2
    assert figures.style(BSES)["linestyle"] == "-"


def test_a_rebuilt_figure_is_the_same_file(tmp_path):
    import pandas as pd
    t = pd.DataFrame({"budget": 10.0, "value": v, "method": m, "iqm": 0.2, "lower": 0.1, "upper": 0.3}
                     for v in ("scoring value", "search value") for m in MAIN)
    t = pd.concat([t, t.assign(budget=50.0)])
    a = figures.rl_iqm(t, {m: m for m in MAIN}, tmp_path / "a", "n")
    b = figures.rl_iqm(t, {m: m for m in MAIN}, tmp_path / "b", "n")
    assert [x.suffix for x in a] == [".png", ".pdf"]
    assert [x.read_bytes() for x in a] == [x.read_bytes() for x in b]
