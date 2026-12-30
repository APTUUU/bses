"""Writes published_results.csv, the numbers behind Table E.1: our baselines and the published results of carps.

Source of the published values: Figure 13 on page 31 of Benjamins et al., "carps: A Framework for Comparing N
Hyperparameter Optimizers on M Benchmarks", arXiv:2506.06143, version 2. The figure prints a table of values. This
program reads them from the text of the PDF. The paper itself is not part of this repository.

Usage: python published_results.py CARPS_PDF FINAL_SEARCH_VALUES_CSV REGRET_BOUNDS_CSV OUTPUT_CSV      (needs pdfplumber)
"""
import sys

import numpy as np
import pandas as pd
import pdfplumber

pdf_file, final_csv, bounds_csv, output = sys.argv[1:5]
PAGE = 31
PREFIX = "multi-fidelity/30/test/"
# horizontal centers of the columns on the page, in points
COLUMNS = {"DEHB": 317.2, "RandomSearch": 344.0, "SMAC3-Hyperband": 371.0, "SMAC3-MultiFidelityFacade": 397.0, "SyneTune-ASHA": 424.0, "SyneTune-BOHB": 451.0}
# our name -> name in the figure
PAIRS = {"Random search": "RandomSearch", "Hyperband": "SMAC3-Hyperband", "DEHB": "DEHB", "SMAC with Hyperband": "SMAC3-MultiFidelityFacade"}

with pdfplumber.open(pdf_file) as pdf:
    words = pd.DataFrame(pdf.pages[PAGE - 1].extract_words())
labels = words[words.text.str.startswith(PREFIX)]
numbers = words[words.text.str.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?") & (words.x0 > labels.x1.max())]
numbers = numbers.assign(x=(numbers.x0 + numbers.x1) / 2, y=(numbers.top + numbers.bottom) / 2, value=numbers.text.astype(float))
numbers = numbers[numbers.x < 470]                                     # without the ticks of the color bar
names, centers = list(COLUMNS), np.array(list(COLUMNS.values()))
numbers["column"] = [names[int(np.argmin(abs(centers - x)))] for x in numbers.x]
published = {}
for row in labels.itertuples():
    line = numbers[abs(numbers.y - (row.top + row.bottom) / 2) < 3.0]
    assert len(line) == len(COLUMNS) and not line.column.duplicated().any(), row.text
    published[row.text.removeprefix(PREFIX)] = line.set_index("column").value.to_dict()
published = pd.DataFrame(published).T

ours, bounds = pd.read_csv(final_csv, index_col=0), pd.read_csv(bounds_csv, index_col=0)
common = [t for t in ours.index if t in published.index]
assert len(common) == 24
width = bounds.loc[common, "worst"] - bounds.loc[common, "best"]
table = pd.DataFrame(index=[t.removeprefix("yahpo/") for t in common])
for name, column in PAIRS.items():
    table[f"{name} | ours"], table[f"{name} | carps"] = ours.loc[common, name].values, published.loc[common, column].values
for name in PAIRS:
    table[f"{name} | difference / task range"] = (table[f"{name} | ours"] - table[f"{name} | carps"]) / width.values
table.index.name = "task (minus the accuracy; lower is better)"
table.round(6).to_csv(output, float_format="%.10g")
print(len(table), "tasks written to", output)
