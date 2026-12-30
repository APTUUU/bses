"""Analysis of finished runs. The only package that reads test metrics (study rule 5).

Importing it sets the numeric environment of the runs (experiments/cpu_env.py), so the analysis gives the same
numbers on every machine. numpy reads these variables when it is loaded, so this only works before numpy is.
"""
import os
import sys

from experiments.cpu_env import CPU_ENV

if "numpy" not in sys.modules:
    os.environ.update(CPU_ENV)
