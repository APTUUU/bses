"""The study's CPU setting (experiments/cpu_env.py) before numpy is loaded, as in tests/conftest.py."""
import os

from experiments.cpu_env import CPU_ENV

os.environ.update(CPU_ENV)
