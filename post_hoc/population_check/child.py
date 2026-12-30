"""The child process of one job: the runner's own main with the versions of methods.yaml added (see versions.py)."""
import sys

from post_hoc.population_check.versions import child

if __name__ == "__main__":
    raise SystemExit(child(sys.argv[1:]))
