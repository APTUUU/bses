"""Nobody reads a test result before the protocol allows it (docs/protocols/test_phase.md, section 1).

Test results may be read only when two things are committed: the protocol, and the analysis code, whose commit
hash is filled in at the top of the protocol. `check(phase)` is called by everything in analysis/ that opens
result files or asks for scoring values. For the phases pilot and dev it does nothing.
Without the history of the development repository the check is skipped (experiments/history.py).
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from experiments import history

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/protocols/test_phase.md"
CODE = "analysis"


class TestResultsLocked(RuntimeError):
    """The test results may not be read yet."""

    __test__ = False  # not a pytest class


def analysis_commit(protocol_text: str) -> str | None:
    """The commit hash of the analysis code filled in in the protocol, or None while it is empty."""
    m = re.search(r"^\*\*Commit hash of the analysis code:\*\* `([0-9a-f]{40})`", protocol_text, re.M)
    return m.group(1) if m else None


def _git(*args: str, root: Path) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout


def check(phase: str, root: Path = ROOT) -> str | None:
    """Raises TestResultsLocked for the test phase unless the committed protocol names a commit of the analysis code and
    analysis/ is exactly that commit's, with nothing changed or added. Returns that commit
    (None if the check is skipped, because the history is not here)."""
    if phase != "test" or history.skipped(root):
        return None
    commit = analysis_commit(_git("show", f"HEAD:{PROTOCOL}", root=root))
    if commit is None:
        raise TestResultsLocked(f"{PROTOCOL} (as committed) has no commit hash of the analysis code, so the test "
                                "results may not be read yet (section 1)")
    changed = _git("diff", "--name-only", commit, "--", CODE, root=root).split()
    changed += _git("ls-files", "--others", "--exclude-standard", "--", CODE, root=root).split()
    if changed:
        raise TestResultsLocked(f"the analysis code differs from commit {commit[:12]} named in {PROTOCOL}: {changed}")
    return commit
