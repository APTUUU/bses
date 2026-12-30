"""Is the frozen commit of the study in the Git history of this folder?

Several checks compare the code with commits of the development repository. This release does not hold that history. If the
frozen commit (tag v1.0-freeze) is there, every check works as it did in the study. If it is not there, the checks against
the history are skipped, and one clear line says so. No number and no result depends on this.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_COMMIT = "540508cf11e5f0e752a2f135e197f666a063709d"  # the commit of the tag v1.0-freeze
MESSAGE = ("Git history: the frozen commit of the study (v1.0-freeze) is not in this copy, so the checks against the history "
           "are skipped.")
_told = False


def _git(*args: str, root: Path) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    except FileNotFoundError:  # git is not installed
        return None


def available(root: Path = ROOT) -> bool:
    """True if the frozen commit is an ancestor of HEAD (or HEAD itself)."""
    r = _git("merge-base", "--is-ancestor", FROZEN_COMMIT, "HEAD", root=root)
    return r is not None and r.returncode == 0


def skipped(root: Path = ROOT) -> bool:
    """True if the checks against the history have to be skipped. Prints MESSAGE the first time."""
    global _told
    if available(root):
        return False
    if not _told:
        print(MESSAGE, flush=True)
        _told = True
    return True


def commit_or_none(root: Path = ROOT) -> str | None:
    """The commit of a repository whose main folder is this one, or None (a copy without Git)."""
    top = _git("rev-parse", "--show-toplevel", root=root)
    if top is None or top.returncode or Path(top.stdout.strip()) != Path(root).resolve():
        return None
    r = _git("rev-parse", "HEAD", root=root)
    return r.stdout.strip() if r.returncode == 0 else None
