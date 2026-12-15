"""The commit a tool's results record: its checkout's HEAD, and only when
the checkout is that commit.

Every tool that records a commit takes it from here. ``git describe
--dirty``, which same_policy and one_step recorded before, and ``git status
--untracked-files=no``, curves' check, miss untracked files: a run recorded
under d5a1bf8 ran tools that commit did not hold. The tools' default outputs
at the checkout's root are ignored (.gitignore), so a run and its resume are
not refused for their own output.
"""

from __future__ import annotations

import pathlib
import subprocess


def committed(folder: pathlib.Path = pathlib.Path(__file__).parent) -> str:
    """The commit of folder's checkout, refused (SystemExit) when anything in
    it differs from that commit, untracked files included."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=folder, capture_output=True, text=True, check=True
        ).stdout

    if changes := git("status", "--porcelain"):
        raise SystemExit(
            f"commit these before a run, so its commit is its code:\n{changes}"
        )
    return git("rev-parse", "--short=12", "HEAD").strip()
