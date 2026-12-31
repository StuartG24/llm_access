#
# Tests - The dependency lock
#

"""Fail when ``uv.lock`` no longer matches ``pyproject.toml``, or git does not track it (requirement DEP-01).

A lock that has drifted from ``pyproject.toml`` means ``uv sync`` installs something other than what was
reviewed, and an untracked lock means a fresh clone resolves its own versions. Either way the package no
longer runs from the committed lock alone.
"""

import os
import shutil
import subprocess

import pytest

from llm_access._tools.paths import repo_root

ROOT = repo_root()


@pytest.mark.req("DEP-01")
def test_19_the_lock_matches_pyproject():
    """`uv lock --check --offline` passes and git tracks `uv.lock`."""
    uv = os.environ.get("UV") or shutil.which("uv")
    assert uv, "uv not found (no UV variable, nothing on PATH): the lock cannot be checked"
    check = subprocess.run([uv, "lock", "--check", "--offline"], cwd=ROOT, capture_output=True, text=True)
    assert check.returncode == 0, f"uv.lock does not match pyproject.toml:\n{check.stderr}"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "uv.lock"], cwd=ROOT, capture_output=True)
    assert tracked.returncode == 0, "uv.lock is not tracked by git: a fresh clone would resolve its own versions"


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# Finding uv — the `UV` variable first.
#   `uv run` sets `UV` to the path of the uv that launched it, so the check uses that same uv
#   even when it is not on PATH, as in VS Code's test panel. `shutil.which("uv")` is the fallback.
#   uv is not a Python package in this environment, so `sys.executable -m uv`, the other gates'
#   trick, is not available here.
#
# `--offline` — the check must not depend on the network.
#   `uv lock --check` resolves the project and compares the result with `uv.lock` without
#   writing it. `--offline` makes it use only what is cached, so a train journey cannot fail
#   the suite; it took 0.01 s on 2026-11-30.
#
# `git ls-files --error-unmatch uv.lock` — is the file committed or staged?
#   It exits 1 for a file git does not know, which a plain `ls-files` would not: it just
#   prints nothing and exits 0.
