#
# Tests - Linter
#

"""Lint the project as part of the test suite (`ruff check`).

Runs the linter over the whole repo and fails if ruff reports anything. Uses
`ruff check` only — formatting is handled by autopep8, not `ruff format`.
"""

import subprocess
import sys

import pytest

from llm_access._tools.paths import repo_root

# `repo_root()` rather than walking up from `__file__` by a fixed number of parents. The
# difference only shows once this file's depth changes — and then the fixed count does not
# fail, it runs `ruff check .` from `tests/general/` and passes having checked two files.
# A wrong root that still looks like a path is the failure mode worth designing out.
PROJECT_ROOT = repo_root()


@pytest.mark.req("DEV-01")
def test_1_ruff_check_passes():
    """`ruff check .` reports no lint violations across the project."""
    # `sys.executable -m ruff` uses the interpreter pytest is running under, so it
    # works the same from the terminal and the VS Code test panel (no PATH reliance).
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"\nruff reported issues:\n{result.stdout}{result.stderr}"
