#
# Tests - Type checker
#

"""Type-check the project as part of the test suite (`pyright`).

Ruff lints; it does not type-check. Without this the only thing seeing this class of error
is the editor, so it is invisible to anyone running the suite — which is how twelve of them
accumulated unnoticed in a single sitting, one of which was a `Protocol` that failed to
describe the very types it was written for.

`pyright` rather than `mypy` because it is the engine Pylance wraps, so this test agrees
with what the editor shows. A different checker would be a second opinion that disagrees in
both directions, and a gate that contradicts your editor teaches you to distrust one of
them without saying which.

Settings live in `[tool.pyright]` in pyproject.toml, which Pylance reads as well.
"""

import os
import subprocess
import sys

import pytest

from llm_access._tools.paths import repo_root

# See the note in test_lint.py: a fixed number of `.parent` hops encodes this file's depth
# under `tests/`, and gets quieter rather than louder when that depth changes.
PROJECT_ROOT = repo_root()


@pytest.mark.req("DEV-01")
def test_2_pyright_reports_no_type_errors():
    """`pyright` reports nothing across `src/` and `tests/`.

    Both directories, and that is the point rather than mere thoroughness: a `Protocol` can be
    violated without the module that defines it being wrong. That module satisfies itself; the
    mismatch appears only where something else tries to conform to the protocol, which is
    typically in the tests. Checking `src` alone would catch none of it — which is the bug that
    earned this gate its place.

    `sys.executable -m pyright` for the same reason as the ruff check: it uses the
    interpreter pytest is running under, so the result is identical from the terminal and
    from the VS Code test panel, with no reliance on PATH.

    **`--pythonpath sys.executable` finishes that thought rather than adding a new one.**
    Launching pyright from this interpreter was never enough on its own: pyright decides which
    *language version* to check against by finding an interpreter of its own, and with no
    `python` on PATH it takes the system one — 3.9 on macOS — then reports phantom errors about
    `X | Y` unions and 3.11+ stdlib imports such as `tomllib`, on code that is correct for this
    project's Python. Naming the interpreter is what makes the check agree with what actually runs.

    **It is a flag here rather than `pythonVersion` in pyproject.toml because that would write
    the version down a second time**, beside `requires-python`, with nothing to keep the two in
    step. uv builds the venv from `requires-python`; this reads the version back off that venv's
    own interpreter, so the number exists in exactly one place. `sys.executable` also spells
    itself correctly on every platform, which a `.venv/bin/python` literal would not.
    """
    # pyright's PyPI wrapper asks pypi.org for its newest version on every run, a network call
    # from the suite; the variable skips that check (found with LuLu in personal_agent, 2026-12-03).
    result = subprocess.run(
        [sys.executable, "-m", "pyright", "--pythonpath", sys.executable, "src", "tests"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYRIGHT_PYTHON_IGNORE_WARNINGS": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"\npyright reported issues:\n{result.stdout}{result.stderr}"
