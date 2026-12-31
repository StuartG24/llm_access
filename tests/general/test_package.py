#
# Tests - The built package
#

"""Fail when the built package leaves out a file its code reads (REG-01 and ALI-03).

Every other test imports the source folder, where such a file is always present, so only a build shows
whether another project would receive it.
"""

import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from llm_access._tools.paths import repo_root


@pytest.mark.req("REG-01", "ALI-03")
def test_51_the_built_package_contains_its_data_files(tmp_path: Path):
    """The wheel that `uv build` makes, which is what another project installs, has the registry and example."""
    uv = os.environ.get("UV") or shutil.which("uv")
    assert uv, "uv not found (no UV variable, nothing on PATH): the package cannot be built"
    build = subprocess.run([uv, "build", "--wheel", "--offline", "--out-dir", str(tmp_path)],
                           cwd=repo_root(), capture_output=True, text=True)
    assert build.returncode == 0, f"the package does not build:\n{build.stderr}"
    [wheel] = tmp_path.glob("*.whl")
    data = {"llm_access/models/registry.toml", "llm_access/aliases/example_aliases.toml"}
    assert data <= set(ZipFile(wheel).namelist())


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# A wheel is a zip file — so `ZipFile(wheel).namelist()` lists what another project would receive.
#   `uv add` builds the same file from the tagged commit and unpacks it into that project's `.venv`.
#
# `{...} <= set(...)` — every item on the left is also on the right.
#
# `[wheel] = tmp_path.glob("*.whl")` — unpack a list that must hold exactly one item.
#   None or two raises `ValueError`, so the test cannot pass on a missing or a leftover wheel. `tmp_path` is a
#   new, empty folder that pytest makes for each test.
