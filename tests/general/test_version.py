#
# Tests - The version between releases
#

"""Fail when code that has moved past a release still carries that release's version (requirement DEV-06).

Right after a release the version in ``pyproject.toml`` goes to the next one's ``.dev0``. Without it, unreleased
code installed in another project calls itself by the release's number, and the two cannot be told apart.
"""

import subprocess
import tomllib

import pytest

from llm_access._tools.paths import repo_root

ROOT = repo_root()


def git(*args: str) -> str:
    """What ``git`` prints when run with *args* in the repo, or an empty string when it fails."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


@pytest.mark.req("DEV-06")
def test_52_unreleased_code_does_not_carry_a_releases_version():
    """Where the version already has a release tag, the code is exactly that release: same commit, nothing changed."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    head = git("rev-parse", "HEAD")
    assert head, "git cannot read this repo's history: the version cannot be checked"
    release = git("rev-parse", "--verify", "--quiet", f"refs/tags/v{version}^{{commit}}")
    if not release:
        return  # no such release yet: a .dev0 version, or a release about to be tagged
    unchanged = head == release and not git("status", "--porcelain")
    assert unchanged, f"{version} is already released: set the version to the next one's .dev0, then `uv lock`"


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `refs/tags/v0.2.0^{commit}` — the commit a tag points at.
#   An annotated tag is an object of its own, with its own id, so `git rev-parse v0.2.0` gives the tag's id and
#   never equals `HEAD`. `^{commit}` follows the tag to its commit. In an f-string the braces are doubled.
#
# What it cannot see — tags git has not fetched.
#   A clone made without tags finds no release and passes. `git fetch --tags` brings them.
