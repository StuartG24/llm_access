#
# Tests - The guard on live tests
#

"""Basic test for ``tests/conftest.py``: a test marked ``live`` runs only when pytest is given ``--live``."""

from pathlib import Path

import pytest

CONFTEST = Path(__file__).parent / "conftest.py"
TOY = """
import pytest


@pytest.mark.live
def test_real():
    pass


def test_local():
    pass
"""


@pytest.mark.req("DEV-04")
def test_10_live_tests_need_the_option(pytester: pytest.Pytester):
    """Without `--live` a live test is skipped with its reason, under `-m "not extended"` too; with it, it runs."""
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    live: reaches a real service\n    extended: beyond the basic test\n")
    pytester.makepyfile(test_toy=TOY)
    for args in ((), ("-m", "not extended")):
        result = pytester.runpytest("-rs", *args)
        result.assert_outcomes(passed=1, skipped=1)
        result.stdout.fnmatch_lines(["*reaches a real service: run with --live*"])
    pytester.runpytest("--live").assert_outcomes(passed=2)
