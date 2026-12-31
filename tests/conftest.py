#
# Tests - What every run does first
#

"""Stop at once if the package's registry has a mistake, and skip the tests marked ``live`` unless given ``--live``.

A ``live`` test reaches a real service. ``--live`` is an option, not ``-m 'not live'`` in ``addopts``: a second ``-m``
on the command line replaces the first, so ``pytest -m "not extended"`` would run the live tests too.
``tests/test_live_guard.py`` runs this file.
"""

import pytest

from llm_access import model_registry

pytest_plugins = ["pytester"]  # the `pytester` fixture, which test_live_guard.py uses to run this file


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="also run the tests marked live, which reach a real service")


def pytest_sessionstart() -> None:
    """Stop before any test if the package's registry has a mistake, which would fail every test that reads it."""
    try:
        model_registry()
    except ValueError as error:
        raise pytest.UsageError(f"no test was run. {error}") from None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live"):
        return
    skip = pytest.mark.skip(reason="reaches a real service: run with --live")
    for item in items:
        if item.get_closest_marker("live"):
            item.add_marker(skip)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# Hooks — pytest calls functions with these exact names.
#   `pytest_addoption` runs before the command line is parsed, so `--live` is known to it;
#   `pytest_sessionstart` runs once, before any test is collected, and `pytest.UsageError` there ends the run;
#   `pytest_collection_modifyitems` runs once every test is collected and before any runs, so it
#   can mark tests skipped. Neither is called by anything in this repository: the name is the
#   contract, and a misspelt hook is silently never called.
#
# Why not `addopts = "-m 'not live'"` — demonstrated 2026-11-30 in a scratch project.
#   pytest keeps only the LAST `-m`. With `-m 'not live'` in addopts, `pytest -m "not extended"`
#   replaced it and ran the live test. An option is not a selection, so no `-m` can undo it.
