#
# Tests - API keys
#

"""An API key is found in the Keychain, then the environment (SEC-02), and its value is never shown (SEC-03).

A stand-in answers for the Mac's ``security`` command; ``test_keys_extended.py`` asks the real one.
"""

import subprocess
import traceback
from typing import Any

import pytest

from llm_access import keys
from llm_access.keys import NOT_FOUND, find_key

NAME = "LLM_ACCESS_MADE_UP_KEY"
IN_KEYCHAIN = "sk-made-up-in-the-keychain"
IN_ENVIRONMENT = "sk-made-up-in-the-environment"


def keychain_answers(monkeypatch: pytest.MonkeyPatch, *, code: int = 0, out: str = "", err: str = "") -> None:
    """Have the Keychain, asked for ``NAME`` and nothing else, end with *code*, *out* and the error message *err*."""
    def run(command: list[str], *, capture_output: bool, **options: Any) -> subprocess.CompletedProcess[str]:
        assert command == [keys.SECURITY, "find-generic-password", "-s", NAME, "-w"]
        assert capture_output                     # or the key would be printed on the screen
        return subprocess.CompletedProcess(command, code, out, err)
    monkeypatch.setattr(keys.subprocess, "run", run)


def keychain_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the Keychain command run out of time."""
    def run(command: list[str], *, timeout: float, **options: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, timeout, output=IN_KEYCHAIN)
    monkeypatch.setattr(keys.subprocess, "run", run)


@pytest.mark.req("SEC-02")
def test_71_the_keychain_comes_first(monkeypatch: pytest.MonkeyPatch):
    """The Keychain's key is used before the environment's, which is used where it has none or there is no Keychain."""
    monkeypatch.setenv(NAME, f" {IN_ENVIRONMENT}\n")
    with monkeypatch.context() as no_keychain:
        no_keychain.setattr(keys, "SECURITY", "/no/such/program")
        key = find_key(NAME)
        assert (key.name, key.value, key.found_in) == (NAME, IN_ENVIRONMENT, "environment")
    keychain_answers(monkeypatch, code=NOT_FOUND)
    key = find_key(NAME)
    assert (key.value, key.found_in) == (IN_ENVIRONMENT, "environment")
    keychain_answers(monkeypatch, out=f"{IN_KEYCHAIN}\n")
    key = find_key(NAME)
    assert (key.name, key.value, key.found_in) == (NAME, IN_KEYCHAIN, "Keychain")


@pytest.mark.req("SEC-02")
def test_72_a_keychain_problem_stops_the_search(monkeypatch: pytest.MonkeyPatch):
    """A Keychain that is locked, holds an empty key or does not answer stops, though the environment has a key."""
    monkeypatch.setenv(NAME, IN_ENVIRONMENT)
    keychain_answers(monkeypatch, code=36, err="User interaction is not allowed.\n")
    with pytest.raises(RuntimeError, match=f'"{NAME}": User interaction is not allowed'):
        find_key(NAME)
    keychain_answers(monkeypatch, out="\n")
    with pytest.raises(RuntimeError, match=f'"{NAME}" with nothing in it'):
        find_key(NAME)
    keychain_is_silent(monkeypatch)
    with pytest.raises(RuntimeError, match=f'did not answer .*"{NAME}"'):
        find_key(NAME)


@pytest.mark.req("SEC-02")
@pytest.mark.parametrize("in_environment", [None, "", "  \n"])
def test_73_a_missing_key_is_named(monkeypatch: pytest.MonkeyPatch, in_environment: str | None):
    """A key found nowhere, or blank in the environment, is refused by name."""
    keychain_answers(monkeypatch, code=NOT_FOUND)
    if in_environment is None:
        monkeypatch.delenv(NAME, raising=False)
    else:
        monkeypatch.setenv(NAME, in_environment)
    with pytest.raises(ValueError, match=f'No key called "{NAME}"'):
        find_key(NAME)


@pytest.mark.req("SEC-03")
def test_74_a_value_is_never_shown(monkeypatch: pytest.MonkeyPatch):
    """The value is not in a printed key, nor in the error when the Keychain fails after printing it."""
    keychain_answers(monkeypatch, out=IN_KEYCHAIN)
    key = find_key(NAME)
    assert key.value == IN_KEYCHAIN
    assert IN_KEYCHAIN not in f"{key} {key!r} {[key]}"
    for make_it_fail in (lambda: keychain_answers(monkeypatch, code=1, out=IN_KEYCHAIN),
                         lambda: keychain_is_silent(monkeypatch)):
        make_it_fail()
        with pytest.raises(RuntimeError) as stopped:
            find_key(NAME)
        assert IN_KEYCHAIN not in "".join(traceback.format_exception(stopped.value))


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `monkeypatch` — pytest's way to change something for one test and have it put back afterwards.
#   `setattr(keys.subprocess, "run", run)` swaps in our stand-in, so no test reads a real key; `setenv` does the same
#   for the environment. `monkeypatch.context()` puts its changes back sooner, at the end of the `with`.
