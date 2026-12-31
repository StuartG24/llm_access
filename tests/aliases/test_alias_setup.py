#
# Tests - Setting up a project's aliases
#

"""Setting up creates a project's aliases file (ALI-03) and checks every alias in it (ALI-11).

The check itself is replaced, so nothing is sent: `test_first_use.py` covers it.
"""

import logging
from importlib.resources import files
from pathlib import Path

import pytest

from llm_access import AliasRefused, CallError
from llm_access.aliases.alias_setup import setup_aliases
from llm_access.aliases.model_aliases import Alias, ModelAliases

EXAMPLE = files("llm_access.aliases").joinpath("example_aliases.toml").read_text(encoding="utf-8")


@pytest.fixture
def checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """An empty project, as the current folder, where every alias passes; the names of those checked, in order."""
    names: list[str] = []
    monkeypatch.setattr(ModelAliases, "_check_first_use", lambda self, alias: names.append(alias.name))
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return names


@pytest.mark.req("ALI-03")
@pytest.mark.parametrize(("path", "place"), [
    (None, "definitions/model_aliases.toml"),
    (Path("study_2/deep/judges.toml"), "study_2/deep/judges.toml"),
])
def test_137_the_aliases_file_is_created_once(checked: list[str], tmp_path: Path, path: Path | None, place: str):
    """The example is written in the usual place or at the path given, and a file already there is never changed."""
    assert setup_aliases(path) == 0
    file = tmp_path / place
    assert file.read_text(encoding="utf-8") == EXAMPLE and checked == ["pretend_alias", "example_alias"]
    file.write_text(EXAMPLE.replace("example_alias", "judge_a"), encoding="utf-8")
    assert setup_aliases(path) == 0
    assert file.read_text(encoding="utf-8") == EXAMPLE.replace("example_alias", "judge_a")
    assert checked == ["pretend_alias", "example_alias", "pretend_alias", "judge_a"]


@pytest.mark.req("ALI-11")
def test_138_every_alias_is_checked_and_failures_are_told(checked: list[str], tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch,
                                                          caplog: pytest.LogCaptureFixture):
    """Each kind of failure is told with its alias and the rest go on; a file or place that is wrong gets one line."""
    failures = {"a": AliasRefused("is retired"), "b": CallError("too busy"), "c": ValueError("no key"),
                "d": NotImplementedError("not built"), "e": RuntimeError("the Keychain is locked"),
                "f": PermissionError("not allowed")}

    def check(self: ModelAliases, alias: Alias) -> None:
        checked.append(alias.name)
        if alias.name in failures:
            raise failures[alias.name]

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(ModelAliases, "_check_first_use", check)
    one = EXAMPLE[EXAMPLE.index("[aliases.example_alias]"):]
    file = tmp_path / "judges.toml"
    file.write_text("\n".join(one.replace("example_alias", name) for name in (*failures, "good")), encoding="utf-8")
    assert setup_aliases(Path("judges.toml")) == 1
    assert checked == [*failures, "good"]
    assert caplog.messages[1:] == [*(f"{name} did not pass: {failure}" for name, failure in failures.items()),
                                   "1 of 7 aliases can be used"]

    file.write_text(one.replace("effort", "efort"), encoding="utf-8")
    assert setup_aliases(Path("judges.toml")) == 1
    assert 'Did you mean "effort"?' in caplog.messages[-1]
    (tmp_path / "uv.lock").unlink()
    assert setup_aliases() == 1
    assert "this is not in a uv project" in caplog.messages[-1]
    assert setup_aliases(tmp_path) == 1
    assert caplog.messages[-1] == f"{tmp_path.resolve()} is a folder. Give the aliases file itself, such as " \
                                  f"{tmp_path.resolve() / 'model_aliases.toml'}"

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("not allowed here")

    monkeypatch.setattr(Path, "mkdir", refuse)
    assert setup_aliases(tmp_path / "locked" / "judges.toml") == 1
    assert caplog.messages[-1] == "not allowed here"
    assert checked == [*failures, "good"]


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `monkeypatch.setattr(ModelAliases, "_check_first_use", ...)` — replace a method on the class, so that every object
#   made from it, here or inside the function tested, uses the replacement until the test ends.
