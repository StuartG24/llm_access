#
# Tests - Command-line entry point
#

"""The ``llm-access`` command runs in-process with the arguments it is given, and hands them over (DEV-05)."""

from pathlib import Path

import pytest

from llm_access import cli


@pytest.mark.req("DEV-05")
def test_12_main_runs_with_the_arguments_given(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """Alone it shows the help; `setup-aliases` gets its path and gives its exit code; `--log` is set; slips exit 2."""
    levels: list[str] = []
    paths: list[Path | None] = []
    monkeypatch.setattr(cli, "setup_logging", lambda *, level: levels.append(level))
    monkeypatch.setattr(cli, "setup_aliases", lambda path: paths.append(path) or 7)
    assert cli.main([]) == 0
    shown = capsys.readouterr().out
    assert "setup-aliases" in shown and "PAID CALLS" in shown and paths == []
    assert cli.main(["setup-aliases"]) == 7
    assert cli.main(["--log", "warning", "setup-aliases", "study_2/judges.toml"]) == 7
    assert paths == [None, Path("study_2/judges.toml")]
    assert levels == ["INFO", "INFO", "WARNING"]
    with pytest.raises(SystemExit) as caught:
        cli.main(["--no-such-option"])
    assert caught.value.code == 2


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `lambda path: paths.append(path) or 7` — note the path, then return 7.
#   `append()` gives `None`, which counts as false, so `or` moves on to the 7.
