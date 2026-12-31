#
# Tests - The file of passes
#

"""What an alias passed its check with is kept, and counts only while none of it has changed (ALI-06)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from llm_access.aliases.alias_passes import AliasPass, MakerModel, passes_file, read_passes, still_counts, write_pass

PASS = AliasPass(passed_on="2026-01-02", package="llm-access 1.0",
                 alias_settings={"model": "ours", "route": "first", "effort": None, "max_output_tokens": 50},
                 maker_model=MakerModel(id="lab/theirs", version=None))
OTHER = AliasPass(passed_on="2026-01-03", package="llm-access 1.1",
                  alias_settings={"model": "ours", "route": "second", "effort": "low", "max_output_tokens": 90},
                  maker_model=MakerModel(id="theirs", version="2025-12-01"))


@pytest.mark.req("ALI-06")
def test_122_a_pass_is_kept_beside_the_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Each pass is read back whole, a new one replaces only its own alias's, and a write that fails changes nothing."""
    file = passes_file(tmp_path / "judges.toml")
    assert file == tmp_path / "judges_passed.json" and read_passes(file) == {}
    write_pass(file, "judge_a", PASS)
    write_pass(file, "judge_b", PASS)
    write_pass(file, "judge_a", OTHER)
    assert read_passes(file) == {"judge_a": OTHER, "judge_b": PASS}
    assert json.loads(file.read_text(encoding="utf-8"))["judge_a"] == {
        "passed_on": "2026-01-03", "package": "llm-access 1.1",
        "alias_settings": {"model": "ours", "route": "second", "effort": "low", "max_output_tokens": 90},
        "maker_model": {"id": "theirs", "version": "2025-12-01"}}

    def fail(part: Path, target: Path) -> None:
        raise OSError("stopped partway")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="stopped partway"):
        write_pass(file, "judge_b", OTHER)
    assert read_passes(file) == {"judge_a": OTHER, "judge_b": PASS}
    assert list(tmp_path.iterdir()) == [file]                         # and nothing is left lying about


@pytest.mark.req("ALI-06")
def test_123_a_pass_counts_until_something_changes():
    """A setting, the maker's id or the package ends a pass; the date and the maker's version do not."""
    assert still_counts(PASS, replace(PASS, passed_on="2027-01-01"))
    assert still_counts(PASS, replace(PASS, maker_model=MakerModel(id="lab/theirs", version="2026-06-01")))
    assert not still_counts(None, PASS)
    assert not still_counts(PASS, replace(PASS, package="llm-access 1.1"))
    assert not still_counts(PASS, replace(PASS, maker_model=MakerModel(id="lab/another", version=None)))
    for line, value in {"model": "another", "route": "second", "effort": "low", "max_output_tokens": 51}.items():
        assert not still_counts(PASS, replace(PASS, alias_settings={**PASS.alias_settings, line: value})), line


@pytest.mark.req("ALI-06")
@pytest.mark.parametrize("damage", [
    "",
    '{"judge_a": {"passed_on": "2026-01-02",',
    "<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> laptop\n",
    "[]",
    '{"judge_a": "passed"}',
    '{"judge_a": {"passed_on": "2026-01-02", "package": "llm-access 1.0", "alias_settings": {}}}',
    '{"judge_a": {"passed_on": "2026-01-02", "alias_settings": {}, "maker_model": {"id": "x", "version": null}}}',
    '{"judge_a": {"passed_on": "2026-01-02", "package": "llm-access 1.0", "alias_settings": {}, "maker_model": {}}}',
    '{"a": {"passed_on": 7, "package": "p", "alias_settings": {}, "maker_model": {"id": "x", "version": null}}}',
    '{"a": {"passed_on": "d", "package": 7, "alias_settings": {}, "maker_model": {"id": "x", "version": null}}}',
    '{"a": {"passed_on": "d", "package": "p", "alias_settings": null, "maker_model": {"id": "x", "version": "1"}}}',
    '{"a": {"passed_on": "d", "package": "p", "alias_settings": {}, "maker_model": {"id": null, "version": "1"}}}',
    '{"a": {"passed_on": "d", "package": "p", "alias_settings": {}, "maker_model": {"id": "x", "version": 5}}}',
    '{"a": {"passed_on": "d", "package": "p", "alias_settings": {}, "maker_model": {"id": "x", "version": 0}}}',
    "caf\xe9",
])
def test_124_a_damaged_file_is_refused_and_left(tmp_path: Path, damage: str):
    """Reading it, or adding a pass to it, names the file and says what to do, and the file stays as it was."""
    file = tmp_path / "judges_passed.json"
    file.write_text(damage, encoding="latin-1")                       # the accent is then not UTF-8
    for use in (lambda: read_passes(file), lambda: write_pass(file, "judge_b", PASS)):
        with pytest.raises(ValueError, match="is damaged .* restore it from git") as refused:
            use()
        assert str(file) in str(refused.value)
    assert file.read_text(encoding="latin-1") == damage and list(tmp_path.iterdir()) == [file]


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `monkeypatch.setattr(Path, "replace", fail)` — make the swap fail, as a full disk or a stopped program would.
#   It changes `Path` for this test only, and pytest puts it back afterwards.
#
# `replace(PASS, package=...)` — a copy of a pass with one field changed, so that each line tests one change alone.
