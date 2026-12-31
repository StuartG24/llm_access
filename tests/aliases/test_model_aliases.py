#
# Tests - Model aliases
#

"""A project's aliases file: every line reaches its alias (ALI-01), and every mistake is refused (ALI-02).

Tests 125 and 126 cover what a project sees of each alias's check, and of a file that has changed (ALI-07), and 136
where the file is looked for (ALI-10).

Test 112 covers the example that the package includes (ALI-03); test 51, that it is in the built package. Test 64, in
``test_registry_checks.py``, covers a line that the checks allow and ``Alias`` does not have.
"""

import logging
import tomllib
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest

from llm_access import model_aliases
from llm_access.aliases.alias_checks import find_alias_mistakes
from llm_access.aliases.alias_passes import AliasPass, MakerModel, passes_file, write_pass
from llm_access.aliases.model_aliases import Alias, ModelAliases
from llm_access.models.registry import PACKAGE, parse_model_registry

EXAMPLE = files("llm_access.aliases").joinpath("example_aliases.toml").read_text(encoding="utf-8")

# Made up: a model that takes two levels by two routes, one that takes none and one whose levels are not known.
REGISTRY = parse_model_registry("""
[routes.first]
api = "openai_chat"
key_name = "A_KEY"
paid_by = "university_of_edinburgh"

[routes.second]
api = "openai_chat"
key_name = "B_KEY"
paid_by = "own_account"

[models.levels]
maker = "maker"
effort = ["low", "high"]
default_effort = "high"
routes.first = { version = "1", proven_settings = [], price = { input = 1, output = 2 }, price_checked = 2026-01-02 }
routes.second = { version = "1", proven_settings = [], price = { input = 3, output = 4 }, price_checked = 2026-01-02 }

[models.none]
maker = "maker"
effort = []
routes.first = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.unsure]
maker = "maker"
effort = "unknown"
default_effort = "unknown"
routes.first = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
""", "made up")

GOOD = """
[aliases.judge_a]
model = "levels"
route = "first"
effort = "low"
max_output_tokens = 2000
"""

# Two models by a route the package has, so that the file tests do not depend on which models it ships.
EXTRA = """
[models."new-1.0"]
maker = "maker"
effort = ["low", "high"]
default_effort = "high"
routes.pretend = { id = "lab/new", version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.plain]
maker = "maker"
effort = []
routes.pretend = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
"""
FILE = """
extra_models = "more/extra_models.toml"

[aliases.reply_model]
model = "plain"
route = "pretend"
max_output_tokens = 300

[aliases.judge-A2]
model = "new-1.0"
route = "pretend"
effort = "low"
max_output_tokens = 2000
"""


def write(folder: Path, text: str) -> Path:
    """The full path of an aliases file holding *text*, in *folder*, with its extra models in a folder beside it."""
    (folder / "more").mkdir()
    (folder / "more" / "extra_models.toml").write_text(EXTRA, encoding="utf-8")
    file = (folder / "model_aliases.toml").resolve()
    file.write_text(text, encoding="utf-8")
    return file


@pytest.mark.req("ALI-01")
def test_107_every_line_reaches_its_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Every line reaches its alias, in the file's order, and extra models are found from the file's own folder."""
    file = write(tmp_path, FILE)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)               # pytest goes back to the first folder afterwards
    found = model_aliases("../model_aliases.toml")
    assert found.list_aliases() == ["reply_model", "judge-A2"]
    assert found.aliases == {
        "reply_model": Alias(name="reply_model", model="plain", route="pretend", max_output_tokens=300, effort=None),
        "judge-A2": Alias(name="judge-A2", model="new-1.0", route="pretend", max_output_tokens=2000, effort="low"),
    }
    assert found.file == file
    assert found.registry.models["new-1.0"].source == str((tmp_path / "more" / "extra_models.toml").resolve())


@pytest.mark.req("ALI-02")
@pytest.mark.parametrize(("right", "wrong", "said"), [
    ("max_output_tokens", "max_output_token", 'aliases.judge_a: "max_output_token" is not a line this table has. Did'),
    ("max_output_tokens = 2000", "", 'aliases.judge_a: "max_output_tokens" is missing'),
    ("max_output_tokens = 2000", "max_output_tokens = 0", '"max_output_tokens" is 0; it must be a whole number'),
    ("max_output_tokens = 2000", "max_output_tokens = true", '"max_output_tokens" is true; it must be a whole number'),
    ("max_output_tokens = 2000", 'max_output_tokens = "2000"', '"max_output_tokens" is "2000"; it must be a whole'),
    ('"low"', '["low"]', 'aliases.judge_a: "effort" is ["low"]; it must be one of "off", "low"'),
    ('"low"', '"lowest"', 'aliases.judge_a: "effort" is "lowest"; it must be one of "off", "low"'),
    ('"low"', '{ level = "low" }', 'aliases.judge_a: "effort" is a table; it must be one of "off", "low"'),
    ('"first"', '""', 'aliases.judge_a: "route" is ""; it must be text in quotes'),
    ('"levels"', '"  "', 'aliases.judge_a: "model" is "  "; it must be text in quotes'),
    ("2000", "2000\ncap = 5.0", 'aliases.judge_a: "cap" is not a line this table has. It can have: model, route'),
    ("2000", '2000\nextra_models = "e.toml"', '"extra_models" is for the whole file, so it goes above the first alias'),
    ("aliases.judge_a", "aliases.judge.a", 'aliases.judge: "judge.a" cannot be an alias'),
    ("aliases.judge_a", 'aliases."judge a"', 'aliases.judge a: "judge a" cannot be an alias'),
    (GOOD, "aliases = {}", '"aliases" is empty'),
    (GOOD, 'aliases = "sk-made-up"', '"aliases" is text; it must be a table'),         # hidden: it could be a real key
    (GOOD, "", 'top level: "aliases" is missing'),
])
def test_108_a_wrong_line_or_name_is_refused(right: str, wrong: str, said: str):
    """Each line that is misspelt, missing, wrong or not acted on, and each wrong name, gives one message."""
    assert find_alias_mistakes(tomllib.loads(GOOD), REGISTRY) == []
    [message] = find_alias_mistakes(tomllib.loads(GOOD.replace(right, wrong)), REGISTRY)
    assert said in message


@pytest.mark.req("ALI-02")
@pytest.mark.parametrize(("right", "wrong", "said"), [
    ('"levels"', '"level"', 'there is no model called "level". Did you mean "levels"?'),
    ('"levels"', '"zzz"', 'there is no model called "zzz". The models are: levels, none, unsure'),
    ('"first"', '"third"', '"levels" has no route called "third". It has: first, second'),
    ('"low"', '"max"', '"levels" cannot take effort "max". It takes: low, high'),
    ('effort = "low"', "", '"effort" is missing. "levels" takes: low, high'),
    ('"levels"', '"none"', '"effort" must be left out for "none", since it takes none'),
    ('"levels"', '"unsure"', '"effort" must be left out for "unsure", since its levels are not known'),
    ("judge_a", "levels", "aliases.levels: this is the name of a model"),
])
def test_109_an_alias_that_does_not_fit_its_model_is_refused(right: str, wrong: str, said: str):
    """A model or route the registry has not, an effort the model does not take, or a model's name gives one message."""
    [message] = find_alias_mistakes(tomllib.loads(GOOD.replace(right, wrong)), REGISTRY)
    assert said in message


@pytest.mark.req("ALI-02")
@pytest.mark.parametrize(("right", "wrong", "said"), [
    ('route = "pretend"', 'route = "pretnd"', "has 2 mistakes:\n- aliases.reply_model: "),
    ('"more/extra_models.toml"', "5", 'has 1 mistake:\n- top level: "extra_models" is 5; it must be text'),
    ('"more/extra_models.toml"', '"  "', 'has 1 mistake:\n- top level: "extra_models" is "  "; it must be text'),
    ("[aliases.reply_model]", "[aliases.reply_model", "is not valid TOML"),
    ("\n[aliases.reply_model]", "\n# caf\xe9\n[aliases.reply_model]", "is not UTF-8 text"),
])
def test_110_every_mistake_is_reported_with_the_file(tmp_path: Path, right: str, wrong: str, said: str):
    """Two mistakes are reported together, a wrong `extra_models` alone, and each kind of unreadable file is named."""
    file = write(tmp_path, "")
    file.write_text(FILE.replace(right, wrong), encoding="latin-1")          # the same as UTF-8, apart from the accent
    with pytest.raises(ValueError, match="model aliases file") as refused:
        model_aliases(file)
    assert str(refused.value).startswith(f"The model aliases file {file} {said}")


@pytest.mark.req("ALI-01")
def test_111_a_description_shows_the_settings_and_the_one_route():
    """An alias is shown with its settings and the price of its own route, not another's; an unknown one is refused."""
    judge = Alias(name="judge_a", model="levels", route="second", max_output_tokens=2000, effort="low")
    text = ModelAliases(file=Path("made_up.toml"), registry=REGISTRY, aliases={"judge_a": judge}).describe_alias
    assert text("judge_a").startswith("judge_a\n  model            levels\n")
    assert "  effort           low\n  output limit     2,000 tokens\n  check  " in text("judge_a")
    assert "  check            not passed yet\n\n  by second\n" in text("judge_a")
    assert "input 3, output 4" in text("judge_a") and "input 1" not in text("judge_a")
    assert "own_account" in text("judge_a") and "university" not in text("judge_a")
    assert "  extra model from made up\n" in text("judge_a")                 # not one of the package's
    with pytest.raises(ValueError, match=r'no alias called "judge_b". Did you mean "judge_a"\?'):
        text("judge_b")


@pytest.mark.req("ALI-03")
def test_112_the_example_works_as_it_is(tmp_path: Path):
    """The example in the package, as a project gets it, passes every check and can be described."""
    copy = tmp_path / "model_aliases.toml"
    copy.write_text(EXAMPLE, encoding="utf-8")
    found = model_aliases(copy)
    assert found.list_aliases() == ["pretend_alias", "example_alias"]
    assert [found.aliases[name].model for name in found.list_aliases()] == ["pretend", "claude-sonnet-5-6"]
    for name in found.list_aliases():
        assert found.describe_alias(name).startswith(f"{name}\n") and "extra model" not in found.describe_alias(name)


@pytest.mark.req("ALI-02")
@pytest.mark.parametrize(("right", "wrong", "said"), [
    ("aliases.judge_a", 'aliases."judge a"', ["cannot be an alias", 'no route called "third"']),
    ("[aliases.judge_a]", "[aliases]", ["aliases.model must be a table", "aliases.route must", "aliases.effort must",
                                        "aliases.max_output_tokens must"]),
])
def test_117_one_mistake_does_not_hide_another(right: str, wrong: str, said: list[str]):
    """A wrong name is reported with the alias's other mistakes, and lines with no alias's name above them, each one."""
    text = GOOD.replace('"first"', '"third"').replace(right, wrong)
    messages = find_alias_mistakes(tomllib.loads(text), REGISTRY)
    assert len(messages) == len(said), messages
    assert all(part in message for part, message in zip(said, messages, strict=True)), messages


@pytest.mark.req("ALI-07")
def test_125_each_alias_shows_whether_it_has_passed(tmp_path: Path):
    """An alias shows as not passed yet, as passed, or as needing a new check once what it passed with has changed."""
    file = write(tmp_path, FILE)
    aliases = model_aliases(file)
    first = "reply_model  plain    not passed yet\njudge-A2     new-1.0  "
    assert aliases.describe_aliases() == f"{first}not passed yet"
    settings = {"model": "new-1.0", "route": "pretend", "effort": "low", "max_output_tokens": 2000}
    judge = AliasPass(passed_on="2026-01-02", package=PACKAGE, alias_settings=settings,
                      maker_model=MakerModel(id="lab/new", version="1"))
    write_pass(passes_file(file), "judge-A2", judge)
    assert aliases.describe_aliases() == f"{first}passed on 2026-01-02"
    assert "\n  check            passed on 2026-01-02\n\n  by pretend\n" in aliases.describe_alias("judge-A2")
    for changed in (replace(judge, package="llm-access 0.0"),
                    replace(judge, alias_settings={**settings, "effort": "high"}),
                    replace(judge, maker_model=MakerModel(id="new-1.0", version="1"))):
        write_pass(passes_file(file), "judge-A2", changed)
        assert aliases.describe_aliases() == f"{first}passed on 2026-01-02, but needs a new check"


@pytest.mark.req("ALI-07")
@pytest.mark.parametrize("changed", ["model_aliases.toml", "more/extra_models.toml"])
def test_126_a_file_changed_since_it_was_read_is_warned_of(tmp_path: Path, caplog: pytest.LogCaptureFixture,
                                                           changed: str):
    """Each description warns while either file differs, or is gone, and still shows the aliases as they were read."""
    file = write(tmp_path, FILE)
    aliases = model_aliases(file)
    as_read, one = aliases.describe_aliases(), aliases.describe_alias("judge-A2")
    assert caplog.messages == []
    edited = tmp_path / changed
    before = edited.read_text(encoding="utf-8")
    warning = f"{edited.name} has changed since it was read. Run model_aliases() again to use the changes"

    edited.write_text(f"{before}\nnot TOML", encoding="utf-8")
    assert [aliases.describe_aliases(), aliases.describe_alias("judge-A2")] == [as_read, one]
    assert caplog.record_tuples == [("llm_access.aliases.model_aliases", logging.WARNING, warning)] * 2
    caplog.clear()
    edited.write_text(before, encoding="utf-8")
    aliases.describe_aliases()
    assert caplog.messages == []
    edited.unlink()
    assert aliases.describe_aliases() == as_read
    assert caplog.messages == [warning]


@pytest.mark.req("ALI-10")
def test_136_the_aliases_are_found_without_a_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The nearest project's definitions folder is used, from its top or below, and what is missing is explained."""
    inside = tmp_path / "project" / "notebooks" / "deep"
    inside.mkdir(parents=True)
    monkeypatch.chdir(inside)
    with pytest.raises(FileNotFoundError, match="no uv.lock in .*deep or any folder above it"):
        model_aliases()
    for project in (tmp_path, tmp_path / "project"):                  # the second is the nearer
        (project / "uv.lock").write_text("", encoding="utf-8")
        (project / "definitions").mkdir()
    file = (tmp_path / "project" / "definitions" / "model_aliases.toml").resolve()
    with pytest.raises(FileNotFoundError) as missing:
        model_aliases()
    assert str(missing.value) == f"There is no aliases file {file}. To create it: uv run llm-access setup-aliases"
    file.write_text(EXAMPLE, encoding="utf-8")
    assert model_aliases().file == file
    monkeypatch.chdir(tmp_path / "project")
    assert model_aliases().file == file
    assert model_aliases("definitions/model_aliases.toml").file == file
    monkeypatch.chdir(inside)                                         # the command may be run from another folder
    with pytest.raises(FileNotFoundError) as missing:
        model_aliases("../other.toml")
    other = (inside.parent / "other.toml").resolve()
    assert str(missing.value).endswith(f'To create it: uv run llm-access setup-aliases "{other}"')
