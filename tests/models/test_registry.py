#
# Tests - The model registry
#

"""The registry's reader: every fact in the package's file, or in a project's extra models, is held and can be shown.

REG-02, REG-03, REG-05 and REG-08, with REG-04 for a mistake in the extra models. Test 76 covers the keys the
routes need (REG-07, SEC-03), and 119 that the registry does not offer to call a model (ALI-05).
"""

import datetime
import re
import tomllib
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import pytest

from llm_access import model_registry
from llm_access._tools.paths import repo_root
from llm_access.keys import Key
from llm_access.models import registry
from llm_access.models.registry import Model, ModelRegistry, ModelRoute, Price, Route, parse_model_registry
from llm_access.models.registry_checks import find_extra_mistakes

# Made up. Every figure differs, so that two swapped fields cannot pass; `full` gives every line there is,
# `bare` only those that must be there.
MADE_UP = """
[routes.full]
api = "openai_chat"
address = "https://example.org/v1"
key_name = "A_KEY"
paid_by = "university_of_edinburgh"
limit_covers_thinking = false

[routes.bare]
api = "anthropic_messages"
key_name = "B_KEY"
paid_by = "own_account"

[models."maker-1.5"]
maker = "maker"
effort = ["low", "high"]
default_effort = "high"

[models."maker-1.5".routes.full]
id = "lab/maker-1.5"
run_by = "lab"
version = "2025-11-12"
proven_settings = ["tools", "stop"]
price = { input = 1.0, output = 2.0, cache_read = 3.0, cache_write = 4.0 }
long_price = { over = 5000, input = 6.0, output = 7.0, cache_read = 8.0, cache_write = 9.0 }
price_checked = 2026-01-02
price_until = 2026-03-04

[models."maker-1.5".routes.bare]
version = "3.0"
proven_settings = "untested"
price = { input = 10.0, output = 11.0 }
price_checked = 2026-05-06

[models.plain]
maker = "other"
effort = []

[models.plain.routes.bare]
version = "unknown"
proven_settings = []
price = "unknown"
price_checked = 2026-07-08

[models.unsure]
maker = "another"
effort = "unknown"
default_effort = "unknown"

[models.unsure.routes.bare]
version = "unchecked"
proven_settings = "untested"
price = { input = 0, output = 12.0 }
price_checked = 2026-09-10
"""


@pytest.mark.req("REG-02")
def test_53_list_models_names_every_model_in_the_file_in_its_order():
    """`list_models()` returns every name in the file, in its order."""
    text = (repo_root() / "src" / "llm_access" / "models" / "registry.toml").read_text(encoding="utf-8")
    assert model_registry().list_models() == list(tomllib.loads(text)["models"])


@pytest.mark.req("REG-02")
def test_79_list_routes_names_every_route_in_the_file_in_its_order():
    """`list_routes()` returns every route in the file, one no model uses included, in its order."""
    unused = '[routes.unused]\napi = "openai_chat"\nkey_name = "C_KEY"\npaid_by = "university_of_edinburgh"\n'
    assert parse_model_registry(f"{MADE_UP}\n{unused}", "made up").list_routes() == ["full", "bare", "unused"]


@pytest.mark.req("REG-03")
def test_54_every_line_of_a_registry_reaches_its_field():
    """Every line of a made-up registry reaches the right field, and the lines it leaves out are filled in."""
    full = ModelRoute(route="full", id="lab/maker-1.5", run_by="lab", version="2025-11-12",
                      proven_settings=("tools", "stop"),
                      price=Price(input=1.0, output=2.0, cache_read=3.0, cache_write=4.0),
                      price_checked=datetime.date(2026, 1, 2),
                      long_price=Price(over=5000, input=6.0, output=7.0, cache_read=8.0, cache_write=9.0),
                      price_until=datetime.date(2026, 3, 4))
    bare = ModelRoute(route="bare", id="maker-1.5", run_by="maker", version="3.0", proven_settings="untested",
                      price=Price(input=10.0, output=11.0, cache_read=None, cache_write=None, over=0),
                      price_checked=datetime.date(2026, 5, 6), long_price=None, price_until=None)
    plain = ModelRoute(route="bare", id="plain", run_by="other", version="unknown", proven_settings=(), price="unknown",
                       price_checked=datetime.date(2026, 7, 8), long_price=None, price_until=None)
    unsure = ModelRoute(route="bare", id="unsure", run_by="another", version="unchecked", proven_settings="untested",
                        price=Price(input=0, output=12.0, cache_read=None, cache_write=None, over=0),
                        price_checked=datetime.date(2026, 9, 10), long_price=None, price_until=None)
    assert parse_model_registry(MADE_UP, "made up") == ModelRegistry(
        routes={"full": Route(name="full", api="openai_chat", key_name="A_KEY", paid_by="university_of_edinburgh",
                              address="https://example.org/v1", limit_covers_thinking=False),
                "bare": Route(name="bare", api="anthropic_messages", key_name="B_KEY", paid_by="own_account",
                              address=None, limit_covers_thinking=True),
                },
        models={"maker-1.5": Model(name="maker-1.5", source="made up", maker="maker", effort=("low", "high"),
                                   default_effort="high", routes={"full": full, "bare": bare}),
                "plain": Model(name="plain", source="made up", maker="other", effort=(), default_effort=None,
                               routes={"bare": plain}),
                "unsure": Model(name="unsure", source="made up", maker="another", effort="unknown",
                                default_effort="unknown", routes={"bare": unsure}),
                },
    )


def words_of(value: object) -> Iterator[str]:
    """Each fact in *value*, as the word a description shows; nothing for ``None``, 0 or true and false."""
    if is_dataclass(value):
        for field in fields(value):
            yield from words_of(getattr(value, field.name))
    elif isinstance(value, Mapping):
        yield from words_of(tuple(value.values()))
    elif isinstance(value, tuple):
        for item in value:
            yield from words_of(item)
    elif value and value is not True:
        yield f"{value:g}" if isinstance(value, float) else str(value)


@pytest.mark.req("REG-05")
def test_65_every_fact_about_a_model_is_shown():
    """Every fact the made-up registry holds about a model, its routes' shared ones included, is in its description."""
    made_up = parse_model_registry(MADE_UP, "made up")
    model = replace(made_up.models["maker-1.5"], source="")       # test 103 covers where a model came from
    routes = tuple(replace(made_up.routes[name], name="") for name in model.routes)    # its name is in the model too
    text = made_up.describe_model("maker-1.5")
    shown = Counter(re.split(r"[\s()]+", text.replace(",", "")))
    assert Counter([*words_of(model), *words_of(routes)]) - shown == Counter()
    _, full, bare = text.split("\n\n")                               # the model, then a block for each route
    assert "    paid by          university_of_edinburgh\n    run by           lab\n" in full     # beside its own label
    assert "    price            input 1, output 2, cache read 3, cache write 4 (USD" in full
    assert "    over 5,000       input 6, output 7, cache read 8, cache write 9\n" in full
    assert "not covered by the output limit" in full
    assert "not covered by the output limit" not in bare
    assert "None" not in text                                       # a line that does not apply is left out
    plain = made_up.describe_model("plain")
    assert "takes none" in plain and "none work" in plain           # an empty list is said in words


@pytest.mark.req("REG-05")
def test_66_an_unknown_model_is_refused():
    """A name the registry does not have is refused, with the nearest name, or where to find them all."""
    made_up = parse_model_registry(MADE_UP, "made up")
    with pytest.raises(ValueError, match=r'no model called "maker-1.6". Did you mean "maker-1.5"\?'):
        made_up.describe_model("maker-1.6")
    with pytest.raises(ValueError, match=r"list_models\(\) gives every name"):
        made_up.describe_model("zzz")


# An extra model, by a route the package has.
EXTRA = """
[models."new-1.0"]
maker = "anthropic"
effort = ["low", "high"]
default_effort = "high"

[models."new-1.0".routes.anthropic_direct]
version = "unchecked"
proven_settings = "untested"
price = { input = 1.0, output = 2.0 }
price_checked = 2026-01-02
"""


@pytest.mark.req("REG-08")
def test_103_an_extra_model_is_added_and_marked(tmp_path: Path):
    """An extra model follows the package's, which are unchanged, and only its own description names its file."""
    file = (tmp_path / "extra_models.toml").resolve()
    file.write_text(EXTRA, encoding="utf-8")
    package, both = model_registry(), model_registry(extra_models=file)
    assert both.list_models() == [*package.list_models(), "new-1.0"]
    assert {name: both.models[name] for name in package.models} == package.models
    assert both.routes == package.routes
    assert both.models["new-1.0"].source == str(file)
    assert f"  extra model from {file}\n" in both.describe_model("new-1.0")
    assert "extra model" not in both.describe_model(package.list_models()[0])


@pytest.mark.req("REG-08")
@pytest.mark.parametrize(("name", "route", "called"), [
    ("claude-sonnet-5-6", "pretend", "another-id"),                  # by a route the package does not have it by
    ("my-sonnet", "anthropic_direct", "claude-sonnet-5-6"),
])
def test_104_an_extra_model_the_package_has_is_refused(tmp_path: Path, name: str, route: str, called: str | None):
    """The name of a package model, or its route and id under another name, gives one message that says to delete it."""
    text = EXTRA.replace("new-1.0", name).replace("anthropic_direct", route)
    if called:
        text = text.replace("version =", f'id = "{called}"\nversion =')
    file = tmp_path / "extra_models.toml"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="has 1 mistake:") as refused:
        model_registry(extra_models=file)
    assert "the package already has this model" in str(refused.value) and "Delete it here" in str(refused.value)


@pytest.mark.req("REG-08")
def test_151_the_id_that_a_route_uses_is_a_repeat_too():
    """An extra model named by the id that a route uses for a package model is refused, naming the package's model."""
    package = tomllib.loads(MADE_UP)
    facts = package["models"]["plain"]["routes"]["bare"]
    extra = {"models": {"lab/maker-1.5": {"maker": "maker", "effort": [], "routes": {"full": facts}}}}
    [message] = find_extra_mistakes(extra, package)
    assert 'the package already has this model, as "maker-1.5"' in message


@pytest.mark.req("REG-08")
def test_118_a_package_model_by_another_route_can_be_added(tmp_path: Path):
    """An extra with a package model's id is not a repeat when the package does not have that model by that route."""
    file = tmp_path / "extra_models.toml"
    text = EXTRA.replace("anthropic_direct", "pretend").replace("version =", 'id = "claude-sonnet-5-6"\nversion =')
    file.write_text(text, encoding="utf-8")
    assert "new-1.0" in model_registry(extra_models=file).list_models()


@pytest.mark.req("REG-08", "REG-04")
@pytest.mark.parametrize(("text", "said"), [
    (f'{EXTRA}\n[routes.mine]\naddress = "https://example.org"\n',
     'has 1 mistake:\n- top level: "routes" must be left out'),
    (EXTRA.replace("maker =", "makr ="), 'has 1 mistake:\n- models."new-1.0": "makr" is not a line this table has'),
    (EXTRA.replace("version =", 'id = ["a"]\nversion ='),
     'has 1 mistake:\n- models."new-1.0".routes.anthropic_direct: "id"'),
    (f'{EXTRA}\n[route.mine]\napi = "openai_chat"\n',
     'has 1 mistake:\n- top level: "route" is not a line this table has. It can have: models'),
    (EXTRA.replace('"new-1.0"]', '"new-1.0"', 1), "is not valid TOML"),
    (f"# caf\xe9\n{EXTRA}", "is not UTF-8 text"),
])
def test_105_a_mistake_in_the_extra_models_names_their_file(tmp_path: Path, text: str, said: str):
    """A route, a wrong line or id, and text that is not TOML or UTF-8 are each refused, with the file's full path."""
    file = (tmp_path / "extra_models.toml").resolve()
    file.write_text(text, encoding="latin-1")          # the same as UTF-8, apart from the accent
    with pytest.raises(ValueError, match="extra models file") as refused:
        model_registry(extra_models=file)
    assert str(refused.value).startswith(f"The extra models file {file} {said}")


@pytest.mark.req("REG-07", "SEC-03")
def test_76_each_routes_key_is_described_unseen(monkeypatch: pytest.MonkeyPatch):
    """A key found, one missing and one with a problem are each on their own route's line, and no value is shown."""
    def find_key(name: str) -> Key:
        if name == "A_KEY":
            return Key(name, "sk-made-up", "environment")
        if name == "B_KEY":
            raise RuntimeError("the Keychain is locked")
        raise ValueError("there is none")

    monkeypatch.setattr(registry, "find_key", find_key)
    third = '[routes.third]\napi = "openai_chat"\nkey_name = "THIRD_KEY"\npaid_by = "university_of_edinburgh"\n'
    text = parse_model_registry(f"{MADE_UP}\n{third}", "made up").describe_keys()
    assert text.splitlines() == ["full   A_KEY      found in the environment",
                                 "bare   B_KEY      problem: the Keychain is locked",
                                 "third  THIRD_KEY  missing"]
    assert parse_model_registry("[routes]\n[models]\n", "empty").describe_keys() == ""


@pytest.mark.req("ALI-05")
def test_119_the_registry_does_not_offer_to_call():
    """A project can only list and describe with the registry; a new public method must be added here on purpose."""
    offered = {name for name in dir(ModelRegistry)
               if not name.startswith("_") and callable(getattr(ModelRegistry, name))}
    assert offered == {"list_models", "list_routes", "describe_model", "describe_keys"}


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `==` between dataclasses — compares every field, all the way down.
#   One assertion therefore covers every line of the made-up file, and pytest names the field that differs.
#   Every default is written out here, so a changed default in `registry.py` fails too.
#
# `Counter(a) - Counter(b) == Counter()` — everything in `a` is in `b`, at least as many times.
#   A `Counter` counts how often each item appears. Counting matters here: the word "maker" is both a label and a
#   made-up maker's name, so finding it once would prove nothing.
#
# `tmp_path` — a new, empty folder that pytest makes for each test, so no test sees another's files.
#
# `dir(ModelRegistry)` — the name of everything the class has, Python's own `__init__` and the like included.
#   `getattr(ModelRegistry, name)` then fetches each one by its name, and `callable()` keeps those that can be called,
#   the methods. The set is compared whole, so a method too many fails as well as one missing.
