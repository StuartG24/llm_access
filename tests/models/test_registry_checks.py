#
# Tests - The checks on a registry file
#

"""A mistake in a registry file is refused, with a message that says where it is and what is wrong (REG-04).

Test 64 guards the readers too: no line is dropped on its way to its field (REG-03 and ALI-01). Tests 69 and 70 guard
the lines where a real key could be written: what they hold is never repeated (SEC-01).
"""

import datetime
import tomllib
from dataclasses import fields
from typing import Any

import pytest

from llm_access.aliases import alias_checks
from llm_access.aliases.model_aliases import Alias
from llm_access.models import registry_checks
from llm_access.models.registry import Model, ModelRegistry, ModelRoute, Price, Route, parse_model_registry
from llm_access.models.registry_checks import Lines, find_mistakes

# Made up, and correct: each test puts its own mistake into it.
CORRECT = """
[routes.direct]
api = "openai_chat"
key_name = "A_KEY"
paid_by = "own_account"

[models."maker-1.5"]
maker = "maker"
effort = ["low", "high"]
default_effort = "high"

[models."maker-1.5".routes.direct]
proven_settings = "untested"
price = { input = 1.0, output = 2.0, cache_read = 3.0 }
long_price = { over = 5000, input = 6.0, output = 7.0 }
price_checked = 2026-01-02
version = "2026-01-01"
"""
MODEL = ("models", "maker-1.5")
MODEL_ROUTE = (*MODEL, "routes", "direct")
FAKE_KEY = "sk-made-up-0123456789"


def table_at(raw: dict[str, Any], place: tuple[str, ...]) -> dict[str, Any]:
    """The table found by following the names in *place* down from *raw*."""
    for name in place:
        raw = raw[name]
    return raw


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("place", "line", "where"), [
    ((), "routes", "top level"),
    ((), "models", "top level"),
    (("routes", "direct"), "paid_by", "routes.direct"),
    (MODEL, "maker", 'models."maker-1.5"'),
    (MODEL_ROUTE, "price_checked", 'models."maker-1.5".routes.direct'),
    ((*MODEL_ROUTE, "price"), "output", 'models."maker-1.5".routes.direct.price'),
    ((*MODEL_ROUTE, "long_price"), "over", 'models."maker-1.5".routes.direct.long_price'),
])
def test_55_a_missing_line_is_named(place: tuple[str, ...], line: str, where: str):
    """A required line left out of any kind of table is reported once, with its table and its name."""
    raw = tomllib.loads(CORRECT)
    del table_at(raw, place)[line]
    assert find_mistakes(raw) == [f'{where}: "{line}" is missing']


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("place", "right", "wrong"), [
    ((), "models", "model"),
    (("routes", "direct"), "paid_by", "payed_by"),
    (MODEL, "default_effort", "defualt_effort"),
    (MODEL, "routes", "rouets"),
    (MODEL_ROUTE, "long_price", "long_prise"),
    ((*MODEL_ROUTE, "price"), "cache_read", "cash_read"),
    ((*MODEL_ROUTE, "long_price"), "over", "ovr"),
    (MODEL_ROUTE, None, "cost"),
])
def test_56_an_unrecognised_line_is_named_with_the_nearest_match(place: tuple[str, ...], right: str | None, wrong: str):
    """A misspelt line gives one message that suggests the right one; a line like no other gets no suggestion."""
    raw = tomllib.loads(CORRECT)
    table = table_at(raw, place)
    table[wrong] = table.pop(right) if right else 1.0
    [message] = find_mistakes(raw)
    assert f'"{wrong}"' in message
    assert (f'Did you mean "{right}"?' in message) if right else ("Did you mean" not in message)


@pytest.mark.req("REG-04")
def test_57_every_mistake_is_reported_at_once():
    """Mistakes in three tables are refused by one `ValueError` that names all three."""
    text = CORRECT.replace("paid_by", "payed_by").replace('maker = "maker"\n', "").replace("long_price", "long_prise")
    with pytest.raises(ValueError, match="3 mistakes") as refused:
        parse_model_registry(text, "made up")
    for part in ('routes.direct: "payed_by"', 'models."maker-1.5": "maker"', '.routes.direct: "long_prise"'):
        assert part in str(refused.value)


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("right", "wrong", "expected", "count"), [
    ('"maker-1.5"', "maker-1.5", 'quotes: [models."maker-1.5"]', 1),
    ('"maker-1.5"', "maker-1.5.2", 'quotes: [models."maker-1.5.2"]', 1),
    ('[models."maker-1.5"]', '[models.maker-1]\nmaker = 5\n[models.maker-1.6]\nmaker = "a"\n[models."maker-1.5"]',
     'models."maker-1": "maker" is 5', 4),
    ('[models."maker-1.5".routes.direct]',
     '[models."maker-1.5".price]\ninput = 1.0\n[models."maker-1.5".routes.direct]',
     '"price" is not a line this table has', 1),
    ("[routes.direct]", "[routes]\nother = 'x'\n[routes.direct]", "routes.other must be a table, not text", 1),
    ('[models."maker-1.5".routes.direct]', "routes = 'x'\n[elsewhere]", '"routes" is text; it must be a table', 2),
])
def test_58_a_wrongly_shaped_table_is_explained(right: str, wrong: str, expected: str, count: int):
    """A model's name cut at a dot, a table in the wrong place and a plain value for a table are each explained."""
    assert right in CORRECT
    messages = find_mistakes(tomllib.loads(CORRECT.replace(right, wrong)))
    assert [message for message in messages if expected in message], messages
    assert len(messages) == count, messages


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("place", "line", "wrong", "allowed"), [
    (("routes", "direct"), "api", "openai_chats", "openai_chat"),
    (("routes", "direct"), "paid_by", "university", "university_of_edinburgh"),
    (MODEL, "default_effort", "extra", "xhigh"),
    (MODEL, "effort", ["low", "extra"], "xhigh"),
    (MODEL, "effort", "untested", "unknown"),
    (MODEL_ROUTE, "proven_settings", ["tool"], "tools"),
    (MODEL_ROUTE, "proven_settings", "unknown", "untested"),
    (MODEL_ROUTE, "price", "unknwn", "unknown"),
    (MODEL_ROUTE, "price_checked", "unknown", "unchecked"),
])
def test_59_a_word_outside_its_list_is_refused(place: tuple[str, ...], line: str, wrong: Any, allowed: str):
    """A word a line may not hold gives one message, which shows the words it may."""
    raw = tomllib.loads(CORRECT)
    table_at(raw, place)[line] = wrong
    [message] = find_mistakes(raw)
    found, expected = message.split("; it must be ")
    assert f'"{line}" is ' in found
    assert f'"{allowed}"' in expected


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("place", "line", "wrong", "expected"), [
    ((*MODEL_ROUTE, "price"), "input", "2.00", "a number"),
    ((*MODEL_ROUTE, "price"), "input", -2.0, "a number"),
    ((*MODEL_ROUTE, "price"), "input", True, "a number"),
    ((*MODEL_ROUTE, "price"), "input", float("inf"), "a number"),
    ((*MODEL_ROUTE, "long_price"), "over", 0, "a whole number"),
    ((*MODEL_ROUTE, "long_price"), "over", 272.5, "a whole number"),
    (MODEL_ROUTE, "price_checked", "2026-01-02", '"unchecked" or a date'),
    (MODEL_ROUTE, "price_checked", datetime.datetime(2026, 1, 2, 10), '"unchecked" or a date'),
    (MODEL_ROUTE, "price_until", "unchecked", "a date"),
    (("routes", "direct"), "limit_covers_thinking", "false", "true or false"),
    (MODEL, "maker", 5, "text"),
    (MODEL, "maker", "", "text"),
    (MODEL_ROUTE, "id", "maker-1.5 ", "text in quotes, not empty, with no space"),
    (MODEL_ROUTE, "id", " ", "text in quotes, not empty, with no space"),
])
def test_60_a_value_of_the_wrong_kind_is_refused(place: tuple[str, ...], line: str, wrong: Any, expected: str):
    """A number, date, true-or-false or text line holding anything else gives one message, which says what it needs."""
    raw = tomllib.loads(CORRECT)
    table_at(raw, place)[line] = wrong
    [message] = find_mistakes(raw)
    assert f'"{line}" is ' in message
    assert f"it must be {expected}" in message


@pytest.mark.req("REG-04")
def test_80_a_version_needs_its_quotes():
    """A version written as a date without quotes is refused, and shown as the file has it, without them."""
    [message] = find_mistakes(tomllib.loads(CORRECT.replace('"2026-01-01"', "2026-01-01")))
    assert '"version" is 2026-01-01; it must be text in quotes' in message


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("wrong", "hint"), [("dirct", 'Did you mean "direct"?'), ("elm", "The routes are: direct")])
def test_61_an_unknown_route_is_named(wrong: str, hint: str):
    """A model reached by a route the file does not have gives one message, with the nearest route or all of them."""
    raw = tomllib.loads(CORRECT)
    routes = table_at(raw, MODEL)["routes"]
    routes[wrong] = routes.pop("direct")
    assert find_mistakes(raw) == [f'models."maker-1.5": there is no route called "{wrong}". {hint}']


@pytest.mark.req("REG-04")
@pytest.mark.parametrize(("effort", "default", "expected"), [
    (["low", "high"], "medium", 'is "medium", a level that "effort" does not list'),
    (["low", "high"], None, "is missing"),
    ("unknown", None, "is missing"),
    ("unknown", "high", 'must be "unknown" too'),
    ([], "high", "must be left out"),
])
def test_62_default_effort_agrees_with_effort(effort: Any, default: str | None, expected: str):
    """A default the model does not take, or that its lines rule out, is refused, as is one left out though needed."""
    raw = tomllib.loads(CORRECT)
    model = table_at(raw, MODEL)
    model |= {"effort": effort, "default_effort": default}
    if default is None:
        del model["default_effort"]
    [message] = find_mistakes(raw)
    assert f'"default_effort" {expected}' in message


@pytest.mark.req("REG-04")
def test_63_a_model_with_no_route_is_refused():
    """A model whose `routes` table is empty gives one message."""
    raw = tomllib.loads(CORRECT)
    table_at(raw, MODEL)["routes"] = {}
    [message] = find_mistakes(raw)
    assert '"routes" is empty' in message


@pytest.mark.req("REG-04")
@pytest.mark.parametrize("wrong", ["", " ", "maker-1.5 "])
def test_115_a_blank_or_untidy_name_is_refused(wrong: str):
    """A model's name that is empty, or has a space at either end, gives one message."""
    raw = tomllib.loads(CORRECT)
    raw["models"][wrong] = raw["models"].pop("maker-1.5")
    [message] = find_mistakes(raw)
    assert message.startswith(f'models."{wrong}": a model\'s name must not be empty')


@pytest.mark.req("REG-04", "REG-08")
def test_116_one_model_listed_twice_is_refused():
    """Two models in one file with the same route and id give one message; the same id by another route gives none."""
    raw = tomllib.loads(CORRECT)
    raw["routes"]["other"] = raw["routes"]["direct"]
    facts = table_at(raw, MODEL_ROUTE)
    raw["models"]["again"] = {**raw["models"]["maker-1.5"], "routes": {"other": {**facts, "id": "maker-1.5"}}}
    assert find_mistakes(raw) == []
    raw["models"]["again"]["routes"] = {"direct": {**facts, "id": "maker-1.5"}}
    assert find_mistakes(raw) == ['models."again".routes.direct: this is the same model as "maker-1.5". List it once']


@pytest.mark.req("REG-03", "ALI-01")
@pytest.mark.parametrize(("lines", "its_class", "not_in_the_file"), [
    (registry_checks.TOP_LEVEL, ModelRegistry, {"checks"}),
    (registry_checks.ROUTE, Route, {"name"}),
    (registry_checks.MODEL, Model, {"name", "source"}),
    (registry_checks.MODEL_WITH_EFFORT, Model, {"name", "source"}),
    (registry_checks.MODEL_ROUTE, ModelRoute, {"route"}),
    (registry_checks.PRICE, Price, {"over"}),
    (registry_checks.LONG_PRICE, Price, set()),
    (alias_checks.ALIAS, Alias, {"name"}),
])
def test_64_the_checks_and_the_classes_name_the_same_lines(lines: Lines, its_class: type, not_in_the_file: set[str]):
    """Every line the checks allow has a field in its class, and every field has a line, so none is dropped."""
    assert set(lines.all) == {field.name for field in fields(its_class)} - not_in_the_file


@pytest.mark.req("SEC-01")
@pytest.mark.parametrize("wrong", [FAKE_KEY, [FAKE_KEY], f"MY_KEY={FAKE_KEY}", "my_api_key", "MY_API", "MY_KEY\n"])
def test_69_a_real_key_as_key_name_is_refused_unseen(wrong: Any):
    """A real key, alone, in a list or after a name, and a name of the wrong form give one message that hides them."""
    raw = tomllib.loads(CORRECT)
    table_at(raw, ("routes", "direct"))["key_name"] = wrong
    [message] = find_mistakes(raw)
    assert "it must be the key's name, never the key" in message
    assert str(wrong).strip() not in message and FAKE_KEY not in message


@pytest.mark.req("SEC-01")
@pytest.mark.parametrize("wrong", ["http://example.com/v1", f"https://me:{FAKE_KEY}@example.com/v1",
                                   f"https://example.com/v1?key={FAKE_KEY}", "https:///v1", f"https://{FAKE_KEY}",
                                   "https://example.com:999999/v1"])
def test_70_an_unsafe_address_is_refused_unseen(wrong: str):
    """An address with no https or proper site name, or with a password or a ? part, gives one message that hides it."""
    raw = tomllib.loads(CORRECT)
    table_at(raw, ("routes", "direct"))["address"] = wrong
    [message] = find_mistakes(raw)
    assert "it must be a plain https address" in message
    assert wrong not in message and FAKE_KEY not in message


@pytest.mark.req("SEC-01")
@pytest.mark.parametrize("heading", ["[routes]", "[[routes]]", "[[routes.direct]]", "[routes.direct.paid_by]"])
def test_77_a_real_key_under_a_wrong_heading_is_unseen(heading: str):
    """A real key and a password in an address, under a heading that is wrong, are in none of the messages."""
    wrong = CORRECT.replace("[routes.direct]", f'{heading}\naddress = "https://me:{FAKE_KEY}@example.com"')
    messages = find_mistakes(tomllib.loads(wrong.replace("A_KEY", FAKE_KEY)))
    assert messages
    assert FAKE_KEY not in "".join(messages)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `[message] = find_mistakes(raw)` — take the only item out of a list.
#   It raises `ValueError` unless the list holds exactly one, so it also checks that there is one message.
#
# `fields(Route)` — the fields of a dataclass, in order, from Python's own `dataclasses`.
#   Each has a `.name`, so the class itself says what its fields are and the test holds no copy of them.
#
# `model |= {...}` — put the lines of one dictionary into another, replacing those it already has.
