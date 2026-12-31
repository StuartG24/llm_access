#
# Registry checks - refuse a registry file that has a mistake in it
#

"""Find the mistakes in a model registry before it is turned into objects.

``find_mistakes(raw)`` returns a message for every mistake, each saying where it is and what is wrong. It checks the
names of the lines (one that is missing, one that is not recognised), what each line holds on its own, and whether
lines that depend on each other agree. ``find_extra_mistakes(raw, package)`` does the same for a project's extra models,
and refuses one that the package already has.
"""

import datetime
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

from llm_access.adapters.adapter import ADAPTERS
from llm_access.keys import NO_KEY


@dataclass(frozen=True)
class Lines:
    """The lines one kind of table may have."""

    always: tuple[str, ...]
    when_needed: tuple[str, ...] = ()

    @property
    def all(self) -> tuple[str, ...]:
        """Every line the table may have."""
        return self.always + self.when_needed


TOP_LEVEL = Lines(always=("routes", "models"))
EXTRA_MODELS = Lines(always=("models",))                               # a project's file: routes are the package's
ROUTE = Lines(always=("api", "key_name", "paid_by"), when_needed=("address", "limit_covers_thinking"))
MODEL = Lines(always=("maker", "effort", "routes"), when_needed=("default_effort",))
MODEL_WITH_EFFORT = Lines(always=(*MODEL.always, "default_effort"))    # once it takes effort, or that is unknown
MODEL_ROUTE = Lines(always=("version", "proven_settings", "price", "price_checked"),
                    when_needed=("id", "run_by", "long_price", "price_until"))
PRICE = Lines(always=("input", "output"), when_needed=("cache_read", "cache_write"))
LONG_PRICE = Lines(always=("over", "input", "output"), when_needed=("cache_read", "cache_write"))

# What a line may hold. A line means the same in every table that has it, and one not named here holds text.
EFFORT_LEVELS = ("off", "low", "medium", "high", "xhigh", "max")
SETTINGS = ("tools", "force_tool", "json_schema", "stop", "temperature", "seed")
ONE_WORD = {"api": tuple(ADAPTERS),
            "paid_by": ("own_account", "university_of_edinburgh", "nobody"),
            "default_effort": (*EFFORT_LEVELS, "unknown"),
            }
LIST_OR_WORD = {"effort": (EFFORT_LEVELS, "unknown"),
                "proven_settings": (SETTINGS, "untested"),
                }
FIGURES = ("input", "output", "cache_read", "cache_write")
A_DATE = "a date without quotes or a time, such as 2026-12-22"
TABLES = ("routes", "models", "long_price", "aliases")                 # aliases: in a project's aliases file

# Where a real key could be written by mistake. Each pattern says what is allowed, not what a key looks like, and a
# message about one of these lines never repeats what it holds.
KEY_NAME = re.compile(r"[A-Z][A-Z0-9_]*_KEY")
ADDRESS = re.compile(r"https://[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+(:[0-9]{1,5})?(/[A-Za-z0-9._/-]*)?")
NEVER_REPEATED = ("key_name", "address")


def find_mistakes(raw: Mapping[str, Any]) -> list[str]:
    """A message for every mistake in *raw*, a registry file as ``tomllib`` reads it; empty when there are none."""
    mistakes = check_lines("top level", raw, TOP_LEVEL)
    for name, route in _entries(raw, "routes"):
        mistakes += check_lines(f"routes.{name}", route, ROUTE)
    for name, model in _entries(raw, "models"):
        if cut := _cut_names(model):
            mistakes += [f'models.{name}: "{rest}" is a table, not a line. If the name has a dot in it, put it in '
                         f'quotes: [models."{name}.{rest}"]' for rest in cut.values()]
            model = {line: value for line, value in model.items() if line not in cut}
            if not model:
                continue                      # it was only the start of a cut name
        if not _tidy(name):
            mistakes.append(f'models."{name}": a model\'s name must not be empty, or have a space at either end')
        # A missing `effort` counts as "takes none" here, so that `default_effort` is not reported missing as well.
        takes_effort = isinstance(model, dict) and model.get("effort", []) != []
        mistakes += check_lines(f'models."{name}"', model, MODEL_WITH_EFFORT if takes_effort else MODEL)
        mistakes += _check_links(f'models."{name}"', model, raw.get("routes"))
        for route, facts in _entries(model, "routes"):
            where = f'models."{name}".routes.{route}'
            mistakes += check_lines(where, facts, MODEL_ROUTE)
            for line, lines in (("price", PRICE), ("long_price", LONG_PRICE)):
                if isinstance(facts, dict) and isinstance(facts.get(line), dict):
                    mistakes += check_lines(f"{where}.{line}", facts[line], lines)
    return mistakes + _check_twice(raw)


def find_extra_mistakes(raw: Mapping[str, Any], package: Mapping[str, Any]) -> list[str]:
    """A message for every mistake in *raw*, a project's extra models, to be added to *package*, the package's registry.

    Both are as ``tomllib`` reads them. An extra model uses the package's routes, and may not repeat one of its models.
    """
    mistakes = []
    if "routes" in raw:
        mistakes.append('top level: "routes" must be left out. Extra models use the package\'s routes; a new route '
                        'needs a release of the package')
    mistakes += check_lines("top level", {line: held for line, held in raw.items() if line != "routes"}, EXTRA_MODELS)
    mistakes += find_mistakes({"routes": package["routes"], "models": dict(_entries(raw, "models"))})
    return mistakes + _check_repeats(raw, package)


# ── One table at a time ─────────────────────────────────────────────────────────────────

def check_lines(where: str, table: Any, lines: Lines,
                expected_of: Callable[[str, Any], str | None] | None = None) -> list[str]:
    """The mistakes in the lines of one *table*, found at *where* in the file: their names, then what each holds.

    *expected_of* says what a line must hold. Left out, it is ``_expected()``, the rules of a registry.
    """
    expected_of = expected_of or _expected
    if not isinstance(table, dict):
        return [f"{where} must be a table, not {_kind(table)}"]
    mistakes = []
    missing = [line for line in lines.always if line not in table]
    unused = [line for line in lines.all if line not in table]
    for line in table:
        if line in lines.all:
            continue
        nearest = nearest_to(line, unused)
        if nearest in missing:
            missing.remove(nearest)           # one mistake, so one message
        hint = f'Did you mean "{nearest}"?' if nearest else f"It can have: {', '.join(lines.all)}"
        mistakes.append(f'{where}: "{line}" is not a line this table has. {hint}')
    mistakes += [f'{where}: "{line}" is missing' for line in missing]
    mistakes += [f'{where}: "{line}" is {_shown(line, value)}; it must be {expected}' for line, value in table.items()
                 if line in lines.all and (expected := expected_of(line, value))]
    return mistakes


def _expected(line: str, value: Any) -> str | None:
    """What *line* must hold, in words, when *value* is not that; ``None`` when *value* is right."""
    if line in ONE_WORD:
        right, expected = value in ONE_WORD[line], f"one of {quoted(ONE_WORD[line])}"
    elif line in LIST_OR_WORD:
        allowed, word = LIST_OR_WORD[line]
        right = value == word or (isinstance(value, list) and all(item in allowed for item in value))
        expected = f'"{word}" or a list of any of {quoted(allowed)}'
    elif line in FIGURES:
        right, expected = type(value) in (int, float) and math.isfinite(value) and value >= 0, "a number, 0 or more"
    elif line == "over":
        right, expected = type(value) is int and value > 0, "a whole number above 0"
    elif line == "price_checked":
        right, expected = type(value) is datetime.date or value == "unchecked", f'"unchecked" or {A_DATE}'
    elif line == "price_until":
        right, expected = type(value) is datetime.date, A_DATE
    elif line == "limit_covers_thinking":
        right, expected = type(value) is bool, "true or false, without quotes"
    elif line == "price":
        right, expected = isinstance(value, dict) or value == "unknown", '"unknown" or a table of figures'
    elif line == "key_name":
        right = isinstance(value, str) and (value == NO_KEY or KEY_NAME.fullmatch(value) is not None)
        expected = ("the key's name, never the key: capitals, digits and _, ending in _KEY, such as ANTHROPIC_API_KEY; "
                    f'or "{NO_KEY}" where the route needs none')
    elif line == "address":
        right = isinstance(value, str) and ADDRESS.fullmatch(value) is not None
        expected = "a plain https address, with no user name, password or ? part, such as https://example.org/v1"
    elif line in TABLES:
        right, expected = isinstance(value, dict), "a table"
    elif line == "id":
        right = isinstance(value, str) and _tidy(value)
        expected = "text in quotes, not empty, with no space at either end"
    else:
        right, expected = isinstance(value, str) and value.strip() != "", "text in quotes, and not empty"
    return None if right else expected


def _check_links(where: str, model: Any, routes: Any) -> list[str]:
    """Where a *model*'s lines disagree with each other, or name a route that is not in *routes*, the file's own."""
    if not isinstance(model, dict):
        return []
    mistakes = []
    effort, default = model.get("effort"), model.get("default_effort")
    if effort == [] and default is not None:
        mistakes.append(f'{where}: "default_effort" must be left out, since "effort" is [], which means it takes none')
    elif isinstance(effort, list) and _expected("effort", effort) is None:
        if default in EFFORT_LEVELS and default not in effort:
            mistakes.append(f'{where}: "default_effort" is "{default}", a level that "effort" does not list')
    elif effort == "unknown" and default in EFFORT_LEVELS:
        mistakes.append(f'{where}: "default_effort" must be "unknown" too, since "effort" is. If "{default}" is known '
                        f'to work, list it: effort = ["{default}"]')
    if model.get("routes") == {}:
        mistakes.append(f'{where}: "routes" is empty; a model needs at least one route')
    if isinstance(routes, dict):              # when it is not, that is the mistake to report
        for route, _ in _entries(model, "routes"):
            if route not in routes:
                nearest = nearest_to(route, routes)
                hint = f'Did you mean "{nearest}"?' if nearest else f"The routes are: {', '.join(routes)}"
                mistakes.append(f'{where}: there is no route called "{route}". {hint}')
    return mistakes


def _called(raw: Mapping[str, Any]) -> list[tuple[str, Any, str]]:
    """Each model in *raw* by each of its routes, as ``(route, what the route calls it, its name)``."""
    return [(route, facts.get("id", name), name) for name, model in _entries(raw, "models")
            for route, facts in _entries(model, "routes") if isinstance(facts, dict)]


def _check_twice(raw: Mapping[str, Any]) -> list[str]:
    """Where two models in *raw* are the same one, by the same route and id."""
    found = _called(raw)
    return [f'models."{name}".routes.{route}: this is the same model as "{first}". List it once'
            for i, (route, called, name) in enumerate(found)
            for its_route, its_called, first in found[:i] if (route, called) == (its_route, its_called)]


def _check_repeats(raw: Mapping[str, Any], package: Mapping[str, Any]) -> list[str]:
    """Where a model in *raw* is one the *package* has, by its name or, under another name, by its route and id."""
    advice = "Delete it here; a correction to it needs a release of the package"
    mistakes = [f'models."{name}": the package already has this model. {advice}'
                for name, _ in _entries(raw, "models") if name in package["models"]]
    mistakes += [f'models."{name}".routes.{route}: the package already has this model, as "{known}". {advice}'
                 for route, called, name in _called(raw) if name not in package["models"]
                 for its_route, its_called, known in _called(package) if (route, called) == (its_route, its_called)]
    return mistakes


def _entries(table: Any, line: str) -> Iterable[tuple[str, Any]]:
    """The name and contents of each entry under *line*; none where there is no table, which is reported elsewhere."""
    entries = table.get(line) if isinstance(table, dict) else None
    return entries.items() if isinstance(entries, dict) else ()


def _cut_names(model: Any) -> dict[str, str]:
    """The rest of each name that TOML cut at a dot, for want of quotes, by the line it left in *model*."""
    if not isinstance(model, dict):
        return {}
    tables = {line: value for line, value in model.items() if isinstance(value, dict) and line not in MODEL.all}
    return {line: rest for line, table in tables.items() if (rest := _rest_of_name(line, table))}


def _rest_of_name(line: str, table: dict[str, Any]) -> str | None:
    """The name from *line* down to the table that holds a model's lines; ``None`` where no table does."""
    if any(name in MODEL.all for name in table):
        return line
    for inner, value in table.items():
        if isinstance(value, dict) and (rest := _rest_of_name(inner, value)):
            return f"{line}.{rest}"
    return None


def _tidy(text: str) -> bool:
    """Whether *text* has something in it, and no space at either end."""
    return text != "" and text == text.strip()


def nearest_to(word: str, words: Iterable[str]) -> str | None:
    """The one of *words* most like *word*, or ``None`` where none is close."""
    return next(iter(get_close_matches(word, words, n=1)), None)


def quoted(words: Iterable[str]) -> str:
    """The *words* as a list to read, each in quotes."""
    return ", ".join(f'"{word}"' for word in words)


def _shown(line: str, value: Any) -> str:
    """The *value* of *line* as a message may show it: hidden where it could be a real key, or have one inside it."""
    if line in NEVER_REPEATED:
        return "not right (hidden here, in case it holds a real key)"
    has_tables = isinstance(value, dict) or (isinstance(value, list) and any(isinstance(item, dict) for item in value))
    return _kind(value) if line in TABLES or has_tables else _as_written(value)


def _kind(value: Any) -> str:
    """What kind of thing *value* is, in words, without showing what it holds."""
    return {str: "text", list: "a list", dict: "a table"}.get(type(value), "a single value")


def _as_written(value: Any) -> str:
    """The *value* much as the file has it: text in double quotes, a date without, ``true`` rather than ``True``."""
    return str(value) if isinstance(value, datetime.date) else json.dumps(value, default=str, ensure_ascii=False)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `get_close_matches(word, words, n=1)` — the most similar words, best first, at most `n` of them.
#   Python's own `difflib` scores two words by the letters they share in order, from 0 to 1, and leaves out any
#   below 0.6: "payed_by" finds "paid_by", "cost" finds nothing. It returns a list, so "nothing" is `[]`.
#
# `next(iter(a_list), None)` — the first item, or `None` when the list is empty.
#   `a_list[0]` would raise `IndexError` on an empty list.
#
# `if cut := _cut_names(model):` — store a result and test it in one line.
#   An empty dictionary counts as false, so the block runs only when something was found.
#
# `_rest_of_name` calls itself — once for each dot that cut the name.
#   `[models.gpt-6.1.2]` is `gpt-6`, holding `1`, holding `2`, which holds the model's lines. Each call looks one table
#   further in, and stops at the one with a line such as `maker`: `"2"`, then `"1.2"`.
#
# `@property` — a method read like a field: `lines.all`, with no brackets.
#   It is worked out from the other two fields each time, so it cannot disagree with them.
#
# `json.dumps(value, default=str)` — a value as text, written almost as TOML writes it.
#   Python prints `True` and `'uni'` where the file has `true` and `"uni"`. JSON has no dates, so `default=str`
#   says to turn anything it does not know into text.
#
# `right, expected = <test>, "<words>"` — two names set at once, the first to True or False.
#   Each branch pairs its test with the words for the message, so neither can be changed without seeing the other.
#
# `for i, (route, called, name) in enumerate(found)` with `found[:i]` — compare each item with those before it.
#   `enumerate` counts as it goes, and `found[:i]` is the list up to, but not including, item `i`. So each pair is
#   looked at once, and no item is compared with itself.
#
# `(route, called) == (its_route, its_called)` — two pairs are equal when both their parts are.
#   Looking them up in a set would be quicker, but a set refuses to hold a list, and a wrong `id = ["a"]` would then
#   stop the checks with `TypeError` before they could report it.
#
# `type(value) is int`, not `isinstance(value, int)`.
#   Python counts `True` as a kind of `int`, and a date with a time as a kind of `date`, so `isinstance` accepts
#   both. `type(value) is` accepts only the exact kind.
#
# `math.isfinite(value)` — false for infinity and for "not a number".
#   TOML allows `inf` and `nan` as numbers. `inf >= 0` is true, so the test for 0 or more would let it pass.
#
# `re.compile(r"[A-Z][A-Z0-9_]*_KEY")` — a pattern that text can be compared with.
#   `[A-Z]` is one capital, `[A-Z0-9_]*` any number of capitals, digits or underscores, then `_KEY` itself. The `r`
#   keeps Python from reading a backslash as something special. In `ADDRESS`, `( ... )?` is a part that may be absent.
#
# `.fullmatch(value)`, not `.match(value)` — the whole text must fit, not only its start.
#   `KEY_NAME.match("MY_KEY=sk-real")` finds `MY_KEY` and accepts it; `fullmatch` gives `None`.
#
# A name with a dot in it, `[models.Llama-3.3-70B]`.
#   A dot in a TOML heading means "inside", so this is a table `3-70B` inside a model `Llama-3`. Quotes keep
#   the name whole: `[models."Llama-3.3-70B"]`.
