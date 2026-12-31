#
# Alias checks - refuse an aliases file that has a mistake in it
#

"""Find the mistakes in a project's model aliases before they are turned into objects.

``find_alias_mistakes(raw, registry)`` returns a message for every mistake, each saying where it is and what is wrong.
It checks each alias's name and lines, then whether the alias fits the model it names: that the registry has the model,
by that route, and that the model takes that effort.
"""

import re
from collections.abc import Mapping
from typing import Any

from llm_access.models.registry import ModelRegistry
from llm_access.models.registry_checks import EFFORT_LEVELS, Lines, check_lines, nearest_to, quoted

TOP_LEVEL = Lines(always=("aliases",), when_needed=("extra_models",))
ALIAS = Lines(always=("model", "route", "max_output_tokens"), when_needed=("effort",))
NAME = re.compile(r"[A-Za-z0-9_-]+")


def find_alias_mistakes(raw: Mapping[str, Any], registry: ModelRegistry) -> list[str]:
    """A message for every mistake in *raw*, an aliases file as ``tomllib`` reads it; empty when there are none."""
    mistakes = check_lines("top level", raw, TOP_LEVEL, _expected)
    extras_known = _expected("extra_models", raw.get("extra_models", "none")) is None
    aliases = raw.get("aliases")
    if aliases == {}:
        mistakes.append('top level: "aliases" is empty; name at least one use of a model')
    for name, alias in aliases.items() if isinstance(aliases, dict) else ():
        where = f"aliases.{name}"
        cut = _cut_name(name, alias)
        if cut or not NAME.fullmatch(name):
            mistakes.append(f'{where}: "{cut or name}" cannot be an alias. '
                            'Use only letters, digits, _ and -, with no dots')
        if cut:
            continue                          # what is here is the rest of a name, not an alias's lines
        if name in registry.models:
            mistakes.append(f"{where}: this is the name of a model. Name the alias for its job, such as judge_a")
        if isinstance(alias, dict) and "extra_models" in alias:
            mistakes.append(f'{where}: "extra_models" is for the whole file, so it goes above the first alias')
            alias = {line: value for line, value in alias.items() if line != "extra_models"}
        mistakes += check_lines(where, alias, ALIAS, _expected)
        # list(): looking in the dictionary itself would raise TypeError where the model is written as a list or a table
        if isinstance(alias, dict) and (extras_known or alias.get("model") in list(registry.models)):
            mistakes += _check_fit(where, alias, registry)
    return mistakes


def _cut_name(name: str, alias: Any) -> str | None:
    """The start of a name that TOML cut at a dot, leaving a table inside *alias*; ``None`` where it did not."""
    held = alias if isinstance(alias, dict) else {}
    inner = [line for line, value in held.items()
             if isinstance(value, dict) and line not in (*ALIAS.all, "extra_models")]
    return f"{name}.{inner[0]}" if inner else None


def _expected(line: str, value: Any) -> str | None:
    """What *line* must hold, in words, when *value* is not that; ``None`` when *value* is right."""
    if line == "aliases":
        right, expected = isinstance(value, dict), "a table"
    elif line == "effort":
        right, expected = value in EFFORT_LEVELS, f"one of {quoted(EFFORT_LEVELS)}"
    elif line == "max_output_tokens":
        right, expected = type(value) is int and value > 0, "a whole number above 0, without quotes"
    else:
        right, expected = isinstance(value, str) and value.strip() != "", "text in quotes, and not empty"
    return None if right else expected


def _check_fit(where: str, alias: Mapping[str, Any], registry: ModelRegistry) -> list[str]:
    """Where an *alias* does not fit the model it names; a line that is missing or wrong in itself is left alone."""
    name, route, effort = alias.get("model"), alias.get("route"), alias.get("effort")
    if _expected("model", name):
        return []
    model = registry.models.get(str(name))
    if model is None:
        close = nearest_to(str(name), registry.models)
        hint = f'Did you mean "{close}"?' if close else f"The models are: {', '.join(registry.models)}"
        return [f'{where}: there is no model called "{name}". {hint}']
    mistakes = []
    if not _expected("route", route) and route not in model.routes:
        mistakes.append(f'{where}: "{name}" has no route called "{route}". It has: {", ".join(model.routes)}')
    if model.effort == "unknown" or not model.effort:
        if "effort" in alias:
            why = "its levels are not known" if model.effort == "unknown" else "it takes none"
            mistakes.append(f'{where}: "effort" must be left out for "{name}", since {why}')
    elif "effort" not in alias:
        mistakes.append(f'{where}: "effort" is missing. "{name}" takes: {", ".join(model.effort)}')
    elif effort in EFFORT_LEVELS and effort not in model.effort:
        mistakes.append(f'{where}: "{name}" cannot take effort "{effort}". It takes: {", ".join(model.effort)}')
    return mistakes


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `check_lines(where, alias, ALIAS, _expected)` — hand one function to another, without brackets after its name.
#   `check_lines` finds a missing or misspelt line in any table. What a line may hold differs: a registry's `effort` is
#   a list of levels and an alias's is one of them, so each file passes the rule of its own.
#
# `for name, alias in aliases.items() if isinstance(aliases, dict) else ():` — loop over nothing when there is no table.
#   The `if ... else` chooses what to loop over. `aliases = "x"` is already reported, and has no `.items()`.
#
# A line below `[aliases.judge_a]` belongs to `judge_a`, whatever it says.
#   TOML has no way back to the top level, so `extra_models` written last is read as one of that alias's lines.
