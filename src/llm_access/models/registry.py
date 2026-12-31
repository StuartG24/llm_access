#
# Registry - the models this package knows about
#

"""Read ``registry.toml``, the model registry shipped inside this package, into Python objects.

``model_registry()`` reads the package's file, adding a project's extra models where it has some. A file with a mistake
in it is refused (``registry_checks.py``), and the rest becomes a ``ModelRegistry``, which answers every question about
its models. What each line of the file means is in the opening comment of ``registry.toml``.
"""

import datetime
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from llm_access.adapters.adapter import ADAPTERS, Adapter, Entry, Request
from llm_access.keys import NO_KEY, find_key
from llm_access.models.registry_checks import find_extra_mistakes, find_mistakes, nearest_to
from llm_access.reply import CallError, CheckResult, Metrics, ModelCheck, ModelUsed, Reply, Sent, Source

PACKAGE = f"llm-access {version('llm-access')}"      # the source of the registry this package ships


@dataclass(frozen=True)
class Route:
    """How a model is reached, and who pays."""

    name: str
    api: str
    key_name: str
    paid_by: str
    address: str | None = None            # None: the adapter already knows it
    limit_covers_thinking: bool = True


@dataclass(frozen=True)
class Price:
    """USD per million tokens, for a request whose input is over *over* tokens.

    A cache figure is ``None`` where the maker lists no such charge.
    """

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    over: int = 0


@dataclass(frozen=True)
class ModelRoute:
    """What is particular to one model by one route; *route* is the name of a ``Route``."""

    route: str
    id: str                               # the model's name as this route spells it
    run_by: str                           # who runs the model, and so sees the text
    version: str                          # the date or version last seen by this route, "unknown" or "unchecked"
    proven_settings: tuple[str, ...] | Literal["untested"]
    price: Price | Literal["unknown"]
    price_checked: datetime.date | Literal["unchecked"]                 # "unchecked": the price is not read yet
    long_price: Price | None = None       # None: long requests cost no more
    price_until: datetime.date | None = None


@dataclass(frozen=True)
class Model:
    """What a model is, and the routes it is reached by."""

    name: str
    source: str                           # the package and its version, or the full path of the project's file it is in
    maker: str
    effort: tuple[str, ...] | Literal["unknown"]
    default_effort: str | None            # a level or "unknown"; None: the model takes no effort
    routes: Mapping[str, ModelRoute]

    @property
    def extra_from(self) -> str | None:
        """The full path of the project's file this model is in; ``None`` for one of the package's."""
        return None if self.source == PACKAGE else self.source


@dataclass(frozen=True)
class ModelRegistry:
    """Every route and every model, each by its name, in the file's order, a project's extra models last.

    *checks* is not from a file: it holds the last ``_check_model()`` of each model by each route, while the program
    runs.
    """

    routes: Mapping[str, Route]
    models: Mapping[str, Model]
    checks: dict[tuple[str, str], ModelCheck] = field(default_factory=dict, repr=False, compare=False)

    def list_models(self) -> list[str]:
        """The name of every model in this registry, in the order the file lists them."""
        return list(self.models)

    def list_routes(self) -> list[str]:
        """The name of every route in this registry, in the order the file lists them."""
        return list(self.routes)

    def describe_model(self, name: str) -> str:
        """Everything this registry holds about the model called *name*, as text to print, a block for each route.

        A line that does not apply is left out; one not known is shown as ``unknown`` or ``untested``.

        Raises:
            ValueError: If the registry has no such model, suggesting the nearest name.
        """
        model = self._find_model(name)
        about = as_rows(2, [("extra model from", model.extra_from),
                            ("maker", model.maker),
                            ("effort", _listed(model.effort, "takes none")),
                            ("default effort", model.default_effort)])
        blocks = [f"{model.name}\n{about}"]
        blocks += [describe_route(facts, self.routes[facts.route]) for facts in model.routes.values()]
        return "\n\n".join(blocks)

    def describe_keys(self) -> str:
        """Whether each route's API key can be found on this machine, and where, as text to print, a line for each.

        It never shows a key's value, and calls no model, so it cannot say whether the key works.
        """
        names = max((len(route.name) for route in self.routes.values()), default=0)
        key_names = max((len(route.key_name) for route in self.routes.values()), default=0)
        return "\n".join(f"{route.name:<{names}}  {route.key_name:<{key_names}}  {_key_state(route.key_name)}"
                         for route in self.routes.values())

    def _call_model(self, model: str, *, user_message: str, system_message: str | None, max_output_tokens: int,
                    effort: str | None = None, route: str | None = None) -> Reply:
        """Send one message to a model and return its finished reply.

        For ``ModelAliases.call_model()`` only: a project calls a model by an alias.

        Args:
            model: The model's name in this registry.
            user_message: What to ask it.
            system_message: Standing instructions for it, or ``None`` for deliberately none.
            max_output_tokens: The most it may write, its thinking included on most routes.
            effort: One of the levels the model takes. Left out, the registry's default is sent; where that is
                ``unknown``, none is.
            route: Which route to use, needed only when the model has more than one.

        Raises:
            ValueError: If the request is wrong or its key is missing. Nothing was sent.
            NotImplementedError: If the route's adapter is not built yet. Nothing was sent.
            RuntimeError: If the Keychain, or a setting in the environment, has a problem. Nothing was sent.
            CallError: If the call failed, or its reply was not finished, was empty or came from another model.
        """
        check_messages(user_message, system_message)
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be a whole number above 0, not {max_output_tokens!r}.")
        found = self._find_model(model)
        effort = _choose_effort(found, effort)
        facts, shared, adapter = self._reach(model, route)
        key = find_key(shared.key_name)
        request = Request(model_id=facts.id, address=shared.address or adapter.address, user_message=user_message,
                          system_message=system_message, max_output_tokens=max_output_tokens, effort=effort)
        functions = adapter.load()            # before the clock starts, as the first time is slow
        started = perf_counter()
        answer = functions.send(request, key)
        seconds = perf_counter() - started
        reply = Reply(text=answer.text, ended=answer.ended, ended_as=answer.ended_as,
                      model=ModelUsed(name=model, asked_for=facts.id, named_in_reply=answer.model_id,
                                      last_check=self.checks.get((model, shared.name), "not checked")),
                      sent=Sent(route=shared.name, address=request.address, system_message=system_message is not None,
                                max_output_tokens=max_output_tokens, effort=effort),
                      source=Source(package=PACKAGE, extra_models=found.extra_from, key_found_in=key.found_in),
                      metrics=Metrics(seconds=seconds, tokens_in=answer.tokens_in, tokens_out=answer.tokens_out),
                      raw=answer.raw)
        return _checked(reply)

    def _check_model(self, model: str, *, route: str | None = None) -> ModelCheck:
        """Ask a model's maker, for nothing, whether it reports a change since the registry's ``version`` was read.

        For this package only. Every later reply from the model by this route, through this registry object, carries the
        result; a project's aliases have a registry object of their own.

        Args:
            model: The model's name in this registry.
            route: Which route to ask, needed only when the model has more than one.

        Raises:
            ValueError: If there is no such model or route, or its key is missing.
            NotImplementedError: If the route's adapter is not built yet.
            RuntimeError: If the Keychain, or a setting in the environment, has a problem.
            CallError: If the maker could not be asked. The last check, if any, stays, with the time it was made.
        """
        facts, shared, adapter = self._reach(model, route)
        key = find_key(shared.key_name)
        entry = adapter.load().look_up(facts.id, shared.address or adapter.address, key)
        result, why = _compare(facts, entry)
        check = ModelCheck(name=model, route=shared.name, result=result, why=why, version=entry.version,
                           leaving=entry.leaving, checked_at=datetime.datetime.now(datetime.UTC), raw=entry.raw)
        self.checks[(model, shared.name)] = check
        return check

    def _reach(self, name: str, route: str | None) -> tuple[ModelRoute, Route, Adapter]:
        """How to reach the model called *name*: the facts for its *route*, the route itself, and the adapter."""
        facts = _choose_route(self._find_model(name), route)
        shared = self.routes[facts.route]
        adapter = ADAPTERS[shared.api]
        if adapter is None:
            raise NotImplementedError(f'"{shared.name}" cannot be used: the adapter for "{shared.api}" is not built.')
        return facts, shared, adapter

    def _find_model(self, name: str) -> Model:
        """The model called *name*; a ``ValueError`` where there is none, suggesting the nearest."""
        if name not in self.models:
            close = nearest_to(name, self.models)
            hint = f'Did you mean "{close}"?' if close else "list_models() gives every name."
            raise ValueError(f'There is no model called "{name}". {hint}')
        return self.models[name]


def check_messages(user_message: str, system_message: str | None) -> None:
    """Raise ``ValueError`` if either message cannot be right."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message is empty, or is not text.")
    if system_message is not None and (not isinstance(system_message, str) or not system_message.strip()):
        raise ValueError("system_message is empty, or is not text. Use None for none.")


def model_registry(extra_models: str | Path | None = None) -> ModelRegistry:
    """The registry shipped inside this package, with the models in a project's *extra_models* file added at the end.

    An extra model uses the package's routes, and may not repeat a model the package has. A relative path starts from
    the current working folder.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If the file is not TOML, or has a mistake in it; the message names the file.
    """
    text = files("llm_access.models").joinpath("registry.toml").read_text(encoding="utf-8")
    registry = parse_model_registry(text, PACKAGE)
    if extra_models is not None:
        file = Path(extra_models).resolve()
        where = f"The extra models file {file}"
        raw = read_file(file, where)
        refuse(find_extra_mistakes(raw, tomllib.loads(text)), where)
        registry = replace(registry, models={**registry.models, **_models(raw, str(file))})
    return registry


def parse_model_registry(text: str, source: str) -> ModelRegistry:
    """Turn the *text* of a registry file into objects, filling in what the file may leave out.

    *source* is where the text came from, named in any error.

    Where the file leaves them out, a route's ``id`` is the model's name, and its ``run_by`` the model's maker.

    Raises:
        ValueError: If the text is not TOML, or has a mistake in it; the message lists every mistake found.
    """
    where = f"The model registry in {source}"
    raw = _read_toml(text, where)
    refuse(find_mistakes(raw), where)
    return ModelRegistry(routes={name: Route(name=name, **row) for name, row in raw["routes"].items()},
                         models=_models(raw, source))


def read_file(file: Path, where: str) -> dict[str, Any]:
    """A project's TOML *file* as a dictionary; a ``ValueError`` that opens with *where* if it is not one."""
    try:
        text = file.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{where} is not UTF-8 text, so save it again as UTF-8: {error}") from error
    return _read_toml(text, where)


def _read_toml(text: str, where: str) -> dict[str, Any]:
    """The *text* of a file as a dictionary; a ``ValueError`` that opens with *where* if it is not TOML."""
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{where} is not valid TOML: {error}") from error


def refuse(mistakes: Sequence[str], where: str) -> None:
    """Raise a ``ValueError`` that opens with *where* and lists the *mistakes*, if there are any."""
    if mistakes:
        count = "1 mistake" if len(mistakes) == 1 else f"{len(mistakes)} mistakes"
        lines = "\n".join(f"- {mistake}" for mistake in mistakes)
        raise ValueError(f"{where} has {count}:\n{lines}")


# ── One table at a time ─────────────────────────────────────────────────────────────────

def _models(raw: Mapping[str, Any], source: str) -> dict[str, Model]:
    """Every model in *raw*, by its name."""
    return {name: _model(name, row, source) for name, row in raw["models"].items()}


def _model(name: str, row: dict[str, Any], source: str) -> Model:
    maker = row["maker"]
    return Model(name=name, source=source, maker=maker,
                 effort=_word_or_tuple(row["effort"]), default_effort=row.get("default_effort"),
                 routes={route: _model_route(route, facts, model=name, maker=maker)
                         for route, facts in row["routes"].items()})


def _model_route(route: str, row: dict[str, Any], *, model: str, maker: str) -> ModelRoute:
    price, long_price = row["price"], row.get("long_price")
    return ModelRoute(route=route, id=row.get("id", model), run_by=row.get("run_by", maker),
                      version=row["version"],
                      proven_settings=_word_or_tuple(row["proven_settings"]),
                      price=price if price == "unknown" else Price(**price),
                      price_checked=row["price_checked"],
                      long_price=Price(**long_price) if long_price else None,
                      price_until=row.get("price_until"))


def _word_or_tuple(value: Any) -> Any:
    """A list as a tuple, which cannot be changed; a word such as ``"unknown"`` as it is."""
    return tuple(value) if isinstance(value, list) else value


# ── Calling a model ─────────────────────────────────────────────────────────────────────

def _choose_route(model: Model, asked: str | None) -> ModelRoute:
    """The route called *asked*, or the *model*'s only one when none is asked for."""
    names = ", ".join(model.routes)
    if asked is None and len(model.routes) > 1:
        raise ValueError(f'"{model.name}" has more than one route, so say which: {names}')
    if asked is not None and asked not in model.routes:
        raise ValueError(f'"{model.name}" has no route called "{asked}". It has: {names}')
    return model.routes[asked] if asked else next(iter(model.routes.values()))


def _choose_effort(model: Model, asked: str | None) -> str | None:
    """The effort to send: *asked*, or the *model*'s default; ``None`` to send none."""
    if asked is None:
        return None if model.default_effort == "unknown" else model.default_effort
    if model.effort == "unknown":
        raise ValueError(f'The registry does not know which effort levels "{model.name}" takes, so leave effort out.')
    if asked not in model.effort:
        raise ValueError(f'"{model.name}" cannot take effort "{asked}". It takes: {_listed(model.effort, "none")}')
    return asked


def _checked(reply: Reply) -> Reply:
    """The *reply*, if finished, not empty and from the model asked for; otherwise a ``CallError`` that carries it."""
    asked, named = reply.model.asked_for, reply.model.named_in_reply
    if named != asked:
        raise CallError(f'"{asked}" was asked for, but the reply says it came from "{named}".', reply)
    if reply.ended != "finished":
        how = {"cut_off": "was cut off", "refused": "is a refusal"}.get(reply.ended, "did not finish normally")
        raise CallError(f'The reply from "{asked}" {how} (the maker\'s word: {reply.ended_as}).', reply)
    if not reply.text.strip():
        raise CallError(f'The reply from "{asked}" is empty (the maker\'s word: {reply.ended_as}).', reply)
    return reply


def _compare(facts: ModelRoute, entry: Entry) -> tuple[CheckResult, str]:
    """What the maker's *entry* shows against the registry's *facts*, and why. The first that is true is given."""
    held, now = facts.version, entry.version
    if entry.model_id != facts.id:
        return "different_model", (f'"{facts.id}" was asked about, but this route described "{entry.model_id}"; if '
                                   "that is the full name of the same model, make it the route's id in the registry")
    if entry.retired:
        return "retired", f"the maker says: {entry.leaving}"
    if now is None:
        return "cannot_tell", "this route gives no date or version for the model"
    if held in ("unchecked", "unknown"):
        return "cannot_tell", f'the registry has no version to compare with; this route gives "{now}"'
    if now != held:
        return "changed", f'the registry has "{held}"; this route now gives "{now}"'
    if not entry.moves_with_model:
        return "cannot_tell", f'still "{now}", but this route would give that even if the model had changed'
    return "no_change_reported", f'still "{now}"'


# ── Describing a model ──────────────────────────────────────────────────────────────────

def describe_route(facts: ModelRoute, route: Route) -> str:
    """The block for one of a model's routes: *facts* are particular to the model, *route* is shared by every model."""
    price, long_price = facts.price, facts.long_price
    return f"  by {route.name}\n" + as_rows(4, [
        ("paid by", route.paid_by),
        ("run by", facts.run_by),
        ("called as", facts.id),
        ("version", facts.version),
        ("api", route.api),
        ("address", route.address),
        ("key name", route.key_name),
        ("proven settings", _listed(facts.proven_settings, "none work")),
        ("thinking", None if route.limit_covers_thinking else "not covered by the output limit"),
        ("price", price if price == "unknown" else f"{_figures(price)} (USD per million tokens)"),
        (f"over {long_price.over:,}" if long_price else "", _figures(long_price) if long_price else None),
        ("price checked", facts.price_checked),
        ("price until", facts.price_until),
    ])


def _key_state(key_name: str) -> str:
    """Where the key called *key_name* was found, or why it was not."""
    if key_name == NO_KEY:
        return "not needed"
    try:
        return f"found in the {find_key(key_name).found_in}"
    except ValueError:
        return "missing"
    except RuntimeError as problem:           # shown in its place, so that the other routes are still listed
        return f"problem: {problem}"


def as_rows(indent: int, pairs: Sequence[tuple[str, object]]) -> str:
    """A line for each label and value, the values lined up; a pair whose value is ``None`` is left out."""
    return "\n".join(f"{' ' * indent}{label:<17}{value}" for label, value in pairs if value is not None)


def _listed(value: tuple[str, ...] | str, when_empty: str) -> str:
    """The items of a tuple with commas between them, or *when_empty*; a word such as ``"unknown"`` as it is."""
    return value if isinstance(value, str) else ", ".join(value) or when_empty


def _figures(price: Price) -> str:
    """The figures of *price* that the maker lists."""
    listed = [("input", price.input), ("output", price.output),
              ("cache read", price.cache_read), ("cache write", price.cache_write)]
    return ", ".join(f"{label} {figure:g}" for label, figure in listed if figure is not None)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `@dataclass(frozen=True)` — list the fields, and Python writes the code that creates, prints and compares.
#   Leaving out a required field, or misspelling one, raises `TypeError` at once; a dictionary's
#   `.get("payed_by")` quietly gives `None`. `frozen` refuses any later change to a field, but not to what a
#   field holds: `registry.models.clear()` runs, and empties that registry. The type checker objects, since the field
#   is a `Mapping`, which has no `clear`. Fields with a default must come after those without.
#
# `replace(registry, models=...)` — a copy of a frozen object with one field changed.
#   The registry itself cannot be changed, so a new one is made and the first is left as it was.
#   The trap is in `{**registry.models, **_models(...)}`: joining two dictionaries, the later one wins without a word,
#   so a project's model would replace the package's of the same name. That is why the file is checked first.
#
# `Price(**row)` — spread a dictionary over a class's fields.
#   `Price(**{"input": 2.0, "output": 10.0})` is `Price(input=2.0, output=10.0)`. It works because the file's
#   line names and the field names are the same words.
#
# `row["price"]` or `row.get("id", model)` — must be there, or may be left out.
#   Square brackets raise `KeyError` when the line is missing; `.get` gives the second value instead.
#
# `Price | Literal["unknown"]` — either a `Price` or exactly that word.
#   The type checker then refuses `price.input` until the code has checked `price != "unknown"`. It is no help
#   with a tuple: `for level in "unknown"` is accepted, and loops over the letters.
#
# `type(x) is not int` — exactly a whole number, where `isinstance(x, int)` would let `True` through.
#   Python counts `True` as the number 1, so a slip such as `max_output_tokens=True` would ask for one token.
#
# `files("llm_access")` — find a file by the package it belongs to, not by a path.
#   It asks Python where `llm_access` is installed, then `joinpath` names a file there. A plain path is read
#   from the folder the program was started in: `Path("src/llm_access/models/registry.toml")` works from this repo's
#   root and raises `FileNotFoundError` in any project that installed the package.
#
# `list(a_dict)` — a dictionary's keys, in order.
#   Looping over a dictionary gives its keys, so `list(registry.models)` collects the models' names.
#
# `f"{label:<17}{figure:g}{over:,}"` — after the colon, how to write the value.
#   `<17` puts it on the left of a space 17 characters wide, which is what lines the values up. `g` drops zeros
#   that say nothing (`2.0` becomes `2`). `,` groups the thousands (`272,000`).
#
# `f"{route.name:<{names}}"` — a width worked out as the program runs, in braces inside the braces.
#   `names` is the length of the longest route name, so the next column always starts in the same place.
#
# `max(..., default=0)` — the answer when there is nothing to compare.
#   Without it, `max` of nothing raises `ValueError`, and a file with no routes would stop here.
#
# `", ".join(value) or when_empty` — the joined text, or the other when it is empty.
#   Joining an empty tuple gives `""`, which counts as false, so `or` moves on to `when_empty`.
#
# `def list_models(self)` inside a class — a method: a function that belongs to an object.
#   `registry.list_models()` calls it with `self` set to that registry, so `self.models` is that registry's own
#   models. Two registries can be open at once, and each answers only for itself.
#
# `Path(path).resolve()` — the full path, from the top of the disk.
#   `Path("extra_models.toml")` means a different file in every folder a program is started from. The full path says
#   which one was read, and stays true when it is recorded.
#
# `raise ValueError(...) from error` — replace an error with a clearer one, and keep the first.
#   `tomllib` is given text, not a file, so its message has a line and column but no file name. `from error` keeps
#   its traceback, printed above ours.
