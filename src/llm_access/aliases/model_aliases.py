#
# Aliases - a project's own names for the models it uses
#

"""Read a project's model aliases: each a name for one use of a model, with the settings for that use.

``model_aliases(path)`` reads the project's file, refuses one with a mistake in it (``alias_checks.py``) and returns a
``ModelAliases``, which describes each alias and calls its model. An alias points to a model in the registry and copies
none of its facts. Its first use, each time the aliases are read, asks the maker about the model, and makes one small
paid test call where it has not passed with its present settings. An alias that fails is refused. Every call that cost
money, or may have, is logged at INFO, without its messages or its reply.
"""

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from threading import Lock

from llm_access.aliases.alias_checks import find_alias_mistakes
from llm_access.aliases.alias_passes import AliasPass, MakerModel, passes_file, read_passes, still_counts, write_pass
from llm_access.models.registry import (
    PACKAGE,
    ModelRegistry,
    ModelRoute,
    as_rows,
    check_messages,
    describe_route,
    model_registry,
    read_file,
    refuse,
)
from llm_access.models.registry_checks import nearest_to
from llm_access.reply import CallError, Metrics, Reply

log = logging.getLogger(__name__)

USUAL_PLACE = Path("definitions", "model_aliases.toml")      # in the project's top folder
TEST_MESSAGE = "Reply with the word OK."
ONE_CHECK_AT_A_TIME = Lock()              # so that calls made at once by a new alias share one test call


class AliasRefused(Exception):
    """Something is wrong with an alias, its model or its test call, so the project's call was not sent.

    It is refused again, without asking the maker, until ``model_aliases()`` is run again.
    """


@dataclass(frozen=True)
class Alias:
    """One use of a model, named for its job, such as ``judge_a``."""

    name: str
    model: str                            # its name in the registry
    route: str
    max_output_tokens: int
    effort: str | None = None             # None: the model takes none, or its levels are not known


@dataclass(frozen=True)
class ModelAliases:
    """A project's aliases, each by its name, in the file's order, and the registry they point to.

    They are a copy, made when the file was read. *as_read* holds what the aliases file, and any extra models file, held
    then, so that a later change can be noticed. *checked* and *warned_of* last as long as this copy: why each alias
    used so far is refused, or ``None``, and the changes to the files already warned of.
    """

    file: Path
    registry: ModelRegistry
    aliases: Mapping[str, Alias]
    as_read: Mapping[Path, bytes | None] = field(default_factory=dict, repr=False)
    checked: dict[str, str | None] = field(default_factory=dict, repr=False, compare=False)
    warned_of: set[tuple[Path, bytes | None]] = field(default_factory=set, repr=False, compare=False)

    def list_aliases(self) -> list[str]:
        """The name of every alias, in the order the file lists them."""
        return list(self.aliases)

    def describe_alias(self, name: str) -> str:
        """What the alias called *name* stands for, as text to print: its settings, then its model by its one route.

        A file that has changed since it was read is logged as a warning, since the text is then out of date.

        Raises:
            ValueError: If there is no such alias, suggesting the nearest name, or the file of passes is damaged.
        """
        alias = self._find_alias(name)
        self._warn_of_changed_files()
        model = self.registry.models[alias.model]
        settings = as_rows(2, [("model", alias.model),
                               ("extra model from", model.extra_from),
                               ("effort", alias.effort),
                               ("output limit", f"{alias.max_output_tokens:,} tokens"),
                               ("check", self._standing(alias, read_passes(passes_file(self.file))))])
        route = describe_route(model.routes[alias.route], self.registry.routes[alias.route])
        return f"{alias.name}\n{settings}\n\n{route}"

    def describe_aliases(self) -> str:
        """Each alias's model, and whether the alias has passed its check, as text to print, a line for each.

        It goes by the project's files and asks no maker, so a model withdrawn since still shows as passed. A file that
        has changed since it was read is logged as a warning, since the lines are then out of date.

        Raises:
            ValueError: If the file of passes is damaged.
        """
        self._warn_of_changed_files()
        passes = read_passes(passes_file(self.file))
        names = max((len(alias.name) for alias in self.aliases.values()), default=0)
        models = max((len(alias.model) for alias in self.aliases.values()), default=0)
        return "\n".join(f"{alias.name:<{names}}  {alias.model:<{models}}  {self._standing(alias, passes)}"
                         for alias in self.aliases.values())

    def call_model(self, alias: str, *, user_message: str, system_message: str | None) -> Reply:
        """Send one message to the model that *alias* stands for, with the alias's settings, and return its reply.

        This is a real call, which costs money. An alias's first call since ``model_aliases()`` was run is checked
        first: the maker is asked about the model, for nothing, and an alias that has not passed with its present
        settings and this version of the package makes a small test call, which is paid for too. A warning says so
        before it is sent.

        The settings cannot be changed in a call: another effort, say, is another alias. The reply names the alias, and
        so does one attached to a ``CallError``.

        Args:
            alias: The project's name for this use of a model.
            user_message: What to ask it.
            system_message: Standing instructions for it, or ``None`` for deliberately none.

        Raises:
            ValueError: If there is no such alias, a message is wrong, the key is missing or the file of passes is
                damaged. Nothing was sent.
            NotImplementedError: If the route's adapter is not built yet. Nothing was sent.
            RuntimeError: If the Keychain, or a setting in the environment, has a problem. Nothing was sent.
            AliasRefused: If the maker has retired the model, describes another, or has changed it since the alias
                passed; or if the reply to the test call was no good, or none came and it may have cost. The messages
                were not sent.
            CallError: If the call failed, or its reply was not finished, was empty or came from another model; or if
                the check itself could not be finished, and then the messages were not sent.
        """
        use = self._find_alias(alias)
        self._warn_of_changed_files(once=True)
        check_messages(user_message, system_message)            # before the check, which may pay for a test call
        self._check_first_use(use)
        return self._send(use, user_message, system_message, why="your call")

    def _check_first_use(self, alias: Alias) -> None:
        """Check *alias* if this copy has not yet, and raise ``AliasRefused`` if it may not be used."""
        if alias.name not in self.checked:
            with ONE_CHECK_AT_A_TIME:
                if alias.name not in self.checked:              # another call may have checked it by now
                    self.checked[alias.name] = self._find_refusal(alias)         # after an error, not kept
        refusal = self.checked[alias.name]
        if refusal:
            raise AliasRefused(f'"{alias.name}" cannot be used: {refusal}')

    def _find_refusal(self, alias: Alias) -> str | None:
        """Ask the maker about the model, and test *alias* if need be: why it may not be used, or ``None``."""
        check = self.registry._check_model(alias.model, route=alias.route)
        if check.result in ("different_model", "retired"):
            return check.why
        last = read_passes(passes_file(self.file)).get(alias.name)
        now = self._pass_now(alias, check.version)
        new_version = _find_new_version(last, now)
        if new_version:
            return new_version
        log.info(f"free check of {alias.name}: {check.why}")
        if check.leaving:
            log.warning(f"{alias.name}: {alias.model} is {check.leaving}")
        if self._is_pretend(alias):
            log.warning(f"{alias.name} uses the pretend model, so its replies are not real")
        if still_counts(last, now):
            return None
        if check.result == "changed":
            log.warning(f"{alias.name}: {alias.model} may have changed since this package looked at it: {check.why}")
        changes = _find_changes(last, now)
        if changes:
            log.warning(f"{alias.name} has changed since it passed: {'; '.join(changes)}")
        if not self._is_pretend(alias):
            untested = "has not been tested yet" if last is None else "needs a new test"
            most = self._most_it_could_cost(alias)
            log.warning(f"{alias.name} {untested}, so a paid test call is being made: {most}")
        return self._test(alias, now)

    def _is_pretend(self, alias: Alias) -> bool:
        """Whether *alias* is for the pretend model, by its route."""
        return self.registry.routes[alias.route].api == "pretend"

    def _most_it_could_cost(self, alias: Alias) -> str:
        """The most a call by *alias* with a short message could cost, in words: all its output limit is used."""
        price = self.registry.models[alias.model].routes[alias.route].price
        if price == "unknown" or not self.registry.routes[alias.route].limit_covers_thinking:
            return "the most it could cost is not known"
        most = alias.max_output_tokens * price.output / 1_000_000
        return f"at most about ${most:,.2f}" if most >= 0.01 else "less than $0.01"

    def _test(self, alias: Alias, now: AliasPass) -> str | None:
        """Make one small paid call by *alias*, and record its pass: why it failed, or ``None``.

        Raises:
            CallError: If the maker turned the call away. That cost nothing, so the alias's next call tries again.
        """
        try:
            self._send(alias, TEST_MESSAGE, None, why="test call")
        except CallError as error:
            if error.reply is not None:
                return f"its test call failed. {error}"
            if not _turned_away(error):                         # a loop would pay for it again at every item
                return ("its test call failed and may have cost money, so it is not sent again until you run "
                        f"model_aliases() again. {error}")
            error.add_note(f'This was the test call of "{alias.name}", so your own call was not sent.')
            raise
        file = passes_file(self.file)
        try:
            write_pass(file, alias.name, now)
            log.info(f"{alias.name} passed its check, recorded in {file.name}")
        except (OSError, ValueError) as error:                  # it did pass, and to stop here would pay for it again
            log.warning(f"{alias.name} passed its check, but {file.name} could not be written, so the test will "
                        f"be paid for again when model_aliases() is next run: {error}")
        return None

    def _send(self, alias: Alias, user_message: str, system_message: str | None, why: str) -> Reply:
        """Call the model by *alias*, put the alias on the reply, and log what it cost, with *why* it was sent."""
        shared = f"{why}: {alias.name} ({alias.model})"
        facts = self.registry.models[alias.model].routes[alias.route]
        paid_by = self.registry.routes[alias.route].paid_by
        paid = "PRETEND" if self._is_pretend(alias) else "PAID"
        try:
            reply = self.registry._call_model(alias.model, route=alias.route, effort=alias.effort,
                                              max_output_tokens=alias.max_output_tokens,
                                              user_message=user_message, system_message=system_message)
        except CallError as error:
            if error.reply is not None:
                error.reply = replace(error.reply, alias=alias.name)
                log.info(f"{paid}, {shared}, {_rough_cost(error.reply.metrics, facts)}, {paid_by}")
            elif not _turned_away(error):
                log.info(f"MAY HAVE COST, {shared}, no whole answer arrived, {paid_by}")
            raise
        except KeyboardInterrupt:                               # Ctrl-C, or a notebook's Interrupt
            log.info(f"MAY HAVE COST, {shared}, stopped before a whole answer arrived, {paid_by}")
            raise
        log.info(f"{paid}, {shared}, {_rough_cost(reply.metrics, facts)}, {paid_by}")
        return replace(reply, alias=alias.name)

    def _warn_of_changed_files(self, once: bool = False) -> None:
        """Log a warning for each file that is no longer as it was read; with *once*, not again for the same change."""
        for file, before in self.as_read.items():
            now = _contents(file)
            if now == before or (once and (file, now) in self.warned_of):
                continue
            self.warned_of.add((file, now))
            log.warning(f"{file.name} has changed since it was read. Run model_aliases() again to use the changes")

    def _standing(self, alias: Alias, passes: Mapping[str, AliasPass]) -> str:
        """Whether *alias* has passed its check, by *passes*, in words."""
        last = passes.get(alias.name)
        if last is None:
            return "not passed yet"
        holds = still_counts(last, self._pass_now(alias))
        return f"passed on {last.passed_on}" + ("" if holds else ", but needs a new check")

    def _pass_now(self, alias: Alias, version: str | None = None) -> AliasPass:
        """The pass that *alias* would get today, with the maker's model at *version*."""
        settings = {line: value for line, value in asdict(alias).items() if line != "name"}
        model_id = self.registry.models[alias.model].routes[alias.route].id
        return AliasPass(passed_on=date.today().isoformat(), package=PACKAGE, alias_settings=settings,
                         maker_model=MakerModel(id=model_id, version=version))

    def _find_alias(self, name: str) -> Alias:
        """The alias called *name*; a ``ValueError`` where there is none, suggesting the nearest."""
        if name not in self.aliases:
            close = nearest_to(name, self.aliases)
            hint = f'Did you mean "{close}"?' if close else "list_aliases() gives every name."
            raise ValueError(f'There is no alias called "{name}". {hint}')
        return self.aliases[name]


def usual_file() -> Path:
    """Where a project's aliases file usually is: ``definitions/model_aliases.toml`` in the project's top folder.

    That is the first folder with a ``uv.lock``, from the current working folder upwards. This package's own place says
    nothing of the project's, since it is installed elsewhere. A project may hold several ``pyproject.toml`` but one
    ``uv.lock``.

    Raises:
        FileNotFoundError: If there is no such folder.
    """
    here = Path.cwd()
    for folder in (here, *here.parents):
        if (folder / "uv.lock").is_file():
            return folder / USUAL_PLACE
    raise FileNotFoundError(f"There is no uv.lock in {here} or any folder above it, so this is not in a uv project."
                            " Go to the project's folder, or give the path of the aliases file.")


def model_aliases(path: str | Path | None = None) -> ModelAliases:
    """The model aliases in a project's file, with the registry they point to.

    Reading them costs nothing. The file is ``definitions/model_aliases.toml`` in the project's top folder, unless
    *path* gives another; a relative one starts from the current working folder. An ``extra_models`` line in the file
    starts from the file's own folder.

    Raises:
        FileNotFoundError: If there is no such file, or no extra models file where it names one.
        ValueError: If either file is not TOML, or has a mistake in it; the message names the file.
    """
    file = usual_file() if path is None else Path(path).resolve()
    if not file.is_file():
        command = "llm-access setup-aliases" + ("" if path is None else f' "{file}"')
        raise FileNotFoundError(f"There is no aliases file {file}. To create it: uv run {command}")
    where = f"The model aliases file {file}"
    as_read = {file: _contents(file)}
    raw = read_file(file, where)
    extra = raw.get("extra_models")                # a wrong one is reported with the file's other mistakes
    extra_models = file.parent / extra if isinstance(extra, str) and extra.strip() else None
    if extra_models:
        as_read[extra_models] = _contents(extra_models)
    registry = model_registry(extra_models=extra_models)
    refuse(find_alias_mistakes(raw, registry), where)
    aliases = {name: Alias(name=name, **row) for name, row in raw["aliases"].items()}
    return ModelAliases(file=file, registry=registry, aliases=aliases, as_read=as_read)


def _contents(file: Path) -> bytes | None:
    """What *file* holds, or ``None`` where it is not there or cannot be read, which must not stop a call."""
    try:
        return file.read_bytes()
    except OSError:
        return None


def _find_new_version(last: AliasPass | None, now: AliasPass) -> str | None:
    """How the maker has changed the model since the *last* pass, or ``None``: no change, or nothing to compare."""
    if last is None or last.maker_model.version in (None, now.maker_model.version):
        return None
    if (last.maker_model.id, last.alias_settings.get("route")) != (now.maker_model.id, now.alias_settings["route"]):
        return None                                             # it passed with another model, or by another route
    is_now = "its maker now gives none" if now.maker_model.version is None else f'is now "{now.maker_model.version}"'
    return (f'{now.alias_settings["model"]} was version "{last.maker_model.version}" when it passed, and {is_now}. '
            "To use it as it is now, give the alias a new name")


def _find_changes(last: AliasPass | None, now: AliasPass) -> list[str]:
    """What the project has changed about an alias since its *last* pass, in words."""
    if last is None:
        return []
    before, settings = last.alias_settings, now.alias_settings
    changes = [f"{line} was {before.get(line)}, now {value}" for line, value in settings.items()
               if before.get(line) != value]
    if last.maker_model.id != now.maker_model.id and before.get("model") == settings["model"]:
        changes.append(f"the maker's name for the model was {last.maker_model.id}, now {now.maker_model.id}")
    return changes


def _rough_cost(metrics: Metrics, facts: ModelRoute) -> str:
    """The tokens of a call, and what they cost at the registry's price, in words. Cached tokens are not counted."""
    tokens_in, tokens_out, price = metrics.tokens_in, metrics.tokens_out, facts.price
    if tokens_in is None or tokens_out is None or price == "unknown":
        cost = "cost unknown"
    else:
        if facts.long_price and tokens_in > facts.long_price.over:
            price = facts.long_price
        amount = (tokens_in * price.input + tokens_out * price.output) / 1_000_000
        cost = f"about ${amount:.6f}" if amount else "no cost"
    counts = ["unknown" if count is None else f"{count:,}" for count in (tokens_in, tokens_out)]
    return f"{counts[0]} tokens in, {counts[1]} out, {cost}"


def _turned_away(error: CallError) -> bool:
    """Whether the maker refused the call before starting on an answer, so that it cost nothing."""
    status = error.details.status if error.details else None
    return status is not None and (300 <= status < 500 or status in (503, 529))       # 503 and 529: too busy


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `file.parent / extra` — a path that starts from the aliases file's own folder, not from where the program runs.
#   A notebook runs in `notebooks/` and a script often in the repo's root, and both must find the same extra models. If
#   `extra` is a full path, `/` gives it back unchanged.
#
# `replace(reply, alias=alias.name)` — a copy of the reply with one field changed, since a reply is frozen.
#
# `log = logging.getLogger(__name__)` — a logger named after this module, `llm_access.aliases.model_aliases`.
#   The package writes the messages, and the project decides which are shown. Python shows only warnings unless told,
#   so a project turns these on with `logging.getLogger("llm_access").setLevel(logging.INFO)`, after its own set-up.
#
# `f"{count:,}"` and `f"{cost:.6f}"` — commas between thousands, and always six figures after the point.
#   Without the `.6f`, a very small cost would be written as `1.5e-05`.
#
# `raise` on its own, inside `except` — send the same error on.
#   The error is caught only to name the alias on the reply it carries. A `raise CallError(...)` here would be a new
#   error, and would lose the maker's details unless each was copied across.
#
# `with ONE_CHECK_AT_A_TIME:` — only one call at a time gets past this line; any other waits for it to finish.
#   A project may make several calls at once, in threads. Without it, four calls by a new alias paid for four tests.
#   The question is asked again inside, since the answer may have changed while waiting. The lock belongs to the module,
#   not to the aliases, as an object that holds a lock cannot be sent to another process.
#
# `error.add_note(...)` — a line that Python prints below the error, which stays the same error.
#
# `field(default_factory=dict)` — a new, empty dictionary for each object that is not given one.
#   `= {}` would be one dictionary shared by them all, which Python refuses in a dataclass.
#
# `asdict(alias)` — the alias's fields as a dictionary.
#   A line added to `Alias` later is then in its pass too, without anyone having to remember it.
#
# `Alias(name=name, **row)` — the file's lines as the class's fields, as `Price(**row)` does in `registry.py`.
