#
# Alias passes - the record of which aliases have passed their check, and what each passed with
#

"""Read and write the file of passes, which the package keeps beside a project's aliases file.

``model_aliases.toml`` has ``model_aliases_passed.json``, with an entry for each alias that has passed. An entry is a
copy of what was true at the time, so that ``still_counts()`` can say whether the pass still holds. Failures are not
kept.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from os import getpid
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MakerModel:
    """A model as its maker knows it."""

    id: str                               # the name sent to the maker, which it confirmed
    version: str | None                   # what the maker gave; None: it gave none


@dataclass(frozen=True)
class AliasPass:
    """One alias's pass. The fields are the lines of its entry in the file."""

    passed_on: str                        # the date, as 2026-12-28; for people, never compared
    package: str                          # this package and its version
    alias_settings: Mapping[str, Any]     # the alias's lines in the aliases file
    maker_model: MakerModel


def passes_file(aliases_file: Path) -> Path:
    """Where the passes of the aliases in *aliases_file* are kept."""
    return aliases_file.with_name(f"{aliases_file.stem}_passed.json")


def read_passes(file: Path) -> dict[str, AliasPass]:
    """The last pass of each alias in *file*, by its name; empty where there is no file yet.

    Raises:
        ValueError: If the file is damaged. Starting afresh would lose the makers' versions, so that is left to you.
    """
    if not file.exists():
        return {}
    try:
        entries = json.loads(file.read_text(encoding="utf-8"))
        return {name: _read_entry(name, entry) for name, entry in entries.items()}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"The file of passes {file} is damaged ({type(error).__name__}: {error}). Put right any merge "
                         "conflict that git left in it, or restore it from git. If you delete it, every alias is "
                         "tested again, and one whose model its maker has changed is no longer refused: there is one "
                         "warning, and only if the new version is not the registry's.") from error


def write_pass(file: Path, name: str, alias_pass: AliasPass) -> None:
    """Put the pass of the alias called *name* in *file*, in place of any it has, and keep every other entry.

    Two programs that write at the same moment can lose one of the two passes, and that alias is then tested again.

    Raises:
        ValueError: If the file there is damaged. It is left as it was.
    """
    passes = read_passes(file) | {name: alias_pass}
    text = json.dumps({name: asdict(each) for name, each in passes.items()}, indent=2) + "\n"
    part = file.with_name(f"{file.name}.{getpid()}.part")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(file)
    finally:
        part.unlink(missing_ok=True)


def _read_entry(name: str, entry: dict[str, Any]) -> AliasPass:
    """The pass in the *entry* of the alias called *name*; an error if a line is missing, unknown or of a wrong kind."""
    found = AliasPass(**{**entry, "maker_model": MakerModel(**entry["maker_model"])})
    model = found.maker_model
    texts = (found.passed_on, found.package, model.id, "" if model.version is None else model.version)
    if not all(isinstance(text, str) for text in texts) or not isinstance(found.alias_settings, dict):
        raise TypeError(f'a line of "{name}" holds the wrong kind of value')
    return found


def still_counts(last: AliasPass | None, now: AliasPass) -> bool:
    """Whether the *last* pass still holds for an alias that would pass as *now*.

    The maker's version is not compared: a new one is no reason to test again, but to refuse the alias.
    """
    return last is not None and ((last.package, last.alias_settings, last.maker_model.id)
                                 == (now.package, now.alias_settings, now.maker_model.id))


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `asdict(alias_pass)` — a dataclass as a dictionary, the one inside it included, which `json` can write.
#   Reading goes the other way: `AliasPass(**entry)` gives each line of an entry to the field of that name. A line too
#   many or too few raises `TypeError`, so a file that has lost a line is noticed.
#
# `read_passes(file) | {name: alias_pass}` — two dictionaries as one, the second winning where both have the name.
#   An alias that has passed before keeps its place in the file, so git shows only the lines that changed.
#
# Write beside, then swap: `part.write_text(...)`, then `part.replace(file)`.
#   Writing takes a moment, and a program stopped partway would leave half a file. The swap is a single step, so the
#   file is always the old one or the new one, whole. `getpid()` is this program's own number, so two programs
#   never share a part; within one, `model_aliases.py` lets only one check run at a time.
#
# `try: ... finally:` — what is in `finally` runs whether or not something went wrong.
#   After a swap there is no part left to remove, which `missing_ok=True` allows.
