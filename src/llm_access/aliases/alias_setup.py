#
# Alias setup - create a project's aliases file, and test every alias in it
#

"""Set a project's aliases up, for the command ``llm-access setup-aliases``.

``setup_aliases()`` writes the package's example where a project has no aliases file yet, then runs on each alias the
check that its first call would, so that a project learns at the start which cannot be used.
"""

import logging
from importlib.resources import files
from pathlib import Path

from llm_access.aliases.model_aliases import USUAL_PLACE, AliasRefused, model_aliases, usual_file
from llm_access.reply import CallError

log = logging.getLogger(__name__)

NOT_PASSED = (AliasRefused, CallError, ValueError, NotImplementedError, RuntimeError, OSError)  # all a check can raise


def setup_aliases(path: Path | None = None) -> int:
    """Create the aliases file at *path*, or in its usual place, if there is none, and test every alias in it.

    Returns 0 when every alias can be used, and 1 when one cannot or the file is refused. What is wrong is logged.
    """
    try:
        file = usual_file() if path is None else path.resolve()
        _create(file)
        aliases = model_aliases(file)
    except (OSError, ValueError) as error:                      # no such place, or one that cannot be used
        log.error(error)
        return 1
    failed = 0
    for alias in aliases.aliases.values():
        try:
            aliases._check_first_use(alias)
        except NOT_PASSED as error:
            log.error(f"{alias.name} did not pass: {error}")
            failed += 1
    log.info(f"{len(aliases.aliases) - failed} of {len(aliases.aliases)} aliases can be used")
    return 1 if failed else 0


def _create(file: Path) -> None:
    """Write the package's example to *file*, unless there is a file there already."""
    if file.is_dir():
        raise IsADirectoryError(f"{file} is a folder. Give the aliases file itself, such as {file / USUAL_PLACE.name}")
    if file.exists():
        log.info(f"{file} is already there, so it was left as it is")
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    example = files("llm_access.aliases").joinpath("example_aliases.toml").read_text(encoding="utf-8")
    file.write_text(example, encoding="utf-8")
    log.info(f"created {file}, with two aliases to start from: a pretend one, which is free, and a real one")


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `except NOT_PASSED as error:` — a tuple of errors, any of which is caught.
#   A mistake of our own, such as a `TypeError`, is not in it, so it still stops the program and shows itself.
