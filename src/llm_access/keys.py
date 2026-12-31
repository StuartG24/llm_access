#
# Keys - find an API key without ever showing it
#

"""Find the API key a route names: in the macOS Keychain, then in the environment.

``find_key(name)`` returns a ``Key``, which hides its value when printed. No message from this module holds a value.
A Keychain that has a problem stops the search, so that an old key in the environment is never used in its place.
``refuse_setting(name)`` stops a call that a setting in the environment could change.
"""

import os
import subprocess
from dataclasses import dataclass, field
from typing import Literal

NO_KEY = "none"                     # what a route that needs no key names
SECURITY = "/usr/bin/security"      # the Mac's own Keychain command
NOT_FOUND = 44                      # its exit code when the Keychain has no such item
TIMEOUT = 60                        # seconds: long enough to answer a request to unlock the Keychain


@dataclass(frozen=True)
class Key:
    """An API key and where it was found.

    .. warning:: ``asdict()`` and ``vars()`` still show *value*: record *found_in*, never the whole ``Key``.
    """

    name: str
    value: str = field(repr=False)
    found_in: Literal["Keychain", "environment", "not needed"]


def find_key(name: str) -> Key:
    """The key called *name*, from the Keychain or, where that has none, the environment.

    A route that needs none names ``NO_KEY``, and gets a key with nothing in it.

    Raises:
        ValueError: If neither has it. A blank one in the environment counts as none.
        RuntimeError: If the Keychain does not answer, or holds the key with nothing in it.
    """
    if name == NO_KEY:
        return Key(name, "", "not needed")
    if value := _from_keychain(name):
        return Key(name, value, "Keychain")
    if value := os.environ.get(name, "").strip():
        return Key(name, value, "environment")
    raise ValueError(f'No key called "{name}" in the Keychain (on a Mac) or the environment. The README says how to '
                     "store one.")


def refuse_setting(name: str, why: str) -> None:
    """Raise ``RuntimeError`` if the environment has a setting called *name*, which is not shown: it may hold a key."""
    if os.environ.get(name):
        raise RuntimeError(f"{name} is set in the environment, and {why}, so nothing was sent. "
                           "Unset it for this program.")


def _from_keychain(name: str) -> str | None:
    """The value the Keychain holds under *name*; ``None`` where it has no such item, or there is no Keychain."""
    try:
        answer = subprocess.run([SECURITY, "find-generic-password", "-s", name, "-w"],
                                capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except FileNotFoundError:               # not a Mac
        return None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'The Keychain did not answer within {TIMEOUT} seconds when asked for "{name}".') from None
    if answer.returncode == NOT_FOUND:
        return None
    if answer.returncode != 0:
        raise RuntimeError(f'The Keychain could not be read for "{name}": {answer.stderr.strip()}')
    if not answer.stdout.strip():
        raise RuntimeError(f'The Keychain holds "{name}" with nothing in it. Store the key again.')
    return answer.stdout.strip()


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `field(repr=False)` — a field left out when the object is printed.
#   `print(key)` gives `Key(name='XAI_API_KEY', found_in='Keychain')`. The value is still there, as `key.value`.
#
# `subprocess.run([...])` — run another program and wait for it.
#   The program and each of its arguments are separate items in the list, so no shell reads them and a name with a
#   space or a `;` in it is only a name. `capture_output` keeps what it prints from reaching the screen, which matters
#   here, since `-w` prints the key. `answer.stdout` holds that, and `answer.stderr` its error messages.
#
# `returncode` — how a program says whether it worked: 0 for yes, any other number for a kind of failure.
#   `check=False` leaves us to read it. With `check=True`, 44 (no such item) would be an error like any other.
#
# `if value := ...:` — an empty text counts as false, as `None` does, so both move on to the next place.
#
# `raise ... from None` — replace an error, and leave the first out of what is printed.
#   The first is `subprocess`'s own, which would only add a longer version of the same news.
