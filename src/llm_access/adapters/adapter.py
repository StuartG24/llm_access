#
# Adapters - the kinds of API this package can speak
#

"""One table of the adapters: our code that calls a model, one for each kind of API.

An adapter turns a ``Request``, in this package's words, into the maker's, sends it with the ``Key``, and turns what
comes back into an ``Answer``. It knows nothing of the registry. A route in a registry names its kind of API on its
``api`` line. ``registry_checks.py`` takes the names it may use from here, so a new adapter is added here, and to
``MAY_USE_A_VALUE`` in ``tests/general/test_key_access.py``, which says who may use a key.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from llm_access.keys import Key
from llm_access.reply import Ended


@dataclass(frozen=True)
class Request:
    """What an adapter is to send. The messages are left out when it is printed, since they may be private."""

    model_id: str
    address: str
    user_message: str = field(repr=False)
    system_message: str | None = field(repr=False)
    max_output_tokens: int
    effort: str | None                    # None: send none


@dataclass(frozen=True)
class Answer:
    """What came back, in this package's words, with all the maker sent in *raw*, as its package put it together."""

    text: str
    ended: Ended
    ended_as: str | None                  # the maker's own word for it
    model_id: str                         # the model the maker says answered
    tokens_in: int | None                 # what the maker counted; None: it did not say
    tokens_out: int | None                # its thinking included
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class Entry:
    """What a maker publishes about one model, with all of it in *raw*."""

    model_id: str                         # the model the maker says this describes
    version: str | None                   # a date or a version; None: it gives none
    moves_with_model: bool                # whether *version* would change if the model behind the name did
    retired: bool                         # whether it has withdrawn the model, so that calls to it fail
    leaving: str | None                   # its plan to withdraw the model, or that it has, in words; None: neither
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class Functions:
    """What an adapter can do. Each raises ``CallError`` when no answer arrives."""

    send: Callable[[Request, Key], Answer]
    look_up: Callable[[str, str, Key], Entry]             # given the model's id, the address and the key


@dataclass(frozen=True)
class Adapter:
    """The code for one kind of API. *load* imports it and the maker's package, and returns its functions."""

    address: str                          # where to send when the route gives no address
    load: Callable[[], Functions]


def _load_anthropic() -> Functions:
    from llm_access.adapters.anthropic_messages import look_up, send
    return Functions(send=send, look_up=look_up)


def _load_pretend() -> Functions:
    from llm_access.adapters.pretend import look_up, send
    return Functions(send=send, look_up=look_up)


# None: planned, not built yet. A registry may name it, so that a route can be written down before its adapter.
ADAPTERS: Mapping[str, Adapter | None] = {
    "anthropic_messages": Adapter("https://api.anthropic.com", _load_anthropic),
    "openai_responses": None,
    "openai_chat": None,
    "pretend": Adapter("nowhere", _load_pretend),
}


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `send: Callable[[Request, Key], Answer]` — a field that holds a function: what it is given, and what it returns.
#   In Python a function is a value like any other: `Functions(send=send, ...)`, without brackets after the name, stores
#   the function itself, and `functions.send(request, key)` calls it.
#
# `from ... import send` inside a function — import only when the function is called.
#   Anthropic's package takes about 0.4 seconds to load, so a program that never calls a model never waits for it.
#   Python remembers what it has loaded, so later calls do not wait either.
