#
# Tests - A stand-in maker
#

"""An adapter that answers in place of a maker, and a made-up registry whose models it answers for.

The tests in ``models/`` and ``aliases/`` share it, so nothing they do is sent anywhere. A ``conftest.py`` in each gives
its tests the ``stand_in`` fixture. It is not the package's own ``pretend`` model, which always answers well: this one
can be told to go wrong, and remembers what it was sent.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest

from llm_access import CallError
from llm_access.adapters.adapter import ADAPTERS, Adapter, Answer, Entry, Functions, Request
from llm_access.keys import Key
from llm_access.models import registry
from llm_access.reply import Ended

# Made up: a model with two routes, one with none of its effort levels known, one that takes none, one not built.
MADE_UP = """
[routes.first]
api = "openai_chat"
address = "https://example.org/v1"
key_name = "A_KEY"
paid_by = "university_of_edinburgh"

[routes.second]
api = "openai_chat"
key_name = "A_KEY"
paid_by = "own_account"

[routes.planned]
api = "openai_responses"
key_name = "A_KEY"
paid_by = "own_account"

[routes.keyless]
api = "openai_chat"
key_name = "MISSING_KEY"
paid_by = "own_account"

[models.two-routes]
maker = "maker"
effort = ["low", "high"]
default_effort = "high"
routes.first = { id = "lab/two", version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
routes.second = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.unsure]
maker = "maker"
effort = "unknown"
default_effort = "unknown"
routes.second = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.no-effort]
maker = "maker"
effort = []
routes.second = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.not-built]
maker = "maker"
effort = []
routes.planned = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }

[models.no-key]
maker = "maker"
effort = []
routes.keyless = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
"""
RAW = {"id": "made-up", "content": "RAW contents"}
GOOD: Mapping[str, Any] = {"user_message": "PRIVATE question", "system_message": "PRIVATE rules",
                           "max_output_tokens": 50}
SAME = Entry(model_id="", version="1", moves_with_model=True, retired=False, leaving=None, raw=RAW)    # "": as asked


class StandIn:
    """An adapter that keeps each request, and answers as it is told to."""

    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.steps: list[str] = []                        # what happened, in order
        self.ended: Ended = "finished"
        self.text = "PRIVATE reply"
        self.tokens: tuple[int | None, int | None] = (14, 150)                # in, out
        self.failure: CallError | None = None             # raised instead of answering
        self.model_id: str | None = None                  # None: the one asked for
        self.entry: Entry | None = SAME                   # what is published about any model; None: no answer
        self.looked_up: list[tuple[str, str]] = []        # each model's id and the address asked

    def load(self) -> Functions:
        self.steps.append("load")
        return Functions(send=self.send, look_up=self.look_up)

    def look_up(self, model_id: str, address: str, key: Key) -> Entry:
        assert key.name == "A_KEY"
        self.looked_up.append((model_id, address))
        if self.entry is None:
            raise CallError("no answer")
        return replace(self.entry, model_id=self.entry.model_id or model_id)

    def clock(self) -> float:
        self.steps.append("clock")
        return 1.5 * self.steps.count("clock")

    def send(self, request: Request, key: Key) -> Answer:
        self.steps.append("send")
        assert key.name == "A_KEY"
        self.requests.append(request)
        if self.failure:
            raise self.failure
        return Answer(self.text, self.ended, "its word", self.model_id or request.model_id, *self.tokens, RAW)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> StandIn:
    """The stand-in adapter for `openai_chat`, with none built for `openai_responses`, and a key called `A_KEY`."""
    def find_key(name: str) -> Key:
        if name != "A_KEY":
            raise ValueError("there is no such key")
        return Key(name, "sk-made-up", "Keychain")

    adapter = StandIn()
    monkeypatch.setitem(ADAPTERS, "openai_chat", Adapter("https://maker.example/v1", adapter.load))
    monkeypatch.setitem(ADAPTERS, "openai_responses", None)
    monkeypatch.setattr(registry, "find_key", find_key)
    return adapter


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `@pytest.fixture` — something a test is given by naming it as an argument.
#   pytest sees `stand_in` in a test's arguments, runs the function of that name first, and passes in what it returns.
#   Its `monkeypatch` changes are undone after each test, so no test sees another's.
#
# `class StandIn` — an object that remembers, where a function on its own would forget.
#   `stand_in.requests` still holds what was sent after the call, so a test can look at it, or see that it is empty.
#
# `stand_in.clock` — a clock that moves on 1.5 seconds each time it is read.
#   `_call_model()` reads it twice, so the time taken is always 1.5 seconds and can be compared exactly.
