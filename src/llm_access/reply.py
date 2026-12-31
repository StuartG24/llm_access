#
# Reply - what a call to a model gives back
#

"""The reply to a call, the same whichever model answered, and the error raised when there is no good one.

A ``Reply`` is only ever returned finished, with some text, and from the model asked for. Any other raises
``CallError``, which carries the reply where one arrived.
"""

import datetime
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Ended = Literal["finished", "cut_off", "refused", "other"]

# What a check of a model found. Where several are true, it is the first of them in this order.
CheckResult = Literal[
    "different_model",                    # the maker described another model than the one asked about
    "retired",                            # the maker has withdrawn it, so calls to it fail
    "changed",                            # its version is not the one in the registry
    "cannot_tell",                        # there is nothing to compare, or the version would not show a change
    "no_change_reported",                 # the same version, which would have moved with the model
]


@dataclass(frozen=True)
class ModelCheck:
    """What a maker published about a model, against what the registry holds. It never says "the same model".

    *why* says in words what led to the *result*. *raw* is all the maker published, as its package read it, and is left
    out when a check is printed.
    """

    name: str                             # the model's name in the registry
    route: str
    result: CheckResult
    why: str
    version: str | None                   # what the route gives now; None: it gives none
    leaving: str | None                   # the maker's plan to withdraw the model, or that it has; None: neither
    checked_at: datetime.datetime         # in UTC
    raw: Mapping[str, Any] = field(repr=False)


@dataclass(frozen=True)
class ModelUsed:
    """Which model was asked for, and which one the reply says it came from."""

    name: str                             # its name in the registry
    asked_for: str                        # the same model, as the route spells it
    named_in_reply: str
    last_check: ModelCheck | Literal["not checked"]       # through the same registry object, by this route


@dataclass(frozen=True)
class Sent:
    """What was sent, apart from the messages themselves."""

    route: str
    address: str
    system_message: bool                  # whether there was one
    max_output_tokens: int
    effort: str | None                    # None: none was sent, as the model takes none or its default is unknown


@dataclass(frozen=True)
class Source:
    """What the call relied on."""

    package: str                          # this package and its version
    extra_models: str | None              # the full path of the project's file the model is in; None: the package's own
    key_found_in: str                     # never the key


@dataclass(frozen=True)
class Metrics:
    """How the call went, in figures."""

    seconds: float                        # from sending to the whole reply, any retries included
    tokens_in: int | None                 # what the maker counted; None: it did not say
    tokens_out: int | None                # its thinking included


@dataclass(frozen=True)
class Reply:
    """One model's reply.

    *raw* is all the maker sent, as its own package put it together, and is left out when a reply is printed.
    """

    text: str
    ended: Ended
    ended_as: str | None                  # the maker's own word for it
    model: ModelUsed
    sent: Sent
    source: Source
    metrics: Metrics
    raw: Mapping[str, Any] = field(repr=False)
    alias: str | None = None              # the project's name for this use of the model, added last


@dataclass(frozen=True)
class ErrorDetails:
    """Why a call failed, in the maker's own words where it gave any.

    Test *kind*, not *status*: a call that fails partway through its answer has the 200 the answer began with.
    """

    kind: str                             # such as "rate_limit_error"; ours is "unreadable_answer"
    message: str
    status: int | None = None             # the web's number for the answer, such as 429; None: none came
    request_id: str | None = None         # what the maker's support would ask for


class CallError(Exception):
    """A call was sent and gave no good reply from the model asked for, or a look-up of a model failed.

    *reply* is what arrived, if anything did. *details* say why, where the call itself failed.
    """

    def __init__(self, message: str, reply: Reply | None = None, details: ErrorDetails | None = None) -> None:
        super().__init__(message)
        self.reply = reply
        self.details = details


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `Literal["finished", "cut_off", ...]` — exactly one of these words, given a name so that two modules can share it.
#   The type checker refuses any other, in an adapter too. Python itself does not check it as it runs.
#
# `class CallError(Exception)` — an error of our own, so that a project can catch it and nothing else.
#   `super().__init__(message)` hands the message to Python's own `Exception`, which prints it. `self.reply` is extra:
#   after `except CallError as error:`, the reply is `error.reply`.
