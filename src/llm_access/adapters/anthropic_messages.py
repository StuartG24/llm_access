#
# Anthropic Messages - the adapter for Anthropic's own API
#

"""Send a request to Anthropic's Messages API, or look a model up, through Anthropic's own Python package.

``send()`` and ``look_up()`` are the functions other modules use, and only ``_client()`` touches the key. Anthropic's
package also takes settings from the environment, so the address and the key are always given here, proxies are ignored,
and nothing is sent while ``ANTHROPIC_CUSTOM_HEADERS`` is set, which could put another key in place of ours. The package
is also told not to follow a server that sends it on to another, and to keep the messages out of its logs and traces.
"""

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import anthropic
import httpx2
from anthropic.types import ModelInfo

from llm_access.adapters.adapter import Answer, Entry, Request
from llm_access.keys import Key, refuse_setting
from llm_access.reply import CallError, Ended, ErrorDetails

# Anthropic's word for how a reply ended, in ours. One that is not here, or not known yet, counts as "other".
ENDED: Mapping[str, Ended] = {
    "end_turn": "finished",
    "stop_sequence": "finished",
    "max_tokens": "cut_off",
    "model_context_window_exceeded": "cut_off",
    "refusal": "refused",
}


def send(request: Request, key: Key) -> Answer:
    """Send *request* with *key*, and return the whole answer once it has all arrived.

    Raises:
        CallError: If the call failed, with Anthropic's own details, or its answer could not be read. It has no reply.
    """
    optional: dict[str, Any] = {}
    if request.system_message is not None:
        optional["system"] = request.system_message
    if request.effort is not None:
        optional["output_config"] = {"effort": request.effort}
    try:
        with (_client(request.address, key) as client,
              client.messages.stream(model=request.model_id, max_tokens=request.max_output_tokens,
                                     messages=[{"role": "user", "content": request.user_message}],
                                     **optional) as stream,
              _reading(request.model_id, stream.response)):
            message = stream.get_final_message()
            text = "".join(block.text for block in message.content if block.type == "text")
            answer = Answer(text=text, ended=ENDED.get(message.stop_reason or "", "other"),
                            ended_as=message.stop_reason, model_id=message.model,
                            tokens_in=_count(message.usage.input_tokens),
                            tokens_out=_count(message.usage.output_tokens), raw=message.to_dict(mode="json"))
    except anthropic.APIError as error:
        raise CallError(f'The call to "{request.model_id}" failed: {error}', details=_details(error)) from error
    return answer


def _count(tokens: object) -> int | None:
    """*tokens* where it is a whole number, or ``None``: a good reply is not lost for want of a count."""
    return tokens if type(tokens) is int else None


def look_up(model_id: str, address: str, key: Key) -> Entry:
    """What Anthropic publishes about the model called *model_id*. It costs nothing.

    Its version is the day it was released. Anthropic says that an id always means the same model, but not one of the
    short names it still takes for the 4.5 models, such as "claude-haiku-4-5": those move to the newest dated id.

    Raises:
        CallError: If the look-up failed, as it does for a model Anthropic does not have, or could not be read.
    """
    try:
        with _client(address, key) as client:
            response = client.models.with_raw_response.retrieve(model_id)
            with _reading(model_id, response.http_response):
                entry = _entry(response.parse())
    except anthropic.APIError as error:
        raise CallError(f'Looking up "{model_id}" failed: {error}', details=_details(error)) from error
    return entry


def _client(address: str, key: Key) -> anthropic.Anthropic:
    """A connection to *address* only, with *key* only, whatever the environment says, that records no messages.

    Raises:
        RuntimeError: If the environment holds headers of its own for Anthropic's package to send.
    """
    refuse_setting("ANTHROPIC_CUSTOM_HEADERS", "could change the key or how the model behaves")
    _keep_messages_out_of_logs()
    return anthropic.Anthropic(api_key=key.value, base_url=address, open_telemetry=False,
                               http_client=anthropic.DefaultHttpxClient(follow_redirects=False, trust_env=False))


def _entry(found: ModelInfo) -> Entry:
    """What Anthropic said about a model, in this package's words."""
    if not isinstance(found.id, str) or not found.id:
        raise ValueError("it does not say which model it describes")
    released = found.created_at.date()
    leaving = None
    if found.lifecycle != "active" or found.retires_at:
        leaving = found.lifecycle + (f", retirement date {found.retires_at.date()}" if found.retires_at else "")
    entry = Entry(model_id=found.id,
                  version=None if released.year == 1970 else released.isoformat(),      # 1970: Anthropic does not know
                  moves_with_model=True, retired=found.lifecycle == "retired", leaving=leaving,
                  raw=found.to_dict(mode="json"))
    return entry


@contextmanager
def _reading(model_id: str, response: httpx2.Response) -> Iterator[None]:
    """Turn any mistake made while reading *response* into a ``CallError``, apart from Anthropic's own errors.

    Only the reading goes inside, so that a mistake of ours in sending still shows as what it is.
    """
    try:
        yield
    except anthropic.APIError:
        raise
    except Exception as error:
        kind = response.headers.get("content-type", "no kind of contents")
        details = ErrorDetails(kind="unreadable_answer", message=f"It came as {kind} ({type(error).__name__})",
                               status=response.status_code, request_id=response.headers.get("request-id"))
        raise CallError(f'The answer for "{model_id}" could not be read. {details.message}.',
                        details=details) from error


def _details(error: anthropic.APIError) -> ErrorDetails:
    """What Anthropic said about *error*; where no answer came from it, what its package said."""
    details = ErrorDetails(kind=type(error).__name__, message=str(error))
    if isinstance(error, anthropic.APIStatusError):
        details = ErrorDetails(kind=error.type or details.kind, message=error.api_message or details.message,
                               status=error.status_code, request_id=error.request_id)
    return details


def _keep_messages_out_of_logs() -> None:
    """Stop the package's most detailed logging, which holds the messages, however logging is set up elsewhere."""
    inside = [name for name in list(logging.Logger.manager.loggerDict) if name.startswith("anthropic.")]
    for name in ["anthropic", *inside]:
        logger = logging.getLogger(name)
        if logger.getEffectiveLevel() < logging.INFO:
            logger.setLevel(logging.INFO)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `with (A as client, B as stream):` — open two things, and close both at the end, even when something goes wrong.
#   The second may use the first. Leaving the block closes the stream, then the connection.
#
# Streaming, though the whole answer is returned at once.
#   The answer arrives in small parts, so a long one does not look like a dead connection. The package refuses a long
#   one that is not streamed. `get_final_message()` waits for the last part and puts them together.
#
# `**optional` — pass a dictionary's lines as named arguments.
#   With `{"system": "..."}` it adds `system="..."` to the call, and with `{}` nothing. A line that is left out is not
#   sent at all, which is not the same as sending an empty one.
#
# `tokens: object` — anything at all, though Anthropic's package says that a count is always a whole number.
#   It does not check what it is sent: a missing count comes out as `None`, and a wrong one as it came.
#
# `@contextmanager` — write a `with` of our own: `with _reading(...):`.
#   The code inside the `with` runs at the `yield`, so an error there comes out of the `yield`, and one `except` serves
#   both `send()` and `look_up()`. An answer is unreadable in many ways: a web page gives `AssertionError` in one and
#   `AttributeError` in the other, and a missing date `AttributeError` too. So it catches `Exception`, any error at all.
#
# `client.models.with_raw_response.retrieve(...)` — send now, read later.
#   Without it, one call does both, and a mistake in sending could not be told from an answer that makes no sense.
#
# `raise CallError(...) from error` — one kind of error for a project to catch, whichever maker failed.
#   `from error` keeps Anthropic's own, printed above ours.
#
# `logging.getLogger("anthropic")` — the logger of that name, the same one wherever it is asked for.
#   The levels go up from DEBUG to INFO and beyond, and a logger drops anything below its own. The messages are
#   written at DEBUG.
#
# `logging.Logger.manager.loggerDict` — every logger's name, so that those inside "anthropic" are held back too.
#   `anthropic._base_client` follows "anthropic" until it is given a level of its own; from then on it goes by that, and
#   raising "anthropic" changes nothing. The trap: `getChildren()` looks made for this, but leaves out
#   `anthropic.lib.middleware`, since no logger was ever made for the step between, `anthropic.lib`.
#
# `refuse_setting("ANTHROPIC_CUSTOM_HEADERS", ...)` — stop, where putting it right would be hard to get right.
#   Giving `Authorization` ourselves replaced one line of that setting, but not a second spelt `authorization`: a
#   dictionary holds both, the web takes them for the same header, and the last one won.
#
# `trust_env=False` — take no proxy or certificate from the environment.
#   A proxy passes on what it cannot read, unless its own certificate is trusted too. With both set, it read the key.
#
# `follow_redirects=False` — a server may answer "ask over there instead", with a 307 and another address.
#   The package would send the whole message on to that address. Now the 307 is an error like any other.
