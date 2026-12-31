#
# Tests - The Anthropic adapter
#

"""The adapter speaks Anthropic's language both ways (CALL-01, CALL-03, CALL-06) and reports a failed call (CALL-05).

It also keeps the key and the messages where they belong (SEC-03, SEC-05, SEC-06). A stand-in for Anthropic's server
runs on this machine, so the real package sends real requests and nothing leaves the machine.
"""

import json
import logging
import threading
import traceback
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
from opentelemetry import trace

from llm_access import CallError
from llm_access.adapters.adapter import ADAPTERS, Answer, Entry, Request
from llm_access.keys import Key
from llm_access.reply import ErrorDetails

FAKE_KEY = "sk-made-up-0123456789"
MODEL = "claude-made-up"
QUESTION, RULES = "PRIVATE question", "PRIVATE rules"      # by name below, as an error shows the lines that led to it
OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "Too busy"}}


class Server(HTTPServer):
    """A stand-in for Anthropic's server: it keeps what it is sent, and answers as it is told to."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.received: list[tuple[list[str], dict[str, Any]]] = []    # each request's keys and its contents
        self.stop_reason: str | None = "end_turn"
        self.usage: dict[str, Any] = {"input_tokens": 9, "output_tokens": 1}      # its first count of the tokens
        self.published: dict[str, Any] = {}                           # changes to what it says of a model
        self.fault = ""                                               # "refused", "midway" or "lost"
        self.instead: tuple[str, str] | None = None                   # the kind and contents of every answer
        self.moved_to = ""                                            # another address to send every request on to

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def parts(self) -> list[dict[str, Any]]:
        """The answer, in the parts that Anthropic streams it in: some thinking, then two blocks of text."""
        start = {"id": "msg_1", "type": "message", "role": "assistant", "model": f"{MODEL}-served", "content": [],
                 "stop_reason": None, "stop_sequence": None, "usage": self.usage}
        parts: list[dict[str, Any]] = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "thinking", "thinking": "PRIVATE thought", "signature": ""}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "PRIVATE "}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "reply"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ", in two"}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
             "usage": {"output_tokens": 30}},
            {"type": "message_stop"},
        ]
        return [*parts[:5], OVERLOADED] if self.fault == "midway" else parts


class Handler(BaseHTTPRequestHandler):
    """What the stand-in server does with each request."""

    def do_POST(self) -> None:
        assert isinstance(self.server, Server)
        contents = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.received.append((self.keys(), contents))
        if self.server.moved_to:
            status, kind, answer = 307, "text/plain", ""
        elif self.server.instead:
            status, (kind, answer) = 200, self.server.instead
        elif self.server.fault == "refused":
            status, kind, answer = 529, "application/json", json.dumps(OVERLOADED)
        else:
            status, kind = 200, "text/event-stream"
            answer = "".join(f"event: {part['type']}\ndata: {json.dumps(part)}\n\n" for part in self.server.parts())
        self.reply(status, kind, answer)

    def do_GET(self) -> None:
        assert isinstance(self.server, Server)
        self.server.received.append((self.keys(), {"path": self.path}))
        published = {"type": "model", "id": MODEL, "display_name": "Made Up", "created_at": "2026-01-02T00:00:00Z",
                     "lifecycle": "active", "deprecated_at": None, "retires_at": None} | self.server.published
        if self.server.moved_to:
            self.reply(307, "text/plain", "")
        elif self.server.instead:
            self.reply(200, *self.server.instead)
        elif self.server.fault == "refused":
            self.reply(529, "application/json", json.dumps(OVERLOADED))
        else:
            self.reply(200, "application/json", json.dumps(published))

    def keys(self) -> list[str]:
        """Every key in the request, by either of the two headers that Anthropic takes one from."""
        return [key for header in ("authorization", "x-api-key") for key in self.headers.get_all(header, [])]

    def reply(self, status: int, kind: str, answer: str) -> None:
        assert isinstance(self.server, Server)
        self.send_response(status)
        if self.server.moved_to:
            self.send_header("location", self.server.moved_to + self.path)
        self.send_header("content-type", kind)
        self.send_header("request-id", "req_1")
        self.send_header("x-should-retry", "false")                   # or the package would wait and try again
        self.send_header("content-length", str(len(answer) + (9 if self.server.fault == "lost" else 0)))
        self.end_headers()
        self.wfile.write(answer.encode())

    def log_message(self, format: str, *args: Any) -> None:
        """Print nothing."""


def running_server() -> Iterator[Server]:
    with Server() as running:
        threading.Thread(target=running.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        yield running
        running.shutdown()


@pytest.fixture
def server() -> Iterator[Server]:
    """The stand-in server, running until the test ends."""
    yield from running_server()


@pytest.fixture
def elsewhere() -> Iterator[Server]:
    """A second one, at an address that nothing should be sent to."""
    yield from running_server()


def send(server: Server, *, system_message: str | None = None, effort: str | None = None) -> Answer:
    """What the adapter returns when it sends a made-up request to *server*."""
    adapter = ADAPTERS["anthropic_messages"]
    assert adapter
    request = Request(model_id=MODEL, address=server.address, user_message=QUESTION, system_message=system_message,
                      max_output_tokens=50, effort=effort)
    return adapter.load().send(request, Key("A_KEY", FAKE_KEY, "Keychain"))


def look_up(server: Server) -> Entry:
    """What the adapter returns when it looks the made-up model up on *server*."""
    adapter = ADAPTERS["anthropic_messages"]
    assert adapter
    return adapter.load().look_up(MODEL, server.address, Key("A_KEY", FAKE_KEY, "Keychain"))


@pytest.mark.req("CALL-01")
def test_87_a_request_is_put_in_anthropics_words(server: Server):
    """Each part of a request has its place in what is sent, and one that is not given is not sent at all."""
    send(server, system_message=RULES, effort="low")
    send(server)
    least = {"model": MODEL, "max_tokens": 50, "messages": [{"role": "user", "content": QUESTION}],
             "stream": True}
    assert [contents for _, contents in server.received] == [
        least | {"system": RULES, "output_config": {"effort": "low"}}, least]


@pytest.mark.req("CALL-01")
def test_88_an_answer_is_put_in_our_words(server: Server):
    """The text comes back whole, without the thinking, with all Anthropic sent, even where a count is missing."""
    answer = send(server)
    assert (answer.text, answer.ended, answer.ended_as, answer.model_id) == (
        "PRIVATE reply, in two", "finished", "end_turn", f"{MODEL}-served")
    assert answer.raw["id"] == "msg_1" and answer.raw["usage"] == {"input_tokens": 9, "output_tokens": 30}
    assert [block["type"] for block in answer.raw["content"]] == ["thinking", "text", "text"]
    json.dumps(answer.raw)                                            # it can be saved as it is
    assert (answer.tokens_in, answer.tokens_out) == (9, 30)
    for usage in ({}, {"input_tokens": None}):
        server.usage = usage
        answer = send(server)
        assert (answer.text, answer.tokens_in, answer.tokens_out) == ("PRIVATE reply, in two", None, 30)
    server.usage = {"input_tokens": "9"}
    with pytest.warns(UserWarning, match="Pydantic serializer"):      # from the package, as the type is not expected
        assert send(server).tokens_in is None


@pytest.mark.req("CALL-03")
@pytest.mark.parametrize(("stop_reason", "ended"), [
    ("stop_sequence", "finished"), ("max_tokens", "cut_off"), ("model_context_window_exceeded", "cut_off"),
    ("refusal", "refused"), ("tool_use", "other"), ("pause_turn", "other"), ("schema_enforcement_failed", "other"),
    ("not_invented_yet", "other"), (None, "other"),
])
def test_89_only_a_normal_ending_is_finished(server: Server, stop_reason: str | None, ended: str):
    """Each of Anthropic's words for an ending has ours, and one we do not know, or none, is never `finished`."""
    server.stop_reason = stop_reason
    answer = send(server)
    assert (answer.ended, answer.ended_as) == (ended, stop_reason)


@pytest.mark.req("CALL-05", "SEC-03", "SEC-06")
@pytest.mark.parametrize(("fault", "details"), [
    ("refused", ErrorDetails("overloaded_error", "Too busy", 529, "req_1")),
    ("midway", ErrorDetails("overloaded_error", "Too busy", 200, "req_1")),
    ("lost", None),
])
def test_90_a_failed_call_says_why(server: Server, fault: str, details: ErrorDetails | None):
    """A call refused, stopped midway or cut off raises `CallError` with the reason, and shows no key or message."""
    server.fault = fault
    with pytest.raises(CallError, match=f'The call to "{MODEL}" failed: .+') as raised:
        send(server, system_message=RULES)
    assert raised.value.reply is None and raised.value.details
    if details:
        assert raised.value.details == details
    else:                                                             # no word from Anthropic, only from its package
        assert (raised.value.details.kind, raised.value.details.status) == ("APIConnectionError", None)
    shown = "".join(traceback.format_exception(raised.value))
    assert FAKE_KEY not in shown and "PRIVATE" not in shown


@pytest.mark.req("SEC-05")
def test_91_only_the_key_given_goes_to_the_address_given(server: Server, elsewhere: Server,
                                                         monkeypatch: pytest.MonkeyPatch):
    """An address, other keys and a proxy in the environment, which Anthropic's package reads, are not used."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", elsewhere.address)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-another")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another")
    monkeypatch.setenv("HTTP_PROXY", elsewhere.address)
    monkeypatch.delenv("NO_PROXY", raising=False)                     # or a proxy might be skipped for this machine
    send(server)
    look_up(server)
    assert elsewhere.received == []
    assert [keys for keys, _ in server.received] == [[f"Bearer {FAKE_KEY}"]] * 2


@pytest.mark.req("SEC-05", "SEC-03")
def test_102_headers_in_the_environment_stop_a_call(server: Server, monkeypatch: pytest.MonkeyPatch):
    """While the setting that could replace the key is there, nothing is sent, and the error does not show it."""
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer sk-1\nauthorization: Bearer sk-2")
    for ask in (send, look_up):
        with pytest.raises(RuntimeError, match="ANTHROPIC_CUSTOM_HEADERS is set .* Unset it") as raised:
            ask(server)
        assert "sk-" not in str(raised.value)
    assert server.received == []


@pytest.mark.req("SEC-05")
def test_100_a_request_is_not_sent_on(server: Server, elsewhere: Server):
    """A server that says to ask at another address gets a `CallError`, and nothing is sent to that address."""
    server.moved_to = elsewhere.address
    for ask in (send, look_up):
        with pytest.raises(CallError) as raised:
            ask(server)
        assert raised.value.details and raised.value.details.status == 307
    assert elsewhere.received == [] and len(server.received) == 2


@pytest.mark.req("CALL-06")
@pytest.mark.parametrize(("published", "version", "retired", "leaving"), [
    ({}, "2026-01-02", False, None),
    ({"created_at": "1970-01-01T00:00:00Z"}, None, False, None),
    ({"lifecycle": "deprecated", "deprecated_at": "2027-01-01T00:00:00Z", "retires_at": "2027-06-01T00:00:00Z"},
     "2026-01-02", False, "deprecated, retirement date 2027-06-01"),
    ({"lifecycle": "deprecated", "deprecated_at": "2026-01-03T00:00:00Z", "retires_at": "2026-03-01T00:00:00Z"},
     "2026-01-02", False, "deprecated, retirement date 2026-03-01"),        # late: only the lifecycle says it is gone
    ({"lifecycle": "deprecated", "deprecated_at": "2027-01-01T00:00:00Z"}, "2026-01-02", False, "deprecated"),
    ({"lifecycle": "not_invented_yet"}, "2026-01-02", False, "not_invented_yet"),
    ({"lifecycle": "retired", "deprecated_at": "2026-02-01T00:00:00Z", "retires_at": "2026-03-01T00:00:00Z"},
     "2026-01-02", True, "retired, retirement date 2026-03-01"),
    ({"retires_at": "2027-06-01T00:00:00Z"}, "2026-01-02", False, "active, retirement date 2027-06-01"),
    ({"id": "claude-another"}, "2026-01-02", False, None),
])
def test_97_what_anthropic_publishes_is_put_in_our_words(server: Server, published: dict[str, Any],
                                                         version: str | None, retired: bool,
                                                         leaving: str | None):
    """The model it describes, its release date as the version where known, and whether it is leaving or has gone."""
    server.published = published
    entry = look_up(server)
    assert (entry.version, entry.moves_with_model, entry.retired, entry.leaving) == (version, True, retired, leaving)
    assert entry.model_id == published.get("id", MODEL)
    assert entry.raw["display_name"] == "Made Up"
    json.dumps(entry.raw)                                             # it can be saved as it is
    assert [contents for _, contents in server.received] == [{"path": f"/v1/models/{MODEL}"}]


@pytest.mark.req("CALL-05", "CALL-06")
def test_98_a_failed_look_up_says_why(server: Server):
    """A look-up that Anthropic turns away raises `CallError` with the reason."""
    server.fault = "refused"
    with pytest.raises(CallError, match=f'Looking up "{MODEL}" failed: .+') as raised:
        look_up(server)
    assert raised.value.details == ErrorDetails("overloaded_error", "Too busy", 529, "req_1")


def events(*parts: dict[str, Any]) -> str:
    return "".join(f"event: {part['type']}\ndata: {json.dumps(part)}\n\n" for part in parts)


START = {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
                                              "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}}}
NO_TEXT = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": None}}
TOOL = {"type": "content_block_start", "index": 0,
        "content_block": {"type": "tool_use", "id": "tool_1", "name": "a_tool", "input": {}}}
BROKEN_INPUT = {"type": "content_block_delta", "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": "{PRIVATE"}}


@pytest.mark.req("CALL-05", "SEC-06")
@pytest.mark.parametrize(("ask", "kind", "contents"), [
    (send, "text/html", "<html>PRIVATE</html>"),
    (send, "application/json", ""),
    (send, "text/event-stream", "event: message_start\ndata: {PRIVATE\n\n"),
    (send, "text/event-stream", events(START, NO_TEXT, {"type": "message_stop"})),
    (send, "text/event-stream", events(START, TOOL, BROKEN_INPUT)),
    (look_up, "text/html", "<html>PRIVATE</html>"),
    (look_up, "application/json", ""),
    (look_up, "application/json", "{}"),
    (look_up, "application/json", json.dumps({"id": MODEL, "created_at": "2026-01-02T00:00:00Z"})),
    (look_up, "application/json", json.dumps({"created_at": "2026-01-02T00:00:00Z", "lifecycle": "active"})),
    (look_up, "application/json", json.dumps({"id": 5, "created_at": "2026-01-02T00:00:00Z", "lifecycle": "active"})),
])
def test_101_an_answer_that_cannot_be_read_says_so(server: Server, ask: Callable[[Server], object], kind: str,
                                                   contents: str):
    """A web page, nothing, broken JSON or an answer with a part missing raises `CallError`, which does not quote it."""
    server.instead = (kind, contents)
    with pytest.raises(CallError, match=f'answer for "{MODEL}" could not be read. It came as {kind}') as raised:
        ask(server)
    details = raised.value.details
    assert details and (details.kind, details.status, details.request_id) == ("unreadable_answer", 200, "req_1")
    assert "PRIVATE" not in f"{raised.value} {details}"               # the package's own error, kept beside it, may


@pytest.mark.req("SEC-06")
def test_92_the_messages_are_not_logged_or_traced(server: Server, monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture):
    """With logging at its most detailed and tracing told to record messages, neither has any, nor the key."""
    traced: list[Any] = []

    class Span(trace.NonRecordingSpan):
        def is_recording(self) -> bool:
            return True

        def set_attribute(self, key: str, value: Any) -> None:
            traced.append((key, value))

    class Tracer(trace.NoOpTracer):
        def start_span(self, *args: Any, attributes: Any = None, **kwargs: Any) -> trace.Span:
            traced.append(attributes)
            return Span(trace.INVALID_SPAN_CONTEXT)

    monkeypatch.setattr(trace, "get_tracer", lambda *args, **kwargs: Tracer())
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    detailed = ("anthropic", "anthropic._base_client", "anthropic.lib.middleware")
    for name in (*detailed, "httpx2"):                                # restored when the test ends
        caplog.set_level(logging.DEBUG, logger=name)
    caplog.set_level(logging.DEBUG)
    send(server, system_message=RULES)
    assert [name for name in detailed if logging.getLogger(name).isEnabledFor(logging.DEBUG)] == []
    assert "HTTP Request" in caplog.text                              # its ordinary logging still works
    recorded = f"{caplog.text} {traced}"
    assert "PRIVATE" not in recorded and FAKE_KEY not in recorded


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `HTTPServer(("127.0.0.1", 0), Handler)` — a small web server, from Python's own library.
#   `127.0.0.1` is this machine, reachable from nowhere else, and port 0 means "any that is free". For each request it
#   makes a `Handler` and calls its `do_POST`.
#
# `threading.Thread(target=...).start()` — run a function beside the rest of the program.
#   The server has to be waiting while the test sends to it, so the two run at the same time.
#
# `yield` in a fixture — what comes before it runs before the test, and what comes after it, afterwards.
#
# A stream of events — `event: <name>`, then `data: <JSON>`, then an empty line, for each part.
#   It is plain text, so the stand-in can write what the real server would.
