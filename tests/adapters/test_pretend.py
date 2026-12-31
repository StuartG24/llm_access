#
# Tests - The pretend model
#

"""A project can try its code for nothing (CALL-08), and nothing pretend is taken for real (CALL-09)."""

import logging
import socket
from pathlib import Path
from typing import Any

import pytest

from llm_access import CallError, keys, model_aliases, model_registry
from llm_access.adapters.adapter import ADAPTERS, Adapter, Answer, Entry, Functions, Request
from llm_access.aliases.alias_setup import setup_aliases
from llm_access.keys import Key
from llm_access.models import registry

PRETEND = """
[aliases.judge_a]
model = "pretend"
route = "pretend"
effort = "xhigh"
max_output_tokens = 2000
"""


@pytest.fixture
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An aliases file with one pretend alias, on a machine where looking for a key or connecting is a failure."""
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the pretend model must not do this")

    monkeypatch.setattr(keys, "_from_keychain", fail)
    monkeypatch.setattr(socket, "socket", fail)
    path = tmp_path / "judges.toml"
    path.write_text(PRETEND, encoding="utf-8")
    return path


@pytest.mark.req("CALL-08")
def test_140_a_pretend_call_needs_nothing_and_sends_nothing(file: Path, tmp_path: Path):
    """With no key and no connection, setup passes the alias, and a call gives the message back as its reply."""
    assert setup_aliases(file) == 0
    reply = model_aliases(file).call_model("judge_a", user_message="  4 out of 5\n", system_message="Give a score.")
    assert (reply.text, reply.ended) == ("  4 out of 5\n", "finished")
    assert (reply.metrics.tokens_in, reply.metrics.tokens_out) == (4, 4)

    text = PRETEND.replace('model = "pretend"', 'model = "mine"')
    file.write_text(f'extra_models = "extra.toml"\n{text}', encoding="utf-8")
    (tmp_path / "extra.toml").write_text("""[models.mine]
maker = "me"
effort = ["xhigh"]
default_effort = "xhigh"
routes.pretend = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
""", encoding="utf-8")
    with pytest.raises(CallError, match='"mine" failed: the only pretend model is "pretend"'):
        model_aliases(file).call_model("judge_a", user_message="Hello", system_message=None)


@pytest.mark.req("CALL-09")
def test_141_everything_pretend_says_so(file: Path, caplog: pytest.LogCaptureFixture):
    """The reply names the pretend model, each program warns once, and no message says that anything was paid."""
    caplog.set_level(logging.INFO)
    for aliases in (model_aliases(file), model_aliases(file)):        # two programs, of two calls each
        aliases.call_model("judge_a", user_message="Hello", system_message=None)
        reply = aliases.call_model("judge_a", user_message="Hello", system_message=None)
        assert reply.model.name == reply.model.named_in_reply == reply.sent.route == "pretend"
        assert reply.source.key_found_in == "not needed" and reply.raw == {"pretend": True}
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == ["judge_a uses the pretend model, so its replies are not real"] * 2
    assert "PAID" not in caplog.text and "paid" not in caplog.text
    yours = "PRETEND, your call: judge_a (pretend), 1 tokens in, 1 out, no cost, nobody"
    assert [message for message in caplog.messages if message.startswith("PRETEND")] == [
        "PRETEND, test call: judge_a (pretend), 5 tokens in, 5 out, no cost, nobody", *[yours] * 4]


@pytest.mark.req("CALL-09")
def test_142_an_alias_made_real_is_tested(file: Path, monkeypatch: pytest.MonkeyPatch):
    """A pretend pass does not count once the alias names a real model, so its first call there makes a test."""
    model_aliases(file).call_model("judge_a", user_message="Hello", system_message=None)
    sent: list[str] = []

    def send(request: Request, key: Key) -> Answer:
        sent.append(request.user_message)
        return Answer("A real reply", "finished", "end_turn", request.model_id, 5, 5, {})

    def look_up(model_id: str, address: str, key: Key) -> Entry:
        return Entry(model_id, version="1", moves_with_model=True, retired=False, leaving=None, raw={})

    maker = Adapter("https://maker.example", lambda: Functions(send=send, look_up=look_up))
    monkeypatch.setitem(ADAPTERS, "anthropic_messages", maker)
    monkeypatch.setattr(registry, "find_key", lambda name: Key(name, "sk-made-up", "Keychain"))
    real = PRETEND.replace('model = "pretend"', 'model = "claude-sonnet-5-6"')
    real = real.replace('route = "pretend"', 'route = "anthropic_direct"')
    file.write_text(real, encoding="utf-8")
    assert model_aliases(file).call_model("judge_a", user_message="Hello", system_message=None).text == "A real reply"
    assert sent == ["Reply with the word OK.", "Hello"]


@pytest.mark.req("CALL-08", "REG-07")
def test_143_the_pretend_route_is_described(file: Path):
    """The registry lists the pretend model last, takes every effort level for it, and says that it needs no key."""
    found = model_registry()
    assert (found.list_models()[-1], found.list_routes()[-1]) == ("pretend", "pretend")
    assert found.models["pretend"].effort == ("off", "low", "medium", "high", "xhigh", "max")
    assert "paid by          nobody\n" in found.describe_model("pretend")
    assert registry._key_state("none") == "not needed"


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `monkeypatch.setattr(socket, "socket", fail)` — make any connection a failure.
#   Every connection Python makes goes through `socket.socket`, so a call that tried to reach anything fails the test.
