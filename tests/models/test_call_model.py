#
# Tests - Calling and checking a model
#

"""A call sends what was asked for (CALL-01), or is refused first (CALL-02), and only a good reply comes back.

A reply that is not finished (CALL-03) or came from another model (CALL-04) raises instead. Tests 94 to 96 cover the
check of a model (CALL-06), and 106 where its facts came from (REG-08). A stand-in maker answers, so nothing is sent.
"""

import datetime
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from llm_access import CallError, model_registry
from llm_access.adapters.adapter import ADAPTERS, Adapter, Entry, Request
from llm_access.keys import Key
from llm_access.models import registry
from llm_access.models.registry import PACKAGE, parse_model_registry
from llm_access.reply import Ended, Metrics, ModelUsed, Reply, Sent, Source
from tests.stand_in import GOOD, MADE_UP, RAW, StandIn


def call(model: str, **changes: Any) -> Reply:
    """The reply of *model*, in the made-up registry, to a good request with *changes* made to it."""
    return parse_model_registry(MADE_UP, "made up")._call_model(model, **{**GOOD, **changes})


@pytest.mark.req("CALL-01", "SEC-03")
def test_81_the_reply_says_what_was_sent_and_came_back(stand_in: StandIn, monkeypatch: pytest.MonkeyPatch):
    """Every part of a request reaches the adapter, and every part of its answer the reply, which hides the key."""
    monkeypatch.setattr(registry, "perf_counter", stand_in.clock)
    reply = call("two-routes", route="first", effort="low")
    assert stand_in.requests == [Request(model_id="lab/two", address="https://example.org/v1", effort="low",
                                         user_message="PRIVATE question", system_message="PRIVATE rules",
                                         max_output_tokens=50)]
    assert reply == Reply(
        text="PRIVATE reply", ended="finished", ended_as="its word",
        model=ModelUsed(name="two-routes", asked_for="lab/two", named_in_reply="lab/two",
                        last_check="not checked"),
        sent=Sent(route="first", address="https://example.org/v1", system_message=True, max_output_tokens=50,
                  effort="low"),
        source=Source(package=PACKAGE, extra_models="made up", key_found_in="Keychain"),
        metrics=Metrics(seconds=1.5, tokens_in=14, tokens_out=150), raw=RAW, alias=None)
    assert stand_in.steps == ["load", "clock", "send", "clock"]   # only the sending is timed
    assert "sk-made-up" not in repr(reply) and "RAW" not in repr(reply)
    assert "PRIVATE" not in repr(stand_in.requests)               # a request can be printed without its messages


@pytest.mark.req("CALL-01", "REG-08")
def test_106_the_reply_says_which_file_the_model_is_in(stand_in: StandIn, monkeypatch: pytest.MonkeyPatch,
                                                       tmp_path: Path):
    """A reply from an extra model names the project's file, and one from a package model names none."""
    monkeypatch.setattr(registry, "find_key", lambda name: Key("A_KEY", "sk-made-up", "Keychain"))
    monkeypatch.setitem(ADAPTERS, "anthropic_messages", Adapter("https://maker.example/v1", stand_in.load))
    file = (tmp_path / "extra_models.toml").resolve()
    file.write_text("""[models.new]
maker = "maker"
effort = []
routes.anthropic_direct = { version = "1", proven_settings = [], price = "unknown", price_checked = 2026-01-02 }
""", encoding="utf-8")
    both = model_registry(extra_models=file)
    assert both._call_model("new", **GOOD).source.extra_models == str(file)
    assert both._call_model("claude-sonnet-5-6", **GOOD).source.extra_models is None


@pytest.mark.req("CALL-01")
@pytest.mark.parametrize(("model", "changes", "sent"), [
    ("two-routes", {"route": "second"}, "high"),
    ("two-routes", {"route": "second", "effort": "low"}, "low"),
    ("unsure", {}, None),
    ("no-effort", {"system_message": None}, None),
])
def test_82_what_is_left_out_is_filled_in(stand_in: StandIn, model: str, changes: dict[str, Any], sent: str | None):
    """With no effort asked for, the default is sent, or none; the only route and the adapter's address are used."""
    reply = call(model, **changes)
    [request] = stand_in.requests
    assert request.effort == reply.sent.effort == sent
    assert request.address == reply.sent.address == "https://maker.example/v1"
    assert reply.sent.system_message is (request.system_message is not None)


@pytest.mark.req("CALL-02")
@pytest.mark.parametrize(("model", "changes", "error", "said"), [
    ("two-route", {}, ValueError, 'Did you mean "two-routes"'),
    ("two-routes", {}, ValueError, "say which: first, second"),
    ("two-routes", {"route": "third"}, ValueError, "It has: first, second"),
    ("two-routes", {"route": "second", "effort": "medium"}, ValueError, "It takes: low, high"),
    ("no-effort", {"effort": "low"}, ValueError, "It takes: none"),
    ("unsure", {"effort": "low"}, ValueError, "does not know which effort levels"),
    ("no-effort", {"system_message": " \n"}, ValueError, "system_message is empty, .* Use None"),
    ("no-effort", {"system_message": 5}, ValueError, "system_message .* is not text"),
    ("no-effort", {"user_message": ""}, ValueError, "user_message is empty"),
    ("no-effort", {"user_message": " \n"}, ValueError, "user_message is empty"),
    ("no-effort", {"user_message": None}, ValueError, "user_message .* is not text"),
    ("no-effort", {"max_output_tokens": 0}, ValueError, "above 0, not 0"),
    ("no-effort", {"max_output_tokens": -5}, ValueError, "above 0, not -5"),
    ("no-effort", {"max_output_tokens": True}, ValueError, "above 0, not True"),
    ("no-effort", {"max_output_tokens": 50.0}, ValueError, "above 0, not 50.0"),
    ("no-effort", {"max_output_tokens": "50"}, ValueError, "above 0, not '50'"),
    ("not-built", {}, NotImplementedError, '"openai_responses" is not built'),
    ("no-key", {}, ValueError, "there is no such key"),
])
def test_83_a_wrong_request_is_not_sent(stand_in: StandIn, model: str, changes: dict[str, Any],
                                        error: type[Exception], said: str):
    """A request that cannot be right is refused, saying why, before anything is sent."""
    with pytest.raises(error, match=said):
        call(model, **changes)
    assert stand_in.requests == []


@pytest.mark.req("CALL-02")
def test_84_the_messages_must_be_named(stand_in: StandIn):
    """A message given without its name is refused, and so is a call that does not mention `system_message`."""
    made_up: Any = parse_model_registry(MADE_UP, "made up")       # Any: the type checker would refuse both calls
    with pytest.raises(TypeError, match="positional"):
        made_up._call_model("no-effort", "Hello", system_message=None, max_output_tokens=50)
    with pytest.raises(TypeError, match="'system_message'"):
        made_up._call_model("no-effort", user_message="Hello", max_output_tokens=50)
    assert stand_in.requests == []


@pytest.mark.req("CALL-03")
@pytest.mark.parametrize(("ended", "text", "said"), [
    ("cut_off", "PRIVATE reply", "was cut off"), ("refused", "PRIVATE reply", "is a refusal"),
    ("other", "PRIVATE reply", "did not finish normally"),
    ("finished", "", "is empty"), ("finished", " \n", "is empty"),
])
def test_85_an_unfinished_or_empty_reply_raises(stand_in: StandIn, ended: Ended, text: str, said: str):
    """A reply that did not finish, or has no text, raises `CallError`, which carries it without repeating its text."""
    stand_in.ended, stand_in.text = ended, text
    with pytest.raises(CallError, match=rf"{said} \(the maker's word: its word\)") as raised:
        call("no-effort")
    assert raised.value.reply and raised.value.reply.text == text and raised.value.reply.ended == ended
    assert "PRIVATE" not in str(raised.value)


@pytest.mark.req("CALL-04")
@pytest.mark.parametrize("ended", ["finished", "cut_off"])
def test_86_a_reply_from_another_model_raises(stand_in: StandIn, ended: Ended):
    """A reply that names another model, finished or not, raises `CallError`, which names both and carries the reply."""
    stand_in.model_id, stand_in.ended = "lesser", ended
    with pytest.raises(CallError, match='"no-effort" was asked for, but .* came from "lesser"') as raised:
        call("no-effort")
    assert raised.value.reply
    assert raised.value.reply.model == ModelUsed("no-effort", "no-effort", "lesser", "not checked")


ENTRY = Entry(model_id="lab/two", version="1", moves_with_model=True, retired=False, leaving="deprecated", raw=RAW)


@pytest.mark.req("CALL-06")
@pytest.mark.parametrize(("described", "held", "now", "moves", "result", "why"), [
    ("lab/two", "1", "1", True, "no_change_reported", 'still "1"'),
    ("lab/two", "1", "2", True, "changed", 'has "1"; this route now gives "2"'),
    ("lab/two", "2", "1", True, "changed", 'has "2"; this route now gives "1"'),
    ("lab/two", "1", "2", False, "changed", 'has "1"; this route now gives "2"'),
    ("lab/two", "1", "1", False, "cannot_tell", "even if the model had changed"),
    ("lab/two", "1", None, True, "cannot_tell", "gives no date or version"),
    ("lab/two", "unchecked", "1", True, "cannot_tell", "no version to compare with"),
    ("lab/two", "unknown", "1", True, "cannot_tell", "no version to compare with"),
    ("lab/other", "1", "1", True, "different_model", '"lab/two" was asked about, but this route described "lab/other"'),
    ("lab/other", "1", None, True, "different_model", 'described "lab/other"'),
    ("lab/other", "unchecked", "1", True, "different_model", "make it the route's id in the registry"),
])
def test_94_a_check_says_only_what_the_maker_shows(stand_in: StandIn, described: str, held: str, now: str | None,
                                                   moves: bool, result: str, why: str):
    """Another model comes first, then a retired one; the same version is no change only where it would move."""
    stand_in.entry = replace(ENTRY, model_id=described, version=now, moves_with_model=moves)
    made_up = parse_model_registry(MADE_UP.replace('version = "1"', f'version = "{held}"'), "made up")
    before = datetime.datetime.now(datetime.UTC)
    check = made_up._check_model("two-routes", route="first")
    assert (check.result, check.version) == (result, now)
    assert why in check.why
    assert (check.name, check.route, check.leaving, check.raw) == ("two-routes", "first", "deprecated", RAW)
    assert "RAW" not in repr(check)
    assert before <= check.checked_at <= datetime.datetime.now(datetime.UTC)
    assert stand_in.looked_up == [("lab/two", "https://example.org/v1")] and stand_in.requests == []

    stand_in.entry = replace(stand_in.entry, retired=True, leaving="retired, retirement date 2026-03-01")
    check = made_up._check_model("two-routes", route="first")
    if described == "lab/two":                                        # whatever its version says
        assert (check.result, check.why) == ("retired", "the maker says: retired, retirement date 2026-03-01")
    else:
        assert (check.result, check.leaving) == ("different_model", "retired, retirement date 2026-03-01")


@pytest.mark.req("CALL-06")
def test_95_a_reply_carries_the_last_check(stand_in: StandIn):
    """A reply has the last check of its own model by its own route, and `not checked` where there was none."""
    made_up, other = parse_model_registry(MADE_UP, "made up"), parse_model_registry(MADE_UP, "made up")
    stand_in.entry = ENTRY
    made_up._check_model("two-routes", route="first")
    stand_in.entry = replace(ENTRY, version="2")
    check = made_up._check_model("two-routes", route="first")
    assert made_up._call_model("two-routes", route="first", **GOOD).model.last_check is check
    assert made_up._call_model("two-routes", route="second", **GOOD).model.last_check == "not checked"
    assert made_up._call_model("no-effort", **GOOD).model.last_check == "not checked"
    assert other._call_model("two-routes", route="first", **GOOD).model.last_check == "not checked"


@pytest.mark.req("CALL-06")
def test_96_a_check_that_fails_raises(stand_in: StandIn):
    """A maker that cannot be asked raises, and the last check of that model, and of any other, is kept."""
    made_up = parse_model_registry(MADE_UP, "made up")
    stand_in.entry = replace(ENTRY, model_id="no-effort")
    last = made_up._check_model("no-effort")
    other = made_up._check_model("unsure")
    stand_in.entry = None
    with pytest.raises(CallError, match="no answer"):
        made_up._check_model("no-effort")
    assert made_up._call_model("no-effort", **GOOD).model.last_check is last
    assert made_up._call_model("unsure", **GOOD).model.last_check is other
    with pytest.raises(NotImplementedError, match='"openai_responses" is not built'):
        made_up._check_model("not-built")


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `{**GOOD, **changes}` — two dictionaries as one, the second winning where both have a line.
