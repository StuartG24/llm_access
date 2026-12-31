#
# Tests - Calling by an alias, and the check on its first use
#

"""An alias is checked, and tested if need be, before the project's first call by it is sent (ALI-08, ALI-09).

Tests 113 and 114 cover a call by alias (ALI-04), 120, 121 and 144 the log of what calls cost (CALL-07), and 129 the
warning that a file has changed (ALI-07). A stand-in maker answers, so nothing is sent.
"""

import datetime
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from llm_access import AliasRefused, CallError
from llm_access.adapters.adapter import Answer, Entry, Request
from llm_access.aliases import model_aliases as aliases_module
from llm_access.aliases.alias_passes import AliasPass, MakerModel, passes_file, read_passes, write_pass
from llm_access.aliases.model_aliases import TEST_MESSAGE, Alias, ModelAliases
from llm_access.keys import Key
from llm_access.models.registry import PACKAGE, parse_model_registry
from llm_access.reply import ErrorDetails, Reply
from tests.stand_in import MADE_UP, SAME, StandIn


def two_judges(file: Path, price: str = 'price = "unknown"') -> ModelAliases:
    """The aliases judge_a and judge_b, for the same model at *price*, as if read from *file*."""
    made_up = parse_model_registry(MADE_UP.replace('price = "unknown"', price), "made up")
    judges = {"judge_a": Alias(name="judge_a", model="two-routes", route="first", effort="low", max_output_tokens=50),
              "judge_b": Alias(name="judge_b", model="two-routes", route="second", effort="high", max_output_tokens=90)}
    return ModelAliases(file=file, registry=made_up, aliases=judges)


PASSED = AliasPass(passed_on="2026-01-02", package=PACKAGE,
                   alias_settings={"model": "two-routes", "route": "first", "effort": "low", "max_output_tokens": 50},
                   maker_model=MakerModel(id="lab/two", version="1"))
PASSED_B = replace(PASSED, maker_model=MakerModel(id="two-routes", version="1"), alias_settings={
    "model": "two-routes", "route": "second", "effort": "high", "max_output_tokens": 90})


def by_alias(folder: Path, name: str, price: str = 'price = "unknown"') -> Reply:
    """The reply to a good request by the alias called *name*, in a program of its own, both having passed before."""
    file = folder / "judges.toml"
    for judge, last in (("judge_a", PASSED), ("judge_b", PASSED_B)):
        write_pass(passes_file(file), judge, last)
    return ask(two_judges(file, price), name)


def ask(judges: ModelAliases, name: str = "judge_a") -> Reply:
    """The reply to a good request by one of *judges*."""
    return judges.call_model(name, user_message="PRIVATE question", system_message="PRIVATE rules")


@pytest.mark.req("ALI-04")
def test_113_an_alias_sends_its_own_settings(stand_in: StandIn, tmp_path: Path):
    """Two aliases of one model each send their own route, effort and limit, and each reply names its own alias."""
    assert [by_alias(tmp_path, name).alias for name in ("judge_a", "judge_b")] == ["judge_a", "judge_b"]
    first = Request(model_id="lab/two", address="https://example.org/v1", effort="low", max_output_tokens=50,
                    user_message="PRIVATE question", system_message="PRIVATE rules")
    second = replace(first, model_id="two-routes", address="https://maker.example/v1", effort="high",
                     max_output_tokens=90)
    assert stand_in.requests == [first, second]


@pytest.mark.req("ALI-04")
def test_114_a_failed_call_by_alias_keeps_its_reply_and_error(stand_in: StandIn, tmp_path: Path):
    """A cut-off reply names its alias too, and a call that fails with no reply raises the adapter's own error."""
    stand_in.ended = "cut_off"
    with pytest.raises(CallError, match="was cut off") as raised:
        by_alias(tmp_path, "judge_b")
    assert raised.value.reply is not None
    assert (raised.value.reply.alias, raised.value.reply.text) == ("judge_b", "PRIVATE reply")

    stand_in.failure = CallError("no answer came")
    with pytest.raises(CallError) as raised:
        by_alias(tmp_path, "judge_a")
    assert raised.value is stand_in.failure and raised.value.reply is None


PRICE = "price = { input = 2, output = 10 }"
LONG_PRICE = f"{PRICE}, long_price = {{ over = 1000, input = 4, output = 20 }}"


@pytest.mark.req("CALL-07", "SEC-06")
@pytest.mark.parametrize(("price", "tokens", "said"), [
    (PRICE, (14, 150), "14 tokens in, 150 out, about $0.001528"),
    (LONG_PRICE, (1000, 150), "1,000 tokens in, 150 out, about $0.003500"),
    (LONG_PRICE, (1001, 150), "1,001 tokens in, 150 out, about $0.007004"),
    ('price = "unknown"', (14, 150), "14 tokens in, 150 out, cost unknown"),
    (PRICE, (None, 150), "unknown tokens in, 150 out, cost unknown"),
    (PRICE, (14, None), "14 tokens in, unknown out, cost unknown"),
])
def test_120_a_paid_call_is_logged(stand_in: StandIn, tmp_path: Path, caplog: pytest.LogCaptureFixture, price: str,
                                   tokens: tuple[int | None, int | None], said: str):
    """A good reply gives one message, with its cost where it can be worked out, and comes back whatever is missing."""
    caplog.set_level(logging.DEBUG)
    stand_in.tokens = tokens
    assert by_alias(tmp_path, "judge_a", price).text == "PRIVATE reply"
    [free, *paid] = caplog.record_tuples
    assert free == ("llm_access.aliases.model_aliases", logging.INFO, 'free check of judge_a: still "1"')
    assert paid == [("llm_access.aliases.model_aliases", logging.INFO, "PAID, your call: judge_a (two-routes), "
                     f"{said}, university_of_edinburgh")]


COUNTED = "PAID, your call: judge_b (two-routes), 14 tokens in, 150 out, cost unknown, own_account"
UNSURE = "MAY HAVE COST, your call: judge_b (two-routes), no whole answer arrived, own_account"


@pytest.mark.req("CALL-07", "SEC-06")
@pytest.mark.parametrize(("answer", "said"), [
    ({"ended": "cut_off"}, [COUNTED]),
    ({"text": ""}, [COUNTED]),
    ({"model_id": "another"}, [COUNTED]),
    ({"failure": "no details"}, [UNSURE]),
    ({"failure": None}, [UNSURE]),
    ({"failure": 200}, [UNSURE]),
    ({"failure": 500}, [UNSURE]),
    ({"failure": 504}, [UNSURE]),
    ({"failure": 307}, []),
    ({"failure": 400}, []),
    ({"failure": 429}, []),
    ({"failure": 503}, []),
    ({"failure": 529}, []),
])
def test_121_a_failed_call_is_logged_if_it_may_have_cost(stand_in: StandIn, tmp_path: Path,
                                                         caplog: pytest.LogCaptureFixture,
                                                         answer: dict[str, Any], said: list[str]):
    """A bad reply is logged with its cost, a lost answer as unsure, and a call the maker turned away not at all."""
    caplog.set_level(logging.DEBUG)
    if "failure" in answer:
        status = answer["failure"]                                    # None: no answer came
        details = None if status == "no details" else ErrorDetails("made_up_error", "PRIVATE", status)
        answer = {"failure": CallError("PRIVATE", details=details)}   # a maker's own error may quote a message
    for name, value in answer.items():
        setattr(stand_in, name, value)
    with pytest.raises(CallError):
        by_alias(tmp_path, "judge_b")
    logged = [(level, message) for _, level, message in caplog.record_tuples[1:]]              # after the free check
    assert logged == [(logging.INFO, line) for line in said]          # the level the README tells a project to show
    assert "PRIVATE" not in caplog.text


@pytest.mark.req("CALL-07")
def test_144_a_call_that_is_stopped_is_logged(stand_in: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture):
    """A call stopped by hand may have cost, so it is logged as unsure, and still stops the program."""
    def stop(request: Request, key: Key) -> Answer:
        raise KeyboardInterrupt

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(stand_in, "send", stop)
    with pytest.raises(KeyboardInterrupt):
        by_alias(tmp_path, "judge_b")
    assert caplog.messages[1:] == ["MAY HAVE COST, your call: judge_b (two-routes), stopped before a whole answer "
                                   "arrived, own_account"]


def sent(stand_in: StandIn) -> list[str]:
    """What each request was, in order: the package's "test", or "yours"."""
    return ["test" if request.user_message == TEST_MESSAGE else "yours" for request in stand_in.requests]


@pytest.mark.req("ALI-08")
@pytest.mark.parametrize(("entry", "said"), [
    (replace(SAME, retired=True, leaving="retired, retirement date 2026-03-01"), "the maker says: retired, retirement"),
    (replace(SAME, model_id="another"), 'this route described "another"'),
    (replace(SAME, version="2"), 'was version "1" when it passed, and is now "2". To use it as it is now, give'),
    (replace(SAME, version=None), 'two-routes was version "1" when it passed, and its maker now gives none. To use it'),
])
def test_127_an_alias_whose_model_is_not_as_it_was_is_refused(stand_in: StandIn, tmp_path: Path, entry: Entry,
                                                              said: str):
    """A model retired, replaced or changed is refused with the reason, unsent, and asked about once for each read."""
    file = tmp_path / "judges.toml"
    write_pass(passes_file(file), "judge_a", PASSED)
    before = passes_file(file).read_bytes()
    stand_in.entry = entry
    judges = two_judges(file)
    for _ in range(3):
        with pytest.raises(AliasRefused, match='^"judge_a" cannot be used: ') as refused:
            ask(judges)
        assert said in str(refused.value)
    assert (len(stand_in.looked_up), stand_in.requests) == (1, [])
    stand_in.entry = SAME
    ask(two_judges(file))                                             # the files read again: it starts afresh
    assert (len(stand_in.looked_up), len(stand_in.requests)) == (2, 1)
    assert passes_file(file).read_bytes() == before


@pytest.mark.req("ALI-08")
@pytest.mark.parametrize("last", [
    None,
    PASSED,
    replace(PASSED, maker_model=MakerModel(id="lab/two", version=None)),
    replace(PASSED, maker_model=MakerModel(id="lab/earlier", version="0")),
    replace(PASSED, maker_model=MakerModel(id="lab/two", version="0"),
            alias_settings={**PASSED.alias_settings, "route": "second"}),
])
def test_128_an_alias_is_checked_on_its_first_use(stand_in: StandIn, tmp_path: Path, caplog: pytest.LogCaptureFixture,
                                                  last: AliasPass | None):
    """The maker is asked once for each alias, and again only if it did not answer; leaving is only warned of."""
    file = tmp_path / "judges.toml"
    write_pass(passes_file(file), "judge_b", PASSED_B)
    if last:
        write_pass(passes_file(file), "judge_a", last)
    judges = two_judges(file)
    stand_in.entry = None
    with pytest.raises(CallError, match="no answer"):
        ask(judges)
    assert stand_in.requests == []
    stand_in.entry = replace(SAME, leaving="deprecated, retirement date 2026-06-01")
    replies = [ask(judges, name) for name in ("judge_a", "judge_a", "judge_b", "judge_b")]
    assert stand_in.looked_up == [("lab/two", "https://example.org/v1")] * 2 + [("two-routes", "https://maker.example/v1")]
    assert sent(stand_in).count("yours") == 4
    assert [reply.model.last_check != "not checked" for reply in replies] == [True] * 4
    warnings = [record.getMessage() for record in caplog.records if " is deprecated" in record.getMessage()]
    leaving = "two-routes is deprecated, retirement date 2026-06-01"
    assert warnings == [f"judge_a: {leaving}", f"judge_b: {leaving}"]


@pytest.mark.req("ALI-07")
def test_129_a_call_warns_once_of_each_change_to_a_file(stand_in: StandIn, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture):
    """A run is told once of each change, not on every call, and goes on with the settings that were read."""
    file = tmp_path / "judges.toml"
    file.write_text("as read", encoding="utf-8")
    write_pass(passes_file(file), "judge_a", PASSED)
    judges = replace(two_judges(file), as_read={file: b"as read"})
    ask(judges)
    assert caplog.messages == []
    for times, text in enumerate(("first change", "second change"), start=1):
        file.write_text(text, encoding="utf-8")
        ask(judges)
        ask(judges)
        assert caplog.messages == ["judges.toml has changed since it was read. Run model_aliases() again to use the "
                                   "changes"] * times
    assert {request.effort for request in stand_in.requests} == {"low"}

    def fail(file: Path) -> bytes:
        raise PermissionError("not just now")

    monkeypatch.setattr(Path, "read_bytes", fail)
    assert ask(judges).text == "PRIVATE reply"                        # a file read only to warn never stops a call


@pytest.mark.req("ALI-09", "CALL-07")
def test_130_a_new_alias_is_tested_once(stand_in: StandIn, tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """The first call sends a test with the alias's settings, records the pass and sends yours; the next, only yours."""
    caplog.set_level(logging.INFO)
    file = tmp_path / "judges.toml"
    judges = two_judges(file)
    ask(judges)
    ask(judges)
    assert sent(stand_in) == ["test", "yours", "yours"]
    assert stand_in.requests[0] == replace(stand_in.requests[1], user_message=TEST_MESSAGE, system_message=None)
    assert [message.split(":")[0] for message in caplog.messages if "PAID" in message] == [
        "PAID, test call", "PAID, your call", "PAID, your call"]
    written = read_passes(passes_file(file))["judge_a"]
    assert written == replace(PASSED, passed_on=written.passed_on)
    assert (datetime.date.today() - datetime.date.fromisoformat(written.passed_on)).days <= 1
    ask(two_judges(file))                                             # the next program
    assert sent(stand_in) == ["test", "yours", "yours", "yours"]


@pytest.mark.req("ALI-09")
@pytest.mark.parametrize(("last", "version", "said"), [
    (replace(PASSED, alias_settings={**PASSED.alias_settings, "effort": "high", "max_output_tokens": 60}), "1",
     ["judge_a has changed since it passed: max_output_tokens was 60, now 50; effort was high, now low"]),
    (replace(PASSED, maker_model=MakerModel(id="lab/earlier", version="1")), "1",
     ["judge_a has changed since it passed: the maker's name for the model was lab/earlier, now lab/two"]),
    (replace(PASSED, package="llm-access 0.0"), "1", []),
    (None, "2", ["judge_a: two-routes may have changed since this package looked at it: "
                 'the registry has "1"; this route now gives "2"']),
])
def test_131_an_alias_is_tested_again_after_a_change(stand_in: StandIn, tmp_path: Path,
                                                     caplog: pytest.LogCaptureFixture, last: AliasPass | None,
                                                     version: str, said: list[str]):
    """A change of the project's is named in a warning, as is a model newer than the registry's, only when tested."""
    file = tmp_path / "judges.toml"
    if last:
        write_pass(passes_file(file), "judge_a", last)
    stand_in.entry = replace(SAME, version=version)
    ask(two_judges(file))
    ask(two_judges(file))
    assert sent(stand_in) == ["test", "yours", "yours"]
    assert caplog.messages[:-1] == said                               # the last says that a test is being paid for


@pytest.mark.req("ALI-08", "ALI-09")
@pytest.mark.parametrize(("answer", "said"), [
    ({"ended": "cut_off"}, "its test call failed. .* was cut off"),
    ({"failure": CallError("no answer came")}, "its test call failed and may have cost money, .* no answer came$"),
    ({"failure": CallError("broke", details=ErrorDetails("api_error", "", 500))}, "may have cost money, .* broke$"),
])
def test_132_a_failed_test_is_not_a_pass(stand_in: StandIn, tmp_path: Path, answer: dict[str, Any], said: str):
    """A test that cost, or may have, refuses the alias; one that the maker turned away is tried again next time."""
    judges = two_judges(tmp_path / "judges.toml")
    for _ in range(2):
        stand_in.failure = CallError("too busy", details=ErrorDetails("rate_limit_error", "too busy", 429))
        with pytest.raises(CallError, match="too busy") as failed:
            ask(judges)
        assert failed.value.__notes__ == ['This was the test call of "judge_a", so your own call was not sent.']
    assert sent(stand_in) == ["test", "test"]
    stand_in.failure = None
    for name, value in answer.items():
        setattr(stand_in, name, value)
    for _ in range(3):
        with pytest.raises(AliasRefused, match=f'^"judge_a" cannot be used: .*{said}'):
            ask(judges)
    assert sent(stand_in) == ["test", "test", "test"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.req("ALI-09", "CALL-02")
@pytest.mark.parametrize("wrong", [{"user_message": ""}, {"system_message": " "}])
def test_133_a_wrong_message_costs_nothing(stand_in: StandIn, tmp_path: Path, wrong: dict[str, str]):
    """A message that cannot be right is refused before a new alias is checked, so no test is paid for."""
    with pytest.raises(ValueError, match="_message is empty"):
        two_judges(tmp_path / "judges.toml").call_model("judge_a", **{"user_message": "Hello", "system_message": None,
                                                                      **wrong})
    assert (stand_in.looked_up, stand_in.requests) == ([], [])


@pytest.mark.req("ALI-09")
def test_134_calls_made_at_once_share_one_test(stand_in: StandIn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Four calls at once by a new alias wait for one check and are all sent; a test that fails is paid for once too."""
    send = stand_in.send
    monkeypatch.setattr(stand_in, "send", lambda request, key: (time.sleep(0.05), send(request, key))[1])
    judges = two_judges(tmp_path / "judges.toml")
    with ThreadPoolExecutor(4) as at_once:
        replies = list(at_once.map(lambda _: ask(judges), range(4)))
    assert [reply.text for reply in replies] == ["PRIVATE reply"] * 4
    assert sent(stand_in) == ["test", "yours", "yours", "yours", "yours"]

    stand_in.requests.clear()
    stand_in.ended = "cut_off"
    refused = two_judges(tmp_path / "others.toml")
    with ThreadPoolExecutor(4) as at_once:
        outcomes = [at_once.submit(ask, refused) for _ in range(4)]
    assert [type(outcome.exception()) for outcome in outcomes] == [AliasRefused] * 4
    assert sent(stand_in) == ["test"]


@pytest.mark.req("ALI-09")
@pytest.mark.parametrize("problem", ["disk full", "is damaged"])
def test_135_a_pass_that_cannot_be_written_still_counts(stand_in: StandIn, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture, problem: str):
    """A test already paid for is not paid for again by the next call, though the record could not be written."""
    file, send = tmp_path / "judges.toml", stand_in.send

    def fail(*args: Any) -> None:
        raise OSError("disk full")

    def damage(request: Request, key: Key) -> Answer:                 # as a git merge would, during the test call
        passes_file(file).write_text("<<<<<<< HEAD", encoding="utf-8")
        return send(request, key)

    if problem == "disk full":
        monkeypatch.setattr(aliases_module, "write_pass", fail)
    else:
        monkeypatch.setattr(stand_in, "send", damage)
    judges = two_judges(file)
    ask(judges)
    ask(judges)
    assert sent(stand_in) == ["test", "yours", "yours"]
    [warning] = caplog.messages[1:]                                   # after the one that a test is being paid for
    assert warning.startswith("judge_a passed its check, but judges_passed.json could not be written, so the test "
                              "will be paid for again when model_aliases() is next run: ")
    assert problem in warning


@pytest.mark.req("ALI-09")
@pytest.mark.parametrize(("price", "limit", "covers", "said"), [
    (PRICE, 2000, True, "at most about $0.02"),
    (PRICE, 123456, True, "at most about $1.23"),
    (PRICE, 50, True, "less than $0.01"),
    (PRICE, 2000, False, "the most it could cost is not known"),
    ('price = "unknown"', 2000, True, "the most it could cost is not known"),
])
def test_139_a_test_call_is_warned_of_before_it_is_sent(stand_in: StandIn, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture, price: str, limit: int,
                                                        covers: bool, said: str):
    """A project that has set up no logging sees that a test is about to be paid for, and the most it could cost."""
    file = tmp_path / "judges.toml"
    judges = two_judges(file, price)
    routes = {name: replace(route, limit_covers_thinking=covers) for name, route in judges.registry.routes.items()}
    judges = replace(judges, registry=replace(judges.registry, routes=routes),
                     aliases={"judge_a": replace(judges.aliases["judge_a"], max_output_tokens=limit)})
    seen: list[list[str]] = []
    send = stand_in.send
    monkeypatch.setattr(stand_in, "send", lambda request, key: (seen.append(caplog.messages), send(request, key))[1])
    ask(judges)
    warning = f"so a paid test call is being made: {said}"
    assert seen == [[f"judge_a has not been tested yet, {warning}"]] * 2          # before the test, and nothing since

    caplog.clear()
    write_pass(passes_file(file), "judge_a", replace(PASSED, package="llm-access 0.0"))
    ask(replace(judges, checked={}))
    assert caplog.messages[-1] == f"judge_a needs a new test, {warning}"


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `ThreadPoolExecutor(4)` — run up to four calls at the same time, each in a thread of its own.
#   `at_once.map(...)` starts them all, and `list()` waits for the results. The short sleep keeps the test call going
#   long enough for the others to arrive, or the fault it looks for would show only now and then.
