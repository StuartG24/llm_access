#
# Tests - The Anthropic adapter, with the real Anthropic
#

"""Anthropic itself still takes what the adapter sends and answers as it expects (CALL-01, CALL-06, REG-09, SEC-06).

.. warning:: Test 93 makes a paid call to each model on ``anthropic_direct``, on the account of the key it finds. Each
   writes at most 1,000 tokens, so at most 4 US cents for Fable 5.2, the dearest, and about 10 for all six. Run it
   after adding a model or updating the ``anthropic`` package:
   ``uv run pytest --live tests/adapters/test_anthropic_messages_live.py``.
"""

import traceback
import warnings

import pytest

from llm_access import CallError, model_registry

pytestmark = pytest.mark.live


def in_words(error: CallError) -> str:
    """What went wrong, and, where an answer came that our code could not read, the lines of code that failed."""
    if error.details is None or error.details.kind != "unreadable_answer":
        return str(error)                                 # the maker's own reason, which the code would add nothing to
    return f"{error}\n{''.join(traceback.format_exception(error.__cause__))}"


@pytest.mark.req("CALL-01", "SEC-06")
def test_93_a_real_reply_is_read():
    """Each model we call directly gives a finished reply, with its name, text and tokens, and no warning quotes it."""
    registry = model_registry()
    models = [model for model in registry.models.values() if "anthropic_direct" in model.routes]
    assert models
    wrong = []
    for model in models:                                  # one that fails must not hide the rest
        with warnings.catch_warnings(record=True) as shown:
            warnings.simplefilter("always")
            try:
                reply = registry._call_model(model.name, route="anthropic_direct", user_message="Say hello.",
                                             system_message="Be brief.", max_output_tokens=1000,
                                             effort="low" if "low" in model.effort else None)
                if not (reply.metrics.tokens_in and reply.metrics.tokens_out):
                    wrong.append(f"{model.name}: its reply has no token counts")
            except CallError as error:                    # not finished, empty or from another model, too
                wrong.append(f"{model.name}: {in_words(error)}")
        wrong += [f"{model.name}: {each.message}" for each in shown if "Pydantic serializer" in str(each.message)]
    if wrong:
        pytest.fail("\n".join(wrong), pytrace=False)     # the lines alone, without the code that led to them


@pytest.mark.req("CALL-06", "REG-09")
def test_99_anthropic_agrees_with_the_registry():
    """Anthropic gives the registry's version and effort levels for each model called, and will retire none. Free."""
    registry = model_registry()
    models = [model for model in registry.models.values() if "anthropic_direct" in model.routes]
    assert models
    wrong = []
    for model in models:
        try:
            check = registry._check_model(model.name, route="anthropic_direct")
        except CallError as error:                        # one that fails must not hide the rest
            wrong.append(f"{model.name}: {in_words(error)}")
            continue
        if check.result != "no_change_reported" or check.leaving:
            wrong.append(f"{model.name}: {check.leaving or check.why}")
        listed = (check.raw.get("capabilities") or {}).get("effort")
        if not listed:                                    # so that a listing that changed cannot pass unread
            wrong.append(f"{model.name}: Anthropic's listing no longer says which effort levels it takes")
            continue
        theirs = [level for level, facts in listed.items() if isinstance(facts, dict) and facts.get("supported")]
        ours = (model.effort,) if isinstance(model.effort, str) else model.effort
        if set(theirs) != set(ours):
            wrong.append(f"{model.name}: the registry's effort levels are {', '.join(ours) or 'none'}; "
                         f"Anthropic's are {', '.join(theirs) or 'none'}")
    if wrong:
        pytest.fail("\n".join(wrong), pytrace=False)     # the lines alone, without the code that led to them
