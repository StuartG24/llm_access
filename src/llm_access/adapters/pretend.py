#
# Pretend - the adapter for a model that is not there
#

"""Answer in place of a maker, so that a project can try its code, or test it, for nothing.

An alias uses it by naming the model ``pretend`` by the route ``pretend``. Nothing is sent, no key is needed, and the
reply is the project's own message, sent back: a test chooses the answer by what it sends. Its replies name the model
``pretend``, and ``model_aliases.py`` logs each call as ``PRETEND``, so that none is taken for a real one.
"""

from llm_access.adapters.adapter import Answer, Entry, Request
from llm_access.keys import Key
from llm_access.reply import CallError

MODEL = "pretend"


def send(request: Request, key: Key) -> Answer:
    """Send the user message of *request* back. Its words stand in for the tokens."""
    words = len(request.user_message.split())
    return Answer(text=request.user_message, ended="finished", ended_as="finished", model_id=request.model_id,
                  tokens_in=words, tokens_out=words, raw={MODEL: True})


def look_up(model_id: str, address: str, key: Key) -> Entry:
    """What is published about the pretend model, which never changes.

    Raises:
        CallError: If *model_id* is another, as a maker would for a model it does not have.
    """
    if model_id != MODEL:
        raise CallError(f'Looking up "{model_id}" failed: the only pretend model is "{MODEL}"')
    return Entry(model_id=model_id, version="1", moves_with_model=True, retired=False, leaving=None, raw={MODEL: True})
