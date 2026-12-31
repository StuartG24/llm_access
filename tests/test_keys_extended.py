#
# Tests - API keys, with the real Keychain
#

"""The Mac's own ``security`` command answers as ``keys.py`` expects (SEC-02). It is asked only for a made-up key."""

from pathlib import Path

import pytest

from llm_access import keys

pytestmark = pytest.mark.extended

NAME = "LLM_ACCESS_MADE_UP_KEY"


@pytest.mark.skipif(not Path(keys.SECURITY).exists(), reason="no Keychain: not a Mac")
@pytest.mark.req("SEC-02")
def test_75_the_real_keychain_has_no_such_key(monkeypatch: pytest.MonkeyPatch):
    """The real Keychain, asked for a key it cannot have, gives the code we take to mean that, so the search goes on."""
    monkeypatch.setenv(NAME, "sk-made-up-in-the-environment")
    assert keys.find_key(NAME).found_in == "environment"
