"""Internal development utilities — not part of the public llm_access API.

Deliberately private (the leading underscore): these are for use from notebooks and the
occasional script during development, and carry no stability promise. Nothing here is
re-exported from ``llm_access/__init__.py``, so ``from llm_access import ...`` will never
reach them.

Import the specific tool you want rather than adding re-exports here::

    from llm_access._tools.custom_logging import setup_logging  # one-call logging setup
    from llm_access._tools.paths import repo_root               # find the repo root from a notebook
"""
