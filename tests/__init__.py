"""Test suite for llm_access.

A package rather than a bare folder, and the ``__init__.py`` files are load-bearing.
Pytest's default import mode is ``prepend``, which derives a test module's importable name
from its filename alone unless the folder is a package. Without these files, the first two
sub-packages that each own a ``test_factory.py`` collide with an "import file mismatch"
error that names neither the cause nor the fix. As a package they are
``tests.<a>.test_factory`` and ``tests.<b>.test_factory``, which cannot clash.

Layout mirrors ``src/llm_access/``: one folder per sub-package, plus ``general/`` for the
repo-wide gates that belong to no sub-package. Run one slice with ``pytest tests/<name>``.
"""
