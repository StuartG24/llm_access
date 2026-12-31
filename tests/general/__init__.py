"""Repo-wide gates — checks that belong to no single sub-package.

Linting and type-checking run over the whole tree, so they live here rather than beside any
one sub-package's tests. Run them alone with ``pytest tests/general``.
"""
