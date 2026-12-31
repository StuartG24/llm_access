#
# Tests - Who may touch an API key
#

"""Fail when library code reads the Keychain or the environment outside ``keys.py``, or uses a key's value.

It guards against a careless change here, not a deliberate one, and says nothing about other projects' code. Read by
AST, so nothing is imported to check it.
"""

import ast

import pytest

from llm_access._tools.paths import repo_root

PACKAGE = repo_root() / "src" / "llm_access"
MAY_READ_KEYS = {"keys.py"}
MAY_USE_A_VALUE = {"adapters/anthropic_messages.py"}       # the adapters

# Each of these is a way to a key that does not go through `find_key()`; `subprocess` can run the Keychain's command.
READS_KEYS = {"environ", "environb", "getenv", "getenvb", "subprocess", "keyring", "_from_keychain"}


def names_used(tree: ast.Module) -> list[tuple[int, str]]:
    """Each name that *tree* imports, or reaches with a dot, as ``(line, name)``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names = [alias.name for alias in node.names]
            names += [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            found += [(node.lineno, part) for name in names for part in name.split(".")]
    return found


def misuses(rel: str, source: str) -> list[str]:
    """What the module at *rel*, holding *source*, does with keys that it may not, as messages."""
    refused = (set() if rel in MAY_READ_KEYS else READS_KEYS) | (set() if rel in MAY_USE_A_VALUE else {"value"})
    return [f"{rel}:{line} uses {name}" for line, name in names_used(ast.parse(source)) if name in refused]


@pytest.mark.req("SEC-04")
def test_78_only_keys_py_reads_keys():
    """No library module but `keys.py` reads the Keychain or the environment, and none uses a key's `value`."""
    modules = {path.relative_to(PACKAGE).as_posix(): path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py")}
    library = {rel: source for rel, source in modules.items() if not rel.startswith("_tools/")}
    assert misuses("another.py", library["keys.py"]), "the check no longer sees how keys.py reads a key"
    offenders = [message for rel, source in library.items() for message in misuses(rel, source)]
    assert not offenders, "only keys.py may read keys, and only the adapters may use a value:\n" + "\n".join(offenders)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `ast.parse(source)` — the code as a tree of its parts, without running it.
#   `key.value` becomes an `Attribute` whose `attr` is `"value"`, so a comment or a text that only mentions `environ`
#   is not mistaken for a use of it, as a search of the file's text would.
#
# It goes by the name alone.
#   Any `.value` counts, whoever's it is: stricter than the rule, but the library has no other so far.
