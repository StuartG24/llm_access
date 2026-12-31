#
# Tests - Import boundaries
#

"""Fail when library code imports ``llm_access._tools``, which holds development utilities only.

``_tools`` may import the library, never the reverse. The command-line entry point, ``cli.py`` and
``__main__.py``, is not library code and may use ``_tools``. Read by AST, so nothing is imported to check it.
"""

import ast

import pytest

from llm_access._tools.paths import repo_root

PACKAGE = repo_root() / "src" / "llm_access"
ALLOWED = {"cli.py", "__main__.py"}


def tools_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Each import in *tree* that reaches ``llm_access._tools``, absolute or relative, as ``(line, module)``."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:  # `from llm_access import _tools` names it here
            names = [node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.ImportFrom):  # relative: `from ._tools import x`, `from . import _tools`
            names = [f".{node.module}"] if node.module else [f".{alias.name}" for alias in node.names]
        else:
            continue
        hits = [name for name in names if name == "llm_access._tools" or name.startswith("llm_access._tools.")
                or name == "._tools" or name.startswith("._tools.")]
        found += [(node.lineno, hits[0])] if hits else []  # one line per statement
    return found


@pytest.mark.req("DEV-03")
def test_11_the_library_never_imports_tools():
    """No module under `src/llm_access` outside `_tools/`, `cli.py` and `__main__.py` imports `llm_access._tools`."""
    checked, offenders = 0, []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel.startswith("_tools/") or rel in ALLOWED:
            continue
        checked += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders += [f"{rel}:{line} imports {name}" for line, name in tools_imports(tree)]
    assert checked >= 1, f"no library module found under {PACKAGE}: the check would pass having read nothing"
    assert not offenders, "library code imports _tools:\n" + "\n".join(offenders)


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# Why a gate, when the rule is already written down.
#   The architecture doc says library code must not import `_tools`; nothing stopped it. A
#   library module that imports a development utility drags it into every caller, and the
#   catalogue or logging set-up starts running inside code that should only be handed paths.
#
# `ast.walk` rather than `tree.body`.
#   `walk` visits every node, so an import inside a function body is caught as well as one at
#   the top of the file. `tree.body` holds only the top-level statements.
#
# Relative imports — `node.level`.
#   `from ._tools.paths import repo_root` has `level == 1` and `module == "_tools.paths"`;
#   `from . import _tools` has `module is None` and the name in `node.names`. The absolute
#   `from llm_access import _tools` is the same trap: `module` is the package, and `_tools` is
#   only in `node.names`, so each imported name is checked as `<module>.<name>`. An earlier
#   version of this gate checked `module` alone, so all three slipped past it.
#
# The floor — `checked >= 1`.
#   A path mistake (`PACKAGE` pointing at a folder that is not there) makes `rglob` find nothing
#   and the loop never runs: no offenders, so the gate passes having read nothing. The package's
#   own `__init__.py` is always a library module, so at least one must be checked.
