#
# CLI - command-line entry point
#

"""The ``llm-access`` command. It reads what was typed and hands over: ``alias_setup.py`` does the work.

``main()`` is what both entry points reach: the ``llm-access`` console script declared in
``[project.scripts]``, and ``python -m llm_access`` via ``__main__.py``.

There is deliberately no ``if __name__ == "__main__"`` guard. Each entry point owns its
own path into this module, so the guard would only ever fire for the one invocation
nobody uses — ``python src/llm_access/cli.py``.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from llm_access._tools.custom_logging import setup_logging
from llm_access.aliases.alias_setup import setup_aliases
from llm_access.aliases.model_aliases import USUAL_PLACE

LOG_LEVELS = ("debug", "info", "warning")


def build_parser() -> argparse.ArgumentParser:
    """The commands and options that can be typed, each with its help."""
    parser = argparse.ArgumentParser(prog="llm-access",
                                     description="One registry of language models and one way to call them, "
                                                 "for any Python project")
    parser.add_argument("--log", choices=LOG_LEVELS, default="info",
                        help="log verbosity (default: info)")
    commands = parser.add_subparsers(dest="command", title="commands")
    does = "create this project's aliases file if there is none, then test its aliases: MAKES REAL, PAID CALLS"
    setup = commands.add_parser("setup-aliases", help=does,
                                description=f"{does[0].upper()}{does[1:]}. A real alias that is new or has changed "
                                            "makes one small call to its model, and what it cost is shown. After an "
                                            "upgrade of this package, every real alias does. The others cost nothing.")
    setup.add_argument("path", nargs="?", type=Path,
                       help=f"the aliases file (default: {USUAL_PLACE} in the project's top folder)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the application with the arguments in *argv*, by default the command line's.

    Returns the process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=args.log.upper())
    if args.command == "setup-aliases":
        return setup_aliases(args.path)
    parser.print_help()
    return 0


# ── Technique / Teaching ────────────────────────────────────────────────────────────────
#
# `main(argv=None)` — testable without a subprocess.
#   `parse_args(None)` reads `sys.argv[1:]`, so the console script and `python -m` work
#   unchanged, while a test calls `main(["--log", "info"])` in-process and checks the exit
#   code. Without the parameter a test cannot call `main()` at all: inside pytest, `sys.argv` is
#   pytest's own command line, and argparse exits with code 2 on options it does not know.
#
# `Sequence[str] | None` — the type says what callers may pass.
#   `Sequence` (from `collections.abc`) accepts a list or a tuple; `| None` is the default that
#   means "use the real command line".
#
# `parser.add_subparsers(dest="command")` — commands with arguments of their own, as `uv` has `uv run` and `uv add`.
#   The one typed is then in `args.command`, which is `None` when none was.
#
# `nargs="?"` — an argument that may be left out, which then gives `None`.
