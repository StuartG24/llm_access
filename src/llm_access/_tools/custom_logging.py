#
# Tools - Custom logging
#

"""Custom application logging, for use in ``.py`` modules and notebooks alike.

Per module, the usual pattern::

    import logging
    log = logging.getLogger(__name__)

Call ``setup_logging()`` once at an entry point — the CLI ``main()`` or the first cell of
a notebook. Levels are DEBUG (default), INFO, WARNING.

To raise or lower one noisy module without touching the global call::

    logging.getLogger("llm_access.some.module").setLevel(logging.DEBUG)
"""

import logging
import sys


def setup_logging(*, level: int | str = "DEBUG") -> None:
    # Attach ONE handler to the root logger (→ stdout), set the format, and pin the root
    # threshold at WARNING so third-party libraries stay quiet. force=True clears any
    # handlers already installed, so re-running a notebook cell won't stack duplicates.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(name)s.%(funcName)s.line_%(lineno)d - %(message)s",
        stream=sys.stdout,
        force=True,
    )

    # Raise only the app's own loggers; third-party libraries stay at the root WARNING
    # default. Each module logs via getLogger(__name__), so setting the level on the
    # common ancestors is enough and inheritance does the rest:
    #   "llm_access" → every llm_access.* module
    #   "__main__"   → entry points run as a script or notebook
    for name in ("llm_access", "__main__"):
        logging.getLogger(name).setLevel(level)
