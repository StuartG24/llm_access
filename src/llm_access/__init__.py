"""llm_access — One registry of language models and one way to call them, for any Python project

Its public functions are imported here, so callers write ``from llm_access import model_registry``
rather than reaching into submodules.
"""

from importlib.metadata import version

from llm_access.aliases.model_aliases import AliasRefused, model_aliases
from llm_access.models.registry import model_registry
from llm_access.reply import CallError, ModelCheck, Reply

# Read the version from installed metadata rather than hardcoding it, so pyproject.toml stays
# the single source of truth. The argument is the DISTRIBUTION name (llm-access), not the
# import name — importlib.metadata looks up installed distributions, not modules.
__version__ = version("llm-access")

# Publish the calls
__all__ = ["AliasRefused", "CallError", "ModelCheck", "Reply", "__version__", "model_aliases", "model_registry"]
