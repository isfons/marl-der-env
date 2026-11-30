"""Multi-agent DER environment (environment semantics v8)."""

from importlib.metadata import version

from marl_der_env.config import load_config, select_prosumers
from marl_der_env.environment import ACTION_COLUMNS, DERMultiAgentEnv

__version__ = version("marl-der-env")
__all__ = [
    "ACTION_COLUMNS",
    "DERMultiAgentEnv",
    "__version__",
    "load_config",
    "select_prosumers",
]
