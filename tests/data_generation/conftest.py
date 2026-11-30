"""Make the ``generator`` package under ``data/`` importable."""

import sys

from marl_der_env.paths import project_root

DATA_DIR = str(project_root() / "data")
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)
