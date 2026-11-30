"""Filesystem path helpers (dependency-free leaf module)."""

import os
from pathlib import Path


def project_root() -> Path:
    """``$MARL_DER_ROOT`` if set, else the working directory."""
    return Path(os.environ.get("MARL_DER_ROOT", ".")).resolve()
