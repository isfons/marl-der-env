"""Episode grid and held-out test block of a dataset.

Episodes are complete, non-overlapping blocks of ``episode_len`` hours. The last
``ceil(test_fraction * n_episodes)`` of them form the test block. Forecasters must
not train on it, so the forecast file and the training split both use this module.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from marl_der_env.paths import project_root


def load_datetime_index(env_config: dict) -> pd.DatetimeIndex:
    """Load the pricing datetime index used to define episodes, within the configured dates."""
    root_dir = Path(env_config["root_dir"])
    if not root_dir.is_absolute():
        root_dir = project_root() / root_dir
    pricing_path = root_dir / env_config["data"]["pricing"]
    pricing = pd.read_csv(pricing_path, usecols=["datetime"])
    datetimes = pd.DatetimeIndex(pd.to_datetime(pricing["datetime"]))

    start = pd.Timestamp(env_config["scenarios"]["start_date"])
    end = pd.Timestamp(env_config["scenarios"]["end_date"])
    if datetimes.tz is not None and start.tzinfo is None:
        start = start.tz_localize(datetimes.tz)
        end = end.tz_localize(datetimes.tz)

    datetimes = datetimes[(datetimes >= start) & (datetimes <= end)]
    if datetimes.empty:
        raise ValueError("No pricing datetimes found within configured date range.")
    return datetimes


def complete_episode_starts(n_timesteps: int, episode_len: int) -> np.ndarray:
    """Return the starts of complete non-overlapping episodes."""
    if episode_len <= 0:
        raise ValueError("episode_len must be positive.")
    if n_timesteps < episode_len:
        raise ValueError(
            f"Data length ({n_timesteps}) must be >= episode_len ({episode_len})."
        )
    return np.arange(0, n_timesteps - episode_len + 1, episode_len, dtype=np.int64)


def num_test_episodes(n_episodes: int, test_fraction: float) -> int:
    """Return the number of final complete episodes held out as the test block."""
    n_test = math.ceil(test_fraction * n_episodes)
    if n_test >= n_episodes:
        raise ValueError("test_fraction leaves no development episodes.")
    return n_test


def development_end_date(env_config: dict, test_fraction: float = 0.15) -> pd.Timestamp:
    """Return the last hour before the held-out test block.

    Forecasters must not train on later hours. It needs no environment, so it can
    be called before the forecast file exists.
    """
    datetimes = load_datetime_index(env_config)
    episode_starts = complete_episode_starts(
        len(datetimes), int(env_config["scenarios"]["episode_len"])
    )
    n_test = num_test_episodes(episode_starts.size, test_fraction)
    return datetimes[int(episode_starts[-n_test]) - 1]
