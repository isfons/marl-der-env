"""The test block is the last complete episodes, and forecasters stop before it."""

import numpy as np
import pandas as pd
import pytest

from marl_der_env.splits import (
    complete_episode_starts,
    development_end_date,
    load_datetime_index,
    num_test_episodes,
)


def test_episode_starts_drop_the_incomplete_tail():
    np.testing.assert_array_equal(complete_episode_starts(10, 3), [0, 3, 6])


@pytest.mark.parametrize(("n_timesteps", "episode_len"), [(10, 0), (2, 3)])
def test_episode_starts_reject_bad_lengths(n_timesteps, episode_len):
    with pytest.raises(ValueError):
        complete_episode_starts(n_timesteps, episode_len)


def test_test_block_rounds_up_and_keeps_a_development_episode():
    assert num_test_episodes(10, 0.15) == 2
    with pytest.raises(ValueError):
        num_test_episodes(2, 0.6)


def test_development_ends_the_hour_before_the_first_test_episode(env_config):
    datetimes = load_datetime_index(env_config)
    episode_len = env_config["scenarios"]["episode_len"]
    starts = complete_episode_starts(len(datetimes), episode_len)
    first_test = int(starts[-num_test_episodes(starts.size, 0.15)])

    end = development_end_date(env_config, 0.15)

    assert end == datetimes[first_test - 1]
    assert end + pd.Timedelta(hours=1) == datetimes[first_test]
    assert first_test % episode_len == 0
