"""Shared fixtures: the paper's environment, built from its real data."""

from copy import deepcopy

import numpy as np
import pytest

from marl_der_env import DERMultiAgentEnv, load_config, select_prosumers

ENV_CONFIG = "data/datasets/10_prosumers_diverse/env_config"


@pytest.fixture
def env_config() -> dict:
    """A fresh copy of the paper's environment configuration."""
    return load_config(ENV_CONFIG)


@pytest.fixture
def make_env(env_config):
    """Build an env of some houses, reset at a fixed week and seed.

    ``shield`` sets ``safety.ev_mobility_shield``; ``None`` keeps the paper config.
    """

    def make(prosumers=None, seed=0, week=1, shield=None) -> DERMultiAgentEnv:
        config = deepcopy(env_config)
        if prosumers is not None:
            config = select_prosumers(config, prosumers)
        if shield is not None:
            config.setdefault("safety", {})["ev_mobility_shield"] = shield
        env = DERMultiAgentEnv(config, seed=seed)
        start = int(env.valid_episode_starts[week])
        env.reset(seed=seed, options={"episode_start": start})
        return env

    return make


@pytest.fixture
def random_actions():
    """Uniform internal actions ``[thermal, battery]`` for every step of an episode."""

    def draw(env, seed=0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        shape = (env.episode_len, env.num_prosumers, 2)
        return rng.uniform(-1, 1, shape).astype(np.float32)

    return draw
