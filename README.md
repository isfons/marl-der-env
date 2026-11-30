# MARL-DER simulation environment

A multi-agent environment for simulating residential energy prosumers connected to the electricity grid.

## Install

```sh
pip install "marl-der-env @ git+https://github.com/isfons/marl-der-env@v8.0.0"
```

Extras: `[forecast]` for forecaster retraining; `[data]` for dataset generation.

## Quick start

Run from the project root, or set `MARL_DER_ROOT` to it:

```python
from marl_der_env import DERMultiAgentEnv, load_config

config = load_config("data/datasets/10_prosumers_diverse/env_config")
env = DERMultiAgentEnv(config, seed=0)
observations, info = env.reset()
observations, rewards, terminated, truncated, info = env.step(
    env.action_space.sample()
)
```

Regenerate the dataset with `python data/run_data_generation.py`.
