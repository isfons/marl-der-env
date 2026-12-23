# MARL-DER simulation environment

A multi-agent environment for simulating residential energy prosumers connected to the electricity grid.

## Install

```sh
pip install "marl-der-env @ git+https://github.com/isfons/marl-der-env@env-v9.0.0"
```

Extras: `[forecast]` for forecaster retraining (`uv run --extra forecast python scripts/data/run_forecast_generation.py`); `[data]` for dataset generation.

## Packages in this repo
|Package|Description|Version|
|-------|-----------|-------|
|interface|Feature engineering: preprocessing environment state and forecasts into observation features.|interface=0.3.0|
|env|Simulation envirionment: dynamic model of a residential energy microgrid of prosumers.|environment semantics=8.0.0|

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
