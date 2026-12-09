"""Manual check of a digital-twin run: one episode, consecutive UTC hours, no jumps.

Run from the repository root: ``python -m scripts.dt.check``.
"""

from datetime import datetime, timedelta
from itertools import pairwise

from marl_der_env.config import load_config
from marl_der_env.dt.comms import load_edge_targets
from marl_der_env.dt.runtime import DigitalTwinRuntime
from scripts.dt.run_simulator import configure_edge_mapping

ENV_CONFIG = "data/datasets/10_prosumers_diverse/env_config_dt"
STEPS = 47


def clock_to_utc(clock: dict[str, float]) -> datetime:
    """UTC time of the step a ``Clock`` reading describes (local fields + utc_offset)."""
    local = datetime(*(int(clock[k]) for k in ("year", "month", "day", "hour")))
    return local - timedelta(hours=float(clock["utc_offset"]))


def main() -> None:
    cfg = load_config(ENV_CONFIG)
    configure_edge_mapping(cfg, load_edge_targets(cfg["data"]["prosumers"]))
    rt = DigitalTwinRuntime(cfg)
    m, _ = rt.reset(seed=0)
    a = rt.agent_ids[0]
    times, temps, episodes = [], [], []
    for _ in range(STEPS):
        clock = {k: float(v[0]) for k, v in m[a]["Clock"].items()}
        times.append(clock_to_utc(clock))
        temps.append(float(m[a]["Thermostat"]["indoor_temp"][0]))
        episodes.append(rt.episode_id)
        m, _, _, _ = rt.advance_one_simulation_step()
    assert all(b - a_ == timedelta(hours=1) for a_, b in pairwise(times)), times
    assert len(set(episodes)) == 1
    print("max |dT| per step:", max(abs(b - a_) for a_, b in pairwise(temps)))


if __name__ == "__main__":
    main()
