import sys
from itertools import pairwise

from marl_der_env.config import load_config
from marl_der_env.dt.comms import load_edge_targets
from marl_der_env.dt.runtime import DigitalTwinRuntime
from scripts.dt.run_simulator import configure_edge_mapping

sys.path.insert(
    0, "/home/equipo/projects/hp2cdt/deployments/marl-energy/funcs/forecasting"
)
from sim_time import clock_to_sim_hour

cfg = load_config("data/datasets/10_prosumers_diverse/env_config_dt")
configure_edge_mapping(cfg, load_edge_targets(cfg["data"]["prosumers"]))
rt = DigitalTwinRuntime(cfg)
m, _ = rt.reset(seed=0)
a = rt.agent_ids[0]
hours, temps, episodes = [], [], []
for _ in range(47):
    hours.append(clock_to_sim_hour({k: float(v[0]) for k, v in m[a]["Clock"].items()}))
    temps.append(float(m[a]["Thermostat"]["indoor_temp"][0]))
    episodes.append(rt.episode_id)
    m, term, trunc, _ = rt.advance_one_simulation_step()
assert all(b - a_ == 1 for a_, b in pairwise(hours)), hours
assert len(set(episodes)) == 1
print("max |dT| per step:", max(abs(b - a_) for a_, b in pairwise(temps)))
