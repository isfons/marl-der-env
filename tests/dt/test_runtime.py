"""The digital-twin runtime against the dataset's own house setups.

Actuations an edge sends for its house must reach ``env.advance_one_simulation_step``
in that house's row, and the readings the runtime sends must carry every sensor
sub-label an edge declares.
"""

import json
from copy import deepcopy
from datetime import datetime, timedelta
from itertools import pairwise

import numpy as np
import pytest

from marl_der_env import ACTION_COLUMNS, load_config
from marl_der_env.dt.comms import load_edge_targets
from marl_der_env.dt.messages import SimEdgeMessage
from marl_der_env.dt.runtime import DigitalTwinRuntime

ENV_CONFIG_DT = "data/datasets/10_prosumers_diverse/env_config_dt"
TH = ACTION_COLUMNS["action_thermal"]
EV = ACTION_COLUMNS["action_ev"]
AGENT = 3


@pytest.fixture(scope="module")
def dt_config() -> dict:
    config = load_config(ENV_CONFIG_DT)
    targets = load_edge_targets(config["data"]["prosumers"])
    config["dt"]["edges"] = [{"prosumer_id": t.label, "edge": t.label} for t in targets]
    return config


@pytest.fixture
def runtime(dt_config) -> DigitalTwinRuntime:
    rt = DigitalTwinRuntime(deepcopy(dt_config))
    rt.reset(seed=0)
    return rt


def actuation(
    rt: DigitalTwinRuntime, device: str, values: list, tag: dict | None = None
) -> SimEdgeMessage:
    edge = rt.agent2edge_map[rt.agent_ids[AGENT]]
    return SimEdgeMessage.build("actuation", edge, {device: values}, tag=tag)


def step_tag(episode: int, step: int) -> dict:
    return {"episode_id": episode, "step_id": step}


def clock_to_utc(clock: dict) -> datetime:
    local = datetime(*(int(clock[k]) for k in ("year", "month", "day", "hour")))
    return local - timedelta(hours=float(clock["utc_offset"]))


def test_readings_carry_every_sensor_sub_label_of_each_edge(dt_config, runtime):
    measurements, _ = runtime.reset(seed=0)
    for agent in runtime.agent_ids:
        path = f"{dt_config['data']['prosumers']}/{runtime.agent2edge_map[agent]}.json"
        with open(path, encoding="utf-8") as f:
            devices = json.load(f)["devices"]
        for device in devices:
            if device["label"] == "RLInfo":
                continue
            labels = device["properties"]["sub-labels"]
            sensors = {s for s in labels if not s.startswith("action_")}
            sent = measurements[agent].get(device["label"], {})
            assert sensors <= set(sent), (agent, device["label"], sensors - set(sent))


def test_per_device_actuations_reach_the_env_as_one_action(runtime):
    episode, step = runtime.episode_id, runtime.sim_step
    tag = step_tag(episode, step)
    runtime.submit_action(actuation(runtime, "EVBattery", [0.5], tag))
    runtime.submit_action(actuation(runtime, "Thermostat", [-0.25], tag))

    runtime.advance_one_simulation_step()

    applied = runtime.env.actions_norm[AGENT, step]
    assert applied[TH] == pytest.approx(-0.25)
    assert applied[EV] == pytest.approx(0.5)
    expected_mask = np.zeros(runtime.env.num_prosumers, bool)
    expected_mask[AGENT] = True
    np.testing.assert_array_equal(runtime._last_action_mask, expected_mask)


@pytest.mark.parametrize("lag", [(0, -1), (-1, 0)], ids=["old_step", "old_episode"])
def test_stale_actuation_is_dropped_and_counted(runtime, lag):
    episode = runtime.episode_id + lag[0]
    step = runtime.sim_step + lag[1]

    result = runtime.submit_action(
        actuation(runtime, "EVBattery", [0.5], step_tag(episode, step))
    )
    runtime.advance_one_simulation_step()

    assert result is None
    assert runtime.get_stats()["stale_actions"] == 1
    assert not runtime._last_action_mask[AGENT]


@pytest.mark.parametrize(
    "tag",
    [None, {"episode_id": None, "step_id": None}],
    ids=["no_tag", "null_ids"],
)
def test_actuation_without_ids_is_stamped_with_the_current_step(runtime, tag):
    step = runtime.sim_step

    result = runtime.submit_action(actuation(runtime, "Thermostat", [0.3], tag))
    runtime.advance_one_simulation_step()

    assert result is not None
    assert runtime.env.actions_norm[AGENT, step, TH] == pytest.approx(0.3)


def test_step_messages_carry_the_tag_and_full_rl_info(runtime):
    measurements, _ = runtime.reset(seed=0)

    messages = runtime.build_step_messages(measurements, None, False, False)

    assert len(messages) == 2 * len(runtime.agent_ids)
    expected_tag = step_tag(runtime.episode_id, runtime.sim_step)
    assert all(m.to_dict()["tag"] == expected_tag for m in messages)
    for rl_message in messages[1::2]:
        assert set(rl_message.values["RLInfo"]) == {
            "episode_id",
            "step_id",
            "parent_step",
            "terminated",
            "truncated",
            "is_action_fresh",
        }


def test_unknown_edge_is_rejected(runtime):
    message = SimEdgeMessage.build("actuation", "house99", {"EVBattery": [0.5]})
    with pytest.raises(ValueError, match="house99"):
        runtime.submit_action(message)


def test_clock_hours_are_consecutive_across_a_clock_change(runtime):
    env = runtime.env
    local = env._local_time_index
    offsets = local.tz_localize(None) - local.tz_convert("UTC").tz_localize(None)
    change = int(np.flatnonzero(np.diff(offsets.total_seconds()))[0]) + 1
    start = int(env.valid_episode_starts[env.valid_episode_starts < change][-1])
    env.reset(seed=0, options={"episode_start": start})

    times, utc_offsets = [], set()
    for _ in range(env.episode_len - 1):
        clock = {k: float(v[0]) for k, v in env.get_readings().items()}
        times.append(clock_to_utc(clock))
        utc_offsets.add(clock["utc_offset"])
        env.advance_one_simulation_step(None)

    assert utc_offsets == {0.0, 1.0}
    assert all(b - a == timedelta(hours=1) for a, b in pairwise(times)), times
