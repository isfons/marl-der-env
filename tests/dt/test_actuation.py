"""Edge actuations land in the right action column, merged per (agent, step)."""

import numpy as np
import pytest

from marl_der_env import ACTION_COLUMNS
from marl_der_env.dt.action_aggregator import ActionBuffer
from marl_der_env.dt.runtime import _build_actuator_index, _read_actuation

TH = ACTION_COLUMNS["action_thermal"]
EV = ACTION_COLUMNS["action_ev"]


def make_buffer(hold_last_action: bool = True) -> ActionBuffer:
    return ActionBuffer(
        agent_ids=["a", "b"], action_dim=2, hold_last_action=hold_last_action
    )


def action(thermal: float = 0.0, ev: float = 0.0) -> np.ndarray:
    out = np.zeros(2, np.float32)
    out[TH], out[EV] = thermal, ev
    return out


def test_actuator_index_maps_each_device_to_its_env_column():
    index = _build_actuator_index({
        "Thermostat": ["action_thermal"],
        "EVBattery": ["action_ev"],
    })
    assert index == {
        "Thermostat": ("action_thermal", TH),
        "EVBattery": ("action_ev", EV),
    }


def test_actuator_with_two_actions_is_rejected():
    with pytest.raises(ValueError, match="exactly one action"):
        _build_actuator_index({"Thermostat": ["action_thermal", "action_ev"]})


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.3, 2, 7], (0.3, 2, 7)),  # [action, episode_id, step_id]
        ([0.3], (0.3, None, None)),  # legacy positional
        ({"action_ev": 0.3, "ev_soc": None}, (0.3, None, None)),  # named
        ([None], (None, None, None)),
        ([0.3, None, 7], (None, None, None)),
        ({"ev_soc": 1.0}, (None, None, None)),
        ([0.1, 0.2], (None, None, None)),
    ],
)
def test_read_actuation_accepts_the_wire_forms(values, expected):
    assert _read_actuation(values, "action_ev") == expected


def test_per_device_actuations_merge_into_one_action():
    buffer = make_buffer()
    buffer.set_columns("a", 0, {EV: 0.5})
    buffer.set_columns("a", 0, {TH: -0.25})

    actions, mask = buffer.joint_action(0)

    np.testing.assert_array_equal(actions[0], action(thermal=-0.25, ev=0.5))
    assert mask.tolist() == [True, False]


@pytest.mark.parametrize("column", [-1, 2])
def test_out_of_range_column_is_rejected_and_buffer_unchanged(column):
    buffer = make_buffer()
    with pytest.raises(ValueError, match="out of range"):
        buffer.set_columns("a", 0, {column: 1.0})

    _, mask = buffer.joint_action(0)
    assert not mask.any()


def test_held_action_fills_the_column_an_edge_did_not_send():
    buffer = make_buffer(hold_last_action=True)
    buffer.set_columns("a", 0, {TH: 0.4, EV: 0.6})
    buffer.joint_action(0)  # applied: becomes the held action
    buffer.update(1)

    buffer.set_columns("a", 1, {EV: -0.6})
    actions, mask = buffer.joint_action(1)

    np.testing.assert_array_equal(actions[0], action(thermal=0.4, ev=-0.6))
    assert mask[0]


def test_without_hold_the_missing_column_is_zero():
    buffer = make_buffer(hold_last_action=False)
    buffer.set_columns("a", 0, {TH: 0.4, EV: 0.6})
    buffer.joint_action(0)
    buffer.update(1)

    buffer.set_columns("a", 1, {EV: -0.6})
    actions, _ = buffer.joint_action(1)

    np.testing.assert_array_equal(actions[0], action(ev=-0.6))


def test_agent_without_a_new_action_repeats_the_last_one_marked_stale():
    buffer = make_buffer(hold_last_action=True)
    buffer.set_columns("a", 0, {TH: 0.4, EV: 0.6})
    buffer.joint_action(0)
    buffer.update(1)

    actions, mask = buffer.joint_action(1)

    np.testing.assert_array_equal(actions[0], action(thermal=0.4, ev=0.6))
    assert not mask[0]


def test_expired_actions_are_dropped():
    buffer = make_buffer()
    buffer.set_columns("a", 0, {TH: 0.4, EV: 0.6})
    buffer.update(1)

    _, mask = buffer.joint_action(0)

    assert not mask[0]


def test_wait_complete_needs_every_column_of_every_agent():
    buffer = make_buffer()
    buffer.set_columns("a", 0, {TH: 0.0, EV: 0.0})
    buffer.set_columns("b", 0, {TH: 0.0})
    assert not buffer.wait_complete(0, timeout=0.01)

    buffer.set_columns("b", 0, {EV: 0.0})
    assert buffer.wait_complete(0, timeout=0.01)
