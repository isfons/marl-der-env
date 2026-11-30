"""Interface between HP2C-DT project and base Gymnasium environment."""

import logging
from collections import Counter
from copy import copy
from threading import Lock, RLock

import pandas as pd
from numpy.typing import NDArray

from marl_der_env import ACTION_COLUMNS, DERMultiAgentEnv
from marl_der_env.constants import ACTUATION_WIRE_LEN
from marl_der_env.dt.action_aggregator import ActionBuffer
from marl_der_env.dt.messages import SimEdgeMessage, iso_now

Measurements = dict[
    str, dict[str, dict[str, NDArray]]
]  # agent -> device -> label -> value

logger = logging.getLogger(__name__)


class DigitalTwinRuntime:
    """
    Runtime interface for the HP2C-DT project, managing the environment and communication with edges.

    Attributes
    ----------
        env (DERMultiAgentEnv): The multi-agent environment instance.
        agent_ids (list[str]): List of agent identifiers in the environment.
        agent2edge_map (dict[str, str]): Mapping from agent IDs to edge labels.
        edge2agent_map (dict[str, str]): Mapping from edge labels to agent IDs.
        action_buffer (ActionBuffer): Buffer for aggregating actions from agents.
        measure_interval_seconds (float): Time interval in seconds for sending measurements.
        hold_last_action (bool): Whether to hold the last action when no new action is received.
        actuator_index (dict[str, int]): Mapping of actuator labels to their indices in the action vector.
        _measurement_lock (Lock): Lock for thread-safe access to measurements.
        _latest_measurements (list[SimEdgeMessage]): Cached latest measurements from the environment.
        _last_action_mask (NDArray | None): Mask indicating which agents have fresh actions.
        stats (Counter[str]): Loss counters; ``stale_actions`` counts actuations dropped
            because their echoed (episode, step) is not the current one.
    """

    def __init__(self, config: dict):
        dt_config = config.get("dt", {})
        self.hold_last_action = dt_config.get("hold_last_action", True)

        self.env = DERMultiAgentEnv(config)
        self.actuator_index = _build_actuator_index(self.env.action_space_schema)
        self.agent_ids = self.env.prosumer_ids
        edges_by_agent = {
            edge["prosumer_id"]: edge["edge"] for edge in dt_config.get("edges", [])
        }
        missing = sorted(set(self.agent_ids) - set(edges_by_agent))
        if missing:
            raise ValueError(f"Missing edge mapping for agents: {missing}")
        self.agent2edge_map = edges_by_agent
        self.edge2agent_map = {
            edge: agent for agent, edge in self.agent2edge_map.items()
        }

        self.action_buffer = ActionBuffer(
            agent_ids=self.agent_ids,
            action_dim=self.env.num_actions,
            hold_last_action=self.hold_last_action,
            default_action=None,
        )
        self._measurement_lock = Lock()
        self._step_lock = RLock()
        self.episode_id = 0
        self._latest_measurements: list[SimEdgeMessage] = []
        self._last_action_mask: NDArray | None = None
        self.stats: Counter[str] = Counter()

    @property
    def simulation_time(self) -> str:
        """Return the current simulation timestamp."""
        timestamp = pd.Timestamp(self.env.datetime[self.env.current_step_global])
        return timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    @property
    def sim_step(self) -> int:
        """Return the current simulation step."""
        with self._step_lock:
            return self.env.current_step

    def submit_action(self, message: SimEdgeMessage) -> NDArray | None:
        """Convert an incoming SimEdgeMessage into a IndividualAction and submit it."""
        agent_id = self.edge2agent_map.get(message.edge)
        if agent_id is None:
            raise ValueError(f"No agent assigned to edge label {message.edge}")
        columns, stamps = {}, set()
        for device, values in message.values.items():
            entry = self.actuator_index.get(device)
            if entry is None:
                logger.warning(
                    "[runtime] unknown actuator %s from %s", device, message.edge
                )
                continue
            action_name, column = entry
            value, episode, step = _read_actuation(values, action_name)
            if value is None:
                continue
            columns[column] = value
            stamps.add((episode, step))

        if not columns:
            return None
        if len(stamps) != 1:
            logger.warning(
                "[runtime] received multiple episode/step stamps from %s: %s",
                message.edge,
                stamps,
            )
            return None

        ((episode, step),) = stamps
        with self._step_lock:
            current = (self.episode_id, self.env.current_step)
            if episode is None:
                episode, step = current
            if (episode, step) != current:
                logger.debug(
                    "[runtime] received action for episode %s step %s, "
                    "but current episode is %s step %s",
                    episode,
                    step,
                    *current,
                )
                self.stats["stale_actions"] += 1
                return None
            return self.action_buffer.set_columns(agent_id, step, columns)

    def advance_one_simulation_step(
        self,
    ) -> tuple[Measurements, bool, bool, dict]:
        """Advance the environment once using the available actions.

        Returns the readings after the step, the termination and truncation flags,
        and the step info.
        """
        with self._step_lock:
            joint_action, action_mask = self.action_buffer.joint_action(
                self.env.current_step
            )
            self._last_action_mask = action_mask
            _, terminated, truncated, info = self.env.advance_one_simulation_step(
                joint_action, action_mask
            )
            measurements = self._get_measurements()
            self.action_buffer.update(self.env.current_step)
        return measurements, terminated, truncated, info

    def build_step_messages(
        self,
        measurements: Measurements,
        parent_step: int | None,
        terminated: bool,
        truncated: bool,
    ) -> list[SimEdgeMessage]:
        """Return two messages per agent (sensor and RL info), and cache them for resends.
        Values returned in send order, that is, sensor message first, then RL info."""
        is_action_fresh = self._last_action_mask
        timestamp = iso_now()
        messages = []
        for i, agent_id in enumerate(self.agent_ids):
            edge = self.agent2edge_map[agent_id]
            rl_info = {
                "episode_id": self.episode_id,
                "step_id": self.env.current_step,
                "parent_step": parent_step,
                "terminated": terminated,
                "truncated": truncated,
                "is_action_fresh": True
                if is_action_fresh is None
                else bool(is_action_fresh[i]),
            }
            messages.append(
                SimEdgeMessage.build(
                    "measurement", edge, measurements[agent_id], timestamp
                )
            )
            messages.append(
                SimEdgeMessage.build(
                    "measurement", edge, {"RLInfo": rl_info}, timestamp
                )
            )
        with self._measurement_lock:
            self._latest_measurements = messages
        return messages

    def _get_measurements(self) -> Measurements:
        """Return each agent's current readings, grouped by device."""
        raw = self.env.get_readings()
        measurements = {}
        schema = self.env.measurements_schema
        for idx, agent_id in enumerate(self.agent_ids):
            values = {}
            for device, labels in schema.items():
                values[device] = {}
                for label in labels:
                    if label in raw:
                        values[device][label] = raw[label][idx : idx + 1]
            measurements[agent_id] = values
        return measurements

    def get_stats(self) -> dict[str, int]:
        """Return a snapshot of the runtime loss counters."""
        with self._step_lock:
            return dict(self.stats)

    def get_latest_measurements(self) -> list[SimEdgeMessage]:
        with self._measurement_lock:
            measurements = copy(self._latest_measurements)
        return measurements

    def reset(self, seed: int | None = None) -> tuple[Measurements, dict]:
        """Reset the environment and clear the action buffer; return the readings."""
        with self._step_lock:
            self.episode_id += 1
            self.env.reset(seed=seed)
            self.action_buffer.clear()
            measurements = self._get_measurements()
            self._last_action_mask = None
        return measurements, {}

    def wait_for_actions(self, timeout: float) -> bool:
        """Wait until every agent's action for the current step is complete."""
        return self.action_buffer.wait_complete(self.sim_step, timeout)


def _read_actuation(
    values: list | dict, action_name: str
) -> tuple[float | None, int | None, int | None]:
    """Return ``(action, episode_id, step_id)`` from one actuator's wire values.

    Accepted forms:

    - ``[action, episode_id, step_id]`` (``ACTUATION_WIRE_LEN`` values): the edge echoes
      the step it acted on, so stale actions can be dropped.
    - ``[action]``: legacy edge without ids; the caller stamps the current step.
    - ``{action_name: action, ...}``: named form, also without ids.

    The ids are ``None`` when the edge did not send them; the action is ``None`` when
    no usable value is present.
    """
    if isinstance(values, dict):
        value = values.get(action_name)
        return (None if value is None else float(value)), None, None
    if (
        isinstance(values, list)
        and len(values) == ACTUATION_WIRE_LEN
        and None not in values
    ):
        return float(values[0]), int(values[1]), int(values[2])
    if isinstance(values, list) and len(values) == 1 and values[0] is not None:
        return float(values[0]), None, None
    return None, None, None


def _build_actuator_index(
    action_space_schema: dict[str, list[str]],
) -> dict[str, tuple[str, int]]:
    """Map each actuator device to its action name and environment column."""
    index = {}
    for device, actions in action_space_schema.items():
        if len(actions) != 1:
            raise ValueError(
                f"Actuator {device} must have exactly one action, got {actions}"
            )
        index[device] = (actions[0], ACTION_COLUMNS[actions[0]])
    return index
