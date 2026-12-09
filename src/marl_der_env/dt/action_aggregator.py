"""Action buffer for storing and retrieving actions for multiple agents in a MARL environment."""

import logging
import threading
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# TODO: reconsider action representation according to what Edge expects.
@dataclass
class IndividualAction:
    agent_id: str
    action: NDArray
    step_id: int
    filled: set[int] = field(default_factory=set)
    policy_version: str | None = None


class ActionBuffer:
    def __init__(
        self,
        agent_ids: list[str],
        action_dim: int,
        default_action: NDArray | None = None,
        hold_last_action: bool = True,
    ) -> None:
        self.agent_ids = agent_ids
        self.action_dim = action_dim
        self.hold_last_action = hold_last_action
        self.default_action = (
            default_action if default_action is not None else np.zeros(action_dim)
        )
        self._actions: dict[str, list[IndividualAction]] = {
            agent_id: [] for agent_id in agent_ids
        }
        self._last_actions: dict[str, NDArray] = {}
        self._lock = threading.Lock()
        self._complete = threading.Condition(self._lock)

    def get_action(self, agent_id: str, step: int) -> tuple[NDArray, bool]:
        """Return the action of ``agent_id`` for ``step`` and whether it is fresh.

        Without a queued action for ``step``, the last applied action is repeated
        (``hold_last_action``) or the default action is used, marked not fresh.
        """
        queued = next(
            (a.action for a in self._actions.get(agent_id, []) if a.step_id == step),
            None,
        )
        if queued is None:
            if self.hold_last_action:
                return self._last_actions.get(agent_id, self.default_action), False
            return self.default_action, False
        self._last_actions[agent_id] = queued
        return queued, True

    def joint_action(self, step: int) -> tuple[NDArray, NDArray]:
        """Return action matrix expected by DERMultiAgentEnv."""
        action_matrix = np.zeros(
            (len(self.agent_ids), self.action_dim), dtype=np.float32
        )
        action_mask = np.zeros((len(self.agent_ids),), dtype=bool)
        with self._lock:
            for i, agent_id in enumerate(self.agent_ids):
                action, is_fresh = self.get_action(agent_id, step)
                action_matrix[i] = action
                action_mask[i] = is_fresh
        return action_matrix, action_mask

    def clear(self) -> None:
        """Remove actions from buffer on environment reset."""
        with self._lock:
            for agent_id in self.agent_ids:
                self._actions[agent_id] = []
            self._last_actions.clear()

    def update(self, step: int) -> None:
        """Remove actions that have expired."""
        with self._lock:
            for agent_id in self.agent_ids:
                self._actions[agent_id] = [
                    action
                    for action in self._actions[agent_id]
                    if action.step_id >= step
                ]

    def set_columns(
        self, agent_id: str, step: int, columns: dict[int, float]
    ) -> NDArray:
        """
        Validate incoming information and update one action per (agent, step),
        one column at a time.
        """
        bad = [c for c in columns if not 0 <= c < self.action_dim]
        if bad:
            error_msg = f"Action columns out of range [0, {self.action_dim}): {bad}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        with self._lock:
            queue = self._actions[agent_id]
            queued = next((a for a in queue if a.step_id == step), None)
            if queued is None:
                base = (
                    self._last_actions.get(agent_id, self.default_action)
                    if self.hold_last_action
                    else self.default_action
                )
                queued = IndividualAction(
                    agent_id, np.array(base, dtype=np.float32), step
                )
                queue.append(queued)
            for column, value in columns.items():
                queued.action[column] = value
            queued.filled.update(columns)
            self._complete.notify_all()
            return queued.action.copy()

    def wait_complete(self, step: int, timeout: float) -> bool:
        """Block until all agents have submitted actions for the given step, or until timeout is reached.
        NOTE: do not call while holding the runtime _step_lock, as this will cause a deadlock."""
        with self._lock:
            return self._complete.wait_for(
                lambda: all(
                    any(
                        a.step_id == step and len(a.filled) == self.action_dim
                        for a in self._actions[agent_id]
                    )
                    for agent_id in self.agent_ids
                ),
                timeout=timeout,
            )
