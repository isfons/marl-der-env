"""TimeManager class to advance simulation time independently of agent-environment interaction."""

import logging
import threading
import time
from collections import Counter
from collections.abc import Callable
from typing import Literal

logger = logging.getLogger(__name__)


class TimeManager:
    """
    Simulation time manager.

    Attributes
    ----------
        env_step_fcn (callable): Function to advance the environment by one step.
        env_reset_fcn (callable): Function to reset the environment.
        control_interval_seconds (float): Frequency to execute control actions and advance
         the environment simulation clock, in seconds.
        time_scale (float): Simulation time to wall time ratio.
        steps_done (int): Number of steps completed in the simulation.
        max_steps (int): Maximum number of steps to run the simulation.
        is_alive (bool): Whether the background thread is alive.
        regime (str): Mode of operation, either "synchronous" or "asynchronous".
        action_timeout_seconds (float): Maximum time to wait for an action from the agent, in seconds.
        action_wait_fcn (callable): Function to wait for an action from the agent.
        stats (Counter[str]): Loss counters: ``transitions_sent`` (transition broadcasts
            queued) and ``action_timeouts`` (synchronous waits that timed out).
        stats_fcn (callable | None): Returns extra counters to log with ``stats``
            (e.g. the runtime's ``stale_actions``).
        stats_log_interval (int): Log the counters every this many steps (0 disables
            periodic logging); they are always logged when the loop ends.
        _thread (threading.Thread | None): Background thread for time management.
        _stop_event (threading.Event): Event to signal the background thread to stop.
    """

    def __init__(
        self,
        env_step_fcn: callable,
        env_reset_fcn: callable,
        message_pack_fcn: callable,
        message_send_fcn: callable,
        control_interval_seconds: float,
        time_scale: float,
        max_steps: int,
        action_timeout_seconds: float,
        action_wait_fcn: callable,
        regime: Literal["synchronous", "asynchronous"],
        stats_fcn: Callable[[], dict[str, int]] | None = None,
        stats_log_interval: int = 24,
    ):
        """Instantiate the TimeManager."""
        self.env_step_fcn = env_step_fcn
        self.env_reset_fcn = env_reset_fcn
        self.message_pack_fcn = message_pack_fcn
        self.message_send_fcn = message_send_fcn

        self.control_interval_seconds = control_interval_seconds
        self.time_scale = time_scale

        if regime not in ("synchronous", "asynchronous"):
            raise ValueError(f"Unknown regime {regime!r}")
        self.regime = regime
        self.action_timeout_seconds = action_timeout_seconds
        self.action_wait_fcn = action_wait_fcn

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        if self.control_interval_seconds != 3600.0:
            # TODO: expand environment to support arbitrary control intervals
            raise NotImplementedError(
                "Currently, only a control interval of 3600 seconds is supported, "
                "matching historical dataset granularity. "
            )

        self.max_steps = max_steps
        self.steps_done = 0

        self.stats: Counter[str] = Counter()
        self.stats_fcn = stats_fcn
        self.stats_log_interval = stats_log_interval

    def start(self, seed: int | None = None) -> None:
        """Start the background thread that manages time."""
        obs, _ = self.env_reset_fcn(seed=seed)
        self._send_message(obs, False, False, None)
        self._thread = threading.Thread(
            daemon=True, target=self.run, name="time_manager", kwargs={"seed": seed}
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread."""
        self._stop_event.set()

    def join(self, timeout: float = 0.0) -> None:
        """Wait for the background thread to finish."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def run(self, seed: int | None = None) -> None:
        """Run the time manager loop."""
        episode_start_wall_time = time.monotonic()
        next_control_tick = episode_start_wall_time
        try:
            while not self._stop_event.is_set():
                if self.steps_done >= self.max_steps:
                    break

                # TODO: Understand this if/else better
                # before each step, wait for complete actions with wait_complete(current_step, action_timeout_seconds). Then step at once. There is no wall-clock pacing, so the run goes exactly as fast as the slowest edge. time_scale is no longer used, and P1-9 matters only in free-running mode.
                # Timeout: if an edge hangs, the simulator steps anyway with held actions. The edge's action_fresh=false marks those transitions, the counter grows, and training does not freeze.
                if self.regime == "synchronous":
                    if not self.action_wait_fcn(self.action_timeout_seconds):
                        self.stats["action_timeouts"] += 1
                else:
                    next_control_tick += self.control_interval_seconds / self.time_scale
                    if next_control_tick < time.monotonic():
                        logger.warning(
                            "[sim] TimeManager is falling behind. Skipping control ticks.\nConsider increasing the control interval."
                        )
                        next_control_tick = time.monotonic()
                    sleep_for = max(0, next_control_tick - time.monotonic())
                    if self._stop_event.wait(sleep_for):
                        break

                try:
                    next_obs, terminated, truncated, info = self.env_step_fcn()
                except Exception:
                    logger.exception("[sim] Failed to advance simulation")
                    break

                self._send_message(
                    next_obs, terminated, truncated, info["applied_step"]
                )

                if terminated or truncated:
                    obs, _ = self.env_reset_fcn(seed=seed)
                    episode_start_wall_time = time.monotonic()
                    self._send_message(obs, False, False, None)

                self.steps_done += 1
                if (
                    self.stats_log_interval > 0
                    and self.steps_done % self.stats_log_interval == 0
                ):
                    self._log_stats()

        except KeyboardInterrupt:
            logger.info("[sim] TimeManager interrupted by user.")
        finally:
            self._log_stats(final=True)

    def get_stats(self) -> dict[str, int]:
        """Return the time manager counters merged with those from ``stats_fcn``."""
        stats = dict(self.stats)
        if self.stats_fcn is not None:
            stats.update(self.stats_fcn())
        return stats

    def _log_stats(self, final: bool = False) -> None:
        """Log the loss counters."""
        logger.info(
            "[sim] %s after %d steps: %s",
            "Final loss counters" if final else "Loss counters",
            self.steps_done,
            self.get_stats(),
        )

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _send_message(self, obs, terminated, truncated, parent_step) -> None:
        """Send transition messages to the message broker."""
        transition_msg = self.message_pack_fcn(
            measurements=obs,
            terminated=terminated,
            truncated=truncated,
            parent_step=parent_step,
        )
        try:
            self.message_send_fcn(transition_msg)
        except Exception:
            logger.exception("[sim] Error occurred while sending transition messages")
            return
        if parent_step is not None:
            self.stats["transitions_sent"] += 1
