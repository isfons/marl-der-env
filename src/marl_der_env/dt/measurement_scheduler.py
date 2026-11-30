"""MeasurementScheduler class for scheduling measurements at a fixed interval."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from marl_der_env.dt.messages import SimEdgeMessage

logger = logging.getLogger(__name__)


class MeasurementScheduler:
    """Schedules the sending of measurements at a fixed interval."""

    def __init__(
        self,
        interval: float,
        get_fcn: Callable[[], list[SimEdgeMessage]],
        send_fcn: Callable[[Any], None],
    ):
        """
        Instantiate  MeasurementScheduler.

        Parameters:
        -----------
            interval (float): The interval in seconds at which to send measurements.
            get_fcn (Callable[[], list[SimEdgeMessage]]): A function that returns a list of measurements to send.
            send_fcn (Callable[[Any], None]): A function that sends the measurements.
        """
        self.interval = interval
        self.get_fcn = get_fcn
        self.send_fcn = send_fcn
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        """Start the background thread streams measurements."""
        self._thread = threading.Thread(
            daemon=True, target=self.run, name="measurement_scheduler"
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background thread."""
        self._stop_event.set()

    def join(self, timeout: float = 0.0) -> None:
        """Wait for the background thread to finish."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def run(self) -> None:
        """Run the measurement scheduler loop."""
        next_tick = time.monotonic()
        try:
            while not self._stop_event.is_set():
                sleep_for = max(0, next_tick - time.monotonic())

                if self._stop_event.wait(sleep_for):
                    break

                try:
                    measurements = self.get_fcn()
                except Exception:
                    logger.exception(
                        "[measurement_scheduler] Error occurred while getting measurements."
                    )
                else:
                    try:
                        self.send_fcn(measurements)
                    except Exception:
                        logger.exception(
                            "[measurement_scheduler] Error occurred while sending measurements."
                        )
                finally:
                    next_tick += self.interval  # Advance the next tick
                    now = time.monotonic()
                    if next_tick < now:
                        logger.warning(
                            "MeasurementScheduler is behind schedule. Skipping missing ticks."
                        )
                        next_tick = now

        except KeyboardInterrupt:
            logger.info("MeasurementScheduler interrupted by user.")
