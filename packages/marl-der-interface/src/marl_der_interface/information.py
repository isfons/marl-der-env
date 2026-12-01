"""Script deciding what the agent is allowed to know at every time step.

Information is stored as a vector ``stream[..., t, k]`` holding the value for
time steps ``t + k`` as seen from decision time ``t``, where``k = 0`` is the current
time step.

Controllers read these vectors directly; ``observations`` turns them into RL features.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FORECAST_HORIZON = 36  # hours; length of the information vector
LOOKBACK_PERIOD = 24  # hours
FLOW_LAG = 1  # hours; PV or domestic demand readings are only known after ``FLOW_LAG`` hours have passed

PRICE_STREAMS = ("import_cost", "export_price")  # import_cost includes the carbon cost
FORECAST_STREAMS = ("external_temp", "solar_ghi", "pv_generation", "domestic_load")


def build_price_forecast(
    price: NDArray,
    known_horizon: NDArray,
    horizon: int = FORECAST_HORIZON,
    lookback_period: int = LOOKBACK_PERIOD,
) -> NDArray:
    """Return price vectors. If k < known_horizon, the published price is used.
    If k >= known_horizon, it repeates the price of the same hour of k - lookback_period.

    Parameters
    ----------
    price : NDArray
        Hourly price series of shape ``(T,)``.
    known_horizon : NDArray
        Number of published hourly prices known at each hour, shape ``(T,)``.
    horizon : int, default=FORECAST_HORIZON
        Length each price vector must have.
    lookback_period : int, default=LOOKBACK_PERIOD
        Number of hours to look back to retrieve prices not yet available.

    Returns
    -------
    NDArray
        A 2D array of shape ``(T, horizon)``.

    Note
    ----
        ``price`` and ``known_horizon`` are read from Agile's published price file,
        which is updated daily around 16:00 local time.
    """
    price = np.asarray(price, dtype=np.float32)
    known_horizon = np.asarray(known_horizon, dtype=np.int64)
    if price.shape != known_horizon.shape or price.ndim != 1:
        raise ValueError("price and known_horizon must be 1-D arrays of one length.")
    if known_horizon.min() < 1:
        raise ValueError("At least the current price must be known.")
    t = np.arange(price.size)[:, None]
    lead = np.arange(horizon)[None, :]
    hours_past_window = np.maximum(lead - (known_horizon[:, None] - 1), 0)
    days_back = -(-hours_past_window // lookback_period)
    source = np.clip(t + lead - lookback_period * days_back, 0, price.size - 1)
    return price[source]


def build_schedule_vectors(
    schedule: NDArray, horizon: int = FORECAST_HORIZON
) -> NDArray:
    """Return the vectors of a schedule known in advance, e.g. the thermostat program.

    Parameters
    ----------
    schedule : NDArray
        Hourly series of shape ``(T,)``.
    horizon : int, default=FORECAST_HORIZON
        Length each vector must have.

    Returns
    -------
    NDArray
        Read-only array of shape ``(T, horizon)``. Leads past the end of the
        series repeat its last value.
    """
    schedule = np.asarray(schedule, dtype=np.float32)
    if schedule.ndim != 1 or schedule.size == 0:
        raise ValueError("schedule must be a non-empty 1-D array.")
    padded = np.concatenate([schedule, np.repeat(schedule[-1:], horizon - 1)])
    return np.lib.stride_tricks.sliding_window_view(padded, horizon)


@dataclass(frozen=True)
class ThermostatProgram:
    """Setpoint schedule selected by UTC hour of day and calendar month.

    ``hour`` values are in ``0..23`` and ``month`` values are in ``1..12``.
    """

    day_start: int = 7
    day_end: int = 22
    day_temp: tuple[float, ...] = (21, 21, 20, 20, 20, 22, 22, 22, 20, 20, 20, 21)
    night_temp: tuple[float, ...] = (18, 18, 17, 17, 17, 20, 20, 20, 17, 17, 17, 18)

    def at(self, hour: int | NDArray, month: int | NDArray) -> NDArray:
        """Return setpoints for UTC hours of day and calendar months."""
        hours, months = np.broadcast_arrays(
            np.asarray(hour, dtype=np.int64), np.asarray(month, dtype=np.int64)
        )
        if np.any((hours < 0) | (hours > 23)):
            raise ValueError("hour must be in 0..23.")
        if np.any((months < 1) | (months > 12)):
            raise ValueError("month must be in 1..12.")
        month_index = months - 1
        is_day = (hours >= self.day_start) & (hours < self.day_end)
        return np.where(
            is_day,
            np.take(self.day_temp, month_index),
            np.take(self.night_temp, month_index),
        ).astype(np.float32)

    def vector(self, hour: int, month: int, horizon: int) -> NDArray:
        """Return ``horizon`` hourly setpoints from hour-of-day ``epoch``.

        ``hour`` is the starting hour in ``0..23``. ``month`` is held constant
        for the vector; a month transition cannot be inferred without a date.
        """
        if horizon < 0:
            raise ValueError("horizon must be non-negative.")
        hours = (hour + np.arange(horizon)) % 24
        return self.at(hours, np.full(horizon, month, dtype=np.int64))
