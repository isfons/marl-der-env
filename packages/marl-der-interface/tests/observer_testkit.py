"""Synthetic houses and measurements for the tests."""

import numpy as np

from marl_der_interface import HouseParams, Measurements
from marl_der_interface.measurements import HOUSE_FORECASTS, SHARED_FORECASTS

HORIZON = 36

SPECS = {
    "ev_ch_efficiency": 0.92,
    "ev_disch_efficiency": 0.93,
    "ev_b_in_max": 7.4,
    "ev_b_out_max": 7.4,
    "ev_battery_capacity": 60.0,
    "ev_battery_soc_min_fraction": 0.15,
    "ev_consumption": 18.0,
    "building_thermal_capacitance": 2.0,
    "building_thermal_resistance": 10.0,
    "building_solar_gain": 0.002,
    "hp_rated_power": 4.0,
    "hp_cop": 3.5,
    "pv_installed_capacity": 4.0,
}


FRACTIONS = ("ev_ch_efficiency", "ev_disch_efficiency", "ev_battery_soc_min_fraction")


def make_params(n: int) -> HouseParams:
    """Return ``n`` houses whose specs differ, as an edge reads them from its setup."""
    return HouseParams.from_config(
        {
            f"house{i}": {
                "specs": {
                    k: v if k in FRACTIONS else v * (1 + 0.05 * i)
                    for k, v in SPECS.items()
                }
            }
            for i in range(n)
        }
    )


def make_inputs(n: int, step: int, rng: np.random.Generator):
    """Return random readings, forecasts and previous action of ``n`` houses."""
    readings = {
        "hour": np.full(n, step % 24),
        "dayofweek": np.full(n, (step // 24) % 7),
        "month": np.full(n, 3),
        "indoor_temp": rng.uniform(17, 23, n),
        "ev_soc": rng.uniform(10, 50, n),
        "ev_availability": rng.integers(0, 2, n).astype(float),
        "ev_time_to_departure": rng.integers(0, 20, n).astype(float),
        "ev_required_soc_departure": rng.uniform(15, 40, n),
        "domestic_load": rng.uniform(0, 2, n),  # extra reading, ignored
    }
    forecasts = {name: rng.uniform(0, 1, HORIZON) for name in SHARED_FORECASTS}
    forecasts |= {name: rng.uniform(0, 3, (n, HORIZON)) for name in HOUSE_FORECASTS}
    forecasts["indoor_temp_setpoint"] = np.repeat(
        rng.choice([18.0, 21.0], (n, 1)), HORIZON, axis=1
    )
    forecasts["indoor_temp_setpoint"][:, 5:] = 20.0  # a schedule change at lead 5
    return readings, forecasts, rng.uniform(-1, 1, n)


def make_measurements(n: int, step: int, rng: np.random.Generator) -> Measurements:
    return Measurements.from_readings(step, *make_inputs(n, step, rng))

