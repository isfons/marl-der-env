"""The generated trips leave every departure target reachable and every trip covered.

If they did not, the EV penalty would bill the data, not the controller.
"""

import numpy as np
import pandas as pd
import pytest
from generator.car import EVSampler

SPECS = {
    "ev_battery_capacity": 60.0,
    "ev_battery_soc_min_fraction": 0.2,
    "ev_consumption": 20.0,
    "ev_b_in_max": 4.0,
}
HOURS = pd.date_range("2024-01-01", "2024-04-30 23:00", freq="h", tz="UTC")


def _sampler(seed=(32, 0)):
    return EVSampler(HOURS, car_data=SPECS, seed=seed)


def _forced_only(df):
    """Replay the env shield with a zero EV action; return the unmet energy."""
    capacity = SPECS["ev_battery_capacity"]
    soc_min = capacity * SPECS["ev_battery_soc_min_fraction"]
    b_in = SPECS["ev_b_in_max"]
    plugged = df["ev_availability"].to_numpy(float)
    ttd = df["ev_time_to_departure"].to_numpy(float)
    required = df["ev_required_soc_departure"].to_numpy(float) * plugged
    trip = df["ev_trip_demand"].to_numpy(float)

    soc, unmet = df["ev_required_soc_departure"].iloc[0], 0.0
    for t in range(len(df)):
        charge = 0.0
        if soc + b_in * max(ttd[t] - 1, 0) < required[t]:
            charge = np.clip(required[t] - soc, 0.0, b_in * plugged[t])
        soc_next = soc + charge - trip[t]
        if ttd[t] == 1:
            unmet += max(required[t] - soc_next, 0.0)
        soc = min(max(soc_next, soc_min), capacity)
    return unmet


def _departures(df):
    leaving = (df["ev_availability"].diff() == -1).to_numpy()
    before = np.roll(leaving, -1)
    return df.loc[before, "ev_required_soc_departure"], df.loc[
        leaving, "ev_trip_demand"
    ]


def test_required_soc_covers_the_trip_above_the_spec_soc_min():
    df = _sampler().generate_data_ev()
    required, demand = _departures(df)
    soc_min = SPECS["ev_battery_capacity"] * SPECS["ev_battery_soc_min_fraction"]

    margin = 1 + EVSampler.RANGE_MARGIN
    assert (required.to_numpy() >= soc_min + margin * demand.to_numpy() - 0.01).all()


@pytest.mark.parametrize("house", range(4))
def test_charging_only_when_forced_meets_every_target(house):
    df = _sampler(seed=(32, house)).generate_data_ev()

    assert _forced_only(df) == pytest.approx(0.0, abs=1e-9)
