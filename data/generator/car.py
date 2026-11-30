from collections.abc import Sequence
from typing import ClassVar, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class Trip(NamedTuple):
    """One home-based tour: the EV is unplugged from ``departure`` to ``arrival``."""

    departure: pd.Timestamp
    arrival: pd.Timestamp
    demand: float  # kWh
    notice_period: int  # hours
    planned: bool  # first departure of the day, charged to the declared target


class EVSampler:
    """
    Sampler for generating electric vehicle charging simulation data.

    This class generates realistic EV departure times, arrival times, and distance
    traveled based on probabilistic distributions. It creates a time-indexed DataFrame
    with EV state information for simulation purposes.

    Each day holds at most one main tour (commute or leisure) followed by at most
    one errand. Each house draws a profile from ``PROFILES`` that fixes its office
    days; on other weekdays it makes no main tour and follows the weekend errand
    pattern. The required SoC at a departure is the larger of two terms:

    - Trip floor: ``soc_min`` plus the energy, with ``RANGE_MARGIN``, of this trip
      and of the later trips the charging windows in between cannot recharge.
    - Declared target: the ready-by level the user sets in the charging app, a
      fraction of capacity drawn per house from ``TARGET_SOC``. It applies to the
      first departure of the day and is capped at the SoC reachable at full power
      by a controller that charges only when forced, so that controller always
      meets it.

    Attributes
    ----------
    WEEKDAY : dict
        Mobility pattern for Monday to Friday (commuting).
    WEEKEND : dict
        Mobility pattern for Saturday and Sunday (leisure).
        Each pattern holds a daily ``trip_prob`` and 'prob'/'low'/'high'
        distributions for ``departures``, ``arrivals``, and one-way ``distances``,
        plus an ``errands`` pattern with its daily ``prob`` and ``departures``,
        ``durations`` and one-way ``distances`` distributions.
    TARGET_SOC : dict
        Distribution of the declared departure target, as a fraction of capacity.
    TARGET_CHANGE_PROB : float
        Daily probability that the user overrides the house's usual target.
    RANGE_MARGIN : float
        Reserve on top of the trip energy in the trip floor, as a fraction of it.
    PROFILES : dict
        Distribution of the working profiles, given by their office weekdays
        (0 is Monday): commuter, hybrid and home-based.
    simulation_time : pd.DatetimeIndex
        Time index for the simulation period.
    num_days : int
        Number of days in the simulation period.
    dt : pd.Timedelta
        Time step between consecutive simulation timesteps.
    car_data : dict or None
        Optional car configuration data.
    rng : np.random.Generator
        Random number generator for the main tours.
    errand_rng : np.random.Generator
        Random number generator for the errands.
    target_rng : np.random.Generator
        Random number generator for the declared targets.
    office_days : tuple of int
        Weekdays on which the house makes its main tour.
    df : pd.DataFrame
        DataFrame containing EV state information indexed by time.
    car_SoC_max : float
        Maximum state of charge in kWh.
    car_SoC_min : float
        Minimum state of charge in kWh.
    car_consumption : float
        Energy consumption in kWh/100km.
    car_b_in_max : float
        Maximum charging energy per hour in kWh.
    """

    WEEKDAY: ClassVar[dict] = {
        "trip_prob": 0.95,
        "departures": {
            "prob": [0.05, 0.4, 0.5, 0.05],
            "low": [5, 7, 8, 9],
            "high": [6, 8, 9, 14],
        },
        "arrivals": {
            "prob": [0.4, 0.45, 0.1, 0.05],
            "low": [17, 18, 20, 15],
            "high": [18, 19, 23, 16],
        },
        "distances": {
            "prob": [0.25, 0.5, 0.15, 0.1],
            "low": [6.0, 10.0, 30.0, 50.0],
            "high": [10.0, 30.0, 50.0, 90.0],
        },
        "errands": {
            "prob": 0.3,
            "departures": {"prob": [0.6, 0.4], "low": [18, 19], "high": [19, 20]},
            "durations": {
                "prob": [0.5, 0.35, 0.15],
                "low": [1, 2, 3],
                "high": [1, 2, 3],
            },
            "distances": {
                "prob": [0.6, 0.3, 0.1],
                "low": [2.0, 5.0, 15.0],
                "high": [5.0, 15.0, 30.0],
            },
        },
    }
    WEEKEND: ClassVar[dict] = {
        "trip_prob": 0.6,
        "departures": {
            "prob": [0.3, 0.4, 0.3],
            "low": [8, 10, 12],
            "high": [9, 11, 14],
        },
        "arrivals": {
            "prob": [0.3, 0.4, 0.3],
            "low": [13, 16, 19],
            "high": [15, 18, 22],
        },
        "distances": {
            "prob": [0.4, 0.4, 0.2],
            "low": [5.0, 20.0, 50.0],
            "high": [20.0, 50.0, 90.0],
        },
        "errands": {
            "prob": 0.5,
            "departures": {"prob": [0.5, 0.5], "low": [10, 15], "high": [12, 18]},
            "durations": {"prob": [0.4, 0.4, 0.2], "low": [1, 2, 3], "high": [1, 2, 4]},
            "distances": {
                "prob": [0.6, 0.3, 0.1],
                "low": [2.0, 5.0, 15.0],
                "high": [5.0, 15.0, 30.0],
            },
        },
    }
    TARGET_SOC: ClassVar[dict] = {
        "prob": [0.1, 0.2, 0.45, 0.15, 0.1],
        "levels": [0.6, 0.7, 0.8, 0.9, 1.0],
    }
    TARGET_CHANGE_PROB = 0.1
    RANGE_MARGIN = 0.2
    PROFILES: ClassVar[dict] = {
        "prob": [0.4, 0.35, 0.25],
        "office_days": [(0, 1, 2, 3, 4), (1, 2, 3), ()],
    }

    def __init__(
        self,
        simulation_time: pd.DatetimeIndex,
        car_data: dict | None = None,
        seed: int | Sequence[int] = 32,
    ) -> None:
        """
        Initialize the EVSampler.

        Parameters
        ----------
        simulation_time : pd.DatetimeIndex
            Time index for the simulation period with hourly frequency.
        car_data : dict, optional
            Prosumer EV specs (``ev_battery_capacity``, ``ev_consumption``,
            ``ev_battery_soc_min_fraction``, ``ev_b_in_max``). Missing specs use
            the defaults of ``_select_EV``. Default is None.
        seed : int or sequence of int, default=32
            Random seed for reproducibility. Pass ``(base_seed, house_number)``
            to give each house an independent stream.
        """

        self.simulation_time = simulation_time
        self.num_days = (self.simulation_time[-1] - self.simulation_time[0]).days
        self.dt = self.simulation_time[1] - self.simulation_time[0]

        self.car_data = car_data if car_data else None

        self.rng = np.random.default_rng(seed=seed)
        errand_seed, target_seed, profile_seed = np.random.SeedSequence(seed).spawn(3)
        self.errand_rng = np.random.default_rng(errand_seed)
        self.target_rng = np.random.default_rng(target_seed)
        profile = np.random.default_rng(profile_seed).choice(
            len(self.PROFILES["prob"]), p=self.PROFILES["prob"]
        )
        self.office_days = self.PROFILES["office_days"][profile]

        self._select_EV(**(self.car_data or {}))
        self._reset_data_frame()

    def generate_data_ev(self) -> pd.DataFrame:
        """
        Generate EV charging simulation data for all days in the simulation period.

        This method populates the DataFrame with EV states, departure times, arrival
        times, and required state of charge over the simulation period.
        """
        trips = self._sample_trips()
        required_soc, final_soc = self._required_soc(trips)

        last_arrival = self.simulation_time[0]
        for trip, soc_req_departure in zip(trips, required_soc, strict=True):
            self.df.loc[trip.departure, "ev_trip_demand"] = trip.demand

            transit_mask = (self.df.index >= trip.departure) & (
                self.df.index < trip.arrival
            )
            self.df.loc[transit_mask, "ev_availability"] = 0

            notice_mask = (
                self.df.index >= trip.arrival - self.dt * trip.notice_period
            ) & (self.df.index < trip.arrival)

            hours_to_dep = (trip.departure - last_arrival).total_seconds() // 3600
            self.df.loc[
                last_arrival : (trip.departure - self.dt), "ev_time_to_departure"
            ] = np.arange(int(hours_to_dep), 0, -1)
            self.df.loc[notice_mask, "ev_time_to_arrival"] = np.arange(
                trip.notice_period, 0, -1
            )
            self.df.loc[
                last_arrival : (trip.departure - self.dt),
                "ev_required_soc_departure",
            ] = soc_req_departure

            last_arrival = trip.arrival

        final_hours = np.arange(len(self.df.loc[last_arrival:]), 0, -1)
        self.df.loc[last_arrival:, "ev_time_to_departure"] = final_hours
        self.df.loc[last_arrival:, "ev_required_soc_departure"] = final_soc
        return self.df

    def _sample_trips(self) -> list[Trip]:
        """Sample each day's main tour and errand, in chronological order."""
        trips = []
        for day_count in range(self.num_days):
            day = self.simulation_time[0] + pd.to_timedelta(day_count, unit="D")
            pattern = self.WEEKEND if day.day_of_week >= 5 else self.WEEKDAY
            main = self._sample_main_trip(day, pattern)
            if day.day_of_week < 5 and day.day_of_week not in self.office_days:
                main, pattern = None, self.WEEKEND
            errand = self._sample_errand(day, pattern["errands"], after=main)
            day_trips = [trip for trip in (main, errand) if trip is not None]
            if day_trips:
                day_trips[0] = day_trips[0]._replace(planned=True)
            trips.extend(day_trips)
        return trips

    def _sample_main_trip(self, day: pd.Timestamp, pattern: dict) -> Trip | None:
        """Sample the day's commute or leisure tour, or None on a day at home."""
        if self.rng.random() > pattern["trip_prob"]:
            return None

        dep, arr = self._sample_trip_hours(pattern)
        dist_outward = self._sample(pattern["distances"])
        dist_return = self._sample(pattern["distances"])
        trip_demand = min(
            (dist_outward + dist_return) / 100 * self.car_consumption,
            self.car_SoC_max - self.car_SoC_min,
        )

        dep_idx = day + pd.to_timedelta(dep, unit="h")
        dep_idx = min(dep_idx, self.simulation_time[-1])

        arr_idx = dep_idx + pd.to_timedelta(arr - dep, unit="h")
        notice_period = self.rng.integers(1, min(3, arr - dep) + 1)
        return Trip(dep_idx, arr_idx, trip_demand, int(notice_period), False)

    def _sample_errand(
        self, day: pd.Timestamp, pattern: dict, after: Trip | None
    ) -> Trip | None:
        """Sample a short tour leaving home at least an hour after ``after``."""
        rng = self.errand_rng
        if rng.random() > pattern["prob"]:
            return None

        dep = self._sample(pattern["departures"], rng)
        if after is not None:
            dep = max(dep, (after.arrival - day) // pd.Timedelta(hours=1) + 1)
        duration = self._sample(pattern["durations"], rng)
        distance = 2 * self._sample(pattern["distances"], rng)
        if dep + duration > 23:
            return None

        dep_idx = day + pd.to_timedelta(dep, unit="h")
        if dep_idx > self.simulation_time[-1]:
            return None
        arr_idx = dep_idx + pd.to_timedelta(duration, unit="h")
        notice_period = rng.integers(1, min(3, duration) + 1)
        return Trip(
            dep_idx,
            arr_idx,
            distance / 100 * self.car_consumption,
            int(notice_period),
            False,
        )

    def _required_soc(self, trips: list[Trip]) -> tuple[NDArray, float]:
        """
        Return the required SoC at each departure and at the end of the data.

        The trip floor is computed backwards: the energy above ``soc_min`` carried
        out of a departure covers the trip plus what the next departure needs beyond
        the full-power charge of the window in between. The declared target is then
        capped forwards at the SoC reachable by a controller that charges only when
        a requirement forces it and never discharges.
        """
        hour = pd.Timedelta(hours=1)
        soc_min, capacity, b_in = self.car_SoC_min, self.car_SoC_max, self.car_b_in_max

        need = np.zeros(len(trips))
        need_next = 0.0
        for k in reversed(range(len(trips))):
            dwell = 0.0
            if k + 1 < len(trips):
                dwell = (trips[k + 1].departure - trips[k].arrival) / hour
            carried = max(need_next - b_in * dwell, 0.0)
            need[k] = (1 + self.RANGE_MARGIN) * trips[k].demand + carried
            need_next = need[k]
        floor = np.minimum(soc_min + need, capacity)

        usual_target = self._sample_target()
        required = np.empty(len(trips))
        arrival_soc, last_arrival = None, self.simulation_time[0]
        for k, trip in enumerate(trips):
            target = 0.0
            if trip.planned:
                target = self._daily_target(usual_target)
                if arrival_soc is not None:
                    dwell = (trip.departure - last_arrival) / hour
                    target = min(target, arrival_soc + b_in * dwell)
            required[k] = min(max(floor[k], target), capacity)
            departure_soc = required[k]
            if arrival_soc is not None:
                departure_soc = max(departure_soc, arrival_soc)
            arrival_soc = max(departure_soc - trip.demand, soc_min)
            last_arrival = trip.arrival

        final_soc = self._daily_target(usual_target)
        if arrival_soc is not None:
            dwell = (self.simulation_time[-1] - last_arrival) / hour + 1
            final_soc = min(final_soc, arrival_soc + b_in * dwell)
        return np.round(required, 2), round(max(final_soc, soc_min), 2)

    def _sample_target(self) -> float:
        """Draw a declared departure target in kWh."""
        level = self.target_rng.choice(
            self.TARGET_SOC["levels"], p=self.TARGET_SOC["prob"]
        )
        return float(level) * self.car_SoC_max

    def _daily_target(self, usual_target: float) -> float:
        """Return the usual target, or an occasional override of it."""
        if self.target_rng.random() < self.TARGET_CHANGE_PROB:
            return self._sample_target()
        return usual_target

    def _sample_trip_hours(self, pattern: dict) -> tuple[int, int]:
        """Sample departure and arrival hours with the arrival after departure."""
        dep = self._sample(pattern["departures"])
        arr = self._sample(pattern["arrivals"])
        while arr <= dep:
            arr = self._sample(pattern["arrivals"])
        return dep, arr

    def _sample(
        self, object: dict, rng: np.random.Generator | None = None
    ) -> int | float:
        """
        Sample a value from a probability distribution.

        Parameters
        ----------
        object : dict
            Distribution dictionary with 'prob', 'low', and 'high' keys.
        rng : np.random.Generator, optional
            Generator to draw from. Default is the main tours' ``rng``.

        Returns
        -------
        int or float
            Sampled value from the distribution.
        """
        rng = self.rng if rng is None else rng
        r = rng.random()
        cumsum = np.cumsum(object["prob"])
        i = 0
        for i in range(len(cumsum)):
            if r <= cumsum[i]:
                out = rng.integers(object["low"][i], object["high"][i] + 1)
                break
        return out

    def _select_EV(
        self,
        ev_consumption: float = 20.6,  #  kWh/100 km
        ev_battery_capacity: float = 40.0,  # kWh
        ev_battery_soc_min_fraction: float = 0.1,
        ev_b_in_max: float = 7.0,  # kW
        **kwargs,
    ) -> None:
        """
        Set EV parameters.

        Parameters
        ----------
        ev_consumption : float, default=20.6
            Energy consumption in kWh/100km.
        ev_battery_capacity : float, default=40.0
            Maximum state of charge in kWh.
        ev_battery_soc_min_fraction : float, default=0.1
            Minimum state of charge as a fraction of capacity.
        ev_b_in_max : float, default=7.0
            Maximum charging power in kW.
        **kwargs
            Other EV specs (efficiencies, discharging power), ignored here.
        """
        self.car_SoC_max = ev_battery_capacity
        self.car_SoC_min = ev_battery_soc_min_fraction * ev_battery_capacity
        self.car_consumption = ev_consumption
        self.car_b_in_max = ev_b_in_max * self.dt / pd.Timedelta(hours=1)

    def _reset_data_frame(self):
        """Reset DataFrame columns to default values."""
        self.df = pd.DataFrame(
            columns=[
                "ev_availability",
                "ev_trip_demand",
                "ev_time_to_departure",
                "ev_required_soc_departure",
                "ev_time_to_arrival",
            ],
            index=self.simulation_time,
        )
        self.df["ev_availability"] = 1  # Plugged
        self.df["ev_trip_demand"] = 0.0  # kWh
        self.df["ev_time_to_departure"] = 0.0  # hours
        self.df["ev_required_soc_departure"] = 0.0  # kWh
