"""Cost and reward of a step, shared by the environment and the HP2CDT edges."""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from marl_der_interface.params import BaseParams, HouseParams

# TODO (FOR ME): improve documentation

EV_HASSLE_FACTOR: float = 1.5
EV_BUFFER_STRESS_FACTOR: float = 0.1

DECISION_READINGS = (
    "indoor_temp_setpoint",
    "ev_required_soc_departure",
    "ev_time_to_departure",
    "import_cost",
    "export_price",
)
"""Readings of the step an action is taken at that its cost uses."""

OUTCOME_READINGS = (
    "domestic_load",
    "pv_generation",
    "applied_ev_charge",
    "applied_ev_discharge",
    "applied_heating_load",
    "applied_cooling_load",
    "indoor_temp",
    "ev_soc",
)
"""Readings of the next step that its cost uses: the flows metered over the step
and the state it ends in."""


@dataclass(frozen=True)
class CostBreakdown(BaseParams):
    """Breakdown of the cost components."""

    grid: NDArray
    battery_degradation: NDArray
    comfort: NDArray
    ev_unmet: NDArray
    exogenous: NDArray
    total: NDArray


@dataclass(frozen=True)
class CostParameters:
    """Parameters to compute cost and related KPIs"""

    delta_temp: float = field(default=1.0)
    k_battery_degradation: float = field(default=0.0)
    k_comfort: float = field(default=0.0)
    k_ev_unmet: float = field(default=0.0)
    k_ev_buffer: float = field(default=0.0)
    price_saved_energy: float = field(default=0.0)
    reward_scale_factor: float = field(default=1.0)
    subtract_exogenous: int = field(default=1)

    def __post_init__(self):
        if self.delta_temp <= 0:
            raise ValueError("delta_temp must be positive.")
        if self.k_battery_degradation < 0:
            raise ValueError("k_battery_degradation must be non-negative.")
        if self.k_comfort < 0:
            raise ValueError("k_comfort must be non-negative.")
        if self.k_ev_unmet < 0:
            raise ValueError("k_ev_unmet must be non-negative.")
        if self.k_ev_buffer < 0:
            raise ValueError("k_ev_buffer must be non-negative.")
        if self.price_saved_energy < 0:
            raise ValueError("price_saved_energy must be non-negative.")
        if self.reward_scale_factor <= 0:
            raise ValueError("reward_scale_factor must be positive.")
        if not isinstance(
            self.subtract_exogenous, int
        ) or self.subtract_exogenous not in (0, 1):
            raise ValueError(
                "subtract_exogenous must be an integer of 1=True or 0=False."
            )

    @classmethod
    def from_config(cls, config: dict) -> "CostParameters":
        """Create a CostParameters object from a config dictionary."""
        k_ev_unmet = config["price_public_ev_charge"] * EV_HASSLE_FACTOR
        k_ev_buffer = k_ev_unmet * EV_BUFFER_STRESS_FACTOR
        return CostParameters(
            k_battery_degradation=config["k_battery_degradation"],
            k_comfort=config["k_comfort"],
            k_ev_unmet=k_ev_unmet,
            k_ev_buffer=k_ev_buffer,
            price_saved_energy=config.get("price_saved_energy", 0.0),
            reward_scale_factor=config["reward_scale_factor"],
            delta_temp=config["delta_temp"],
            subtract_exogenous=int(config["subtract_exogenous"]),
        )


def compute_net_import(
    domestic_load: NDArray,
    pv_generation: NDArray,
    b_in: NDArray,
    b_out: NDArray,
    heating_load: NDArray,
    cooling_load: NDArray,
    p: HouseParams,
) -> NDArray:
    return (
        domestic_load
        - pv_generation
        + b_in / p.ev.ev_ch_efficiency
        - b_out * p.ev.ev_disch_efficiency
        + (heating_load + cooling_load) / p.thermal.hp_cop
    )


def grid_cost(
    net_import: NDArray,
    price_import: float,
    price_export: float,
    delta_t: float = 1.0,
) -> NDArray:
    """Compute the grid cost [MU]."""

    return (
        price_import * np.maximum(net_import, 0.0)
        - price_export * np.maximum(-net_import, 0.0)
    ) * delta_t


def comfort_violation(
    indoor_temp_next: NDArray, setpoint_next: NDArray, delta_temp: float
) -> NDArray:
    """Compute the comfort violation [K] resulting from the action applied at time ``t``."""
    return np.maximum(np.abs(indoor_temp_next - setpoint_next) - delta_temp, 0.0)


def ev_unmet_demand(
    required_soc: NDArray, soc_next: NDArray, time_to_departure: NDArray
) -> NDArray:
    """Compute the EV unmet demand [kWh]. Non-zero only if the EV is departing at the next timestep."""
    return np.maximum(required_soc - soc_next, 0.0) * (time_to_departure == 1.0).astype(
        float
    )


def cost_function(
    domestic_load: NDArray,
    pv_generation: NDArray,
    b_in: NDArray,
    b_out: NDArray,
    heating_load: NDArray,
    cooling_load: NDArray,
    indoor_temp_next: NDArray,
    setpoint_next: NDArray,
    required_soc: NDArray,
    soc_next: NDArray,
    time_to_departure: NDArray,
    price_import: float,
    price_export: float,
    house_param: HouseParams,
    cost_param: CostParameters,
    delta_t: float = 1.0,
) -> CostBreakdown:
    """Compute the cost breakdown."""
    net_import = compute_net_import(
        domestic_load,
        pv_generation,
        b_in,
        b_out,
        heating_load,
        cooling_load,
        house_param,
    )
    exogenous_import = domestic_load - pv_generation
    grid = grid_cost(net_import, price_import, price_export, delta_t)
    exogenous = grid_cost(exogenous_import, price_import, price_export, delta_t)
    battery_degradation = cost_param.k_battery_degradation * (b_in + b_out)
    comfort = (
        cost_param.k_comfort
        * comfort_violation(indoor_temp_next, setpoint_next, cost_param.delta_temp)
        * delta_t
    )
    ev_unmet = cost_param.k_ev_unmet * ev_unmet_demand(
        required_soc, soc_next, time_to_departure
    )

    total = grid + battery_degradation + comfort + ev_unmet

    return CostBreakdown(
        grid=grid,
        battery_degradation=battery_degradation,
        comfort=comfort,
        ev_unmet=ev_unmet,
        exogenous=exogenous,
        total=total,
    )


def transition_cost(
    readings: Mapping[str, ArrayLike],
    next_readings: Mapping[str, ArrayLike],
    house_param: HouseParams,
    cost_param: CostParameters,
    delta_t: float = 1.0,
) -> CostBreakdown:
    """Compute the cost of a step from the readings a house takes at its start and
    at its end, as an HP2CDT edge does.

    Parameters
    ----------
    readings : Mapping[str, ArrayLike]
        Readings of the step the action is taken at, named as in
        ``DECISION_READINGS``, one value per house; extra readings are ignored.
    next_readings : Mapping[str, ArrayLike]
        Readings of the next step, named as in ``OUTCOME_READINGS``.
    house_param : HouseParams
        Parameters of the houses.
    cost_param : CostParameters
        Cost parameters.
    delta_t : float, default=1.0
        Step length (h).

    Raises
    ------
    KeyError
        If a reading is missing.
    """
    missing = [name for name in DECISION_READINGS if name not in readings] + [
        name for name in OUTCOME_READINGS if name not in next_readings
    ]
    if missing:
        raise KeyError(f"Missing readings: {missing}")

    def now(name: str) -> NDArray:
        return np.atleast_1d(np.asarray(readings[name], dtype=np.float32))

    def after(name: str) -> NDArray:
        return np.atleast_1d(np.asarray(next_readings[name], dtype=np.float32))

    return cost_function(
        domestic_load=after("domestic_load"),
        pv_generation=after("pv_generation"),
        b_in=after("applied_ev_charge"),
        b_out=after("applied_ev_discharge"),
        heating_load=after("applied_heating_load"),
        cooling_load=after("applied_cooling_load"),
        indoor_temp_next=after("indoor_temp"),
        setpoint_next=now("indoor_temp_setpoint"),
        required_soc=now("ev_required_soc_departure"),
        soc_next=after("ev_soc"),
        time_to_departure=now("ev_time_to_departure"),
        price_import=now("import_cost"),
        price_export=now("export_price"),
        house_param=house_param,
        cost_param=cost_param,
        delta_t=delta_t,
    )


def reward(breakdown: CostBreakdown, cost_param: CostParameters) -> NDArray:
    """Return the reward of a step: the scaled negative cost, net of the exogenous
    cost when ``subtract_exogenous`` is set."""
    return -cost_param.reward_scale_factor * (
        breakdown.total - breakdown.exogenous * cost_param.subtract_exogenous
    )


def terminal_value(terminal_soc: NDArray, cost_param: CostParameters) -> NDArray:
    """Compute the terminal value of the battery state of charge."""
    return cost_param.price_saved_energy * terminal_soc


def stored_energy_credit(
    initial_soc: NDArray, final_soc: NDArray, cost_param: CostParameters
) -> NDArray:
    """Return the value of the energy stored over an episode, in reward units.

    The reward does not value the energy left in the battery when an episode is
    cut, so a policy that ends it emptier looks cheaper. Adding this credit to an
    episode's return (in evaluation only; training bootstraps at the cut) prices
    the change of SoC at ``price_saved_energy``. Using the change rather than the
    final SoC removes the randomized initial SoC, which no policy controls.
    """
    return cost_param.reward_scale_factor * (
        terminal_value(final_soc, cost_param) - terminal_value(initial_soc, cost_param)
    )
