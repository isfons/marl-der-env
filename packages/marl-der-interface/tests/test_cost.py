"""The cost every controller is scored on, computed from the readings of a step.

The expected values are worked out by hand, not with the cost code.
"""

import numpy as np
import pytest
from observer_testkit import SPECS

from marl_der_interface import CostParameters, HouseParams, reward, transition_cost
from marl_der_interface.cost import stored_energy_credit

COST = CostParameters(
    delta_temp=1.0,
    k_battery_degradation=0.02,
    k_comfort=1.5,
    k_ev_unmet=0.8,
    reward_scale_factor=2.0,
    subtract_exogenous=1,
)
HOUSES = HouseParams.from_config({
    f"h{i}": {
        "specs": {
            **SPECS,
            "ev_ch_efficiency": 0.9,
            "ev_disch_efficiency": 0.8,
            "hp_cop": 2.0,
        }
    }
    for i in range(2)
})


def readings(**after):
    """Readings of two idle houses at setpoint, at 0.3 / 0.05 per kWh; ``after``
    overrides the readings of the next step."""
    now = {
        "indoor_temp_setpoint": [20.0, 20.0],
        "import_cost": [0.3, 0.3],
        "export_price": [0.05, 0.05],
    }
    idle = {
        "domestic_load": [0.0, 0.0],
        "pv_generation": [0.0, 0.0],
        "applied_ev_charge": [0.0, 0.0],
        "applied_ev_discharge": [0.0, 0.0],
        "applied_heating_load": [0.0, 0.0],
        "applied_cooling_load": [0.0, 0.0],
        "indoor_temp": [20.0, 20.0],
        "ev_soc": [30.0, 30.0],
        "ev_public_charge": [0.0, 0.0],
    }
    return now, idle | after


def test_import_heating_and_public_charge_versus_export():
    # House 0 imports 2 - 1 + 0.9 / 0.9 + 4 / 2 = 4 kWh, is 3 K below the setpoint
    # and buys 5 kWh publicly; house 1 exports 0 - 3 - 1 * 0.8 = -3.8 kWh.
    now, after = readings(
        domestic_load=[2.0, 0.0],
        pv_generation=[1.0, 3.0],
        applied_ev_charge=[0.9, 0.0],
        applied_ev_discharge=[0.0, 1.0],
        applied_heating_load=[4.0, 0.0],
        indoor_temp=[17.0, 20.5],
        ev_public_charge=[5.0, 0.0],
    )

    cost = transition_cost(now, after, HOUSES, COST)

    np.testing.assert_allclose(cost.grid, [1.2, -0.19], rtol=1e-6)
    np.testing.assert_allclose(cost.exogenous, [0.3, -0.15], rtol=1e-6)
    np.testing.assert_allclose(cost.battery_degradation, [0.018, 0.02], rtol=1e-6)
    np.testing.assert_allclose(cost.comfort, [3.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(cost.ev_unmet, [4.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(cost.total, [8.218, -0.17], rtol=1e-6)
    # -2 * (total - exogenous)
    np.testing.assert_allclose(reward(cost, COST), [-15.836, 0.04], rtol=1e-5)


def test_cooling_and_reward_without_subtracting_the_exogenous_cost():
    # House 0 cools 3 kWh at COP 2 on top of 1 kWh of load, 6 K above the setpoint;
    # house 1's PV covers its load.
    cost_param = CostParameters(
        delta_temp=1.0, k_comfort=1.5, reward_scale_factor=2.0, subtract_exogenous=0
    )
    now, after = readings(
        domestic_load=[1.0, 1.0],
        pv_generation=[0.0, 1.0],
        applied_cooling_load=[3.0, 0.0],
        indoor_temp=[26.0, 20.0],
    )

    cost = transition_cost(now, after, HOUSES, cost_param)

    np.testing.assert_allclose(cost.grid, [0.3 * 2.5, 0.0], rtol=1e-6)
    np.testing.assert_allclose(cost.comfort, [1.5 * 5.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(reward(cost, cost_param), [-16.5, 0.0], rtol=1e-6)


def test_ev_prices_come_from_the_public_charging_price():
    config = {
        "k_battery_degradation": 0.0152,
        "k_comfort": 1.0,
        "delta_temp": 2.0,
        "price_public_ev_charge": 0.8,
        "reward_scale_factor": 1.0,
        "subtract_exogenous": True,
    }

    cost = CostParameters.from_config(config)

    # One EV price: the reward, the MPC slack (k_ev_unmet) and its reserve
    # (k_ev_buffer) all use it, so no mechanism is a cheaper way to miss a kWh.
    assert cost.k_ev_unmet == pytest.approx(0.8)
    assert cost.k_ev_buffer == pytest.approx(0.08)


def test_stored_energy_credit_prices_the_change_of_soc():
    cost = CostParameters(price_saved_energy=0.13, reward_scale_factor=2.0)

    credit = stored_energy_credit(np.array([20.0, 30.0]), np.array([25.0, 10.0]), cost)

    np.testing.assert_allclose(credit, [2.0 * 0.13 * 5.0, -2.0 * 0.13 * 20.0])
