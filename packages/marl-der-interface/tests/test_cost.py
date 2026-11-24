import numpy as np
import pytest
from observer_testkit import SPECS, make_params

from marl_der_interface import (
    CostParameters,
    HouseParams,
    cost_function,
    reward,
    transition_cost,
)

COST = CostParameters(
    delta_temp=1.0,
    k_battery_degradation=0.02,
    k_comfort=1.5,
    k_ev_unmet=1.2,
    reward_scale_factor=2.0,
)


def readings_of_a_step(rng, n):
    readings = {
        "indoor_temp_setpoint": rng.choice([18.0, 21.0], n),
        "ev_required_soc_departure": rng.uniform(15, 40, n),
        "ev_time_to_departure": rng.integers(1, 3, n).astype(float),
        "import_cost": np.full(n, 0.3),
        "export_price": np.full(n, 0.05),
        "hour": np.full(n, 7),  # extra reading, ignored
    }
    next_readings = {
        "domestic_load": rng.uniform(0, 2, n),
        "pv_generation": rng.uniform(0, 3, n),
        "applied_ev_charge": rng.uniform(0, 7, n),
        "applied_ev_discharge": np.zeros(n),
        "applied_heating_load": rng.uniform(0, 4, n),
        "applied_cooling_load": np.zeros(n),
        "indoor_temp": rng.uniform(16, 24, n),
        "ev_soc": rng.uniform(10, 50, n),
    }
    return readings, next_readings


def test_a_step_costs_its_actions_at_its_prices_and_its_outcome(rng):
    params = make_params(3)
    now, after = readings_of_a_step(rng, 3)

    cost = transition_cost(now, after, params, COST, delta_t=0.5)

    expected = cost_function(
        domestic_load=after["domestic_load"],
        pv_generation=after["pv_generation"],
        b_in=after["applied_ev_charge"],
        b_out=after["applied_ev_discharge"],
        heating_load=after["applied_heating_load"],
        cooling_load=after["applied_cooling_load"],
        indoor_temp_next=after["indoor_temp"],
        setpoint_next=now["indoor_temp_setpoint"],
        required_soc=now["ev_required_soc_departure"],
        soc_next=after["ev_soc"],
        time_to_departure=now["ev_time_to_departure"],
        price_import=0.3,
        price_export=0.05,
        house_param=params,
        cost_param=COST,
        delta_t=0.5,
    )
    for name in ("grid", "battery_degradation", "comfort", "ev_unmet", "exogenous", "total"):
        np.testing.assert_allclose(getattr(cost, name), getattr(expected, name), rtol=1e-6)


def test_an_edge_rewards_its_house_from_scalar_readings(rng):
    params = make_params(3)
    now, after = readings_of_a_step(rng, 3)
    houses = reward(transition_cost(now, after, params, COST), COST)

    for i in range(3):
        edge_now = {k: float(v[i]) for k, v in now.items()}
        edge_after = {k: float(v[i]) for k, v in after.items()}
        edge = reward(transition_cost(edge_now, edge_after, params.agent(i), COST), COST)
        assert edge.shape == (1,)
        np.testing.assert_allclose(edge, houses[i : i + 1], rtol=1e-6)


@pytest.mark.parametrize("subtract", [0, 1])
def test_the_reward_is_the_scaled_negative_cost_net_of_the_exogenous_cost(rng, subtract):
    params = make_params(2)
    now, after = readings_of_a_step(rng, 2)
    cost_param = CostParameters(reward_scale_factor=2.0, subtract_exogenous=subtract)
    cost = transition_cost(now, after, params, cost_param)

    np.testing.assert_allclose(
        reward(cost, cost_param), -2.0 * (cost.total - subtract * cost.exogenous)
    )


def test_a_house_that_only_meets_its_exogenous_load_is_rewarded_zero(rng):
    params = make_params(2)
    now, after = readings_of_a_step(rng, 2)
    for name in ("applied_ev_charge", "applied_heating_load"):
        after[name] = np.zeros(2)
    after["indoor_temp"] = now["indoor_temp_setpoint"]
    after["ev_soc"] = now["ev_required_soc_departure"]

    np.testing.assert_allclose(reward(transition_cost(now, after, params, COST), COST), 0.0)


def test_an_edge_reads_its_params_from_its_function_parameters():
    # An edge receives its specs flat, next to the other parameters of its function.
    params = HouseParams.from_specs({**SPECS, "edge_id": "house0", "cost": {}})

    expected = make_params(1)
    for part in ("thermal", "ev", "pv"):
        got, want = getattr(params, part).to_dict(), getattr(expected, part).to_dict()
        assert got.keys() == want.keys()
        for name in want:
            np.testing.assert_array_equal(got[name], want[name])
    with pytest.raises(KeyError, match="hp_cop"):
        HouseParams.from_specs({k: v for k, v in SPECS.items() if k != "hp_cop"})


def test_a_missing_reading_is_named(rng):
    params = make_params(1)
    now, after = readings_of_a_step(rng, 1)
    del now["export_price"], after["applied_heating_load"]

    with pytest.raises(KeyError, match="export_price.*applied_heating_load"):
        transition_cost(now, after, params, COST)
