import numpy as np
import pytest
from observer_testkit import HORIZON, make_inputs

from marl_der_interface import Measurements


def test_from_readings_takes_the_readings_forecasts_and_previous_action(rng):
    readings, forecasts, previous = make_inputs(3, 30, rng)

    m = Measurements.from_readings(30, readings, forecasts, previous)

    assert (m.step, m.hour, m.dayofweek, m.month) == (30, 6, 1, 3)
    np.testing.assert_allclose(m.indoor_temp, readings["indoor_temp"])
    np.testing.assert_allclose(m.previous_thermal_action, previous)
    assert m.setpoint.shape == (3, HORIZON) and m.price.shape == (HORIZON,)
    np.testing.assert_allclose(
        m.tracking_error, forecasts["indoor_temp_setpoint"][:, 1] - m.indoor_temp, rtol=1e-6
    )


def test_required_soc_is_zero_while_the_car_is_away(rng):
    readings, forecasts, previous = make_inputs(4, 0, rng)
    readings["ev_availability"] = np.array([1.0, 0.0, 1.0, 0.0])

    m = Measurements.from_readings(0, readings, forecasts, previous)

    np.testing.assert_array_equal(m.required_soc == 0, [False, True, False, True])


def test_one_house_may_send_scalars_and_one_dimensional_vectors(rng):
    readings, forecasts, previous = make_inputs(1, 7, rng)
    scalars = {k: float(v[0]) for k, v in readings.items()}
    vectors = {k: (v[0] if v.ndim == 2 else v) for k, v in forecasts.items()}

    m = Measurements.from_readings(7, scalars, vectors, float(previous[0]))

    assert m.num_houses == 1 and m.setpoint.shape == (1, HORIZON)


def test_missing_inputs_are_reported(rng):
    readings, forecasts, previous = make_inputs(2, 0, rng)
    del readings["ev_soc"], forecasts["solar_ghi"]

    with pytest.raises(KeyError, match="ev_soc.*solar_ghi"):
        Measurements.from_readings(0, readings, forecasts, previous)


def test_agent_selects_one_house_and_keeps_the_shared_vectors(rng):
    m = Measurements.from_readings(5, *make_inputs(3, 5, rng))

    one = m.agent(2)

    assert one.num_houses == 1 and one.step == 5
    np.testing.assert_array_equal(one.setpoint, m.setpoint[2:3])
    np.testing.assert_array_equal(one.ev_soc, m.ev_soc[2:3])
    np.testing.assert_array_equal(one.price, m.price)
