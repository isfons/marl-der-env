"""What an action does to the houses: actuator limits, battery and thermal physics."""

import numpy as np


def test_physics_assumes_hourly_steps(env_config):
    # The SoC and temperature updates add one step's energy with no step length,
    # so they are only valid for 1 h steps.
    assert env_config["dt"]["control_interval_seconds"] == 3600.0


def test_random_rollout_respects_the_physics(make_env, random_actions):
    env = make_env()
    ev = env.param.ev
    free_steps = 0
    for action in random_actions(env):
        t, g = env.current_step, env.current_step_global
        soc = env.ev_soc[:, t].copy()
        obs, _, _, _, info = env.step(action)

        assert env.observation_space.contains(obs)

        # Battery: one direction at a time, idle while away, inside its limits.
        b_in, b_out = env.b_in[:, t], env.b_out[:, t]
        plugged = env.ev_availability[:, g] > 0
        soc_next = env.ev_soc[:, t + 1]
        assert np.all((b_in == 0) | (b_out == 0))
        assert not b_in[~plugged].any() and not b_out[~plugged].any()
        assert np.all(soc_next >= ev.ev_soc_min - 1e-4)
        assert np.all(soc_next <= ev.ev_battery_capacity + 1e-4)

        # Every kWh is accounted for, and no car leaves below its target.
        public = env.ev_public_charge[:, t]
        assert np.all(public >= 0)
        balance = soc + b_in - b_out - env.ev_trip_demand[:, g] + public
        np.testing.assert_allclose(soc_next, balance, atol=1e-4)
        departing = env.ev_time_to_departure[:, g] == 1
        required = env.ev_required_soc_departure[:, g]
        assert np.all(soc_next[departing] >= required[departing] - 1e-4)

        # A battery command inside the limits is applied unchanged.
        a = action[:, 1]
        commanded = np.where(a > 0, a * ev.ev_b_in_max, a * ev.ev_b_out_max)
        free = (
            plugged
            & ~info["ev_forced_charge"]
            & (commanded <= ev.ev_battery_capacity - soc)
            & (-commanded <= soc - ev.ev_soc_min)
        )
        np.testing.assert_allclose((b_in - b_out)[free], commanded[free], atol=1e-5)
        free_steps += int(free.sum())

        # Heat pump: one mode at a time.
        heat, cool = env.heating_load[:, t], env.cooling_load[:, t]
        assert np.all((heat == 0) | (cool == 0))
    assert free_steps > 0


def test_free_floating_house_decays_to_the_outdoor_temperature(make_env):
    # Closed-form solution of the RC model with no heating, no sun and a constant
    # outdoor temperature: T[t] - T_out = (T[0] - T_out) * (1 - 1 / RC) ** t.
    env = make_env()
    env.external_temp[:] = 5.0
    env.solar_ghi[:] = 0.0
    temp0 = env.indoor_temp[:, 0].copy()
    for _ in range(env.episode_len):
        env.step(np.zeros((env.num_prosumers, 2), np.float32))

    th = env.param.thermal
    rate = 1.0 - 1.0 / (
        th.building_thermal_resistance * th.building_thermal_capacitance
    )
    steps = np.arange(env.episode_len + 1)
    expected = 5.0 + (temp0 - 5.0)[:, None] * rate[:, None] ** steps
    np.testing.assert_allclose(env.indoor_temp, expected, atol=1e-3)


def test_energy_the_battery_cannot_supply_is_bought_publicly(make_env, env_config):
    # House 0 leaves next hour 5 kWh short and does not charge; house 1 drives 3 kWh
    # from 1 kWh above soc_min; house 2 leaves with more than its target.
    env = make_env(["house0", "house1", "house2"])  # paper config: shield off
    ev, g = env.param.ev, env.current_step_global
    soc = np.array([20.0, ev.ev_soc_min[1] + 1.0, 30.0], np.float32)
    env.ev_soc[:, 0] = soc
    env.ev_availability[:, g] = [1.0, 0.0, 1.0]
    env.ev_time_to_departure[:, g] = [1.0, 5.0, 1.0]
    env.ev_required_soc_departure[:, g] = [25.0, 0.0, 29.0]
    env.ev_trip_demand[:, g] = [0.0, 3.0, 0.0]

    *_, info = env.step(np.zeros((3, 2), np.float32))

    assert not env.ev_mobility_shield
    np.testing.assert_allclose(env.b_in[:, 0], 0.0)  # nothing forces a charge
    np.testing.assert_allclose(env.ev_public_charge[:, 0], [5.0, 2.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(
        env.ev_soc[:, 1], [25.0, ev.ev_soc_min[1], 30.0], atol=1e-5
    )
    np.testing.assert_allclose(
        env.get_readings()["ev_public_charge"], [5.0, 2.0, 0.0], atol=1e-5
    )
    # Billed once, at the public price.
    price = env_config["cost"]["price_public_ev_charge"]
    assert env.cost_param.k_ev_unmet == price
    np.testing.assert_allclose(
        info["cost"]["ev_unmet"], price * np.array([5.0, 2.0, 0.0]), atol=1e-5
    )


def test_battery_is_cut_only_at_its_physical_limits(make_env):
    # Full action on a nearly full, a nearly empty and an unplugged battery.
    env = make_env(["house0", "house1", "house2"])
    ev, g = env.param.ev, env.current_step_global
    env.ev_soc[:, 0] = [ev.ev_battery_capacity[0] - 1.0, ev.ev_soc_min[1] + 1.0, 20.0]
    env.ev_availability[:, g] = [1.0, 1.0, 0.0]
    env.ev_time_to_departure[:, g] = 100.0
    env.ev_trip_demand[:, g] = 0.0

    env.step(np.array([[0.0, 1.0], [0.0, -1.0], [0.0, 1.0]], np.float32))

    np.testing.assert_allclose(env.b_in[:, 0], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(env.b_out[:, 0], [0.0, 1.0, 0.0], atol=1e-5)


def test_shield_forces_the_charge_a_departure_needs(make_env):
    env = make_env(["house0"], shield=True)
    ev, g = env.param.ev, env.current_step_global
    soc = float(ev.ev_soc_min[0]) + 1.0
    env.ev_soc[0, 0] = soc
    env.ev_availability[0, g] = 1.0
    env.ev_time_to_departure[0, g] = 1.0
    env.ev_required_soc_departure[0, g] = soc + 3.0

    *_, info = env.step(np.array([[0.0, -1.0]], np.float32))  # asks to discharge

    np.testing.assert_allclose([env.b_in[0, 0], env.b_out[0, 0]], [3.0, 0.0], atol=1e-5)
    assert info["ev_forced_charge"][0]
    assert env.ev_public_charge[0, 0] == 0.0  # the shield met the target at home


def test_heat_pump_never_pushes_out_of_the_comfort_band(make_env):
    # House 0 is too cold, house 1 too hot, house 2 inside the band.
    env = make_env(["house0", "house1", "house2"])
    g, delta = env.current_step_global, env.cost_param.delta_temp
    setpoint = env.indoor_temp_setpoint[:, g + 1]
    env.indoor_temp[:, 0] = setpoint + np.array([-3.0, 3.0, 0.0]) * delta
    env._update_hvac_mode()

    env.step(np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], np.float32))

    heat, cool = env.heating_load[:, 0], env.cooling_load[:, 0]
    temp = env.indoor_temp[:, 1]
    assert heat[0] > 0 and temp[0] <= setpoint[0] + delta + 1e-4  # heats, no overshoot
    assert heat[1] == 0  # above the band only cooling is allowed
    assert cool[2] == 0 or temp[2] >= setpoint[2] - delta - 1e-4
