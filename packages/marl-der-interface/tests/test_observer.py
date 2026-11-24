import json

import numpy as np
import pytest
from observer_testkit import make_measurements, make_params

from marl_der_interface import (
    FEATURES,
    STATIC_FEATURES,
    FeatureScales,
    Observer,
    ObserverSpec,
)

ALL_NAMES = tuple(FEATURES) + tuple(STATIC_FEATURES)


def spec(names=ALL_NAMES, window=4):
    return ObserverSpec(names=names, delta_temp=2.0, window=window)


def test_observation_has_one_column_per_feature_and_is_clipped(rng):
    observer = Observer(spec(), make_params(3))

    obs = observer.observe(make_measurements(3, 0, rng))

    assert obs.shape == (3, len(ALL_NAMES)) and obs.dtype == np.float32
    assert np.all(np.abs(obs) <= FeatureScales().clip)


def test_static_features_are_the_scaled_house_parameters(rng):
    params = make_params(2)
    names = ("hp_cop", "building_ua_coeff")
    observer = Observer(spec(names), params)

    obs = observer.observe(make_measurements(2, 0, rng))

    def scaled(x, name):
        _, low, high = STATIC_FEATURES[name]
        return (x - (low + high) / 2) / ((high - low) / 2)

    np.testing.assert_allclose(obs[:, 0], scaled(params.thermal.hp_cop, "hp_cop"), rtol=1e-6)
    ua = 1.0 / params.thermal.building_thermal_resistance
    np.testing.assert_allclose(obs[:, 1], scaled(ua, "building_ua_coeff"), rtol=1e-5)


def test_population_ranges_are_ordered():
    reversed_ranges = [n for n, (_, low, high) in STATIC_FEATURES.items() if low >= high]
    assert not reversed_ranges


def test_error_features_follow_the_tracking_error_memory(rng):
    observer = Observer(spec(("error", "error_int", "error_der"), window=4), make_params(2))
    errors = []
    for step in range(6):
        m = make_measurements(2, step, rng)
        errors.append(m.tracking_error)
        obs = observer.observe(m)

    np.testing.assert_allclose(obs[:, 0], errors[-1] / 2.0, rtol=1e-5)
    np.testing.assert_allclose(obs[:, 1], np.sum(errors[-4:], axis=0) / 8.0, rtol=1e-5)
    np.testing.assert_allclose(obs[:, 2], (errors[-1] - errors[-2]) / 2.0, rtol=1e-5)


def test_one_house_alone_sees_what_it_sees_among_others():
    # An edge observes one house; training observes all of them together.
    params = make_params(3)
    together = Observer(spec(), params)
    alone = [Observer(spec(), params.agent(i)) for i in range(3)]
    rng = np.random.default_rng(1)
    for step in range(30):
        m = make_measurements(3, step, rng)
        joint = together.observe(m)
        for i, observer in enumerate(alone):
            np.testing.assert_array_equal(observer.observe(m.agent(i))[0], joint[i])


def test_a_new_episode_restarts_the_memory(rng):
    observer = Observer(spec(("error_int",), window=10), make_params(1))
    for step in range(5):
        observer.observe(make_measurements(1, step, rng))
    first = make_measurements(1, 0, rng)

    obs = observer.observe(first)

    np.testing.assert_allclose(obs[:, 0], first.tracking_error / 20.0, rtol=1e-5)


def test_spec_round_trips_through_json_and_reads_an_env_config():
    original = spec(("error", "hp_cop"), window=6)
    assert ObserverSpec.from_dict(json.loads(json.dumps(original.to_dict()))) == original

    config = {
        "observations": {"error": {"active": True}, "p_imp": {"active": False}},
        "cost": {"delta_temp": 1.5},
        "feature_scales": {"price_ref": 0.25},
    }
    from_config = ObserverSpec.from_env_config(config)
    assert from_config.names == ("error",) and from_config.delta_temp == 1.5
    assert from_config.scales.price_ref == 0.25 and from_config.window == 12


def test_unknown_features_are_rejected():
    with pytest.raises(ValueError, match="not implemented"):
        spec(("error", "unknown_feature"))
