"""Nothing the controllers observe is unknown at decision time."""

import json

import numpy as np
import pandas as pd
import pytest
from marl_der_interface.information import FORECAST_HORIZON, build_price_forecast

from marl_der_env.information import check_forecast_leakage


def test_price_vector_is_exact_when_published_and_blind_after():
    price = np.random.default_rng(0).normal(size=300).astype(np.float32)
    known = 8 + (np.arange(300) * 5) % 24  # day-ahead publication: 8..31 h ahead
    vectors = build_price_forecast(price, known, FORECAST_HORIZON)

    t = 120
    np.testing.assert_array_equal(vectors[t, : known[t]], price[t : t + known[t]])
    unpublished = price.copy()
    unpublished[t + known[t] :] += 100.0
    np.testing.assert_array_equal(
        build_price_forecast(unpublished, known, FORECAST_HORIZON)[t], vectors[t]
    )


def test_observation_sees_the_future_only_through_forecasts(make_env):
    env = make_env()
    for _ in range(5):
        env.step(np.zeros((env.num_prosumers, 2), np.float32))
    g = env.current_step_global

    def observe():
        return env.observer.observe(env.get_measurements())

    before = observe()
    env.domestic_load[:, g:] += 100.0
    env.pv_generation[:, g:] += 100.0
    env.solar_ghi[g:] += 1000.0
    env.external_temp[g + 1 :] += 30.0
    env.import_cost[g + 1 :] += 10.0
    np.testing.assert_array_equal(observe(), before)  # realized future: unseen

    env.forecasts["domestic_load"][:, g] += 100.0
    assert not np.array_equal(observe(), before)  # forecasts: seen


def test_forecasts_fitted_on_the_test_block_are_rejected(tmp_path):
    test_start = pd.Timestamp("2024-01-02", tz="UTC")
    config = {"root_dir": str(tmp_path), "data": {"forecasting": "f.npz"}}

    def write(development_end):
        metadata = json.dumps({"development_end": str(development_end)})
        np.savez(tmp_path / "f.npz", metadata_json=metadata)

    write(test_start - pd.Timedelta(hours=1))
    check_forecast_leakage(config, test_start)
    write(test_start + pd.Timedelta(hours=6))
    with pytest.raises(ValueError, match="overlaps the held-out block"):
        check_forecast_leakage(config, test_start)
