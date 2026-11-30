"""The forecasts the policy and the expert observe are fitted without the future."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from marl_der_env.forecasting import (  # noqa: E402  (after importorskip)
    ForecastData,
    cross_fit,
    decision_features,
    training_rows,
)


def _data(n_hours: int, n_prosumers: int = 2, seed: int = 0) -> ForecastData:
    rng = np.random.default_rng(seed)
    hours = np.arange(n_hours)
    daily = np.sin(2 * np.pi * hours / 24)
    index = pd.date_range("2024-01-01", periods=n_hours, freq="h", tz="UTC")
    return ForecastData(
        index=index,
        external_temp=(10 + 5 * daily + rng.normal(0, 0.3, n_hours)).astype(np.float32),
        solar_ghi=np.clip(300 * daily, 0, None).astype(np.float32),
        pv_generation=np.clip(
            np.outer(daily, np.arange(1, n_prosumers + 1)), 0, None
        ).astype(np.float32),
        domestic_load=(
            1
            + 0.3 * np.outer(daily, np.ones(n_prosumers))
            + rng.normal(0, 0.05, (n_hours, n_prosumers))
        ).astype(np.float32),
        prosumer_ids=[f"house{i}" for i in range(n_prosumers)],
    )


def test_decision_features_use_nothing_after_the_decision_time():
    data = _data(200)
    flow_lag = 1
    t = 100
    changed = _data(200)
    changed.external_temp[t + 1 :] += 50.0
    changed.solar_ghi[t:] += 50.0
    changed.pv_generation[t:] += 50.0
    changed.domestic_load[t:] += 50.0

    original, _ = decision_features(data, flow_lag)
    perturbed, _ = decision_features(changed, flow_lag)

    np.testing.assert_array_equal(original[: t + 1], perturbed[: t + 1])
    assert not np.array_equal(original[t + 2], perturbed[t + 2])


@pytest.mark.parametrize("held_out", [(0, 40), (40, 80), (80, 120)])
def test_training_samples_never_overlap_the_held_out_block(held_out):
    window, horizon, n_rows, dev_end, lag = 8, 6, 160, 119, 1
    lo, hi = held_out

    rows = training_rows(
        n_rows, window, horizon, dev_end, held_out=held_out, flow_lag=lag
    )

    held_out_span = set(range(lo - window + 1 - lag, hi + horizon - 1))
    for t in rows:
        span = set(range(t - window + 1 - lag, t + horizon))
        assert not span & held_out_span
        assert t + horizon - 1 <= dev_end
    assert rows.size > 0


def _cross_fit(data, **kwargs):
    options = {
        "n_folds": 2,
        "window_width": 8,
        "horizon": 6,
        "hidden_size": 8,
        "epochs": 2,
        "batch_size": 64,
        "seed": 3,
    }
    return cross_fit(data, **{**options, **kwargs})


def test_held_out_block_forecasts_do_not_depend_on_its_own_future():
    horizon = 6
    data = _data(300)
    changed = _data(300)
    first_block_end = 110
    # Hours right after the block are targets of its last samples, so no model
    # that forecasts the block may have been trained on them.
    changed.external_temp[first_block_end : first_block_end + horizon - 1] += 30.0
    changed.pv_generation[first_block_end : first_block_end + horizon - 1] += 30.0
    changed.domestic_load[first_block_end : first_block_end + horizon - 1] += 30.0

    original, _ = _cross_fit(data, development_end_idx=219)
    perturbed, _ = _cross_fit(changed, development_end_idx=219)

    for name in original:
        block = np.s_[..., :first_block_end, :]
        np.testing.assert_array_equal(original[name][block], perturbed[name][block])
    later = np.s_[..., first_block_end:220, :]
    assert not np.array_equal(
        original["pv_generation"][later], perturbed["pv_generation"][later]
    )
