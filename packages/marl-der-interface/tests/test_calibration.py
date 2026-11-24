from dataclasses import replace

import numpy as np
import pytest
from observer_testkit import HORIZON, make_measurements

from marl_der_interface import ScaleFitter


def test_fitted_scales_are_robust_to_spikes_and_the_horizon_scales_times(rng):
    fitter = ScaleFitter()
    for step in range(200):
        m = make_measurements(2, step, rng)
        spike = 10.0 if step == 0 else 1.0  # 0.5% of the samples
        fitter.add(
            replace(
                m,
                price=np.full(HORIZON, -0.2 * spike),
                load=m.pv + 1.5,
                external_temp=np.full(HORIZON, 0.0),
                setpoint=np.full_like(m.setpoint, 20.0),
            )
        )

    scales = fitter.fit()

    assert scales.price_ref == pytest.approx(0.2)
    assert scales.net_load_ref == pytest.approx(1.5)
    assert scales.temp_ref == pytest.approx(20.0)
    assert scales.hours_ref == scales.setpoint_horizon == HORIZON


def test_fit_requires_measurements():
    with pytest.raises(RuntimeError):
        ScaleFitter().fit()
