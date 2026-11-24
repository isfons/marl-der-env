"""Fit the FeatureScales of a policy from the measurements of its training data."""

import numpy as np
from numpy.typing import NDArray

from marl_der_interface.measurements import Measurements
from marl_der_interface.observer import FeatureScales

STC_IRRADIANCE = 1000.0  # W/m², irradiance at which PV capacity is rated

FITTED_SCALES = {  # scale -> raw quantity it normalizes, in physical units
    "price_ref": lambda m: m.price[:13],
    "net_load_ref": lambda m: m.load[:, :6] - m.pv[:, :6],
    "temp_ref": lambda m: m.setpoint[:, 1] - m.external_temp[0],
}


class ScaleFitter:
    """Collect the measurements of the training steps, then ``fit`` the scales."""

    def __init__(self) -> None:
        self._samples: dict[str, list[NDArray]] = {name: [] for name in FITTED_SCALES}
        self._horizon: int | None = None

    def add(self, m: Measurements) -> None:
        for name, raw in FITTED_SCALES.items():
            self._samples[name].append(np.abs(raw(m)).ravel())
        self._horizon = m.price.shape[0]

    def fit(self, quantile: float = 0.99, clip: float = 5.0) -> FeatureScales:
        """Return the ``quantile`` of ``|raw|`` of each fitted scale, rounded to 3
        significant digits, and the forecast horizon as the scale of times."""
        if self._horizon is None:
            raise RuntimeError("add must be called before fit.")
        fitted = {
            name: float(f"{np.quantile(np.concatenate(s), quantile):.3g}")
            for name, s in self._samples.items()
        }
        return FeatureScales(
            **fitted,
            hours_ref=float(self._horizon),
            setpoint_horizon=float(self._horizon),
            ghi_ref=STC_IRRADIANCE,
            clip=clip,
        )
