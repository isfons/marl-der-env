"""Observations and rewards shared by marl_der and HP2CDT edges.

Depends on NumPy only. An edge builds ``HouseParams`` from its device specs and an
``Observer`` from the ``ObserverSpec`` saved with the policy, then, every step,
``observer.observe(Measurements.from_readings(step, readings, forecasts,
previous_thermal_action))``. When the readings of the next step arrive, it rewards
the step with ``reward(transition_cost(readings, next_readings, params,
cost_param), cost_param)``.
"""

from marl_der_interface.calibration import ScaleFitter
from marl_der_interface.cost import (
    DECISION_READINGS,
    OUTCOME_READINGS,
    CostBreakdown,
    CostParameters,
    cost_function,
    reward,
    transition_cost,
)
from marl_der_interface.information import (
    FLOW_LAG,
    FORECAST_HORIZON,
    FORECAST_STREAMS,
    PRICE_STREAMS,
    build_price_forecast,
    build_schedule_vectors,
)
from marl_der_interface.measurements import Measurements
from marl_der_interface.observer import (
    FEATURES,
    STATIC_FEATURES,
    FeatureScales,
    Observer,
    ObserverSpec,
    time_to_change,
)
from marl_der_interface.params import (
    HOUSE_SPECS,
    BaseParams,
    EVParams,
    HouseParams,
    PVParams,
    ThermalModelParams,
)
from marl_der_interface.tracking import (
    DEFAULT_ERROR_WINDOW,
    ErrorState,
    TrackingErrorFilter,
)

__all__ = [
    "DECISION_READINGS",
    "DEFAULT_ERROR_WINDOW",
    "FEATURES",
    "FLOW_LAG",
    "FORECAST_HORIZON",
    "FORECAST_STREAMS",
    "HOUSE_SPECS",
    "OUTCOME_READINGS",
    "PRICE_STREAMS",
    "STATIC_FEATURES",
    "BaseParams",
    "CostBreakdown",
    "CostParameters",
    "ErrorState",
    "EVParams",
    "FeatureScales",
    "HouseParams",
    "Measurements",
    "Observer",
    "ObserverSpec",
    "PVParams",
    "ScaleFitter",
    "ThermalModelParams",
    "TrackingErrorFilter",
    "build_price_forecast",
    "build_schedule_vectors",
    "cost_function",
    "reward",
    "time_to_change",
    "transition_cost",
]
