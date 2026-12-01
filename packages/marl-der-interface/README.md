# MARL-DER Interface

`marl-der-interface` provides shared observation and reward calculations for the
energy microgrid in [MARL_energy_flexibility](https://github.com/isfons/MARL_energy_flexibility)
and its HP2CDT edges. It requires Python 3.10+ and NumPy.

## Install

Lives in the marl-der-env repo. 
```bash
pip install "marl-der-interface @ git+https://github.com/isfons/marl-der-env@interface-v0.3.0#subdirectory=packages/marl-der-interface"
```
|Version|Compatibility with `MARL_energy_flexibility` repo|
|-------|-----------|
|0.2.0|environment semantics v7|
|0.3.0|environment semantics v8|

## Usage

Build household parameters from the setup configuration, then create an observer
using the feature names and comfort-band width saved with the policy:

```python
from marl_der_interface import HouseParams, Measurements, Observer, ObserverSpec

params = HouseParams.from_config(config)
spec = ObserverSpec(names=("hour_sin", "error", "ev_soc_frac"), delta_temp=1.0)
observer = Observer(spec, params)

measurements = Measurements.from_readings(
    step, readings, forecasts, previous_thermal_action
)
observation = observer.observe(measurements)  # shape: (number of houses, features)
```

`config` maps each house to its device `specs`. `readings` contains the current
device readings; `forecasts` contains shared hourly vectors (prices, outdoor
temperature and irradiance) and per-house vectors (setpoint, load and PV
generation). See `Measurements.from_readings` for the expected input names and
shapes.

To calculate a step's cost and reward, call
`transition_cost(readings, next_readings, params, cost_params)`, then pass its
result and `cost_params` to `reward`.
