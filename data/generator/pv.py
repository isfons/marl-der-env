"""Rooftop PV generation from hourly weather with pvlib's PVWatts model."""

import os

import pandas as pd
from generator.weather import LATITUDE, LONGITUDE
from pvlib import temperature
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.pvsystem import PVSystem

DC_AC_RATIO = 1.1
INVERTER_EFFICIENCY = 0.96
TEMPERATURE_COEFFICIENT = -0.004  # 1/degC, crystalline silicon
DEFAULT_CAPACITY = 4.0  # kW


def sample_pv_generation(
    start: str,
    end: str,
    data_dir: str,
    capacity: float | None,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    timezone: str = "UTC",
    print_info: bool = False,
    dc_ac_ratio: float = DC_AC_RATIO,
) -> pd.Series:
    """
    Calculate PV generation for a given location and time period.

    Args:
        start: Start date/time in a format parseable by pandas (e.g., 'YYYY-MM-DD')
        end: End date/time in a format parseable by pandas (e.g., 'YYYY-MM-DD')
        data_dir: Dataset directory containing ``weather.csv``.
        capacity: Installed DC capacity of the array in kW. Default is 4 kW.
        latitude: Geographic latitude in decimal degrees. Default is the project site (generator.weather.LATITUDE).
        longitude: Geographic longitude in decimal degrees. Default is the project site (generator.weather.LONGITUDE).
        timezone: Timezone string (e.g., 'Europe/London'). Default is 'UTC'.
        print_info: If True, print annual production and system information. Default is False.
        dc_ac_ratio: Array DC rating over inverter DC input rating. Default is DC_AC_RATIO.

    Returns:
        pd.Series: Time series of AC power output in kW, indexed by datetime.
    """
    if capacity is None:
        capacity = DEFAULT_CAPACITY

    site = Location(latitude, longitude, tz=timezone)

    weather_data_dir = os.path.join(data_dir, "weather.csv")
    df = pd.read_csv(weather_data_dir, index_col=0, parse_dates=True)
    weather = df[
        [
            "external_temp",
            "solar_ghi",
            "solar_diff",
            "solar_dni",
        ]
    ]
    weather.columns = ["temp_air", "ghi", "dhi", "dni"]
    start = (
        start.tz_localize(weather.index.tzinfo)
        if pd.to_datetime(start).tzinfo is None
        else start
    )
    end = (
        end.tz_localize(weather.index.tzinfo)
        if pd.to_datetime(end).tzinfo is None
        else end
    )
    weather = weather.loc[start:end]

    array_w = capacity * 1000
    system = PVSystem(
        surface_tilt=site.latitude,
        surface_azimuth=180,
        module_parameters={"pdc0": array_w, "gamma_pdc": TEMPERATURE_COEFFICIENT},
        inverter_parameters={
            "pdc0": array_w / dc_ac_ratio,
            "eta_inv_nom": INVERTER_EFFICIENCY,
        },
        temperature_model_parameters=temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][
            "open_rack_glass_glass"
        ],
    )
    mc = ModelChain(
        system,
        site,
        aoi_model="physical",
        spectral_model="no_loss",
        losses_model="pvwatts",
    )

    mc.run_model(weather)

    pv_ac_kw = mc.results.ac / 1000
    pv_ac_kw = pv_ac_kw.clip(lower=0)

    if print_info:
        years = (pv_ac_kw.index.max() - pv_ac_kw.index.min()).days / 365.25
        annual_production = pv_ac_kw.sum() / years
        inverter_kw = capacity / dc_ac_ratio * INVERTER_EFFICIENCY
        print(f"Annual production: {annual_production:.0f} kWh")
        print(f"Installed capacity: {capacity} kW")
        print(f"Inverter AC rating: {inverter_kw:.2f} kW")

    return pv_ac_kw
