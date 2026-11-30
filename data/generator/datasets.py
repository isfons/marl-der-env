import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from generator.car import EVSampler
from generator.carbon import latest_carbon_slot
from generator.demand import latest_demand_slot, load_national_demand
from generator.pv import sample_pv_generation
from generator.sources import clear_cache, to_utc
from generator.tariff import create_tariff_dataset
from generator.weather import latest_weather_hour, load_weather
from numpy.typing import NDArray

from marl_der_env.config import extract_agent_number, load_config

EV_BASE_SEED = 32
DEMAND_NOISE_BASE_SEED = 33
N_HOUSEHOLDS_UK = 28_000_000  # https://www.ons.gov.uk/peoplepopulationandcommunity/birthsdeathsandmarriages/families/bulletins/familiesandhouseholds/2023


def add_gaussian_noise(
    data: NDArray,
    std: NDArray,
    window: int = 3,
    rng: np.random.Generator | None = None,
) -> NDArray:
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.normal(0, std)
    noise = (
        pd
        .DataFrame(noise)
        .rolling(window=window, min_periods=1, center=True)
        .mean()
        .to_numpy()
    ).squeeze()
    return data + noise


def create_weather_dataset(start, end, data_dir: str, tz: str = "UTC"):
    DIR_WEATHER_DATA_OUT = Path(data_dir) / "weather.csv"

    start, end = to_utc(start, tz), to_utc(end, tz)
    df_in = load_weather(start, end)
    df_in.index.name = "datetime"

    base_columns = {
        "external_temp": "T2M",
        # "outdoor_relative_humidity": "RH2M",
        "solar_diff": "ALLSKY_SFC_SW_DIFF",
        "solar_dni": "ALLSKY_SFC_SW_DNI",
        "solar_ghi": "ALLSKY_SFC_SW_DWN",
    }

    df_out = df_in[list(base_columns.values())].rename(
        columns={src: name for name, src in base_columns.items()}
    )
    df_out["month_sin"] = np.sin(2 * np.pi * df_out.index.month / 12)
    df_out["hour_sin"] = np.sin(2 * np.pi * df_out.index.hour / 24)
    df_out["dow_sin"] = np.sin(2 * np.pi * (df_out.index.weekday + 1) / 7)
    df_out["month_cos"] = np.cos(2 * np.pi * df_out.index.month / 12)
    df_out["hour_cos"] = np.cos(2 * np.pi * df_out.index.hour / 24)
    df_out["dow_cos"] = np.cos(2 * np.pi * (df_out.index.weekday + 1) / 7)
    df_out = df_out.loc[start:end]
    DIR_WEATHER_DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    if Path.exists(Path.cwd() / DIR_WEATHER_DATA_OUT):
        (Path.cwd() / DIR_WEATHER_DATA_OUT).unlink()
    df_out.to_csv(Path.cwd() / DIR_WEATHER_DATA_OUT, index=True)
    print("weather.csv dataset created successfully.")


def sample_car_data(
    start, end, car_data: dict | None = None, tz: str = "UTC", seed: int | tuple = 32
) -> pd.DataFrame:
    simulation_time = pd.date_range(start=start, end=end, freq="h", tz=tz)
    car = EVSampler(simulation_time, car_data=car_data, seed=seed)
    df = car.generate_data_ev()

    # dir_out = rf"data\datasets\{car.car_id}.csv"
    # df.to_csv(Path.cwd() / dir_out, index=True)
    # print(f"{car.car_id}.csv dataset created successfully.")

    return df


def create_household_dataset(
    start,
    end,
    prosumer_data: dict,
    data_dir: str,
    tz: str = "UTC",
) -> None:
    prosumer_id = prosumer_data["data_file"].removesuffix(".csv")
    specs = prosumer_data.get("specs", {})

    out_path = Path(data_dir) / f"{prosumer_id}.csv"

    domestic_load_arr = sample_domestic_load(
        start, end, seed=(DEMAND_NOISE_BASE_SEED, extract_agent_number(prosumer_id))
    )
    pv_generation_df = sample_pv_generation(
        start, end, data_dir, capacity=specs.get("pv_installed_capacity"), timezone=tz
    )
    car_df = sample_car_data(
        start,
        end,
        car_data={k: v for k, v in specs.items() if k.startswith("ev_")},
        tz=tz,
        seed=(EV_BASE_SEED, extract_agent_number(prosumer_id)),
    )
    temperature_setpoints_df = define_indoor_temp_setpoint(start, end, tz=tz)

    df_out = pd.DataFrame(index=pd.date_range(start=start, end=end, freq="h", tz=tz))
    df_out["domestic_load"] = domestic_load_arr
    df_out["pv_generation"] = pv_generation_df.values
    df_out["indoor_temp_setpoint"] = temperature_setpoints_df.values

    df_out = pd.concat([df_out, car_df], axis=1)
    df_out.index.name = "datetime"

    if Path.exists(out_path):
        out_path.unlink()
    df_out.to_csv(out_path, index=True)
    print(f"{prosumer_id}.csv dataset created successfully.")


def define_indoor_temp_setpoint(start: str, end: str, tz: str = "UTC") -> pd.DataFrame:
    """
    Generate hourly indoor temperature setpoints for London based on season and time of day.

    Args:
        start: Start date/time in a format parseable by pandas (e.g., 'YYYY-MM-DD')
        end: End date/time in a format parseable by pandas (e.g., 'YYYY-MM-DD')
        timezone: Timezone string (e.g., 'Europe/London'). Default is 'Europe/London'.

    Returns:
        pd.DataFrame: Hourly indoor temperature setpoints in °C, indexed by datetime.
    """
    date_index = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    df_temp = pd.DataFrame(index=date_index, columns=["indoor_temp_setpoint"])

    month = date_index.month
    hour = date_index.hour

    day_temp = np.where(
        month.isin([12, 1, 2]),
        21,
        np.where(month.isin([3, 4, 5]), 20, np.where(month.isin([6, 7, 8]), 22, 20)),
    )
    night_temp = np.where(
        month.isin([12, 1, 2]),
        18,
        np.where(month.isin([3, 4, 5]), 17, np.where(month.isin([6, 7, 8]), 20, 17)),
    )

    is_day = (hour >= 7) & (hour < 22)
    df_temp["indoor_temp_setpoint"] = np.where(is_day, day_temp, night_temp)

    return df_temp


def read_domestic_demand_dataset(start, end, tz: str = "UTC"):
    start, end = to_utc(start, tz), to_utc(end, tz)
    # Hours average the two half-hourly National Demand outturns.
    national_demand = load_national_demand(start, end + pd.Timedelta(minutes=30))
    national_demand = national_demand.resample("h").mean().loc[start:end]

    # Convert from MW to kW and scale down to per household demand
    return national_demand * 1000 / N_HOUSEHOLDS_UK


def sample_domestic_load(start, end, seed: int | tuple | None = None):
    domestic_loads = read_domestic_demand_dataset(start, end)
    domestic_loads.ffill(inplace=True)

    peak_demand_morning = domestic_loads.between_time("07:00", "10:00")
    peak_demand_evening = domestic_loads.between_time("17:00", "22:00")
    peak_demand = pd.concat([peak_demand_morning, peak_demand_evening]).sort_index()
    off_peak_demand = domestic_loads[~domestic_loads.index.isin(peak_demand.index)]
    peak_std = peak_demand.std()
    off_peak_std = off_peak_demand.std()

    std = np.ones_like(domestic_loads) * peak_std
    std[~domestic_loads.index.isin(peak_demand.index)] = off_peak_std
    domestic_loads = add_gaussian_noise(
        domestic_loads.values, std, window=5, rng=np.random.default_rng(seed)
    )

    return np.clip(domestic_loads, 0, None)


def read_env_config(config_file: str) -> list[dict]:
    with open(config_file) as file:
        data = json.load(file)

    scenarios = data["scenarios"]
    env_data = {}
    env_data["start_date"] = scenarios.get("start_date", "2023-01-01 00:00:00")
    env_data["start_date"] = pd.to_datetime(env_data["start_date"], errors="coerce")
    env_data["end_date"] = scenarios.get(
        "end_date", env_data["start_date"] + timedelta(days=365)
    )
    env_data["end_date"] = pd.to_datetime(env_data["end_date"], errors="coerce")

    assert env_data["start_date"] < env_data["end_date"], (
        "start_date must be before end_date"
    )
    assert env_data["start_date"] >= datetime.strptime(
        "2023-01-01 00:00:00", "%Y-%m-%d %H:%M:%S"
    ), "start_date must be after 2023-01-01"

    env_data["episode_len"] = scenarios.get("episode_len", "168")
    env_data["prosumers"] = load_config(config_file)["prosumers"]
    return env_data


def latest_data_end() -> pd.Timestamp:
    """Return the last hour for which every API source has complete data.

    NASA irradiances trail real time the most. The two half-hourly sources must
    cover both halves of the last hour.
    """

    def last_full_hour(last_slot: pd.Timestamp) -> pd.Timestamp:
        return (last_slot + pd.Timedelta(minutes=30)).floor("h") - pd.Timedelta(hours=1)

    return min(
        latest_weather_hour(),
        last_full_hour(latest_demand_slot()),
        last_full_hour(latest_carbon_slot()),
    )


def set_config_end_date(config_file: str | Path, end: pd.Timestamp) -> None:
    """Overwrite ``end_date`` in a JSON environment configuration, keeping its layout."""
    path = Path(config_file)
    text = path.read_text()
    text, count = re.subn(
        r'("end_date"\s*:\s*)"[^"]*"', rf'\g<1>"{end:%Y-%m-%d %H:%M:%S}"', text
    )
    if count != 1:
        raise ValueError(f"Expected exactly one end_date in {path}, found {count}.")
    path.write_text(text)


def run_data_generation(
    config_file: str | None = None,
    data_dir: str | None = None,
    end_date: str | None = None,
    refresh: bool = False,
) -> None:
    """Regenerate the datasets of a configuration from the current API data.

    Parameters
    ----------
    config_file : str | None
        Environment configuration file.
    data_dir : str | None
        Dataset directory below ``data/datasets``.
    end_date : str | None, default=None
        Overrides the configuration's ``end_date``; ``"latest"`` uses the most
        recent hour every source has published (see ``latest_data_end``) and
        also overwrites ``end_date`` in ``config_file`` once the datasets are written.
    refresh : bool, default=False
        Delete the cached API downloads first, picking up retrospective
        corrections and new data.
    """
    save_path = (
        Path.cwd() / "data" / "datasets" / data_dir
        if data_dir
        else Path.cwd() / "data" / "datasets"
    )
    data = read_env_config(config_file) if config_file else {}
    if refresh:
        clear_cache()
    start = data["start_date"]
    end = data["end_date"]
    if end_date is not None:
        end = latest_data_end() if end_date == "latest" else pd.Timestamp(end_date)
        end = to_utc(end).tz_localize(None)
        assert start < end, "start_date must be before end_date"
        print(f"Generating datasets until {end}.")
    create_weather_dataset(start, end, save_path)
    create_tariff_dataset(start, end, save_path)
    for prosumer_data in data["prosumers"].values():
        create_household_dataset(start, end, prosumer_data, save_path)
    if end_date == "latest":
        set_config_end_date(config_file, end)
        print(f"end_date of {config_file} set to {end}.")
