"""Octopus Agile import/export tariffs and their day-ahead publication schedule.

Agile prices are set day-ahead: the half-hourly rates for 23:00-23:00 (UK local
time) of the next tariff day are published around 16:00 local time. At any hour
the household therefore knows the exact prices of the next 8 to 31 hours.
"""

import json
import urllib.request
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from generator.carbon import load_carbon_intensity

OCTOPUS_API = "https://api.octopus.energy/v1/products"
# Successive Agile product versions; where their histories overlap the rates are
# identical, so earlier products only fill dates the later ones do not cover.
AGILE_PRODUCTS = {
    "import": ("AGILE-24-10-01", "AGILE-23-12-06", "AGILE-FLEX-22-11-25"),
    "export": ("AGILE-OUTGOING-19-05-13",),
}
AGILE_REGION = "C"  # London; matches data/original_data/octopus_electricity_price.csv
TARIFF_TZ = "Europe/London"
PUBLICATION_HOUR = 16  # local hour at which next-day prices become known
LAST_TARIFF_HOUR = 22  # local start hour of the last hourly slot of a tariff day
CARBON_PRICE = 41.84  # £/tonCO2eq https://www.gov.uk/government/publications/determinations-of-the-uk-ets-carbon-price/uk-ets-carbon-prices-for-use-in-civil-penalties-2025
MAX_FILLED_SLOTS = 4  # longest run of missing half-hours bridged by forward fill

DIR_ORIGINAL_DATA = Path("data/original_data")


def fetch_unit_rates(
    product: str, region: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Series:
    """Download half-hourly unit rates of one Octopus product and region.

    Parameters
    ----------
    product : str
        Octopus product code, e.g. ``"AGILE-24-10-01"``.
    region : str
        Distribution region letter.
    start, end : pd.Timestamp
        UTC period to download, end exclusive.

    Returns
    -------
    pd.Series
        Rates in p/kWh including VAT, indexed by UTC slot start.
    """
    tariff = f"E-1R-{product}-{region}"
    url = (
        f"{OCTOPUS_API}/{product}/electricity-tariffs/{tariff}/standard-unit-rates/"
        f"?period_from={start:%Y-%m-%dT%H:%MZ}&period_to={end:%Y-%m-%dT%H:%MZ}"
        "&page_size=1500"
    )
    records = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        records.extend(page["results"])
        url = page["next"]

    rates = pd.Series(
        [r["value_inc_vat"] for r in records],
        index=pd.to_datetime([r["valid_from"] for r in records], utc=True),
        dtype=float,
    )
    return rates[~rates.index.duplicated()].sort_index()


def load_agile_rates(
    direction: Literal["import", "export"],
    start: pd.Timestamp,
    end: pd.Timestamp,
    region: str = AGILE_REGION,
    cache_dir: Path = DIR_ORIGINAL_DATA,
) -> pd.Series:
    """Return half-hourly Agile rates, downloading them once into a cache file.

    Parameters
    ----------
    direction : Literal["import", "export"]
        Agile (import) or Agile Outgoing (export).
    start, end : pd.Timestamp
        UTC period, both inclusive at hourly resolution.
    region : str, default="C"
        Distribution region letter.
    cache_dir : Path, default=data/original_data
        Directory of the ``octopus_agile_<direction>_<region>.csv`` cache.

    Returns
    -------
    pd.Series
        Rates in p/kWh including VAT on a complete half-hourly UTC index.
    """
    slots = pd.date_range(start, end + pd.Timedelta(minutes=30), freq="30min")
    cache_path = Path.cwd() / cache_dir / f"octopus_agile_{direction}_{region}.csv"
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col="datetime", parse_dates=True)
        rates = cached["value_inc_vat"]
        if slots.isin(rates.index).all():
            return rates.reindex(slots)

    rates = pd.Series(dtype=float)
    for product in AGILE_PRODUCTS[direction]:
        rates = rates.combine_first(
            fetch_unit_rates(product, region, slots[0], slots[-1] + slots.freq)
        )
    rates = rates.reindex(slots)

    missing = rates.isna()
    longest_gap = missing.groupby((~missing).cumsum()).sum().max()
    if longest_gap > MAX_FILLED_SLOTS:
        raise ValueError(
            f"Agile {direction} rates miss {longest_gap} consecutive half-hours "
            f"between {start} and {end}."
        )
    rates = rates.ffill().bfill()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rates.rename("value_inc_vat").rename_axis("datetime").to_csv(cache_path)
    return rates


def load_carbon_cost(
    index: pd.DatetimeIndex, carbon_price: float = CARBON_PRICE
) -> pd.Series:
    """Return the hourly carbon cost of grid electricity in £/kWh.

    Uses the actual (not forecast) GB carbon intensity from the Carbon Intensity
    API, averaged over each hour.
    """
    intensity = load_carbon_intensity(index[0], index[-1] + pd.Timedelta(minutes=30))
    intensity = intensity.resample("h").mean().reindex(index)
    return intensity * carbon_price / 1e6  # gCO2eq/kWh -> £/kWh


def known_price_horizon(
    index: pd.DatetimeIndex,
    tz: str = TARIFF_TZ,
    publication_hour: int = PUBLICATION_HOUR,
    last_tariff_hour: int = LAST_TARIFF_HOUR,
) -> np.ndarray:
    """Return how many hourly prices are known at each hour, the current included.

    Before ``publication_hour`` the last known slot is today's
    ``last_tariff_hour``; from then on it is tomorrow's. Computed in local time,
    so daylight-saving changes are respected.

    Parameters
    ----------
    index : pd.DatetimeIndex
        Timezone-aware hourly decision times.
    tz : str, default="Europe/London"
        Timezone of the tariff day and publication time.
    publication_hour : int, default=16
        Local hour at which the next tariff day is published.
    last_tariff_hour : int, default=22
        Local start hour of the last hourly slot of a tariff day.

    Returns
    -------
    np.ndarray
        Integer horizon ``H`` such that prices of hours ``t .. t+H-1`` are known.
    """
    local = index.tz_convert(tz)
    days_ahead = pd.to_timedelta((local.hour >= publication_hour).astype(int), unit="D")
    last_slot = (
        local.tz_localize(None).normalize()
        + days_ahead
        + pd.Timedelta(hours=last_tariff_hour)
    ).tz_localize(tz)
    horizon = (last_slot - local) // pd.Timedelta(hours=1) + 1
    return np.asarray(horizon, dtype=np.int64)


def create_tariff_dataset(
    start: pd.Timestamp,
    end: pd.Timestamp,
    data_dir: str | Path,
    tz: str = "UTC",
    region: str = AGILE_REGION,
) -> pd.DataFrame:
    """Write the hourly tariff dataset ``grid_cost_coefficient.csv``.

    Columns (prices in £/kWh including VAT, hourly means of the half-hourly rates):

    - ``import_price``: Agile import price.
    - ``export_price``: Agile Outgoing export price.
    - ``carbon_cost``: carbon cost of grid electricity.
    - ``import_cost``: ``import_price + carbon_cost``, the cost of imported
      electricity charged by the environment.
    - ``price_horizon``: number of hourly prices known at that hour.

    Parameters
    ----------
    start, end : pd.Timestamp
        Period of the dataset, both inclusive.
    data_dir : str | Path
        Output dataset directory.
    tz : str, default="UTC"
        Timezone assumed for naive ``start``/``end``.
    region : str, default="C"
        Agile distribution region letter.

    Returns
    -------
    pd.DataFrame
        The written dataset.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    start = start.tz_localize(tz) if start.tzinfo is None else start
    end = end.tz_localize(tz) if end.tzinfo is None else end
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    index = pd.date_range(start, end, freq="h", name="datetime")

    def hourly_price(direction: Literal["import", "export"]) -> pd.Series:
        rates = load_agile_rates(direction, start, end, region=region)
        return rates.resample("h").mean().reindex(index) / 100  # p/kWh -> £/kWh

    df_out = pd.DataFrame(index=index)
    df_out["import_price"] = hourly_price("import")
    df_out["export_price"] = hourly_price("export")
    df_out["carbon_cost"] = load_carbon_cost(index)
    df_out["import_cost"] = df_out["import_price"] + df_out["carbon_cost"]
    df_out["price_horizon"] = known_price_horizon(index)
    if df_out.isna().any().any():
        raise ValueError("Tariff dataset has missing values.")

    out_path = Path(data_dir) / "grid_cost_coefficient.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=True)
    print("grid_cost_coefficient.csv dataset created successfully.")
    return df_out
