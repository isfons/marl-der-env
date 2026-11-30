"""GB national electricity demand from the NESO Data Portal (CKAN datastore API).

Two NESO packages are combined:

- ``historic-demand-data``: one datastore resource per calendar year ("Historic
  Demand Data YYYY"), published about 21 days in arrears and corrected
  retrospectively. These are authoritative.
- ``daily-demand-update``: the single resource "Demand Data Update", refreshed
  daily with roughly the latest two months. It fills the days the yearly
  resources do not cover yet. Only its actual (``A``) rows with a positive demand
  are used; ``F`` rows are embedded-generation forecasts with ``ND = 0``.

``ND`` is the National Demand outturn in MW (average over the settlement period).
``SETTLEMENT_DATE`` follows the Europe/London clock and period 1 starts at local
midnight, so days have 46, 48 or 50 half-hourly periods.
"""

from pathlib import Path

import pandas as pd
from generator.sources import (
    DIR_ORIGINAL_DATA,
    ApiError,
    fill_gaps,
    get_json,
    read_cache,
    to_utc,
    write_cache,
)

NESO_API = "https://api.neso.energy/api/3/action"
HISTORIC_PACKAGE = "historic-demand-data"
UPDATE_PACKAGE = "daily-demand-update"
UPDATE_RESOURCE = "Demand Data Update"
SETTLEMENT_TZ = "Europe/London"
PAGE_SIZE = 32000
SLOT = pd.Timedelta(minutes=30)
MAX_FILLED_SLOTS = 4  # longest run of missing half-hours bridged by forward fill
MAX_PATCHED_SLOTS = 7 * 48  # longest outage patched from the neighbouring week
CACHE_FILE = "api_neso_national_demand.csv"
DATE_FORMATS = ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y")  # formats differ between years


def _datastore_get(action: str, params: dict) -> dict:
    """Call a CKAN action and return its ``result``."""
    body = get_json(f"{NESO_API}/{action}", params)
    if not body.get("success"):
        raise ApiError(f"NESO {action} failed: {body.get('error')}")
    return body["result"]


def package_resources(package: str) -> dict[str, str]:
    """Return ``{resource name: resource id}`` of a NESO package."""
    result = _datastore_get("package_show", {"id": package})
    return {
        r["name"]: r["id"] for r in result["resources"] if r.get("datastore_active")
    }


def fetch_resource(resource_id: str) -> pd.DataFrame:
    """Download every record of a datastore resource.

    The response's ``_links.next`` is always present, so pages are requested until
    ``total`` records have been read.
    """
    records, offset = [], 0
    while True:
        result = _datastore_get(
            "datastore_search",
            {"resource_id": resource_id, "limit": PAGE_SIZE, "offset": offset},
        )
        records.extend(result["records"])
        offset += PAGE_SIZE
        if offset >= result["total"] or not result["records"]:
            return pd.DataFrame.from_records(records)


def _parse_settlement_date(values: pd.Series) -> pd.Series:
    for date_format in DATE_FORMATS:
        parsed = pd.to_datetime(values, format=date_format, errors="coerce")
        if parsed.notna().all():
            return parsed
    raise ValueError(f"Unrecognised SETTLEMENT_DATE format, e.g. {values.iloc[0]!r}.")


def settlement_start(dates: pd.Series, periods: pd.Series) -> pd.DatetimeIndex:
    """Return the UTC start of settlement periods.

    Parameters
    ----------
    dates : pd.Series
        Settlement dates in any of the NESO formats (local calendar day).
    periods : pd.Series
        Settlement periods, 1 starting at local midnight.

    Returns
    -------
    pd.DatetimeIndex
        UTC start instants; local midnight plus elapsed half-hours is correct on
        the 46- and 50-period clock-change days.
    """
    midnight = _parse_settlement_date(dates).dt.tz_localize(SETTLEMENT_TZ)
    offset = pd.to_timedelta((periods.astype(int) - 1) * 30, unit="min")
    return pd.DatetimeIndex(
        (midnight.dt.tz_convert("UTC") + offset).to_numpy(), tz="UTC"
    )


def national_demand(records: pd.DataFrame) -> pd.Series:
    """Convert a datastore table into actual ``ND`` (MW) indexed by UTC slot start."""
    if records.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    if "FORECAST_ACTUAL_INDICATOR" in records:
        records = records[records["FORECAST_ACTUAL_INDICATOR"] == "A"]
    records = records[records["ND"] > 0]
    demand = pd.Series(
        records["ND"].to_numpy(dtype=float),
        index=settlement_start(
            records["SETTLEMENT_DATE"], records["SETTLEMENT_PERIOD"]
        ),
    )
    return demand[~demand.index.duplicated()].sort_index()


def latest_demand_slot() -> pd.Timestamp:
    """Return the start of the most recent half-hour with published actual demand."""
    resources = package_resources(UPDATE_PACKAGE)
    return national_demand(fetch_resource(resources[UPDATE_RESOURCE])).index[-1]


def fetch_national_demand(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Download half-hourly National Demand.

    Parameters
    ----------
    start, end : pd.Timestamp
        UTC period, both inclusive.

    Returns
    -------
    pd.Series
        ``ND`` in MW indexed by UTC slot start; slots without valid data are absent.
    """
    resources = package_resources(HISTORIC_PACKAGE)
    years = range(
        start.tz_convert(SETTLEMENT_TZ).year, end.tz_convert(SETTLEMENT_TZ).year + 1
    )
    parts = [
        national_demand(fetch_resource(resources[f"Historic Demand Data {year}"]))
        for year in years
        if f"Historic Demand Data {year}" in resources
    ]
    demand = pd.concat(parts) if parts else pd.Series(dtype=float)
    if demand.empty or demand.index[-1] < end:
        update = package_resources(UPDATE_PACKAGE)[UPDATE_RESOURCE]
        demand = demand.combine_first(national_demand(fetch_resource(update)))
    return demand if demand.empty else demand.loc[start:end]


def load_national_demand(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str | None = None,
    cache_dir: Path = DIR_ORIGINAL_DATA,
    refresh: bool = False,
) -> pd.Series:
    """Return half-hourly GB National Demand, downloading it once into a cache file.

    NESO corrects the historic resources retrospectively; use ``refresh=True`` to
    pick up corrections.

    Parameters
    ----------
    start : pd.Timestamp | str
        First slot (UTC when naive).
    end : pd.Timestamp | str | None, default=None
        Last slot, inclusive (UTC when naive). ``None`` means the most recent
        published slot, which always re-downloads.
    cache_dir : Path, default=data/original_data
        Directory of the ``api_neso_national_demand.csv`` cache.
    refresh : bool, default=False
        Ignore the cache and download again.

    Returns
    -------
    pd.Series
        National Demand in MW on a complete half-hourly UTC index.

    Raises
    ------
    ValueError
        If NESO has not published the end of the period yet, or a gap is longer
        than ``MAX_PATCHED_SLOTS`` slots.
    """
    start = to_utc(start).floor("30min")
    if end is None:
        end, refresh = latest_demand_slot(), True
    end = to_utc(end).floor("30min")
    slots = pd.date_range(start, end, freq=SLOT)

    cache_path = Path.cwd() / cache_dir / CACHE_FILE
    cached = None if refresh else read_cache(cache_path, start, end)
    if cached is not None:
        demand = cached["national_demand_mw"]
    else:
        demand = fetch_national_demand(start, end)
        if not demand.empty:
            write_cache(demand.rename("national_demand_mw").to_frame(), cache_path)
    demand = demand.reindex(slots)

    last = demand.last_valid_index()
    if last is None or last < end - MAX_FILLED_SLOTS * SLOT:
        raise ValueError(
            f"NESO demand is only published until {last}; requested {end}."
        )
    return fill_gaps(demand, MAX_FILLED_SLOTS, "NESO demand", MAX_PATCHED_SLOTS).rename(
        "national_demand_mw"
    )
