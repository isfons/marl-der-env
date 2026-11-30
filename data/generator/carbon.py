"""GB national carbon intensity from the official Carbon Intensity API.

``GET /intensity/{from}/{to}`` returns half-hourly national intensity in
gCO2eq/kWh with UTC slot boundaries. ``actual`` is the outturn estimate and is
null for the most recent slots; ``forecast`` is always present. The API accepts
at most 14 days per request in its documentation, so longer periods are
downloaded in 14-day windows.
"""

from pathlib import Path

import pandas as pd
from generator.sources import (
    DIR_ORIGINAL_DATA,
    fill_gaps,
    get_json,
    read_cache,
    to_utc,
    write_cache,
)

CARBON_API = "https://api.carbonintensity.org.uk/intensity"
MAX_DAYS_PER_REQUEST = 14
SLOT = pd.Timedelta(minutes=30)
MAX_FILLED_SLOTS = 4  # longest run of missing half-hours bridged by forward fill
MAX_PATCHED_SLOTS = 7 * 48  # longest outage patched from the neighbouring week
CACHE_FILE = "api_carbon_intensity.csv"
STAMP = "%Y-%m-%dT%H:%MZ"


def fetch_carbon_intensity(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Download half-hourly national carbon intensity.

    Parameters
    ----------
    start, end : pd.Timestamp
        UTC period; slots starting in ``[start, end)`` are returned.

    Returns
    -------
    pd.DataFrame
        ``actual`` and ``forecast`` in gCO2eq/kWh, indexed by UTC slot start.
        ``actual`` is ``NaN`` where the API has not published it yet.
    """
    records = []
    window_start = start
    while window_start < end:
        window_end = min(window_start + pd.Timedelta(days=MAX_DAYS_PER_REQUEST), end)
        page = get_json(f"{CARBON_API}/{window_start:{STAMP}}/{window_end:{STAMP}}")
        records.extend(page["data"])
        window_start = window_end

    index = pd.to_datetime([r["from"] for r in records], utc=True)
    frame = pd.DataFrame(
        {
            # Either field may be null or absent in individual slots.
            "actual": [r["intensity"].get("actual") for r in records],
            "forecast": [r["intensity"].get("forecast") for r in records],
        },
        index=index,
        dtype=float,
    )
    # Windows share their boundary slot and the API also returns the slot that
    # ends at the window start.
    frame = frame[~frame.index.duplicated()].sort_index()
    return frame.loc[(frame.index >= start) & (frame.index < end)]


def latest_carbon_slot() -> pd.Timestamp:
    """Return the start of the most recent half-hour with a published ``actual``."""
    now = pd.Timestamp.now(tz="UTC").floor("30min")
    recent = fetch_carbon_intensity(now - pd.Timedelta(days=3), now + SLOT)["actual"]
    return recent.dropna().index[-1]


def load_carbon_intensity(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str | None = None,
    cache_dir: Path = DIR_ORIGINAL_DATA,
    refresh: bool = False,
) -> pd.Series:
    """Return half-hourly GB carbon intensity, downloading it once into a cache file.

    Slots without a published ``actual`` take the API ``forecast``; remaining
    isolated gaps are forward filled.

    Parameters
    ----------
    start : pd.Timestamp | str
        First slot (UTC when naive).
    end : pd.Timestamp | str | None, default=None
        Last slot, inclusive (UTC when naive). ``None`` means the most recent
        slot with a published ``actual``, which always re-downloads.
    cache_dir : Path, default=data/original_data
        Directory of the ``api_carbon_intensity.csv`` cache.
    refresh : bool, default=False
        Ignore the cache and download again.

    Returns
    -------
    pd.Series
        Carbon intensity in gCO2eq/kWh on a complete half-hourly UTC index.

    Raises
    ------
    ValueError
        If the API has no data for the end of the period, or leaves a gap longer
        than ``MAX_PATCHED_SLOTS`` slots.
    """
    start = to_utc(start).floor("30min")
    if end is None:
        end, refresh = latest_carbon_slot(), True
    end = to_utc(end).floor("30min")
    slots = pd.date_range(start, end, freq=SLOT)

    cache_path = Path.cwd() / cache_dir / CACHE_FILE
    raw = None if refresh else read_cache(cache_path, start, end)
    if raw is None:
        raw = fetch_carbon_intensity(start, end + SLOT)
        if raw.empty:
            raise ValueError(
                f"No carbon intensity published between {start} and {end}."
            )
        # Slots whose actual is still unpublished are not cached, or the forecast
        # fallback would be frozen in.
        write_cache(raw.loc[: raw["actual"].last_valid_index()], cache_path)
    raw = raw.reindex(slots)

    published = raw["actual"].dropna()
    if published.empty or published.index[-1] < end - MAX_FILLED_SLOTS * SLOT:
        latest = published.index[-1] if not published.empty else None
        raise ValueError(
            f"Carbon intensity is only published until {latest}; requested {end}."
        )
    intensity = raw["actual"].fillna(raw["forecast"])
    return fill_gaps(
        intensity, MAX_FILLED_SLOTS, "Carbon intensity", MAX_PATCHED_SLOTS
    ).rename("carbon_intensity")
