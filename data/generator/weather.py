"""Hourly weather from the NASA POWER hourly point API.

``GET /api/temporal/hourly/point`` with ``time-standard=UTC`` returns one value
per UTC hour (timestamp ``YYYYMMDDHH``) and parameter, with ``-999`` marking
missing values. Units: ``T2M`` degC, ``RH2M`` %, irradiances in Wh/m^2 per hour,
which equals the hourly mean in W/m^2 that pvlib expects.

The sources differ in latency: temperature and humidity are available a few days
after the fact, whereas the all-sky irradiances (CERES SYN1deg) trail by about
three months. The most recent complete hour is therefore set by the irradiances.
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

POWER_API = "https://power.larc.nasa.gov/api/temporal/hourly/point"
PARAMETERS = (
    "T2M",
    "RH2M",
    "ALLSKY_SFC_SW_DIFF",
    "ALLSKY_SFC_SW_DNI",
    "ALLSKY_SFC_SW_DWN",
)
LATITUDE = 51.5  # London; the project site, also used for the PV model
LONGITUDE = -0.18
HOUR = pd.Timedelta(hours=1)
MAX_FILLED_HOURS = 3  # longest run of missing hours bridged by forward fill
MAX_PATCHED_HOURS = 7 * 24  # longest outage patched from the neighbouring week
LOOKBACK_DAYS = 400  # window searched for the most recent complete hour


def fetch_nasa_power(
    start: pd.Timestamp,
    end: pd.Timestamp,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
) -> pd.DataFrame:
    """Download hourly NASA POWER weather for one location, one year per request.

    Parameters
    ----------
    start, end : pd.Timestamp
        UTC period, both inclusive. Hours not yet published are returned as ``NaN``.
    latitude, longitude : float
        Location in decimal degrees.

    Returns
    -------
    pd.DataFrame
        One column per entry of ``PARAMETERS``, indexed by UTC hour start.
    """
    end = min(end, pd.Timestamp.now(tz="UTC").floor("h"))
    if start > end:
        return pd.DataFrame(
            columns=PARAMETERS, index=pd.DatetimeIndex([], tz="UTC"), dtype=float
        )
    frames = []
    for year in range(start.year, end.year + 1):
        first = max(start, pd.Timestamp(year=year, month=1, day=1, tz="UTC"))
        last = min(end, pd.Timestamp(year=year, month=12, day=31, tz="UTC"))
        body = get_json(
            POWER_API,
            {
                "parameters": ",".join(PARAMETERS),
                "community": "RE",
                "latitude": latitude,
                "longitude": longitude,
                "start": f"{first:%Y%m%d}",
                "end": f"{last:%Y%m%d}",
                "format": "JSON",
                "time-standard": "UTC",
            },
        )
        try:
            parameter = body["properties"]["parameter"]
            fill_value = body["header"]["fill_value"]
        except KeyError as error:
            raise ApiError(
                f"NASA POWER returned no data: {body.get('messages')}"
            ) from error
        frame = pd.DataFrame(
            {name: parameter[name] for name in PARAMETERS}, dtype=float
        )
        frame.index = pd.to_datetime(frame.index, format="%Y%m%d%H", utc=True)
        frames.append(frame.mask(frame == fill_value))

    weather = pd.concat(frames).sort_index()
    return weather.loc[start:end]


def _cache_file(latitude: float, longitude: float) -> str:
    return f"api_nasa_power_{latitude}_{longitude}.csv"


def latest_weather_hour(
    latitude: float = LATITUDE, longitude: float = LONGITUDE
) -> pd.Timestamp:
    """Return the most recent UTC hour at which every parameter is published."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    recent = fetch_nasa_power(
        now - pd.Timedelta(days=LOOKBACK_DAYS), now, latitude, longitude
    )
    return recent.dropna().index[-1]


def load_weather(
    start: pd.Timestamp | str,
    end: pd.Timestamp | str | None = None,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    cache_dir: Path = DIR_ORIGINAL_DATA,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return hourly NASA POWER weather, downloading it once into a cache file.

    Parameters
    ----------
    start : pd.Timestamp | str
        First hour (UTC when naive).
    end : pd.Timestamp | str | None, default=None
        Last hour, inclusive (UTC when naive). ``None`` means the most recent hour
        with every parameter published, which always re-downloads.
    latitude, longitude : float
        Location in decimal degrees; defaults to London.
    cache_dir : Path, default=data/original_data
        Directory of the ``api_nasa_power_<lat>_<lon>.csv`` cache.
    refresh : bool, default=False
        Ignore the cache and download again.

    Returns
    -------
    pd.DataFrame
        ``PARAMETERS`` on a complete hourly UTC index; short interior gaps are
        forward filled.

    Raises
    ------
    ValueError
        If NASA POWER has not published all parameters up to ``end`` yet, or a gap
        is longer than ``MAX_PATCHED_HOURS`` hours.
    """
    start = to_utc(start).floor("h")
    if end is None:
        end, refresh = latest_weather_hour(latitude, longitude), True
    end = to_utc(end).floor("h")
    hours = pd.date_range(start, end, freq="h")

    cache_path = Path.cwd() / cache_dir / _cache_file(latitude, longitude)
    weather = None if refresh else read_cache(cache_path, start, end)
    if weather is None:
        weather = fetch_nasa_power(start, end, latitude, longitude)
        # Hours after the last complete one are not cached: they get revised.
        complete_until = weather.dropna().index[-1] if weather.dropna().size else None
        if complete_until is not None:
            write_cache(weather.loc[:complete_until], cache_path)
    weather = weather.reindex(hours)

    complete = weather.dropna()
    if complete.empty or complete.index[-1] < end - MAX_FILLED_HOURS * HOUR:
        latest = complete.index[-1] if not complete.empty else None
        raise ValueError(
            f"NASA POWER is only complete until {latest}; requested {end} "
            f"(irradiances trail temperature by about three months)."
        )
    return weather.apply(
        lambda column: fill_gaps(
            column, MAX_FILLED_HOURS, column.name, MAX_PATCHED_HOURS
        )
    )
