"""Shared plumbing of the API importers: HTTP with retries, gap filling, caching."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import pandas as pd

DIR_ORIGINAL_DATA = Path("data/original_data")
RETRY_STATUS = {429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    """An API request failed or returned an unusable response."""


def get_json(
    url: str,
    params: dict | None = None,
    retries: int = 4,
    timeout: float = 120,
) -> dict:
    """GET a JSON document, retrying transient failures with exponential backoff.

    Parameters
    ----------
    url : str
        Endpoint URL.
    params : dict | None, default=None
        Query parameters; ``None`` values are dropped.
    retries : int, default=4
        Extra attempts after a transient failure (HTTP 429/5xx, network error).
    timeout : float, default=120
        Seconds before a single request is abandoned.

    Returns
    -------
    dict
        Parsed response body.

    Raises
    ------
    ApiError
        On a non-transient HTTP error (with the server's message) or once the
        retries are exhausted.
    """
    if params:
        query = urllib.parse.urlencode({
            k: v for k, v in params.items() if v is not None
        })
        url = f"{url}?{query}"
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or attempt == retries:
                body = error.read()[:500].decode("utf-8", errors="replace")
                raise ApiError(f"HTTP {error.code} from {url}: {body}") from error
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt == retries:
                raise ApiError(f"Request to {url} failed: {error}") from error
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fill_gaps(
    series: pd.Series, max_gap: int, label: str, max_seasonal_gap: int = 0
) -> pd.Series:
    """Fill missing values of a series on a complete regular index.

    Runs of at most ``max_gap`` consecutive missing values are forward/back
    filled. Longer runs of at most ``max_seasonal_gap`` values (an API outage) are
    patched with the value one week earlier, or one week later where that is
    missing too, which keeps the daily and weekly pattern. Longer runs raise.

    Parameters
    ----------
    series : pd.Series
        Series on a complete regular index, ``NaN`` marking missing values.
    max_gap : int
        Longest run bridged by forward fill.
    label : str
        Name of the data used in messages.
    max_seasonal_gap : int, default=0
        Longest run patched from the neighbouring weeks.

    Returns
    -------
    pd.Series
        Series without missing values.

    Raises
    ------
    ValueError
        If a run of missing values exceeds ``max(max_gap, max_seasonal_gap)`` or
        cannot be patched.
    """
    missing = series.isna()
    run_length = missing.groupby((~missing).cumsum()).transform("sum").where(missing, 0)
    longest_gap = run_length.max()
    if longest_gap > max(max_gap, max_seasonal_gap):
        raise ValueError(
            f"{label} misses {longest_gap} consecutive values "
            f"between {series.index[0]} and {series.index[-1]}."
        )

    week = pd.Timedelta(weeks=1)
    seasonal = series.shift(freq=week).reindex(series.index)
    seasonal = seasonal.fillna(series.shift(freq=-week).reindex(series.index))
    patched = missing & (run_length > max_gap)
    filled = series.ffill().bfill().where(~patched, seasonal)
    if filled.isna().any():
        raise ValueError(f"{label} has a gap that neighbouring weeks cannot patch.")
    if patched.any():
        warnings.warn(
            f"{label}: {int(patched.sum())} values in gaps longer than {max_gap} "
            "were patched from the same time in the neighbouring week.",
            stacklevel=2,
        )
    return filled


def to_utc(timestamp: pd.Timestamp | str, tz: str = "UTC") -> pd.Timestamp:
    """Return ``timestamp`` as UTC, assuming ``tz`` when it is naive."""
    timestamp = pd.Timestamp(timestamp)
    timestamp = timestamp.tz_localize(tz) if timestamp.tzinfo is None else timestamp
    return timestamp.tz_convert("UTC")


def read_cache(
    path: Path, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame | None:
    """Return the cached frame if it spans ``start``..``end``, else ``None``."""
    if not path.exists():
        return None
    cached = pd.read_csv(path, index_col="datetime", parse_dates=True)
    if cached.empty or cached.index[0] > start or cached.index[-1] < end:
        return None
    return cached


def write_cache(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` (UTC ``datetime`` index) to the cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.rename_axis("datetime").to_csv(path)


def clear_cache(cache_dir: Path = DIR_ORIGINAL_DATA) -> None:
    """Delete every downloaded API cache so the next run re-downloads everything."""
    for path in Path(cache_dir).glob("api_*.csv"):
        path.unlink()
    for path in Path(cache_dir).glob("octopus_agile_*.csv"):
        path.unlink()
