"""Script complementing the information module of marl_der_interface.
It provides functions to read forecast files and check for leakage.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from marl_der_interface import FORECAST_HORIZON, FORECAST_STREAMS
from numpy.typing import NDArray

from marl_der_env.paths import project_root


def read_forecast_file(
    path: str | Path,
    index: pd.DatetimeIndex,
    prosumer_ids: tuple[str, ...],
    horizon: int = FORECAST_HORIZON,
) -> tuple[dict[str, NDArray], dict]:
    """Load forecast vectors of the requested hours and prosumers.

    Parameters
    ----------
    path : str | Path
        Path to the ``.npz`` containing forecasts and metadata.
    index : pd.DatetimeIndex
        UTC hours of the environment; every hour must be in the file.
    prosumer_ids : tuple[str, ...]
        Prosumers of the environment, in order.
    horizon : int, default=FORECAST_HORIZON
        Expected number of leads.

    Returns
    -------
    tuple[dict[str, NDArray], dict]
        ``external_temp`` and ``solar_ghi`` of shape ``(T, H)``, ``pv_generation``
        and ``domestic_load`` of shape ``(N, T, H)``, and the file metadata.

    Raises
    ------
    ValueError
        If the file does not match the environment configuration.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Forecast file {path} does not exist. "
            "Generate it with scripts/data/run_forecast_generation.py."
        )
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata_json"].item())
        file_index = pd.DatetimeIndex(pd.to_datetime(data["datetime"], utc=True))
        positions = file_index.get_indexer(index)
        if (positions < 0).any():
            raise ValueError(
                f"Forecast file {path} does not cover the environment's hours "
                f"({index[0]} .. {index[-1]}); it covers {file_index[0]} .. "
                f"{file_index[-1]}. Regenerate it with scripts/data/run_forecast_generation.py."
            )
        if metadata.get("horizon") != horizon:
            raise ValueError(
                f"Forecast file {path} has horizon {metadata.get('horizon')}, "
                f"expected {horizon}."
            )
        missing = sorted(set(FORECAST_STREAMS) - set(data.files))
        if missing:
            raise ValueError(
                f"Forecast file {path} has missing forecasts for: {missing}. "
                "Regenerate it with scripts/data/run_forecast_generation.py."
            )
        missing = sorted(set(prosumer_ids) - set(metadata["prosumer_ids"]))
        if missing:
            raise ValueError(f"Forecast file {path} has no rows for {missing}.")
        rows = [metadata["prosumer_ids"].index(pid) for pid in prosumer_ids]
        vectors = {}
        for stream in FORECAST_STREAMS:
            x = data[stream]
            x = x[positions] if x.ndim == 2 else x[rows][:, positions]
            vectors[stream] = np.asarray(x, np.float32)
    return vectors, metadata


def resolve_forecast_path(root_dir: str | Path, path: str | Path) -> Path:
    """Return the forecast file, relative to the dataset or the project root.

    Raises
    ------
        If the file is in neither place.
    """
    project = project_root()
    root_dir = Path(root_dir)
    if not root_dir.is_absolute():
        root_dir = project / root_dir
    path = Path(path)
    candidates = [path] if path.is_absolute() else [root_dir / path, project / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]  # will raise FileNotFoundError when opened


def check_forecast_leakage(
    env_config: dict, first_evaluation_time: pd.Timestamp
) -> None:
    """Raise if the configured forecast file was trained on evaluation data.

    Raises
    ------
    FileNotFoundError
        If the configured forecast file does not exist.
    ValueError
        If the file overlaps the evaluation block or lacks ``development_end``.
    """
    forecasting_data_path = env_config.get("data", {}).get("forecasting")
    if forecasting_data_path is None:
        return
    path = resolve_forecast_path(env_config["root_dir"], forecasting_data_path)
    with np.load(path, allow_pickle=False) as data:
        development_end = json.loads(data["metadata_json"].item()).get(
            "development_end"
        )
    first_evaluation_time = pd.Timestamp(first_evaluation_time)
    if development_end is None:
        raise ValueError(
            f"Forecast file {path} does not record its development_end; "
            "regenerate it with scripts/data/run_forecast_generation.py."
        )
    development_end = pd.Timestamp(development_end)
    if first_evaluation_time.tzinfo is None:
        first_evaluation_time = first_evaluation_time.tz_localize(development_end.tz)
    if development_end >= first_evaluation_time:
        raise ValueError(
            f"Forecast file {path} was trained on data up to {development_end}, "
            f"which overlaps the held-out block starting {first_evaluation_time}. "
            "Regenerate it with scripts/data/run_forecast_generation.py."
        )
