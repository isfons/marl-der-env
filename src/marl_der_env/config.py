"""Environment-config helpers for transferable policies."""

import json
import re
from copy import deepcopy
from pathlib import Path

from marl_der_interface.params import HOUSE_SPECS

from marl_der_env.constants import ACTUATION_WIRE_LEN
from marl_der_env.information import resolve_forecast_path
from marl_der_env.paths import project_root

EXCLUDED_FILES = ("server", "template")

REQUIRED_SPECS = frozenset(HOUSE_SPECS)


def select_prosumers(env_config: dict, prosumer_ids: list[str]) -> dict:
    """Return a config restricted to prosumers, preserving fitted bounds."""
    available = list(env_config["prosumers"])
    unknown = sorted(set(prosumer_ids) - set(available))
    if unknown:
        raise ValueError(f"Unknown prosumers: {unknown}")
    if not prosumer_ids:
        raise ValueError("prosumer_ids cannot be empty")

    config = deepcopy(env_config)
    config["prosumers"] = {
        prosumer_id: deepcopy(env_config["prosumers"][prosumer_id])
        for prosumer_id in prosumer_ids
    }
    return config


def build_prosumer_config(setup_dir: str) -> tuple[dict, dict]:
    """
    Read JSON files from external directory, build a prosumer config dictionary
    and identify the reference observation and action space schemas.

    Actuator devices are also checked against the digital-twin actuation contract
    (see `check_actuator`), so a setup that would silently lose actions fails here.
    """
    if not setup_dir:
        raise ValueError("Prosumer config directory is not specified")
    if not Path(setup_dir).exists():
        raise FileNotFoundError(
            f"Prosumer config directory does not exist: {setup_dir}"
        )

    prosumers = {}
    prosumer_files = [
        p
        for p in Path(setup_dir).glob("*.json")
        if not any(term in p.name for term in EXCLUDED_FILES)
    ]
    if not prosumer_files:
        raise FileNotFoundError(f"No prosumer config files found in {setup_dir}")
    prosumer_files = sorted(prosumer_files, key=lambda f: extract_number(f.name))

    reference_schemas = None
    obs_schemas = {}
    action_schemas = {}
    for file in prosumer_files:
        if any(term in file.name for term in ("server", "template")):
            continue

        with open(file) as f:
            setup = json.load(f)

        id = setup["global-properties"]["label"]
        prosumers[id] = {}
        prosumers[id]["data_file"] = id + ".csv"
        prosumers[id]["specs"] = {}
        obs_schemas[id] = {}
        action_schemas[id] = {}

        for device in setup["devices"]:
            if device["label"] == "RLInfo":
                continue

            props = device["properties"]
            prosumers[id]["specs"].update(device["properties"].get("specs", {}))

            signals = props.get("sub-labels", {})
            if signals:
                actions = [a for a in signals if a.startswith("action")]
                measurement = [m for m in signals if m not in actions]
                if measurement:
                    obs_schemas[id].update({props["kind"]: measurement})
                if actions:
                    check_actuator(device, file)
                    action_schemas[id].update({props["kind"]: actions})

        missing_specs = REQUIRED_SPECS - set(prosumers[id]["specs"])
        if missing_specs:
            raise ValueError(
                f"Prosumer config file {file} is missing required agent-context "
                f"spec(s): {', '.join(missing_specs)}."
            )

        if reference_schemas is None:
            reference_schemas = {
                "obs": deepcopy(obs_schemas[id]),
                "action": deepcopy(action_schemas[id]),
            }
        else:
            mismatched = ()
            if obs_schemas[id] != reference_schemas["obs"]:
                mismatched += ("observation",)
            if action_schemas[id] != reference_schemas["action"]:
                mismatched += ("action",)
            if mismatched:
                raise ValueError(
                    f"Prosumer config file {file} has a mismatch in {' and '.join(mismatched)} schemas."
                )
    return prosumers, reference_schemas


def check_actuator(device: dict, file: Path) -> None:
    """Raise if an actuator device would break the digital-twin actuation contract.

    Two silent failures are prevented:

    - The action schema is keyed by device ``kind``, but edges address actuators by
      ``label``. If they differ, the runtime cannot map incoming actuations to action
      columns and drops every action.
    - The edge sends ``ACTUATION_WIRE_LEN`` values per actuation
      (``[action, episode_id, step_id]``). HP2C-DT's ``SimBridgeComm`` turns them into a
      named object when their count equals the device's number of sub-labels, so the
      action and its ids would arrive under unrelated sub-label names.
    """
    props = device["properties"]
    if props["kind"] != device["label"]:
        raise ValueError(
            f"{file}: actuator label {device['label']!r} differs from its kind "
            f"{props['kind']!r}; edges address actuators by label, the action schema by kind."
        )
    if len(props["sub-labels"]) == ACTUATION_WIRE_LEN:
        raise ValueError(
            f"{file}: actuator {device['label']!r} has {ACTUATION_WIRE_LEN} sub-labels; "
            f"SimBridgeComm would send its {ACTUATION_WIRE_LEN}-value actuations as a named "
            "object instead of [action, episode_id, step_id]. Add or remove a sub-label."
        )


def load_config(env_config_path: str) -> dict:
    """Load environment and prosumer configs from JSON files.

    Relative paths become absolute here: ``root_dir`` against ``project_root()``,
    the prosumer setup and the forecast file against ``root_dir`` (the forecast
    file falls back to the project root, as ``resolve_forecast_path`` does).
    """
    with open(env_config_path) as f:
        env_config = json.load(f)
    root = Path(env_config["root_dir"])
    root = root if root.is_absolute() else project_root() / root
    env_config["root_dir"] = str(root)
    data = env_config["data"]
    setup = Path(data["prosumers"])
    data["prosumers"] = str(setup if setup.is_absolute() else root / setup)
    if data.get("forecasting"):
        data["forecasting"] = str(resolve_forecast_path(root, data["forecasting"]))
    prosumer_config, schemas = build_prosumer_config(data["prosumers"])
    env_config["prosumers"] = prosumer_config
    env_config["measurements_schema"] = schemas["obs"]
    env_config["action_space_schema"] = schemas["action"]
    return env_config


def extract_number(filename):
    match = re.search(r"(\d+)(?=\.[^.]+$)", Path(filename).name)
    if not match:
        raise ValueError(f"No trailing number found in filename: {filename}")
    return int(match.group(1))


def extract_agent_number(agent_id):
    match = re.search(r"(\d+)$", agent_id)
    if not match:
        raise ValueError(f"No trailing number found in agent ID: {agent_id}")
    return int(match.group(1))
