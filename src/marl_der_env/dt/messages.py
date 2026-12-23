"""Simulator <-> Edge message contract.

This module defines *only* the newline-delimited JSON messages exchanged
between this simulator and an HP2C-DT edge node (see EnvironmentComm.java
in the hp2cdt repository).

Format: Newline-delimited UTF-8 JSON

    {"type": "measurement"|"actuation",
     "edge": <edge_label>,
     "tag": {"episode_id": <episode_id>, "step_id": <step_id>},
     "timestamp": <ISO-8601 UTC timestamp>,
     "values": {<device_label>: {<signal_label>: [<value>, ...], ...}, ...}}
"""

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

type JsonNumber = float | int | None
MSG_TYPES = ["measurement", "actuation"]


def format_label(label: str) -> str:
    """Normalize device label (remove spaces and dashes)."""
    return label.replace(" ", "").replace("-", "")


def to_json_numbers(obj: Any) -> JsonNumber | list[JsonNumber]:
    """Replace non-finite floats (NaN/inf) with None.

    Notes
    -----
    Acts as safety layer in case Edge sends NaN/inf if no actuation is desired for a device,
    which will be converted to None for compatibility with JSON.
    """
    if obj is None:
        return obj
    if isinstance(obj, (bool, np.bool_)):
        return float(obj)
    if isinstance(obj, (int, float)):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        values = obj.ravel().tolist()
        return to_json_numbers(values)
    if isinstance(obj, list):
        return [to_json_numbers(v) for v in obj]
    if isinstance(obj, np.integer):
        return to_json_numbers(int(obj))
    if isinstance(obj, np.floating):
        return to_json_numbers(float(obj))

    raise TypeError(f"Unsupported type for JSON conversion: {type(obj)}")


@dataclass(kw_only=True)
class SimEdgeMessage:
    """Base class for simulator<->edge messages.

    Attributes
    ----------
    type : Literal["measurement", "actuation"]
        Type of message.
    edge : str
        Edge label.
    timestamp : str
        ISO-8601 UTC timestamp.
    tag: dict[str, int | None], optional
        Metadata about the message including episode and step IDs, echoed by the edge.
    values : dict[str, list[float | None]]
        Map device labels to values.
    """

    type: Literal["measurement", "actuation"]
    edge: str
    timestamp: str
    values: dict[str, dict[str, list[float | None]]] = field(default_factory=dict)
    tag: dict[str, int] | None = None

    def to_dict(self) -> dict:
        """Convert the message to a dictionary."""
        msg_dict = {
            "type": self.type,
            "edge": self.edge,
            "timestamp": self.timestamp,
            "values": {
                device: {
                    signal: to_json_numbers(value) for signal, value in signals.items()
                }
                for device, signals in self.values.items()
            },
        }
        if self.tag is not None:
            msg_dict["tag"] = self.tag
        return msg_dict

    def to_json(self) -> str:
        """Convert the message to a JSON string."""
        return json.dumps(self.to_dict())

    def to_line(self) -> str:
        """Serialize to one newline-terminated JSON line."""
        return self.to_json() + "\n"

    @classmethod
    def build(
        cls,
        type: Literal["measurement", "actuation"],
        edge: str,
        values: dict[str, dict[str, list]],
        timestamp: str | None = None,
        *,
        tag: dict[str, int | None] | None = None,
    ) -> "SimEdgeMessage":
        """Convenience constructor: fills in `timestamp` with `iso_now()` if omitted."""
        return cls(
            type=type,
            edge=edge,
            timestamp=timestamp or iso_now(),
            values=values,
            tag=tag,
        )


def iso_now() -> str:
    """Return the current time as an ISO-8601 UTC.

    Timestamp format mirrors household_simulator.py / mock_edge.py
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_line(line: str) -> SimEdgeMessage | None:
    """Read newline-delimited JSON line and translate into a `SimEdgeMessage`.

    Returns None for failed parsing instead of raising an exception, so that
    execution continues.
    """
    line = line.strip()
    if not line:
        return None
    try:
        raw = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    msg_type = raw.get("type")
    if msg_type not in MSG_TYPES:
        return None
    values = raw.get("values")
    if not isinstance(values, dict):
        return None
    edge = raw.get("edge")
    timestamp = raw.get("timestamp")
    if not isinstance(edge, str) or not isinstance(timestamp, str):
        return None
    tag = raw.get("tag")
    if tag is not None and not isinstance(tag, dict):
        return None
    return SimEdgeMessage(
        type=msg_type, edge=edge, timestamp=timestamp, values=values, tag=tag
    )
