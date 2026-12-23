"""The newline-delimited JSON contract between the simulator and an edge."""

import numpy as np
import pytest

from marl_der_env.dt.messages import SimEdgeMessage, parse_line

TS = "2026-01-01T00:00:00.000Z"


def test_measurement_round_trips_through_one_json_line():
    message = SimEdgeMessage.build(
        "measurement",
        "house0",
        {"Thermostat": {"indoor_temp": np.array([19.5], np.float32)}},
        TS,
    )

    line = message.to_line()
    parsed = parse_line(line)

    assert line.count("\n") == 1 and line.endswith("\n")
    assert (parsed.type, parsed.edge, parsed.timestamp) == ("measurement", "house0", TS)
    assert parsed.values == {"Thermostat": {"indoor_temp": [19.5]}}


def test_non_finite_values_become_null_and_flags_become_floats():
    message = SimEdgeMessage.build(
        "measurement",
        "house0",
        {
            "Device": {"x": np.array([np.nan, np.inf, 1.0])},
            "RLInfo": {"terminated": True},
        },
        TS,
    )

    values = message.to_dict()["values"]

    assert values["Device"]["x"] == [None, None, 1.0]
    assert values["RLInfo"]["terminated"] == 1.0


def test_tagged_actuation_is_parsed_as_sent():
    line = (
        '{"type":"actuation","edge":"house0","timestamp":"' + TS + '",'
        '"tag":{"episode_id":1,"step_id":3},"values":{"EVBattery":[0.5]}}'
    )

    message = parse_line(line)

    assert message.type == "actuation"
    assert message.values == {"EVBattery": [0.5]}
    assert message.tag == {"episode_id": 1, "step_id": 3}


def test_tag_round_trips():
    tag = {"episode_id": 1, "step_id": 5}
    message = SimEdgeMessage.build("measurement", "house0", {}, TS, tag=tag)

    assert message.to_dict()["tag"] == tag
    assert parse_line(message.to_line()).tag == tag


def test_untagged_message_has_no_tag_key():
    assert "tag" not in SimEdgeMessage.build("measurement", "house0", {}, TS).to_dict()


@pytest.mark.parametrize("tag", ["", ',"tag":null'], ids=["missing", "null"])
def test_missing_or_null_tag_parses_as_none(tag):
    line = (
        '{"type":"actuation","edge":"house0","timestamp":"' + TS + '"'
        + tag + ',"values":{"EVBattery":[0.5]}}'
    )

    assert parse_line(line).tag is None


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not json",
        "[]",
        '{"type":"other","edge":"house0","timestamp":"t","values":{}}',
        '{"type":"actuation","edge":"house0","timestamp":"t"}',
        '{"type":"actuation","edge":"house0","timestamp":"t","values":[]}',
        '{"type":"actuation","edge":0,"timestamp":"t","values":{}}',
        '{"type":"actuation","edge":"house0","values":{}}',
        '{"type":"actuation","edge":"house0","timestamp":"t","values":{},"tag":[1]}',
    ],
)
def test_malformed_lines_are_skipped(line):
    assert parse_line(line) is None
