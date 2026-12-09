"""Edge targets come from the setup files; only actuations reach the runtime."""

import json
import queue
import socket
import threading

import pytest

from marl_der_env.dt.comms import (
    EdgeConnection,
    EdgeSetup,
    MeasurementsStreamQueue,
    MultiEdgeConnection,
    load_edge_targets,
)
from marl_der_env.dt.messages import SimEdgeMessage
from marl_der_env.paths import project_root

SETUP = project_root() / "data/datasets/10_prosumers_diverse/setup"
TS = "2026-01-01T00:00:00.000Z"


def write_edge(path, label: str, port: int) -> None:
    setup = {"global-properties": {"label": label, "comms": {"port": port}}}
    path.write_text(json.dumps(setup), encoding="utf-8")


def test_dataset_setup_gives_one_edge_per_house_in_order():
    targets = load_edge_targets(SETUP)

    assert [t.label for t in targets] == [f"house{i}" for i in range(10)]
    assert len({t.port for t in targets}) == 10


def test_targets_are_sorted_numerically_and_skip_server_and_template(tmp_path):
    write_edge(tmp_path / "house10.json", "house10", 21010)
    write_edge(tmp_path / "house2.json", "house2", 21002)
    (tmp_path / "server.json").write_text("{}", encoding="utf-8")
    (tmp_path / "setup_template.json").write_text("{}", encoding="utf-8")

    targets = load_edge_targets(tmp_path)

    assert targets == [
        EdgeSetup("house2", "0.0.0.0", 21002),
        EdgeSetup("house10", "0.0.0.0", 21010),
    ]


def test_relative_setup_dir_is_rejected():
    with pytest.raises(ValueError, match="absolute"):
        load_edge_targets("data/datasets/10_prosumers_diverse/setup")


def test_reader_dispatches_only_actuations():
    received: list[SimEdgeMessage] = []
    connection = EdgeConnection(EdgeSetup("house0", "localhost", 0), received.append)
    sim_side, edge_side = socket.socketpair()
    actuation = (
        '{"type":"actuation","edge":"house0","timestamp":"' + TS + '",'
        '"values":{"EVBattery":[0.5,1,3]}}\n'
    )
    measurement = (
        '{"type":"measurement","edge":"house0","timestamp":"' + TS + '","values":{}}\n'
    )
    try:
        edge_side.sendall(measurement.encode())
        edge_side.sendall(b"garbage\n")
        edge_side.sendall(actuation[:20].encode())  # a line split across reads
        edge_side.sendall(actuation[20:].encode())
        edge_side.close()

        connection.reader_loop(sim_side, threading.Event())
    finally:
        sim_side.close()

    assert len(received) == 1
    assert received[0].values == {"EVBattery": [0.5, 1, 3]}


def test_messages_are_routed_to_their_edge():
    multi = MultiEdgeConnection(
        [EdgeSetup("house0", "localhost", 0), EdgeSetup("house1", "localhost", 1)],
        on_actuation=lambda _: None,
    )
    messages = [
        SimEdgeMessage.build("measurement", edge, {}, TS)
        for edge in ("house0", "house1", "house0")
    ]

    multi.send_all(messages)

    assert len(multi._connections["house0"].outgoing.queue) == 2
    assert len(multi._connections["house1"].outgoing.queue) == 1
    with pytest.raises(KeyError, match="house9"):
        multi.send_all([SimEdgeMessage.build("measurement", "house9", {}, TS)])


def test_a_resend_is_dropped_while_messages_are_waiting():
    stream = MeasurementsStreamQueue()
    first = SimEdgeMessage.build("measurement", "house0", {}, TS)
    resend = SimEdgeMessage.build("measurement", "house0", {}, TS)

    stream.add([first])
    stream.add([resend], coalesce=True)

    assert stream.get(timeout=0.01) is first
    with pytest.raises(queue.Empty):
        stream.get(timeout=0.01)
