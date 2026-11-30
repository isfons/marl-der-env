"""TCP communications module: simulator (client) <-> HP2C-DT edges (servers)."""

import json
import logging
import queue
import re
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock

from marl_der_env.constants import (
    COMMS_CONNECT_RETRY_S,
    COMMS_CONNECT_TIMEOUT_S,
    COMMS_OUTGOING_TIMEOUT_S,
    COMMS_READER_JOIN_TIMEOUT_S,
)
from marl_der_env.dt.messages import SimEdgeMessage, parse_line

EXCLUDED_FILES = {"template", "server"}

logger = logging.getLogger(__name__)


@dataclass
class EdgeSetup:
    """Where to connect for one edge, and the label to stamp on its messages.

    Attributes
    ----------
    label : str
        The label of the edge, used in the `edge` field of SimEdgeMessage.
    host : str
        The IP address or hostname of the edge server.
    port : int
        The TCP port of the edge server.
    """

    label: str
    host: str
    port: int


def load_edge_target(setup_path: str | Path) -> EdgeSetup:
    """Read a `*.json` edge setup file and return the label/host/port to connect to.

    If no IP is specified, defaults to `0.0.0.0`, which implies that the Edge server listens
    on all network interfaces available".
    """
    try:
        with open(setup_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to load edge target from %s", setup_path)
        raise

    global_props = data["global-properties"]
    label = global_props["label"]
    comms = global_props["comms"]
    ip = comms.get("ip", "0.0.0.0")
    port = int(comms["port"])
    return EdgeSetup(label=label, host=ip, port=port)


def load_edge_targets(setup_dir: str | Path) -> list[EdgeSetup]:
    """Load all `*.json` edge setup files in a directory and return a list of EdgeSetup instances."""

    def _extract_number(filename):
        match = re.search(r"(\d+)(?=\.[^.]+$)", Path(filename).name)
        if not match:
            raise ValueError(f"No trailing number found in filename: {filename}")
        return int(match.group(1))

    setup_dir = Path(setup_dir)
    if not setup_dir.is_absolute():
        logger.error(
            "Deployment directory must be an absolute path: %s. Please provide an absolute path.",
            setup_dir,
        )
        raise ValueError(f"Deployment directory must be absolute: {setup_dir}")
    if not setup_dir.is_dir():
        logger.error(
            "Deployment directory does not exist: %s. Please create it and add edge setup files.",
            setup_dir,
        )
        raise FileNotFoundError(f"Deployment directory does not exist: {setup_dir}")

    edge_files = sorted(
        (
            file
            for file in setup_dir.glob("*.json")
            if not any(term in file.name for term in EXCLUDED_FILES)
        ),
        key=lambda f: _extract_number(f.name),
    )

    return [load_edge_target(p) for p in edge_files]


class MeasurementsStreamQueue:
    """FIFO and thread-safe queue for streaming measurement to edges."""

    def __init__(self):
        self.queue = deque()
        self._not_empty = Condition(Lock())

    def add(self, items: list[SimEdgeMessage], coalesce: bool = False) -> None:
        """Add a batch of items to the queue. A resend is queued only if no other messages are waiting,
        to avoid sending duplicates."""
        with self._not_empty:
            if coalesce and self.queue:
                return
            self.queue.extend(items)
            self._not_empty.notify()

    def get(self, timeout: float | None = None) -> SimEdgeMessage:
        """Return the oldest item, waiting up to ``timeout`` if the queue is empty."""
        with self._not_empty:
            if not self._not_empty.wait_for(lambda: bool(self.queue), timeout):
                raise queue.Empty
            return self.queue.popleft()


class EdgeConnection:
    """TCP connection from client (DERMultiAgentEnv) to Edge server."""

    def __init__(
        self,
        target: EdgeSetup,
        on_actuation: Callable[[SimEdgeMessage], None],
        interval: float = 0.0,
    ) -> None:
        """Instantiate the connection to a single edge.

        Parameters
        ----------
        target : EdgeSetup
            The target edge to connect to.
        on_actuation : Callable[[SimEdgeMessage], None]
            Callback function to handle actuation messages received from the edge.
        interval : float, optional
            Measurement/actuation streaming rate in seconds. Default is 0.0 (no delay).
        """
        if not callable(on_actuation):
            error_msg = (
                f"on_actuation must be callable, got {type(on_actuation).__name____}"
            )
            logger.error(error_msg)
            raise TypeError(error_msg)

        self.target = target
        self.on_actuation = on_actuation
        self.interval = interval
        self.outgoing = MeasurementsStreamQueue()
        self.running = True
        self.sock: socket.socket | None = None
        self.connected = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background thread that owns this edge's connection."""
        self._thread = threading.Thread(
            target=self.run, name=f"edge-conn-{self.target.label}", daemon=True
        )
        self._thread.start()

    def reader_loop(self, sock: socket.socket, stop_event: threading.Event) -> None:
        """Read newline-delimited actuation lines and dispatch them."""
        buffer = ""
        while self.running and not stop_event.is_set():
            try:
                data = sock.recv(4096)
            except OSError as e:
                logger.warning(
                    "[sim] read failed for edge %s (%s)",
                    self.target.label,
                    e,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
                stop_event.set()
                break
            if not data:
                logger.info("[sim] edge %s closed the connection", self.target.label)
                stop_event.set()
                break
            buffer += data.decode("utf-8")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                message = parse_line(line)
                if isinstance(message, SimEdgeMessage) and message.type == "actuation":
                    self.on_actuation(message)

    def sender_loop(self, sock: socket.socket, stop_event: threading.Event) -> None:
        """Stream measurements and write each message as one JSON line."""
        while self.running and not stop_event.is_set():
            try:
                message = self.outgoing.get(timeout=COMMS_OUTGOING_TIMEOUT_S)
            except queue.Empty:
                continue
            try:
                sock.sendall(message.to_line().encode("utf-8"))
            except OSError as e:
                logger.warning(
                    "[sim] send failed for edge %s (%s)",
                    self.target.label,
                    e,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
                stop_event.set()
                break
            if stop_event.wait(self.interval):
                break

    def send_batch(
        self, messages: list[SimEdgeMessage], coalesce: bool = False
    ) -> None:
        """Queue a batch of messages for delivery; never blocks the caller."""
        self.outgoing.add(messages, coalesce=coalesce)

    def stop(self) -> None:
        self.running = False

    def run(self) -> None:
        """
        Loop to keep the client running until self.running is False. Implements a persistent
        connection with automatic reconnect on failure, and two background threads:
        - reader: reads actuation messages from the edge and calls a callback function
        - sender: sends measurement messages to the edge, with optional delay between messages
        """
        try:
            while self.running:
                sock = self._connect()
                if sock is None:
                    return
                self.sock = sock
                self.connected.set()

                stop_event = threading.Event()
                reader = threading.Thread(
                    target=self.reader_loop,
                    args=(sock, stop_event),
                    name=f"edge-reader-{self.target.label}",
                    daemon=True,
                )
                reader.start()

                self.sender_loop(sock, stop_event)
                self.connected.clear()
                stop_event.set()

                try:
                    sock.close()
                except OSError as exc:
                    logger.info(
                        "[sim] socket close failed for edge %s: %s",
                        self.target.label,
                        exc,
                    )

                reader.join(timeout=COMMS_READER_JOIN_TIMEOUT_S)
                if reader.is_alive():
                    logger.warning(
                        "[sim] reader thread still alive after connection shutdown for edge %s",
                        self.target.label,
                    )
                if self.running:
                    logger.info(
                        "[sim] connection loop ended for edge %s; reconnecting...",
                        self.target.label,
                    )

        except KeyboardInterrupt:
            logger.info("[sim] stopping edge connection %s", self.target.label)
        finally:
            self.running = False
            if self.sock:
                try:
                    self.sock.close()
                except OSError:
                    pass
                finally:
                    self.sock = None

    def _connect(self) -> socket.socket | None:
        """
        Open one socket to the edge, blocking until connected. Return the socket or None
        if stopped while waiting.
        """
        while self.running:
            try:
                sock = socket.create_connection(
                    (self.target.host, self.target.port),
                    timeout=COMMS_CONNECT_TIMEOUT_S,
                )
                logger.info(
                    "[sim] connected to edge %s at %s:%s",
                    self.target.label,
                    self.target.host,
                    self.target.port,
                )
                sock.settimeout(None)
                return sock
            except OSError as e:
                logger.warning(
                    "[sim] waiting for edge %s at %s:%s (%s)",
                    self.target.label,
                    self.target.host,
                    self.target.port,
                    e,
                )
                time.sleep(COMMS_CONNECT_RETRY_S)
        logger.debug("[sim] stopped before connecting to edge %s", self.target.label)
        return None


class MultiEdgeConnection:
    """Manage multiple `EdgeConnection` instances, one per edge.

    This is a convenience wrapper used by `scripts/dt/run_simulator.py` to start/stop
    all TCP connections.
    """

    def __init__(
        self, targets: list[EdgeSetup], on_actuation: Callable[[SimEdgeMessage], None]
    ) -> None:
        self._connections = {
            t.label: EdgeConnection(t, on_actuation=on_actuation) for t in targets
        }

    def start(self) -> None:
        """Start all edge connections in background threads."""
        logger.info("[sim] starting %d edge connections", len(self._connections))
        for conn in self._connections.values():
            conn.start()

    def send_all(self, messages: list[SimEdgeMessage], coalesce: bool = False) -> None:
        """Send a list of measurements to their respective edges."""
        by_edge: dict[str, list[SimEdgeMessage]] = {}
        for message in messages:
            by_edge.setdefault(message.edge, []).append(message)
        for edge, batch in by_edge.items():
            conn = self._connections.get(edge)
            if conn is None:
                raise KeyError(f"No EdgeConnection configured for edge '{edge}'")
            conn.send_batch(batch, coalesce=coalesce)

    def stop(self) -> None:
        logger.info("[sim] stopping %d edge connections", len(self._connections))
        for conn in self._connections.values():
            conn.stop()

    def wait_connected(self, timeout: float) -> bool:
        """Block until every edge is connected or the timeout expires."""
        deadline = time.monotonic() + timeout
        return all(
            conn.connected.wait(max(0.0, deadline - time.monotonic()))
            for conn in self._connections.values()
        )
