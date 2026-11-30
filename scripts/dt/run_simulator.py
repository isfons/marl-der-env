"""Run the DER environment as a simulator streaming measurements to HP2C-DT edges.

Usage:
    python3 [-m debugpy --listen 5678 --wait-for-client] scripts/dt/run_simulator.py \
    --env-config data/datasets/10_prosumers_diverse/env_config \
    [--max-steps 1000] [--log-level DEBUG] [--log-file simulator.log]
"""

import argparse
import logging
import sys
from pathlib import Path

from marl_der_env.config import load_config
from marl_der_env.constants import SIMULATOR_TIMEOUT_S
from marl_der_env.dt.comms import EdgeSetup, MultiEdgeConnection, load_edge_targets
from marl_der_env.dt.measurement_scheduler import MeasurementScheduler
from marl_der_env.dt.runtime import DigitalTwinRuntime
from marl_der_env.dt.time_manager import TimeManager

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-config",
        type=Path,
        required=True,
        help="Path to the environment configuration JSON file.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum number of simulation steps to run.",
    )
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path(f"{Path(__file__).stem}.log"),
        help="Path to the simulator log file.",
    )
    args = parser.parse_args()
    return args


def configure_logging(log_level: str, log_file: Path | None) -> None:
    """Configure process-wide logging for the simulator and connection threads."""
    # TODO: move this to a shared logging configuration utility script
    level = logging._nameToLevel.get(log_level.upper())
    if level is None:
        raise ValueError(
            f"Unknown log level: {log_level}. Use one of {list(logging._nameToLevel.keys())}."
        )

    formatter = logging.Formatter(
        fmt="{asctime} - {levelname:<8} - {name} - [{threadName}] - {message}",
        datefmt="%Y-%m-%d %H:%M:%S",
        style="{",
    )

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8", mode="a"))

    for handler in handlers:
        handler.setFormatter(formatter)

    logging.basicConfig(level=level, handlers=handlers, force=True)


def configure_edge_mapping(env_config: dict, targets: list[EdgeSetup]) -> None:
    """Map ordered edge setups to agents without changing environment IDs."""
    agent_ids = list(env_config.get("prosumers", {}))
    if len(targets) != len(agent_ids):
        raise ValueError(
            f"Number of edges ({len(targets)}) does not match number of agents "
            f"({len(agent_ids)})."
        )
    env_config.setdefault("dt", {})["edges"] = [
        {"prosumer_id": agent_id, "edge": target.label}
        for agent_id, target in zip(agent_ids, targets, strict=True)
    ]


def main() -> None:
    args = parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    configure_logging(args.log_level, args.log_file)

    env_config = load_config(args.env_config)
    targets = load_edge_targets(env_config["data"]["prosumers"])
    regime = env_config.get("dt", {}).get("regime", "synchronous")
    connection_timeout = env_config.get("dt", {}).get("connect_timeout_seconds", 30)
    configure_edge_mapping(env_config, targets)
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else env_config["scenarios"]["episode_len"]
    )
    env = DigitalTwinRuntime(env_config)
    comms = MultiEdgeConnection(targets, on_actuation=env.submit_action)
    comms.start()
    logger.info(
        "[sim] Connecting to %d edges: %s",
        len(targets),
        [(t.label, t.host, t.port) for t in targets],
    )
    scheduler = MeasurementScheduler(
        interval=env_config["dt"]["measure_interval_seconds"],
        get_fcn=env.get_latest_measurements,
        send_fcn=lambda messages: comms.send_all(messages, coalesce=True),
    )
    sim_clock = TimeManager(
        env_step_fcn=env.advance_one_simulation_step,
        env_reset_fcn=env.reset,
        message_pack_fcn=env.build_step_messages,
        message_send_fcn=comms.send_all,
        control_interval_seconds=env_config["dt"]["control_interval_seconds"],
        time_scale=env_config["dt"]["time_scale"],
        max_steps=max_steps,
        regime=regime,
        action_timeout_seconds=env_config["dt"]["action_timeout_seconds"],
        action_wait_fcn=env.wait_for_actions,
        stats_fcn=env.get_stats,
    )

    update_interval_wall_clock = (
        sim_clock.control_interval_seconds / sim_clock.time_scale
    )
    logger.info(
        "[sim] Starting simulation:\n"
        "    - Config file: env_config=%s\n"
        "    - Log file: %s\n"
        "    - Max steps: %s\n"
        "    - Environment update interval: %.3fs (wall-clock)\n",
        args.env_config,
        args.log_file,
        max_steps,
        update_interval_wall_clock,
    )

    try:
        if regime == "synchronous" and not comms.wait_connected(connection_timeout):
            raise RuntimeError("Not all edges connected before the timeout")
        # Important: start the clock before the scheduler
        sim_clock.start()  # Resets the environment upon startup
        scheduler.start()  # Sends the post-reset measurements
        while sim_clock.is_alive():
            # time.sleep(update_interval_wall_clock)
            sim_clock.join(timeout=1.0)  # TODO: Check if this is correct
    except KeyboardInterrupt:
        logger.info("[sim] Stopping after keyboard interrupt")
    except Exception:
        logger.exception("[sim] Simulator failed at step %d", sim_clock.steps_done)
        raise
    finally:
        scheduler.stop()
        scheduler.join(timeout=SIMULATOR_TIMEOUT_S)
        sim_clock.stop()
        sim_clock.join(timeout=SIMULATOR_TIMEOUT_S)
        comms.stop()  # No need to join, as it is a daemon thread
        logger.info("[sim] Simulator stopped after %d steps", sim_clock.steps_done)


if __name__ == "__main__":
    main()
