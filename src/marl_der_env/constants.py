"""Environment-side constants."""

ENVIRONMENT_SEMANTICS_VERSION = 8
SCHEMA_VERSION = "0.1"

DEFAULT_EV_INITIAL_SOC_RANGE = (0.3, 0.9)
DEFAULT_LOCAL_TZ = "Europe/London"

# TODO: fine-tune timeouts
COMMS_CONNECT_TIMEOUT_S = 5.0
COMMS_CONNECT_RETRY_S = 1.0
COMMS_OUTGOING_TIMEOUT_S = 0.5
COMMS_READER_JOIN_TIMEOUT_S = 2.0
SIMULATOR_TIMEOUT_S = 2.0

ACTUATION_WIRE_LEN = 3
"""Number of values in one actuation sent by an HP2C-DT edge: ``[action, episode_id, step_id]``.

The edge appends the episode and step it acted on, so the simulator can drop actions
that arrive after their step was applied. HP2C-DT's ``SimBridgeComm`` sends these values
as a positional list only when their count differs from the actuator's number of
sub-labels; when the counts are equal it sends a named object keyed by the sub-labels,
and the ids would arrive under the wrong names. ``build_prosumer_config`` therefore
rejects actuators with exactly this many sub-labels.
"""
