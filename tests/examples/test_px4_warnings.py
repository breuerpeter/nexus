"""The ``px4_sitl`` example's warnings gate: what it counts as a sim problem, and what it forgives."""

import re

from nexus_uav.examples.controllers.px4.log_warnings import WARN_ALLOWLIST, px4_warnings

# The airframe's boot-time line for a parameter this PX4 build lacks, as PX4's `param` command prints it.
ABSENT_PARAM = "ERROR [param] Parameter MAV_0_CONFIG not found."

# One PX4 boot log: two lines that must gate, both allowlist entries, an info-level line, and a warning
# with terminal color escapes written on a \r-terminated line; PX4 writes both.
LOG = (
    "INFO  [px4] startup\n"
    "WARN  [health] Preflight Fail: Strong magnetic interference\n"
    f"{ABSENT_PARAM}\n"
    "\x1b[31mERROR\x1b[0m [simulator_mavlink] poll timeout 0, 22\r"
    "WARN  [commander] Preflight Fail: no heading reference\r\n"
    "INFO  [commander] Ready for takeoff\n"
)


def _write(tmp_path, text):
    p = tmp_path / "px4.log"
    p.write_text(text)
    return p


def test_flags_only_sim_problems(tmp_path):
    assert px4_warnings(_write(tmp_path, LOG)) == [
        "WARN  [health] Preflight Fail: Strong magnetic interference",
        "ERROR [simulator_mavlink] poll timeout 0, 22",
    ]


def test_carriage_return_breaks_lines(tmp_path):
    r"""PX4 ends lines with a bare \r; without the break the whole log reads as one line and a
    single allowlisted token would suppress every warning on it.
    """
    log = f"{ABSENT_PARAM}\rWARN  [health] Preflight Fail: Strong magnetic interference\r"
    assert px4_warnings(_write(tmp_path, log)) == [
        "WARN  [health] Preflight Fail: Strong magnetic interference",
    ]


def test_missing_file_is_not_a_warning(tmp_path):
    assert px4_warnings(tmp_path / "never-written.log") == []


def test_logger_cap_line_is_forgiven_for_any_topic(tmp_path):
    """The gate forgives PX4's logger cap line whatever topic it names: the topics PX4's logger
    refuses at its cap change from boot to boot, and a refused topic is a logging limit, not a sim
    problem.
    """
    log = (
        "WARN  [logger] Too many subscriptions, failed to add: distance_sensor 9\n"
        "WARN  [logger] Too many subscriptions, failed to add: distance_sensor 9\n"
        "WARN  [logger] Too many subscriptions, failed to add: vehicle_attitude 0\n"
    )
    assert px4_warnings(_write(tmp_path, log)) == []


def test_every_other_logger_line_still_gates(tmp_path):
    """Every other logger warning or error still fails the gate: when a PX4 log carries a logger
    line other than the cap line, a watchdog trigger for one, the gate counts that line.
    """
    log = "ERROR [logger] Watchdog triggers - cycle trigger: 1, ready trigger: 0\n"
    assert px4_warnings(_write(tmp_path, log)) == [
        "ERROR [logger] Watchdog triggers - cycle trigger: 1, ready trigger: 0",
    ]


def test_a_near_match_of_the_logger_cap_line_still_gates(tmp_path):
    """Every other logger warning or error still fails the gate, a near-match of the cap line
    included: the cap text at error level, or from another module, still counts.
    """
    log = (
        "ERROR [logger] Too many subscriptions, failed to add: distance_sensor 9\n"
        "WARN  [commander] Too many subscriptions, failed to add: distance_sensor 9\n"
    )
    assert px4_warnings(_write(tmp_path, log)) == [
        "ERROR [logger] Too many subscriptions, failed to add: distance_sensor 9",
        "WARN  [commander] Too many subscriptions, failed to add: distance_sensor 9",
    ]


def test_allowlist_names_messages_never_modules():
    """The allowlist names messages, never modules: each ``WARN_ALLOWLIST`` entry is the text of
    one specific message, and none is a bare module tag such as ``[param]``.
    """
    assert [e for e in WARN_ALLOWLIST if re.fullmatch(r"\s*\[\w+\]\s*", e)] == []


def test_parameter_module_fault_trips_the_gate(tmp_path):
    """A parameter-module fault trips the gate: when a PX4 log carries a ``[param]`` storage,
    validation or save failure at warn or error level, the gate counts that line and the example
    fails.
    """
    # A corrupt parameter file, a rejected value and a failed save, as PX4's `param` command prints them.
    log = (
        "ERROR [param] parameter storage is corrupt (-1)\n"
        "ERROR [param] Parameter MPC_THR_HOVER is read-only.\n"
        "ERROR [param] Param save failed (-1)\n"
    )
    assert px4_warnings(_write(tmp_path, log)) == [
        "ERROR [param] parameter storage is corrupt (-1)",
        "ERROR [param] Parameter MPC_THR_HOVER is read-only.",
        "ERROR [param] Param save failed (-1)",
    ]


def test_benign_absent_parameter_line_stays_exempt(tmp_path):
    """The benign missing-parameter line stays exempt: when a PX4 log carries the airframe's line
    for a parameter the build lacks, the gate skips that line.
    """
    assert px4_warnings(_write(tmp_path, f"{ABSENT_PARAM}\n")) == []


def test_every_other_sim_warning_still_gates(tmp_path):
    """Every other simulation warning still gates: when a PX4 log carries a pre-arm warning outside
    the allowlist, mag interference for one, the gate counts the line, and the ``px4_warnings``
    stat means the same as today.
    """
    log = "WARN  [health] Preflight Fail: Strong magnetic interference\n"
    assert px4_warnings(_write(tmp_path, log)) == [
        "WARN  [health] Preflight Fail: Strong magnetic interference",
    ]


def test_empty_log_cleanup_warning_is_forgiven(tmp_path):
    """The gate forgives PX4's empty-cleanup notice on a fresh run directory when host disk space is low."""
    log = "WARN  [logger] No log directories found to clean up\n"
    assert px4_warnings(_write(tmp_path, log)) == []
