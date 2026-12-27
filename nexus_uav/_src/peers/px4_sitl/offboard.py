"""OffboardClient: the host end of the PX4 Software In The Loop (SITL) peer's offboard link, a thin
pymavlink client. A background daemon thread keeps the MAVLink link alive: it sends the Ground
Control Station (GCS) heartbeat plus the current MANUAL_CONTROL setpoint, services outstanding
mode, arm, mission-protocol, command, and parameter requests, and caches telemetry and
``STATUSTEXT`` messages. Default flight verbs (``set_mode``, ``arm()``, ``takeoff``, ``land``,
``goto``, ``upload_mission``, ``param_set()``) are non-blocking requests that return immediately so
the caller drives the sim with ``sim.wait_until(...)``. Synchronous protocol helpers
(``connect``, ``param_get``, ``send_command``, ``try_arm``, ``arm(check=True)``, ``terminate``,
``param_set(..., verify=True)``, ``wait_status_text``, ``set_current_mission_item``,
``upload_geofence``, ``clear_geofence``, ``upload_rally_points``, ``clear_rally_points``,
``shell_command``, and ``reboot``) wait for PX4's reply, stepping an attached :class:`nexus_uav.Sim`
under lockstep or waiting on incoming packets when used standalone. The arm and mode recipe is the
proven headless one: switch mode before arming, and wait until armable before hammering arm.

The name refers to the **link**: PX4's offboard and onboard API where PX4 pushes
User Datagram Protocol (UDP) traffic to ``14540 + instance``, where MAVSDK connects with ``-m onboard``,
*not* PX4's OFFBOARD flight mode. During ``sim.start()``, the run binds ``14540 + instance`` behind its
fault proxy and publishes the proxied UDP client port in ``sim.ports["offboard"]``. It's a separate link
from the controller's Hardware In The Loop (HIL) lockstep on ``:4560``, mirroring the real topology, the
PX4 link map. The link leaves the run: the loop never calls this class. A script opens it after the sim
has started with :meth:`OffboardClient.connect` (or reads ``sim.ports["offboard"]["port"]``), which
listens on the proxied port and steps the sim while it waits for PX4's heartbeat, since PX4 runs on the
sim's clock. The public import is ``nexus_uav.px4``.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from nexus_uav._src.core.errors import MissingExtraError, RunError
from nexus_uav._src.core.schema import Setpoint, as_position_goal

from . import OFFBOARD_PORT
from .qgc_plan import NAV_WAYPOINT, MissionItem, Plan, rally_point, read_plan

# Pin the MAVLink dialect before importing mavutil; this matches Px4MavlinkController. Because the
# package might eagerly import OffboardClient, this can be the *first* pymavlink import in the process;
# the HIL controller's HIL_GPS uses the common-dialect `id`/`yaw` fields, so this file must set the
# dialect too or that later import is a cached no-op and HIL_GPS loses those fields.
os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")

try:
    from pymavlink import mavutil
except ImportError as exc:
    raise MissingExtraError("MAVLink support requires the px4 extra; install nexus-uav[px4]") from exc

if TYPE_CHECKING:
    from nexus_uav._src.api.sim import Sim

# PX4 px4_custom_mode main modes.
_PX4_MAIN = {"MANUAL": 1, "ALTCTL": 2, "POSCTL": 3, "AUTO": 4, "ACRO": 5, "OFFBOARD": 6, "STABILIZED": 7}
# Sub-modes of the auto main mode, Return To Launch (RTL) among them.
_AUTO = {"READY": 1, "TAKEOFF": 2, "LOITER": 3, "MISSION": 4, "RTL": 5, "LAND": 6}
# Friendly name -> (main mode name, sub mode int; 0 = no sub).
_MODES: dict[str, tuple[str, int]] = {
    "Manual": ("MANUAL", 0),
    "Altitude": ("ALTCTL", 0),
    "Position": ("POSCTL", 0),
    "Stabilized": ("STABILIZED", 0),
    "Offboard": ("OFFBOARD", 0),
    "Hold": ("AUTO", _AUTO["LOITER"]),
    "Takeoff": ("AUTO", _AUTO["TAKEOFF"]),
    "Mission": ("AUTO", _AUTO["MISSION"]),
    "RTL": ("AUTO", _AUTO["RTL"]),
    "Land": ("AUTO", _AUTO["LAND"]),
}
# Manual flight modes: PX4 rejects entering these unless a manual-control source, a joystick, is live,
# so set_mode auto-starts a neutral MANUAL_CONTROL stream first; see set_mode.
_MANUAL_MODES = {"Manual", "Altitude", "Position", "Stabilized", "Acro"}
_LANDED = {
    mavutil.mavlink.MAV_LANDED_STATE_ON_GROUND: "ON_GROUND",
    mavutil.mavlink.MAV_LANDED_STATE_IN_AIR: "IN_AIR",
    mavutil.mavlink.MAV_LANDED_STATE_TAKEOFF: "TAKING_OFF",
    mavutil.mavlink.MAV_LANDED_STATE_LANDING: "LANDING",
}


@dataclass
class _RequestState:
    """The pump's private send-timing for the outstanding mode and arm requests: when each command was
    last put on the wire, and which phase a stick-gesture arm is in. Lives on the pump's stack, not
    on the client, because nothing outside the pump has any business reading it.
    """

    last_mode: float = 0.0
    last_mode_name: str | None = None  # mode name last put on the wire; a new mode goes out without waiting
    mode_cmd_times: list[float] = field(default_factory=list)  # recent DO_SET_MODE send times in this session
    conflict_ack_target: int = 0  # target _mode_ack_seq required after overriding an unconfirmed mode
    last_arm: float = 0.0
    last_restart: float = 0.0  # when MISSION_SET_CURRENT last went out, starting a mission
    gesture_since: float = 0.0  # when the current stick phase started; 0.0 = nothing held yet
    gesture_held: bool = False  # True = streaming the gesture, False = streaming neutral


# Largest finite 32-bit float value accepted by MAVLink float wire fields.
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
# Window over which earlier unconfirmed DO_SET_MODE commands can still be in flight.
_MODE_IN_FLIGHT_WINDOW_S = 5.0
# Retry cadences for MAVLink request/response handshakes.
_PARAM_RETRY_SIM_S = 0.5
_CMD_RETRY_S = 1.0
_MISSION_KICK_RETRY_S = 1.0
_MISSION_STALL_RETRY_S = 3.0
_MISSION_SET_CURRENT_RETRY_S = 0.5
# Client source MAVLink identity used when opening connections and filtering addressed replies.
_CLIENT_SYSID = 255
_CLIENT_COMPID = 240
# Recent STATUSTEXT window [s] attached to background COMMAND_ACK replies.
_ACK_STATUS_WINDOW_S = 2.0
# Idle flush window [s] for exact-50-byte chunked STATUSTEXT messages without an empty terminator,
# and retention limit [s] for orphaned partial chunks missing chunk 0.
_STATUSTEXT_FLUSH_S = 0.25
_STATUSTEXT_ABANDON_S = 5.0
# Smallest backwards jump [ms] on a single telemetry stream treated as an autopilot reboot.
_BOOT_RESET_MARGIN_MS = 1000
# PX4 magic param2 value for forced arming in MAV_CMD_COMPONENT_ARM_DISARM.
_FORCE_ARM_MAGIC = 21196.0
# MAVLink SERIAL_CONTROL payload width and PX4 shell prompt patterns.
_SERIAL_CONTROL_MAX_BYTES = 70
_SHELL_PROMPT_RE = re.compile(r"(?:^|\n)(?:nsh|pxh)> ?$")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# Ring buffer size for STATUSTEXT messages.
_STATUS_TEXT_MAXLEN = 1000
_MAV_RESULT_NAMES = {
    mavutil.mavlink.MAV_RESULT_ACCEPTED: "ACCEPTED",
    mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED: "TEMPORARILY_REJECTED",
    mavutil.mavlink.MAV_RESULT_DENIED: "DENIED",
    mavutil.mavlink.MAV_RESULT_UNSUPPORTED: "UNSUPPORTED",
    mavutil.mavlink.MAV_RESULT_FAILED: "FAILED",
    mavutil.mavlink.MAV_RESULT_IN_PROGRESS: "IN_PROGRESS",
    mavutil.mavlink.MAV_RESULT_COMMAND_LONG_ONLY: "COMMAND_LONG_ONLY",
    mavutil.mavlink.MAV_RESULT_COMMAND_INT_ONLY: "COMMAND_INT_ONLY",
}
_MAV_MISSION_RESULT_NAMES = {
    mavutil.mavlink.MAV_MISSION_ACCEPTED: "ACCEPTED",
    mavutil.mavlink.MAV_MISSION_ERROR: "ERROR",
    mavutil.mavlink.MAV_MISSION_UNSUPPORTED_FRAME: "UNSUPPORTED_FRAME",
    mavutil.mavlink.MAV_MISSION_UNSUPPORTED: "UNSUPPORTED",
    mavutil.mavlink.MAV_MISSION_NO_SPACE: "NO_SPACE",
    mavutil.mavlink.MAV_MISSION_INVALID: "INVALID",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM1: "INVALID_PARAM1",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM2: "INVALID_PARAM2",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM3: "INVALID_PARAM3",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM4: "INVALID_PARAM4",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM5_X: "INVALID_PARAM5_X",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM6_Y: "INVALID_PARAM6_Y",
    mavutil.mavlink.MAV_MISSION_INVALID_PARAM7: "INVALID_PARAM7",
    mavutil.mavlink.MAV_MISSION_INVALID_SEQUENCE: "INVALID_SEQUENCE",
    mavutil.mavlink.MAV_MISSION_DENIED: "DENIED",
    mavutil.mavlink.MAV_MISSION_OPERATION_CANCELLED: "OPERATION_CANCELLED",
}
_PARAM_INT_FORMATS = {
    mavutil.mavlink.MAV_PARAM_TYPE_UINT8: "<B",
    mavutil.mavlink.MAV_PARAM_TYPE_INT8: "<b",
    mavutil.mavlink.MAV_PARAM_TYPE_UINT16: "<H",
    mavutil.mavlink.MAV_PARAM_TYPE_INT16: "<h",
    mavutil.mavlink.MAV_PARAM_TYPE_UINT32: "<I",
    mavutil.mavlink.MAV_PARAM_TYPE_INT32: "<i",
}
_PARAM_FLOAT_TYPES = frozenset({mavutil.mavlink.MAV_PARAM_TYPE_REAL32, mavutil.mavlink.MAV_PARAM_TYPE_REAL64})


@dataclass(frozen=True)
class StatusText:
    """One ``STATUSTEXT`` message received from PX4 on the offboard link.

    Attributes:
        timestamp: Monotonic host time in seconds when the message arrived.
        severity: MAVLink ``MAV_SEVERITY`` integer (``0`` = emergency through ``7`` = debug).
        text: Decoded message text with trailing null bytes removed.
        sim_time: Simulation time in seconds when attached to a :class:`nexus_uav.Sim`, else ``None``.
    """

    timestamp: float
    severity: int
    text: str
    sim_time: float | None = None


@dataclass(frozen=True)
class CommandAck:
    """One final ``COMMAND_ACK`` reply from PX4.

    Attributes:
        command: MAVLink ``MAV_CMD`` integer that PX4 acknowledged.
        result: MAVLink ``MAV_RESULT`` integer (``0`` = accepted).
        result_param2: Optional secondary result parameter from ``COMMAND_ACK``.
        timestamp: Monotonic host time in seconds when the reply arrived.
        status_texts: Recent :class:`StatusText` messages captured around this command.
    """

    command: int
    result: int
    result_param2: int = 0
    timestamp: float = 0.0
    status_texts: tuple[StatusText, ...] = ()

    @property
    def accepted(self) -> bool:
        """Whether ``result`` equals ``MAV_RESULT_ACCEPTED`` (``0``)."""
        return self.result == mavutil.mavlink.MAV_RESULT_ACCEPTED

    @property
    def result_name(self) -> str:
        """Readable name for ``result``, such as ``"ACCEPTED"`` or ``"DENIED"``."""
        return _MAV_RESULT_NAMES.get(self.result, f"RESULT_{self.result}")


class CommandError(RuntimeError):
    """Raised when PX4 refuses or fails a MAVLink command.

    Attributes:
        ack: The :class:`CommandAck` returned by PX4, including any captured ``STATUSTEXT`` reasons.
    """

    def __init__(self, message: str, *, ack: CommandAck) -> None:
        super().__init__(message)
        self.ack = ack


@dataclass(eq=False)
class _PendingParam:
    name: str | None
    raw_name: bytes
    param_index: int = -1
    send_fn: Callable[[], None] | None = None
    armed: bool = False
    cancelled: bool = False
    session_id: int = 0
    reply: tuple[str, bytes | None, float, int] | None = None


@dataclass(eq=False)
class _PendingCommand:
    command: int
    send_fn: Callable[[int], None]
    on_initial_send: Callable[[], None] | None = None
    armed: bool = False
    cancelled: bool = False
    session_id: int = 0
    attempts: int = 0
    sent_wall: float = 0.0
    in_progress: bool = False
    ack: CommandAck | None = None


@dataclass(eq=False)
class _PendingMissionCurrent:
    seq: int
    armed: bool = False
    cancelled: bool = False
    confirmed: bool = False
    session_id: int = 0


@dataclass
class _MissionTransfer:
    """Active or settled MAVLink mission-protocol transfer for mission, geofence, or rally items."""

    mission_type: int
    items: tuple[MissionItem, ...] = ()
    clear: bool = False
    synchronous: bool = False
    require_open: bool = False
    armed: bool = True
    opened: bool = False
    active: bool = False
    cancelled: bool = False
    session_id: int = 0
    started_pull: bool = False
    sent_seqs: set[int] = field(default_factory=set)
    progress_count: int = 0
    last_progress_count: int = 0
    ack: int | None = None
    last_kick: float | None = None
    last_progress: float | None = None


def _validate_param_name(name: str) -> bytes:
    """Check a MAVLink parameter identifier (1..16 plain 7-bit characters without null bytes)."""
    if not isinstance(name, str) or not (0 < len(name) <= 16) or "\x00" in name or not name.isascii():
        raise ValueError(f"parameter name must be 1..16 plain 7-bit characters, got {name!r}")
    return name.encode("ascii")


def _decode_param_reply(name: str, raw4: bytes | None, param_value: float, param_type: int) -> float | int:
    """Decode one ``PARAM_VALUE`` payload into ``int`` or ``float``."""
    fmt = _PARAM_INT_FORMATS.get(param_type)
    if fmt is not None and raw4 is not None:
        return int(struct.unpack_from(fmt, raw4, 0)[0])
    if param_type in _PARAM_FLOAT_TYPES:
        return float(param_value)
    raise ValueError(f"unsupported MAVLink parameter type {param_type!r} for {name!r}")


def _format_status_suffix(statuses: Sequence[StatusText]) -> str:
    """Format recent ``STATUSTEXT`` entries as a diagnostic suffix, or empty string when none exist."""
    if not statuses:
        return ""
    joined = " | ".join(entry.text for entry in statuses[-5:])
    return f"; status: {joined}"


def _clean_shell_text(raw: bytes) -> str:
    """Normalize MAVLink shell bytes by decoding text, normalizing newlines, and stripping terminal escape codes."""
    text = raw.decode("utf-8", errors="replace").replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _ANSI_ESCAPE_RE.sub("", text)


def _extract_shell_output(cleaned: str, command: str, *, require_echo: bool = False) -> str | None:
    """Return stripped command output once ``cleaned`` ends with a PX4 shell prompt, else ``None``."""
    echo_re = re.compile(rf"(?m)^(?:(?:nsh|pxh)> ?)?{re.escape(command)}\n")
    echo_match = echo_re.search(cleaned)
    if echo_match is not None:
        after = cleaned[echo_match.end() :]
        prompt_match = _SHELL_PROMPT_RE.search(after)
        if prompt_match is None:
            return None
        return after[: prompt_match.start()].strip("\n")
    if require_echo:
        return None
    prompt_match = _SHELL_PROMPT_RE.search(cleaned)
    if prompt_match is None:
        return None
    return cleaned[: prompt_match.start()].strip("\n")


def _check_wire_float32(value: float, label: str, *, allow_nan: bool = False) -> float:
    """Check ``value`` for a MAVLink 32-bit float wire field."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    fval = float(value)
    if math.isnan(fval):
        if allow_nan:
            return fval
        raise ValueError(f"{label} must be a finite 32-bit float, got {value!r}")
    if not math.isfinite(fval) or abs(fval) > _FLOAT32_MAX:
        raise ValueError(f"{label} must be a finite 32-bit float, got {value!r}")
    return fval


def _resequence(items: Sequence[MissionItem]) -> tuple[MissionItem, ...]:
    """Check wire bounds and return ``items`` with consecutive sequence numbers starting at 0."""
    if len(items) > 65535:
        raise ValueError(f"mission-protocol transfer supports at most 65535 items, got {len(items)}")
    out: list[MissionItem] = []
    for seq, item in enumerate(items):
        if not isinstance(item, MissionItem):
            raise TypeError(f"expected MissionItem at index {seq}, got {type(item).__name__}")
        if isinstance(item.frame, bool) or not isinstance(item.frame, int) or not (0 <= item.frame <= 255):
            raise ValueError(f"item {seq} frame must be an integer in 0..255, got {item.frame!r}")
        if isinstance(item.command, bool) or not isinstance(item.command, int) or not (0 <= item.command <= 65535):
            raise ValueError(f"item {seq} command must be an integer in 0..65535, got {item.command!r}")
        if isinstance(item.x, bool) or not isinstance(item.x, int) or not (_INT32_MIN <= item.x <= _INT32_MAX):
            raise ValueError(f"item {seq} x must be a 32-bit integer, got {item.x!r}")
        if isinstance(item.y, bool) or not isinstance(item.y, int) or not (_INT32_MIN <= item.y <= _INT32_MAX):
            raise ValueError(f"item {seq} y must be a 32-bit integer, got {item.y!r}")
        z = _check_wire_float32(item.z, f"item {seq} z")
        if len(item.params) != 4:
            raise ValueError(f"item {seq} params must have 4 entries, got {len(item.params)}")
        params = tuple(
            _check_wire_float32(p, f"item {seq} param{idx + 1}", allow_nan=True) for idx, p in enumerate(item.params)
        )
        out.append(replace(item, seq=seq, params=params, z=z))
    return tuple(out)


def _mission_result_name(result: int) -> str:
    """Readable name for a MAVLink ``MAV_MISSION_RESULT`` code."""
    return _MAV_MISSION_RESULT_NAMES.get(result, f"RESULT_{result}")


def _param_value_bytes(msg) -> bytes:
    buf = msg.get_msgbuf() if hasattr(msg, "get_msgbuf") else None
    if buf and ((buf[0] == 0xFD and len(buf) >= 10) or (buf[0] == 0xFE and len(buf) >= 6)):
        hdr = 10 if buf[0] == 0xFD else 6
        return bytes(buf[hdr : hdr + min(buf[1], 4)]).ljust(4, b"\x00")
    return struct.pack("<f", msg.param_value)


# Spherical-earth radius for the local tangent-plane conversion [m].
_R_EARTH = 6378137.0

# The stick-gesture arm; see arm(gesture=True). PX4 arms on the *rising* edge of the gesture
# hysteresis, so a gesture it can't act on burns the one edge it gets and never re-fires until the
# sticks leave the gesture and come back. The pump so cycles hold -> neutral -> hold until the
# vehicle arms. Both windows are wall-clock, the same as everything else in the pump, while PX4
# measures COM_RC_ARM_HYST, 1 s, on its sim clock: generous in this client's favour at any
# Real-Time Factor (RTF) over 1.
_GESTURE_HOLD_S = 3.0  # hold the gesture this long before dropping the edge
_GESTURE_GAP_S = 0.5  # then neutral this long, so PX4 registers the falling edge before the next rising one
_NEUTRAL_RC = {"roll": 0.0, "pitch": 0.0, "throttle": 0.5, "yaw": 0.0}
_GESTURE_RC = {"roll": 0.0, "pitch": 0.0, "throttle": 0.0, "yaw": 1.0}  # throttle down + yaw full right


def _check_timeout(value: float, name: str = "timeout") -> float:
    """Return ``value`` as a finite positive ``float``, raising ``ValueError`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return seconds


def _wrap_pi(angle: float) -> float:
    """Wrap an angle to [-pi, pi), so a heading error never reads as most of a turn."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class _ClimbTarget:
    """What a :meth:`OffboardClient.takeoff` is heading for: an altitude over the launch point [m]."""

    rel_alt: float


@dataclass
class _GotoTarget:
    """What a :meth:`OffboardClient.goto` is heading for, in the frame PX4 reports: the commanded fix,
    the altitude over the launch point, and the commanded heading, where ``None`` means the caller
    commanded no yaw. ``yaw`` is the PX4-frame value that went on the wire, not the caller's world
    yaw, so arrival checks compare PX4 frame with PX4 frame against ``ATTITUDE``.
    """

    lat: float
    lon: float
    rel_alt: float
    yaw: float | None


class OffboardClient:
    def __init__(
        self,
        conn: str = f"udpin:0.0.0.0:{OFFBOARD_PORT}",
        *,
        system_id: int = 1,
        arrive_m: float = 2.0,
        yaw_tol_rad: float = math.radians(5.0),
        alt_tol_m: float = 1.0,
        wait_clear_s: float = 5.0,
    ):
        """Configure the offboard link; nothing opens a connection until entered.

        Args:
            conn: pymavlink connection string for the PX4 offboard link. The default
                listens on ``OFFBOARD_PORT``, the raw PX4 offboard port of instance 0.
                :meth:`OffboardClient.connect` passes the proxied UDP client port from
                ``sim.ports["offboard"]`` instead, because the run's fault proxy holds raw
                ``OFFBOARD_PORT + instance`` while the simulation is active.
            system_id: PX4's MAVLink system id, ``instance + 1``: the heartbeat this client waits
                for and the system every verb addresses.
            arrive_m: 3D arrival radius for :meth:`at_target` after a :meth:`goto`, in meters.
            yaw_tol_rad: Heading tolerance for :meth:`at_target` when the caller commanded a yaw, in radians.
            alt_tol_m: Altitude tolerance for :meth:`at_target` after a :meth:`takeoff`, in meters.
            wait_clear_s: Seconds the vehicle must be failure-free, and the initial settle
                period, before the pump sends an arm command.
        """
        self._conn_str = conn
        self._system_id = system_id
        self._arrive_m = arrive_m
        self._yaw_tol_rad = yaw_tol_rad
        self._alt_tol_m = alt_tol_m
        self._wait_clear_s = wait_clear_s
        self._mav = None
        self._lock = threading.Lock()  # guards every send on the shared connection
        self._wake = threading.Condition()  # wakes standalone waiters on any incoming message or close
        self._wake_seq = 0
        self._shell_owner: object | None = None  # serializes MAVLink shell commands on the link
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sysid = None
        self._compid = None
        self._sim: Sim | None = None
        self._hb_sim_clock: Sim | None = None
        self._session_id = 0
        self._param_waiters: list[_PendingParam] = []
        self._cmd_waiters: list[_PendingCommand] = []
        self._mc_waiters: list[_PendingMissionCurrent] = []
        self._last_cmd_acks: dict[int, CommandAck] = {}
        self._status_texts: deque[StatusText] = deque(maxlen=_STATUS_TEXT_MAXLEN)
        self._status_chunks: dict[tuple[int, int, int], tuple[float, float, int, dict[int, str], int | None]] = {}
        self._shell_buf = bytearray()
        self._shell_used = False
        self._shell_synced = False
        self._shell_dirty = False
        self._verified_params: dict[str, float | int] = {}
        self._param_write_gen: dict[str, int] = {}
        # cached telemetry: the pump thread writes it, callers read it
        self._armed = False
        self._mode = ""
        self._hb_seq = 0  # count of target-system HEARTBEAT messages received
        self._hb_events: deque[tuple[int, float, float | None, int]] = deque(maxlen=64)
        self._last_hb_status = 0  # most recent target-system HEARTBEAT system_status
        self._boot_hb_seq = 0  # _hb_seq of the most recent MAV_STATE_BOOT heartbeat
        self._last_boot_ms_by_type: dict[str, int] = {}  # per-stream time_boot_ms from target autopilot
        self._boot_reset_count = 0  # count of credible per-stream time_boot_ms resets from target autopilot
        self._boot_reset_hb_seq = 0  # _hb_seq when the most recent time_boot_ms reset occurred
        self._mode_cmds_sent = 0  # count of MAV_CMD_DO_SET_MODE commands sent in this session
        self._mode_ack_seq = 0  # count of final COMMAND_ACK replies for MAV_CMD_DO_SET_MODE
        self._last_mode_ack_hb = 0  # _hb_seq when the most recent mode COMMAND_ACK arrived
        self._last_mode_ack_ok = False  # whether the most recent mode COMMAND_ACK succeeded
        self._landed = "UNKNOWN"
        self._rel_alt: float | None = None
        self._lat: float | None = None  # deg, from GLOBAL_POSITION_INT
        self._lon: float | None = None  # deg
        self._amsl: float | None = None  # m over mean sea level, the frame DO_REPOSITION resolves in
        self._yaw: float | None = None  # rad, world heading from ATTITUDE
        self._battery_voltage: float | None = None  # V, from PX4 BATTERY_STATUS / SYS_STATUS
        self._battery_current: float | None = None  # A, from PX4 BATTERY_STATUS / SYS_STATUS
        self._battery_remaining: float | None = None  # fraction in [0, 1], from PX4 BATTERY_STATUS / SYS_STATUS
        self._last_fail = 0.0
        self._rc: tuple[int, int, int, int] | None = None  # streamed MANUAL_CONTROL setpoint
        self._t0 = time.monotonic()  # monotonic epoch for SET_ATTITUDE_TARGET time_boot_ms
        self._last_rates_sent = -math.inf  # last SET_ATTITUDE_TARGET send time, guarded by _lock
        self._body_rates: tuple[float, float, float, float] | None = None  # streamed body rates, guarded by _lock
        # Outstanding requests, serviced by the pump; see _service_requests. Each clears the
        # moment telemetry confirms it, so the pump never re-commands a state PX4 has already
        # left of its own accord: Takeoff mode hands over to Hold on arrival, and PX4 disarms
        # itself after landing; a latched request would fight the first and re-arm after the second.
        self._want_mode: str | None = None  # guarded by _lock
        self._want_arm = False
        self._arm_gesture = False  # the outstanding arm is a stick gesture, not a command
        self._mission_arm_pending = False  # True while _want_arm came from start_mission()
        self._arm_since = 0.0  # when the caller requested the arm; the settle window starts here
        # The local tangent-plane anchor, lat0 [deg], lon0 [deg] and home altitude over mean sea level
        # [m], captured lazily on the first goto, and the target the last verb commanded, which
        # at_target measures against.
        self._anchor: tuple[float, float, float] | None = None
        self._target: _ClimbTarget | _GotoTarget | None = None
        # Shared MAVLink mission-protocol state across mission, geofence, and rally transfers.
        self._transfers: dict[int, _MissionTransfer] = {}
        self._active_transfer: _MissionTransfer | None = None
        self._opened_mission_types: set[int] = set()
        self._reached = -1  # highest MISSION_ITEM_REACHED seq; -1 = none reached yet
        self._mission_current = 0  # most recent MISSION_CURRENT seq
        self._mission_current_updates = 0
        # Outstanding start from the first item: keep sending MISSION_SET_CURRENT 0 until PX4 reports
        # item 0 current, and hold the arm until then.
        self._want_restart = False

    # ---- lifecycle ----
    @classmethod
    def connect(cls, sim: Sim, timeout: float | None = None) -> OffboardClient:
        """Open a client on the run's offboard link and wait for PX4's heartbeat, stepping the sim.

        The client listens on the address the run's port map names, ``sim.ports["offboard"]``, and
        addresses the system it names. PX4 runs on the sim's clock, so the wait steps the sim, and
        ``timeout`` counts sim seconds. Call it once the sim has started; the client returned is open,
        and entering it as a context manager closes it on the way out::

            sim.start()
            with OffboardClient.connect(sim) as op:
                op.takeoff(2.0)
                sim.wait_until(op.at_target, sim_timeout=60.0)

        Args:
            sim: The started run.
            timeout: Sim seconds to wait for PX4's first heartbeat. ``None`` uses
                ``sim.wait_timeout``.

        Returns:
            The open client, with PX4's heartbeat: :attr:`connected` is ``True``.

        Raises:
            ValueError: Resolved ``timeout`` isn't a finite positive number.
            KeyError: The run has no offboard link; the message says why, such as a run on the fake PX4.
            RunError: No heartbeat came within ``timeout``, naming the port, or the run lost a peer meanwhile;
                the client closes first.
        """
        budget = (
            _check_timeout(sim.wait_timeout, "wait_timeout") if timeout is None else _check_timeout(timeout, "timeout")
        )
        link = sim.ports["offboard"]
        client = cls(f"udpin:0.0.0.0:{link['port']}", system_id=link["system_id"]).open()
        client._sim = sim
        try:
            sim.wait_until(lambda: client.connected, sim_timeout=budget)
        except TimeoutError:
            client.close()
            raise RunError(
                f"no PX4 heartbeat on the offboard link, UDP port {link['port']}, within {budget}s of sim time"
            ) from None
        except BaseException:
            client.close()
            raise
        return client

    def open(self) -> OffboardClient:
        """Open the MAVLink link and start the pump, returning at once, with no wait for PX4.

        The caller owns the waiting, because PX4's clock is the sim's under lockstep: the sim has
        to keep stepping or no heartbeat ever arrives, so the wait has to be a stepping loop rather
        than a sleep, ``sim.wait_until(lambda: op.connected, sim_timeout=…)``. Poll
        :attr:`connected` to know when PX4 has answered. Entering the client as a context manager
        calls this, and leaving it calls :meth:`close`.

        Returns:
            ``self``, so it chains.
        """
        self._stop.clear()
        with self._lock:
            self._session_id += 1
            self._t0 = time.monotonic()
            self._last_rates_sent = -math.inf
            # Reset cached telemetry and navigation state for a fresh session while leaving close() reads intact.
            self._armed = False
            self._mode = ""
            self._landed = "UNKNOWN"
            self._rel_alt = None
            self._lat = None
            self._lon = None
            self._amsl = None
            self._yaw = None
            self._battery_voltage = None
            self._battery_current = None
            self._battery_remaining = None
            self._last_fail = 0.0
            self._anchor = None
            self._target = None
            self._reached = -1
            self._mission_current = 0
            self._mission_current_updates = 0
            self._hb_events.clear()
            self._last_hb_status = 0
            self._boot_hb_seq = 0
            self._last_boot_ms_by_type = {}
            self._boot_reset_count = 0
            self._boot_reset_hb_seq = 0
            self._param_waiters = []
            self._cmd_waiters = []
            self._mc_waiters = []
            self._last_cmd_acks = {}
            self._status_texts.clear()
            self._status_chunks.clear()
            self._shell_buf.clear()
            self._shell_owner = None
            self._shell_used = False
            self._shell_synced = False
            self._shell_dirty = False
            self._hb_sim_clock = None
            self._verified_params.clear()
            self._param_write_gen.clear()
            self._opened_mission_types.clear()
            if self._active_transfer is None or not self._active_transfer.active:
                self._transfers = {}
                self._active_transfer = None
            else:
                self._active_transfer.session_id = self._session_id
                self._transfers = {self._active_transfer.mission_type: self._active_transfer}
            self._mav = mavutil.mavlink_connection(
                self._conn_str, source_system=_CLIENT_SYSID, source_component=_CLIENT_COMPID
            )
        self._thread = threading.Thread(target=self._pump, name="px4-offboard", daemon=True)
        self._thread.start()
        return self

    @property
    def connected(self) -> bool:
        """Whether PX4 has answered on the offboard link: a heartbeat has arrived and the pump has
        learned the peer's system id, so every verb has somewhere to send.

        Returns:
            ``True`` once the first PX4 heartbeat has arrived on the offboard link.
        """
        return self._sysid is not None

    def __enter__(self) -> OffboardClient:
        """Open the link and start the pump, returning at once; see ``open``. A client that :meth:`connect`
        opened keeps its link. The wait for PX4's heartbeat is the caller's, who steps the sim meanwhile.
        """
        return self if self._mav is not None else self.open()

    def __exit__(self, *exc) -> None:
        """Stop the pump and close the link on exit; see ``close``."""
        self.close()

    def close(self) -> None:
        """Stop the background pump thread and close the MAVLink connection.

        Idempotent and safe to call after a partial start: signals the pump to stop,
        joins it, for up to 5 s, then closes the connection if ``open`` made one.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        with self._lock:
            if self._shell_used and self._mav is not None and self._sysid is not None:
                try:
                    self._mav.mav.serial_control_send(
                        mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL,
                        0,
                        0,
                        0,
                        0,
                        [0] * _SERIAL_CONTROL_MAX_BYTES,
                    )
                except Exception:
                    pass
            if self._mav is not None:
                self._mav.close()
                self._mav = None
            self._session_id += 1
            self._sysid = None
            self._compid = None
            self._sim = None
            self._hb_sim_clock = None
            for waiter in self._param_waiters:
                waiter.cancelled = True
            self._param_waiters.clear()
            for waiter in self._cmd_waiters:
                waiter.cancelled = True
            self._cmd_waiters.clear()
            for waiter in self._mc_waiters:
                waiter.cancelled = True
            self._mc_waiters.clear()
            self._shell_used = False
            self._shell_synced = False
            self._shell_dirty = False
            self._body_rates = None
            self._last_rates_sent = -math.inf
            self._rc = None
            self._hb_seq = 0
            self._hb_events.clear()
            self._last_hb_status = 0
            self._boot_hb_seq = 0
            self._last_boot_ms_by_type = {}
            self._boot_reset_count = 0
            self._boot_reset_hb_seq = 0
            self._mode_cmds_sent = 0
            self._mode_ack_seq = 0
            self._last_mode_ack_hb = 0
            self._last_mode_ack_ok = False
            self._want_mode = None
            self._want_arm = False
            self._arm_gesture = False
            self._mission_arm_pending = False
            self._opened_mission_types.clear()
            self._param_write_gen.clear()
            if self._active_transfer is not None:
                self._active_transfer.active = False
                self._active_transfer.cancelled = True
            self._want_restart = False
        self._notify_wake()

    def _notify_wake(self) -> None:
        """Wake standalone waiters waiting on incoming MAVLink messages or client close."""
        with self._wake:
            self._wake_seq += 1
            self._wake.notify_all()

    def _wait(
        self,
        predicate: Callable[[], bool],
        *,
        timeout: float,
        sim: Sim | None = None,
        on_tick: Callable[[float], None] | None = None,
        timeout_message: Callable[[], str],
    ) -> None:
        """Wait until ``predicate()`` becomes true, stepping ``sim`` when available or waiting on messages.

        Calls ``on_tick`` only strictly before the deadline so expired waits never send late retries.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        with self._lock:
            target_sim = sim if sim is not None else self._sim
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                raise RuntimeError("OffboardClient pump stopped")
            session_id = self._session_id

        def step_check(now: float, deadline: float) -> bool:
            with self._lock:
                closed = (
                    self._session_id != session_id
                    or self._mav is None
                    or self._sysid is None
                    or self._compid is None
                    or (pump_alive and (self._thread is None or not self._thread.is_alive()))
                )
            if closed:
                raise RuntimeError("OffboardClient closed while waiting")
            if predicate():
                return True
            if on_tick is not None and now < deadline:
                on_tick(now)
            return bool(predicate())

        if target_sim is not None:
            start_sim = target_sim.time
            deadline_sim = start_sim + timeout_s
            try:
                target_sim.wait_until(lambda: step_check(target_sim.time, deadline_sim), sim_timeout=timeout_s)
            except TimeoutError:
                if target_sim.time - start_sim < timeout_s:
                    raise TimeoutError(f"the run ended early: {timeout_message()}") from None
                raise TimeoutError(timeout_message()) from None
            return

        deadline = time.monotonic() + timeout_s
        while True:
            with self._wake:
                seq = self._wake_seq
            if step_check(time.monotonic(), deadline):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(timeout_message())
            with self._wake:
                if self._wake_seq == seq:
                    self._wake.wait(timeout=min(remaining, 0.05))

    # ---- background pump: heartbeat + RC streaming + request service + telemetry cache ----
    def _send_body_rates_locked(self, rates: tuple[float, float, float, float], ts: float) -> bool:
        """Put one ``SET_ATTITUDE_TARGET`` body-rate packet on the wire while holding ``self._lock``."""
        if self._mav is None or self._sysid is None or self._compid is None:
            return False
        boot_ms = int((ts - self._t0) * 1000.0) & 0xFFFFFFFF
        self._mav.mav.set_attitude_target_send(
            boot_ms,
            self._sysid,
            self._compid,
            mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE,
            [1.0, 0.0, 0.0, 0.0],
            rates[0],
            rates[1],
            rates[2],
            rates[3],
        )
        self._last_rates_sent = ts
        return True

    def _pump(self) -> None:
        last_hb = last_rc = 0.0
        state = _RequestState()
        while not self._stop.is_set():
            now = time.monotonic()
            if now - last_hb > 1.0:
                with self._lock:
                    self._mav.mav.heartbeat_send(
                        mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0
                    )
                last_hb = now
            rc = self._rc
            if rc is not None and self._sysid is not None and now - last_rc > 0.05:  # ~20 Hz MANUAL_CONTROL
                with self._lock:
                    rc = self._rc
                    if rc is not None and self._mav is not None and self._sysid is not None:
                        self._mav.mav.manual_control_send(self._sysid, rc[0], rc[1], rc[2], rc[3], 0)
                        last_rc = now
            with self._lock:
                rates = self._body_rates
                if rates is not None:
                    ts = time.monotonic()
                    if ts - self._last_rates_sent >= 0.02:  # ~50 Hz keepalive while idle
                        self._send_body_rates_locked(rates, ts)
            if self._status_chunks:
                with self._lock:
                    flushed = self._flush_status_chunks_locked(now)
                if flushed:
                    self._notify_wake()
            self._service_requests(now, state)
            self._service_waiters()
            msg = self._mav.recv_match(blocking=True, timeout=0.01)
            if msg is not None:
                self._on_msg(msg)

    def _service_waiters(self) -> None:
        """Drain queued messages before arming and sending new parameter, command, mission-current, or transfer waiters."""
        with self._lock:
            unarmed_params = [w for w in self._param_waiters if not w.armed and not w.cancelled]
            unarmed_cmds = [w for w in self._cmd_waiters if not w.armed and not w.cancelled]
            unarmed_mc = [w for w in self._mc_waiters if not w.armed and not w.cancelled]
            transfer = self._active_transfer
            unarmed_transfer = transfer if (transfer is not None and transfer.active and not transfer.armed) else None
            if (
                (not unarmed_params and not unarmed_cmds and not unarmed_mc and unarmed_transfer is None)
                or self._mav is None
                or self._sysid is None
                or self._compid is None
            ):
                return
            mav = self._mav
        for _ in range(256):
            if self._stop.is_set():
                return
            stale = mav.recv_match(blocking=False)
            if stale is None:
                break
            self._on_msg(stale)
        else:
            return
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                return
            for waiter in unarmed_params:
                if (
                    waiter in self._param_waiters
                    and not waiter.armed
                    and not waiter.cancelled
                    and waiter.session_id == self._session_id
                ):
                    if waiter.send_fn is not None:
                        waiter.send_fn()
                    else:
                        self._mav.mav.param_request_read_send(
                            self._sysid, self._compid, waiter.raw_name, waiter.param_index
                        )
                    waiter.armed = True
            for cmd_waiter in unarmed_cmds:
                if (
                    cmd_waiter in self._cmd_waiters
                    and not cmd_waiter.armed
                    and not cmd_waiter.cancelled
                    and cmd_waiter.session_id == self._session_id
                ):
                    cmd_waiter.sent_wall = time.monotonic()
                    if cmd_waiter.on_initial_send is not None:
                        cmd_waiter.on_initial_send()
                    cmd_waiter.send_fn(0)
                    cmd_waiter.attempts = 1
                    cmd_waiter.armed = True
            for mc_waiter in unarmed_mc:
                if (
                    mc_waiter in self._mc_waiters
                    and not mc_waiter.armed
                    and not mc_waiter.cancelled
                    and mc_waiter.session_id == self._session_id
                ):
                    self._mav.mav.mission_set_current_send(self._sysid, self._compid, mc_waiter.seq)
                    mc_waiter.armed = True
            if (
                unarmed_transfer is not None
                and self._active_transfer is unarmed_transfer
                and unarmed_transfer.active
                and not unarmed_transfer.armed
                and unarmed_transfer.session_id == self._session_id
            ):
                self._send_transfer_open_locked(unarmed_transfer)

    def _send_transfer_open_locked(self, transfer: _MissionTransfer, *, now: float | None = None) -> None:
        """Send ``MISSION_COUNT`` or ``MISSION_CLEAR_ALL`` and mark ``transfer`` open under ``self._lock``."""
        if transfer.clear:
            self._mav.mav.mission_clear_all_send(self._sysid, self._compid, transfer.mission_type)
        else:
            self._mav.mav.mission_count_send(self._sysid, self._compid, len(transfer.items), transfer.mission_type)
        self._opened_mission_types.add(transfer.mission_type)
        transfer.opened = True
        transfer.armed = True
        transfer.started_pull = False
        transfer.last_progress_count = transfer.progress_count
        if now is not None:
            transfer.last_kick = now
            transfer.last_progress = now

    def _maybe_retry_transfer_locked(self, transfer: _MissionTransfer, now: float) -> None:
        """Drive opening and stall retries for ``transfer`` on the caller's clock while holding ``self._lock``."""
        if (
            not transfer.active
            or not transfer.armed
            or transfer.ack is not None
            or transfer.cancelled
            or transfer.session_id != self._session_id
            or self._mav is None
            or self._sysid is None
            or self._compid is None
        ):
            return
        if not transfer.opened:
            self._send_transfer_open_locked(transfer, now=now)
            return
        if transfer.last_kick is None:
            # First tick after _service_waiters or _wait_transfer opened the handshake on another clock.
            transfer.last_kick = now
            transfer.last_progress = now
            transfer.last_progress_count = transfer.progress_count
            return
        if transfer.progress_count != transfer.last_progress_count:
            transfer.last_progress_count = transfer.progress_count
            transfer.last_progress = now
            transfer.last_kick = now
            return
        if now - transfer.last_kick < _MISSION_KICK_RETRY_S:
            return
        # Once PX4 starts pulling items, suppress periodic MISSION_COUNT retries while item
        # requests keep arriving so slow multi-item transfers never restart mid-flight.
        if (
            transfer.started_pull
            and transfer.last_progress is not None
            and now - transfer.last_progress < _MISSION_STALL_RETRY_S
        ):
            return
        self._send_transfer_open_locked(transfer, now=now)

    def _service_requests(self, now: float, state: _RequestState) -> None:
        """Send the outstanding mode/arm commands, retrying until telemetry confirms them.

        The retry is what the blocking ``set_mode`` and ``arm`` used to do inline: under load PX4 can
        silently ignore a single command, because the command races the autopilot's state machine,
        or the vehicle isn't yet armable, and the vehicle simply stays put. Verification-based, so
        it's robust to the sim's real-time factor. Wall-clock pacing is right here because the
        client is a remote GCS, not a node in the sim loop.

        Args:
            now: ``time.monotonic()`` for this pump iteration.
            state: The pump's private send-timing state.
        """
        if self._sysid is None:
            return
        # Asynchronous mission transfers retry on the pump; synchronous geofence and rally
        # transfers drive retries from their selected wait clock under a strict deadline.
        active_transfer = self._active_transfer
        if active_transfer is not None and active_transfer.active and not active_transfer.synchronous:
            with self._lock:
                self._maybe_retry_transfer_locked(active_transfer, now)
        if self._want_restart and now - state.last_restart > 1.0:
            with self._lock:
                self._mav.mav.mission_set_current_send(self._sysid, self._compid, 0)
            state.last_restart = now
        with self._lock:
            want_mode = self._want_mode
        if want_mode is None:
            state.last_mode_name = None
            state.conflict_ack_target = 0
        else:
            mode_matches_cmd = state.last_mode_name is None or state.last_mode_name == want_mode
            conflict_settled = state.conflict_ack_target == 0 or (
                self._mode_ack_seq >= state.conflict_ack_target
                and self._last_mode_ack_ok
                and self._hb_seq > self._last_mode_ack_hb
            )
            if self._mode == want_mode and mode_matches_cmd and conflict_settled:
                with self._lock:
                    if self._want_mode == want_mode:
                        self._want_mode = None  # confirmed: stop commanding it
                state.last_mode_name = None
                state.conflict_ack_target = 0
            elif want_mode != state.last_mode_name or now - state.last_mode > 1.0:
                main_name, sub = _MODES[want_mode]
                sent = False
                cmds_before = 0
                with self._lock:
                    if (
                        self._want_mode == want_mode
                        and self._mav is not None
                        and self._sysid is not None
                        and self._compid is not None
                    ):
                        self._mav.mav.command_long_send(
                            self._sysid,
                            self._compid,
                            mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                            0,
                            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                            _PX4_MAIN[main_name],
                            sub,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        )
                        cmds_before = self._mode_cmds_sent
                        self._mode_cmds_sent += 1
                        sent = True
                if sent:
                    if state.last_mode_name is None:
                        state.conflict_ack_target = 0
                    elif state.last_mode_name != want_mode:
                        unacked = max(0, cmds_before - self._mode_ack_seq)
                        recent = sum(1 for ts in state.mode_cmd_times if now - ts <= _MODE_IN_FLIGHT_WINDOW_S)
                        in_flight = min(unacked, max(1, recent))
                        state.conflict_ack_target = max(state.conflict_ack_target, self._mode_ack_seq + in_flight + 1)
                    state.last_mode = now
                    state.last_mode_name = want_mode
                    state.mode_cmd_times = [ts for ts in state.mode_cmd_times if now - ts <= _MODE_IN_FLIGHT_WINDOW_S]
                    state.mode_cmd_times.append(now)
        with self._lock:
            want_arm = self._want_arm
            arm_gesture = self._arm_gesture
            mode_pending = self._want_mode is not None
            want_restart = self._want_restart
        if not want_arm:
            if state.gesture_held:
                state.gesture_held, state.gesture_since = False, 0.0
            return
        if self._armed:
            with self._lock:
                self._want_arm = False  # confirmed: never re-arm after PX4's own post-landing disarm
                was_gesture = self._arm_gesture
                self._arm_gesture = False
                self._mission_arm_pending = False
                if was_gesture:
                    self._set_rc_locked(
                        **_NEUTRAL_RC
                    )  # never leave the vehicle armed at throttle-down + full-right yaw
            if was_gesture:
                state.gesture_held, state.gesture_since = False, 0.0
            return
        # The mode change goes *first* and telemetry must confirm it before arming: PX4's arming
        # checks are mode-dependent, and in the default manual mode the missing joystick leaves the
        # vehicle non-armable. Armable also means PX4 is publishing a position estimate, so the
        # Extended Kalman Filter (EKF) has converged, and has been failure-free for wait_clear_s:
        # arming during the convergence transient trips the strict pre-arm health check, so the pump
        # doesn't hammer it. The request counts as "just failed" so the *first* try waits out a full
        # settle period.
        clear_for = now - max(self._last_fail, self._arm_since)
        armable = (
            not mode_pending and not want_restart and self._rel_alt is not None and clear_for >= self._wait_clear_s
        )
        if not armable:
            if arm_gesture and state.gesture_held:
                with self._lock:
                    if self._want_arm and self._arm_gesture:
                        self._set_rc_locked(**_NEUTRAL_RC)  # a gesture PX4 can't act on burns the one edge it gets
                state.gesture_held, state.gesture_since = False, 0.0
            return
        if arm_gesture:
            # Cycle the sticks so PX4 always has a fresh rising edge to arm on; see _GESTURE_HOLD_S.
            phase_s = now - state.gesture_since
            if not state.gesture_held and (state.gesture_since == 0.0 or phase_s >= _GESTURE_GAP_S):
                with self._lock:
                    still_gesture = (
                        self._want_arm and self._arm_gesture and self._want_mode is None and not self._want_restart
                    )
                    if still_gesture:
                        self._set_rc_locked(**_GESTURE_RC)  # the rising edge PX4 arms on
                if still_gesture:
                    state.gesture_held, state.gesture_since = True, now
            elif state.gesture_held and phase_s >= _GESTURE_HOLD_S:
                with self._lock:
                    if self._want_arm and self._arm_gesture:
                        self._set_rc_locked(**_NEUTRAL_RC)  # denied: drop the edge so the next hold re-creates it
                state.gesture_held, state.gesture_since = False, now
            return
        if now - state.last_arm > 1.5:
            with self._lock:
                if (
                    self._want_arm
                    and not self._arm_gesture
                    and self._want_mode is None
                    and not self._want_restart
                    and self._mav is not None
                    and self._sysid is not None
                    and self._compid is not None
                ):
                    self._mav.mav.command_long_send(
                        self._sysid,
                        self._compid,
                        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                        0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    )
                    state.last_arm = now

    def _record_status_text_locked(
        self,
        text: str,
        severity: int,
        timestamp: float,
        *,
        observed_at: float | None = None,
    ) -> None:
        """Append one complete ``STATUSTEXT`` entry and refresh the pre-arm failure stamp under ``self._lock``."""
        sim_time = self._sim.time if self._sim is not None else None
        entry = StatusText(timestamp=timestamp, severity=severity, text=text, sim_time=sim_time)
        self._status_texts.append(entry)
        if any(k in text for k in ("Fail", "denied", "Denied", "reject", "interference")):
            self._last_fail = max(self._last_fail, timestamp if observed_at is None else observed_at)

    def _flush_status_chunks_locked(
        self,
        now: float,
        *,
        src: tuple[int, int] | None = None,
        keep_key: tuple[int, int, int] | None = None,
    ) -> bool:
        """Publish exact-50-byte contiguous chunked ``STATUSTEXT`` assemblies once finished or idle."""
        flushed = False
        for key, (first_ts, last_ts, sev, parts, end_seq) in list(self._status_chunks.items()):
            if key == keep_key:
                continue
            contiguous = end_seq is None and 0 in parts and len(parts) == max(parts) + 1
            if contiguous and ((src is not None and key[:2] == src) or (now - last_ts >= _STATUSTEXT_FLUSH_S)):
                self._status_chunks.pop(key, None)
                self._record_status_text_locked(
                    "".join(parts[i] for i in range(len(parts))),
                    sev,
                    first_ts,
                    observed_at=now,
                )
                flushed = True
            elif now - last_ts >= _STATUSTEXT_ABANDON_S:
                self._status_chunks.pop(key, None)
        return flushed

    def _from_autopilot(self, msg) -> bool:
        """Return whether ``msg`` originated from the target autopilot system and component."""
        if msg.get_srcSystem() != self._system_id:
            return False
        if not hasattr(msg, "get_srcComponent"):
            return True
        src_comp = msg.get_srcComponent()
        expected = self._compid or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
        return src_comp in (0, expected)

    def _targets_client(self, msg) -> bool:
        """Return whether ``msg`` targets all stations or this client's MAVLink system and component."""
        client_sys = getattr(self._mav, "source_system", _CLIENT_SYSID)
        client_comp = getattr(self._mav, "source_component", _CLIENT_COMPID)
        tgt_sys = int(getattr(msg, "target_system", 0))
        tgt_comp = int(getattr(msg, "target_component", 0))
        return tgt_sys in (0, client_sys) and tgt_comp in (0, client_comp)

    def _record_boot_ms(self, stream: str, msg) -> None:
        """Track per-stream ``time_boot_ms`` and count credible backwards resets from the autopilot."""
        if not hasattr(msg, "time_boot_ms") or not self._from_autopilot(msg):
            return
        boot_ms = int(msg.time_boot_ms)
        with self._lock:
            prev = self._last_boot_ms_by_type.get(stream)
            if prev is not None and prev - boot_ms >= _BOOT_RESET_MARGIN_MS:
                self._boot_reset_count += 1
                self._boot_reset_hb_seq = self._hb_seq
            self._last_boot_ms_by_type[stream] = boot_ms

    def _on_msg(self, msg) -> None:
        t = msg.get_type()
        if t == "HEARTBEAT" and msg.get_srcSystem() == self._system_id:
            src_comp = msg.get_srcComponent() if hasattr(msg, "get_srcComponent") else 0
            # Ignore same-system peripheral heartbeats (for example a gimbal on component 154).
            if src_comp not in (0, mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1):
                return
            hb_wall = time.monotonic()
            with self._lock:
                if self._sysid is None:
                    target_comp = src_comp or self._mav.target_component or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
                    self._sysid, self._compid = self._system_id, target_comp
                self._armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                self._mode = self._decode_mode(msg.custom_mode)
                self._last_hb_status = int(getattr(msg, "system_status", 0))
                self._hb_seq += 1
                clock_sim = self._sim if self._sim is not None else self._hb_sim_clock
                hb_sim = clock_sim.time if clock_sim is not None else None
                self._hb_events.append((self._hb_seq, hb_wall, hb_sim, self._last_hb_status))
                if self._last_hb_status == mavutil.mavlink.MAV_STATE_BOOT:
                    self._boot_hb_seq = self._hb_seq
        elif t == "GLOBAL_POSITION_INT":
            self._rel_alt = msg.relative_alt / 1000.0
            self._lat = msg.lat / 1e7
            self._lon = msg.lon / 1e7
            self._amsl = msg.alt / 1000.0
            self._record_boot_ms("GLOBAL_POSITION_INT", msg)
        elif t == "ATTITUDE":
            self._yaw = msg.yaw
            self._record_boot_ms("ATTITUDE", msg)
        elif t == "EXTENDED_SYS_STATE":
            self._landed = _LANDED.get(msg.landed_state, "UNKNOWN")
        elif (
            t == "BATTERY_STATUS"
            and msg.get_srcSystem() == self._system_id
            and msg.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
            and getattr(msg, "id", 0) == 0
        ):
            # Only cache PX4's own primary-battery telemetry (component 1, id 0), not forwarded external packets or secondary packs.
            cells = [v for v in msg.voltages if v < 65535]
            ext = [v for v in getattr(msg, "voltages_ext", ()) if 0 < v < 65535]
            if cells:
                self._battery_voltage = (sum(cells) + sum(ext)) / 1000.0
            if msg.current_battery != -1:
                self._battery_current = msg.current_battery / 100.0
            if msg.battery_remaining >= 0:
                self._battery_remaining = msg.battery_remaining / 100.0
        elif (
            t == "SYS_STATUS"
            and msg.get_srcSystem() == self._system_id
            and msg.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
        ):
            if msg.voltage_battery < 65535 and (self._battery_voltage is None or self._battery_voltage <= 65.534):
                self._battery_voltage = msg.voltage_battery / 1000.0
            if msg.current_battery != -1:
                self._battery_current = msg.current_battery / 100.0
            if msg.battery_remaining >= 0:
                self._battery_remaining = msg.battery_remaining / 100.0
        elif t == "COMMAND_ACK" and self._sysid is not None and self._from_autopilot(msg) and self._targets_client(msg):
            cmd_id = int(msg.command)
            result = int(msg.result)
            if result == mavutil.mavlink.MAV_RESULT_IN_PROGRESS:
                with self._lock:
                    for waiter in self._cmd_waiters:
                        if waiter.armed and not waiter.cancelled and waiter.command == cmd_id and waiter.ack is None:
                            waiter.in_progress = True
                            break
            else:
                if cmd_id == mavutil.mavlink.MAV_CMD_DO_SET_MODE and self._mode_ack_seq < self._mode_cmds_sent:
                    self._mode_ack_seq += 1
                    self._last_mode_ack_hb = self._hb_seq
                    self._last_mode_ack_ok = result == mavutil.mavlink.MAV_RESULT_ACCEPTED
                now = time.monotonic()
                ack_src_comp = msg.get_srcComponent() if hasattr(msg, "get_srcComponent") else 0
                with self._lock:
                    if self._status_chunks:
                        self._flush_status_chunks_locked(now, src=(self._system_id, ack_src_comp))
                    cutoff = now - _ACK_STATUS_WINDOW_S
                    recent_statuses = tuple(s for s in self._status_texts if s.timestamp >= cutoff)
                    ack = CommandAck(
                        command=cmd_id,
                        result=result,
                        result_param2=int(getattr(msg, "result_param2", 0)),
                        timestamp=now,
                        status_texts=recent_statuses,
                    )
                    self._last_cmd_acks[cmd_id] = ack
                    for waiter in self._cmd_waiters:
                        if waiter.armed and not waiter.cancelled and waiter.command == cmd_id and waiter.ack is None:
                            waiter.ack = ack
                            break
        elif (
            t == "PARAM_VALUE"
            and self._sysid is not None
            and msg.get_srcSystem() == self._system_id
            and msg.get_srcComponent() == (self._compid or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1)
        ):
            with self._lock:
                if self._param_waiters:
                    rid = msg.param_id
                    pid = (rid.decode("ascii", "ignore") if isinstance(rid, bytes) else str(rid)).split("\x00", 1)[0]
                    pindex = int(getattr(msg, "param_index", 0))
                    ptype, reply = int(msg.param_type), None
                    for waiter in self._param_waiters:
                        name_match = waiter.name is not None and waiter.name == pid
                        index_match = waiter.name is None and pindex == waiter.param_index
                        if (
                            waiter.armed
                            and not waiter.cancelled
                            and (name_match or index_match)
                            and waiter.reply is None
                        ):
                            if reply is None:
                                raw4 = _param_value_bytes(msg) if ptype in _PARAM_INT_FORMATS else None
                                reply = (pid, raw4, float(msg.param_value), ptype)
                            waiter.reply = reply
                            break
        elif t == "STATUSTEXT" and msg.get_srcSystem() == self._system_id:
            raw_txt = msg.text if isinstance(msg.text, str) else msg.text.decode("utf-8", errors="ignore")
            txt = raw_txt.rstrip("\x00")
            now = time.monotonic()
            severity = int(getattr(msg, "severity", mavutil.mavlink.MAV_SEVERITY_INFO))
            chunk_id = int(getattr(msg, "id", 0))
            src_comp = msg.get_srcComponent() if hasattr(msg, "get_srcComponent") else 0
            src = (self._system_id, src_comp)
            with self._lock:
                # Refresh the pre-arm failure timer per chunk so dropped trailing chunks never
                # let the background arm pump skip its failure-free settle window.
                if any(k in txt for k in ("Fail", "denied", "Denied", "reject", "interference")):
                    self._last_fail = max(self._last_fail, now)
                if chunk_id == 0:
                    self._flush_status_chunks_locked(now, src=src)
                    self._record_status_text_locked(txt, severity, now, observed_at=now)
                else:
                    chunk_seq = int(getattr(msg, "chunk_seq", 0))
                    key = (self._system_id, src_comp, chunk_id)
                    self._flush_status_chunks_locked(now, src=src, keep_key=key)
                    existing = self._status_chunks.get(key)
                    if existing is not None and chunk_seq == 0 and 0 in existing[3]:
                        # Duplicate chunk 0 replaces an unfinished earlier assembly rather than publishing a prefix.
                        self._status_chunks.pop(key, None)
                        existing = None
                    if existing is None:
                        if len(self._status_chunks) >= 64:
                            self._status_chunks.pop(next(iter(self._status_chunks)))
                        first_ts, sev, parts, end_seq = now, severity, {}, None
                    else:
                        first_ts, _last_ts, sev, parts, end_seq = existing
                    parts[chunk_seq] = txt
                    if len(txt) < 50:
                        end_seq = chunk_seq if end_seq is None else min(end_seq, chunk_seq)
                    if end_seq is not None and all(i in parts for i in range(end_seq + 1)):
                        self._status_chunks.pop(key, None)
                        self._record_status_text_locked(
                            "".join(parts[i] for i in range(end_seq + 1)),
                            sev,
                            first_ts,
                            observed_at=now,
                        )
                    else:
                        self._status_chunks[key] = (first_ts, now, sev, parts, end_seq)
        elif (
            t in ("MISSION_REQUEST_INT", "MISSION_REQUEST") and self._from_autopilot(msg) and self._targets_client(msg)
        ):
            # PX4 pulls each mission, fence, or rally item by seq with MISSION_REQUEST_INT; the
            # plain MISSION_REQUEST form keeps the client compatible with older peers.
            self._send_transfer_item(int(msg.seq), getattr(msg, "mission_type", None))
        elif t == "MISSION_ACK" and self._from_autopilot(msg) and self._targets_client(msg):
            # Settles the active transfer either way so an error ack stops retries immediately.
            self._handle_mission_ack(int(msg.type), getattr(msg, "mission_type", None))
        elif t == "MISSION_ITEM_REACHED" and self._from_autopilot(msg):
            self._reached = max(self._reached, int(msg.seq))
        elif t == "MISSION_CURRENT" and self._from_autopilot(msg):
            seq = int(msg.seq)
            with self._lock:
                self._mission_current = seq
                self._mission_current_updates += 1
                if seq == 0:
                    self._want_restart = False  # PX4 is at the first item: the mission can arm
                for waiter in self._mc_waiters:
                    if waiter.armed and not waiter.cancelled and not waiter.confirmed and waiter.seq == seq:
                        waiter.confirmed = True
        elif (
            t == "SERIAL_CONTROL"
            and msg.get_srcSystem() == self._system_id
            and getattr(msg, "device", None) == mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL
            and (
                getattr(msg, "flags", mavutil.mavlink.SERIAL_CONTROL_FLAG_REPLY)
                & mavutil.mavlink.SERIAL_CONTROL_FLAG_REPLY
            )
        ):
            data = getattr(msg, "data", ())
            count = max(0, min(int(getattr(msg, "count", 0)), len(data)))
            if count > 0:
                chunk = bytes(data[:count])
                with self._lock:
                    self._shell_buf.extend(chunk)
        self._notify_wake()

    def _transfer_matches_type(self, transfer: _MissionTransfer, mission_type: int | None) -> bool:
        """Whether an incoming mission-protocol message with ``mission_type`` belongs to ``transfer``."""
        if mission_type is None:
            return transfer.mission_type == mavutil.mavlink.MAV_MISSION_TYPE_MISSION
        return int(mission_type) == transfer.mission_type

    def _send_transfer_item(self, seq: int, mission_type: int | None) -> None:
        """Answer PX4's request for one item of the active mission, geofence, or rally transfer."""
        with self._lock:
            transfer = self._active_transfer
            if (
                transfer is None
                or not transfer.active
                or not transfer.armed
                or (transfer.require_open and not transfer.opened)
                or transfer.clear
                or not self._transfer_matches_type(transfer, mission_type)
                or self._mav is None
                or self._sysid is None
                or self._compid is None
                or not 0 <= seq < len(transfer.items)
            ):
                return
            transfer.started_pull = True
            transfer.sent_seqs.add(seq)
            transfer.progress_count += 1
            it = transfer.items[seq]
            # Mark seq 0 current only for flight missions so PX4 never resumes at the earlier
            # mission's last item; geofence and rally items carry current = 0.
            is_current = int(transfer.mission_type == mavutil.mavlink.MAV_MISSION_TYPE_MISSION and it.seq == 0)
            self._mav.mav.mission_item_int_send(
                self._sysid,
                self._compid,
                it.seq,
                it.frame,
                it.command,
                is_current,
                int(it.autocontinue),
                it.params[0],
                it.params[1],
                it.params[2],
                it.params[3],
                it.x,
                it.y,
                it.z,
                transfer.mission_type,
            )

    def _handle_mission_ack(self, ack_type: int, mission_type: int | None) -> None:
        """Settle the active mission-protocol transfer on ``MISSION_ACK``."""
        with self._lock:
            transfer = self._active_transfer
            if (
                transfer is None
                or not transfer.active
                or not transfer.armed
                or (transfer.require_open and not transfer.opened)
                or not self._transfer_matches_type(transfer, mission_type)
            ):
                return
            # A non-empty synchronous upload requires PX4 to pull every item before accepting
            # MAV_MISSION_ACCEPTED, so a stale ACCEPTED from an earlier clear or upload can't
            # falsely complete the new upload.
            if (
                transfer.synchronous
                and not transfer.clear
                and transfer.items
                and ack_type == mavutil.mavlink.MAV_MISSION_ACCEPTED
                and len(transfer.sent_seqs) < len(transfer.items)
            ):
                return
            transfer.ack = ack_type
            transfer.active = False
            if (
                transfer.mission_type == mavutil.mavlink.MAV_MISSION_TYPE_MISSION
                and ack_type != mavutil.mavlink.MAV_MISSION_ACCEPTED
            ):
                self._want_restart = False  # a refused mission has no first item to start at

    @staticmethod
    def _decode_mode(custom_mode: int) -> str:
        main = (custom_mode >> 16) & 0xFF
        sub = (custom_mode >> 24) & 0xFF
        for name, (m, s) in _MODES.items():
            if _PX4_MAIN[m] == main and (s == 0 or s == sub):
                return name
        return f"main={main},sub={sub}"

    def _cmd(self, command, *params) -> None:
        with self._lock:
            self._mav.mav.command_long_send(
                self._sysid, self._compid, command, 0, *(list(params) + [0.0] * (7 - len(params)))
            )

    def _cmd_int(self, command, *params) -> None:
        """Send a COMMAND_INT in ``MAV_FRAME_GLOBAL``, the form DO_REPOSITION needs, because its
        lat and lon ride the integer x and y fields; a float param would lose the last metres of precision.
        """
        with self._lock:
            self._mav.mav.command_int_send(
                self._sysid, self._compid, mavutil.mavlink.MAV_FRAME_GLOBAL, command, 0, 0, *params
            )

    # ---- the local tangent plane: world axes, Newton Forward-Left-Up (FLU) and Z-up -> WGS84 ----
    def _anchor_now(self) -> tuple[float, float, float]:
        """The tangent-plane anchor, captured on first use from the cached position.

        The anchor is whatever PX4 was reporting the first time a ``goto`` needed one. A script
        waits for the climb before its first ``goto``, so in practice that's "after takeoff
        settles"; a script that never takes off anchors at its current position instead.

        Returns:
            ``(lat0 [deg], lon0 [deg], home_amsl [m])``, where ``home_amsl`` is the launch point's
            altitude over mean sea level, the frame DO_REPOSITION altitudes resolve against.

        Raises:
            RuntimeError: No position has arrived on the offboard link yet.
        """
        if self._anchor is None:
            if self._lat is None or self._lon is None or self._amsl is None or self._rel_alt is None:
                raise RuntimeError("no PX4 position yet: goto needs a GLOBAL_POSITION_INT to anchor against")
            self._anchor = (self._lat, self._lon, self._amsl - self._rel_alt)
        return self._anchor

    def _to_global(self, x: float, y: float) -> tuple[float, float]:
        """Convert a world-axes offset from the anchor to a WGS84 fix on a spherical-earth local
        tangent plane. Newton's world frame is FLU with north along +x, which forces east onto −y.

        Args:
            x: Offset along the world +x axis, north, from the anchor, in meters.
            y: Offset along the world +y axis, west, from the anchor, in meters.

        Returns:
            ``(lat, lon)`` in degrees.
        """
        lat0, lon0, _ = self._anchor_now()
        north, east = x, -y
        lat = lat0 + math.degrees(north / _R_EARTH)
        lon = lon0 + math.degrees(east / (_R_EARTH * math.cos(math.radians(lat0))))
        return lat, lon

    # ---- verbs: default flight verbs return at once; protocol helpers wait for confirmation ----
    def set_mode(self, mode: str) -> None:
        """Request a flight mode. Returns at once; the pump commands it until telemetry confirms.

        Entering a manual mode requires a live manual-control source, so a neutral MANUAL_CONTROL
        stream is auto-started first. Observe the result with :meth:`mode`.

        Args:
            mode: Friendly mode name; one of the keys of the mode table, for example ``"Manual"``,
                ``"Altitude"``, ``"Position"``, ``"Offboard"``, ``"Hold"``, ``"Takeoff"``,
                ``"Mission"``, ``"RTL"`` or ``"Land"``.

        Raises:
            ValueError: If ``mode`` isn't a known mode name.
        """
        if mode not in _MODES:
            raise ValueError(f"unknown mode {mode!r}; known: {sorted(_MODES)}")
        # PX4 rejects a switch *into* a manual mode unless a manual-control source is live, so
        # ensure the neutral MANUAL_CONTROL stream is running; the pump streams self._rc.
        if mode in _MANUAL_MODES and self._rc is None:
            self.set_rc(roll=0.0, pitch=0.0, throttle=0.5, yaw=0.0)
        with self._lock:
            self._want_mode = mode

    def cancel_mode(self) -> None:
        """Drop any unconfirmed mode request and dependent arming or mission-start requests."""
        with self._lock:
            was_gesture = self._arm_gesture
            self._want_mode = None
            self._want_arm = False
            self._arm_gesture = False
            self._mission_arm_pending = False
            self._want_restart = False
            if was_gesture:
                self._set_rc_locked(**_NEUTRAL_RC)

    def arm(
        self,
        *,
        gesture: bool = False,
        check: bool = False,
        force: bool = False,
        timeout: float = 5.0,
        sim: Sim | None = None,
    ) -> CommandAck | None:
        """Request arming, either asynchronously through the pump or synchronously with ``COMMAND_ACK`` verification.

        With the default ``check=False``, this returns immediately and the pump arms once the vehicle
        is armable: telemetry has confirmed any pending mode change, PX4 is publishing a position
        estimate, so the Extended Kalman Filter (EKF) has converged, and the link has been
        failure-free for the configured settle period. Observe the result with :meth:`is_armed`.

        With ``check=True``, this sends ``MAV_CMD_COMPONENT_ARM_DISARM`` directly, waits for PX4's
        ``COMMAND_ACK``, and raises :class:`CommandError` carrying the result code and recent
        ``STATUSTEXT`` reasons if PX4 refuses arming. Use :meth:`try_arm` to inspect refusals without
        raising.

        Args:
            gesture: Arm with the pilot's throttle-down plus yaw-right **stick gesture** rather than
                ``MAV_CMD_COMPONENT_ARM_DISARM``: the manual path a real pilot flies. The pump
                holds neutral sticks until the vehicle is armable, then presents the gesture, so
                PX4 only ever gets an edge it can act on. Needs a live manual-control source, which
                this starts if none is running. Incompatible with ``check=True``.
            check: When ``True``, send one arm command synchronously, verify ``COMMAND_ACK``, and
                raise :class:`CommandError` on refusal. Defaults to ``False``.
            force: When ``True`` with ``check=True``, pass PX4's force-arm magic value in ``param2``.
                Ignored when ``check=False``.
            timeout: Seconds to wait for ``COMMAND_ACK`` when ``check=True``.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting when ``check=True``.

        Returns:
            ``None`` when ``check=False``, or the accepted :class:`CommandAck` when ``check=True``.

        Raises:
            ValueError: ``gesture=True`` and ``check=True`` are both set, or ``timeout`` is invalid.
            RuntimeError: ``check=True`` and the client isn't connected or closed while waiting.
            CommandError: ``check=True`` and PX4 refused or failed the arm command.
            TimeoutError: ``check=True`` and no ``COMMAND_ACK`` arrived within ``timeout``.
        """
        if check:
            if gesture:
                raise ValueError("arm(check=True) cannot be combined with gesture=True")
            with self._lock:
                was_gesture = self._arm_gesture
                self._want_arm = False
                self._arm_gesture = False
                self._mission_arm_pending = False
                if was_gesture:
                    self._set_rc_locked(**_NEUTRAL_RC)
            return self.send_command(
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                1.0,
                _FORCE_ARM_MAGIC if force else 0.0,
                timeout=timeout,
                sim=sim,
                check=True,
            )
        self._arm_since = time.monotonic()  # the settle window starts now
        self._want_arm = True
        self._arm_gesture = gesture
        self._mission_arm_pending = False
        if gesture and self._rc is None:
            self.set_rc(**_NEUTRAL_RC)  # PX4 needs a live manual-control source before a gesture can arm
        return None

    def try_arm(
        self,
        *,
        force: bool = False,
        timeout: float = 5.0,
        sim: Sim | None = None,
    ) -> CommandAck:
        """Send one arm command and return PX4's ``COMMAND_ACK`` without raising on refusal.

        Clears any pending background arm request before sending so a deliberate preflight refusal
        check isn't retried by the pump. Inspect ``ack.accepted``, ``ack.result``,
        ``ack.result_name``, and ``ack.status_texts`` to verify why PX4 accepted or rejected arming.

        Args:
            force: When ``True``, pass PX4's force-arm magic value in ``param2``.
            timeout: Seconds to wait for ``COMMAND_ACK`` (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            The :class:`CommandAck` from PX4, carrying any recent ``STATUSTEXT`` messages.

        Raises:
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected or closed while waiting.
            TimeoutError: No ``COMMAND_ACK`` arrived within ``timeout``.
        """
        with self._lock:
            was_gesture = self._arm_gesture
            self._want_arm = False
            self._arm_gesture = False
            self._mission_arm_pending = False
            if was_gesture:
                self._set_rc_locked(**_NEUTRAL_RC)
        return self.send_command(
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            1.0,
            _FORCE_ARM_MAGIC if force else 0.0,
            timeout=timeout,
            sim=sim,
            check=False,
        )

    def terminate(self, timeout: float = 5.0, *, sim: Sim | None = None) -> CommandAck:
        """Trigger flight termination via ``MAV_CMD_DO_FLIGHTTERMINATION`` and verify ``COMMAND_ACK``.

        Drops any pending mode, arm, mission-start, mission-protocol transfer, or conflicting
        synchronous command waiter before sending ``MAV_CMD_DO_FLIGHTTERMINATION`` with
        ``param1=1.0`` so no background or concurrent retry can re-arm or override termination.

        Args:
            timeout: Seconds to wait for ``COMMAND_ACK`` (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            The accepted :class:`CommandAck` from PX4.

        Raises:
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected or closed while waiting.
            CommandError: PX4 refused or failed flight termination (for example while disarmed).
            TimeoutError: No ``COMMAND_ACK`` arrived within ``timeout``.
        """
        self.cancel_mode()
        self.cancel_transfer()
        with self._lock:
            for waiter in self._cmd_waiters:
                waiter.cancelled = True
            self._cmd_waiters.clear()
        self._notify_wake()
        self._target = None
        return self.send_command(
            mavutil.mavlink.MAV_CMD_DO_FLIGHTTERMINATION,
            1.0,
            timeout=timeout,
            sim=sim,
            check=True,
        )

    def _send_command_long(
        self,
        command: int,
        *params: float,
        timeout: float = 5.0,
        sim: Sim | None = None,
        check: bool = True,
        on_initial_send: Callable[[], None] | None = None,
    ) -> CommandAck:
        """Send one ``COMMAND_LONG`` and wait for PX4's final ``COMMAND_ACK``."""
        if isinstance(command, bool) or not isinstance(command, int) or not (0 <= command <= 65535):
            raise ValueError(f"command must be an integer in 0..65535, got {command!r}")
        if len(params) > 7:
            raise ValueError(f"COMMAND_LONG accepts at most 7 parameters, got {len(params)}")
        wire_params: list[float] = []
        for idx, val in enumerate(params):
            wire_params.append(_check_wire_float32(val, f"param{idx + 1}", allow_nan=True))
        wire_params.extend([0.0] * (7 - len(wire_params)))
        timeout_s = _check_timeout(timeout, "timeout")
        fallback_wall = time.monotonic()

        def _send_wire(confirmation: int) -> None:
            self._mav.mav.command_long_send(self._sysid, self._compid, command, confirmation, *wire_params)

        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                raise RuntimeError("OffboardClient pump stopped")
            if any(w.command == command and not w.cancelled for w in self._cmd_waiters):
                raise RuntimeError(f"another synchronous MAVLink command {command} is already in progress")
            session_id = self._session_id
            pending = _PendingCommand(
                command=command,
                send_fn=_send_wire,
                on_initial_send=on_initial_send,
                armed=not pump_alive,
                session_id=session_id,
            )
            self._cmd_waiters.append(pending)
            if not pump_alive:
                try:
                    pending.sent_wall = time.monotonic()
                    if on_initial_send is not None:
                        on_initial_send()
                    _send_wire(0)
                    pending.attempts = 1
                except BaseException:
                    self._cmd_waiters.remove(pending)
                    raise
        last_sent: float | None = None

        def _retry_send(now: float) -> None:
            nonlocal last_sent
            with self._lock:
                if (
                    pending.ack is not None
                    or pending.cancelled
                    or pending.in_progress
                    or not pending.armed
                    or self._session_id != session_id
                    or self._mav is None
                    or self._sysid is None
                    or self._compid is None
                ):
                    return
                if last_sent is None:
                    last_sent = now
                    return
                if now - last_sent < _CMD_RETRY_S:
                    return
                confirmation = min(pending.attempts, 255)
                pending.send_fn(confirmation)
                pending.attempts += 1
                last_sent = now

        try:
            self._wait(
                lambda: pending.ack is not None or pending.cancelled,
                timeout=timeout_s,
                sim=sim,
                on_tick=_retry_send,
                timeout_message=lambda: (
                    f"no COMMAND_ACK for MAVLink command {command} within {timeout_s}s"
                    f"{_format_status_suffix(self.status_texts(since=pending.sent_wall or fallback_wall))}"
                ),
            )
        finally:
            with self._lock:
                if pending in self._cmd_waiters:
                    self._cmd_waiters.remove(pending)
                raw_ack = pending.ack
                cancelled = pending.cancelled
                since_wall = pending.sent_wall or fallback_wall
        if cancelled and raw_ack is None:
            raise RuntimeError(f"MAVLink command {command} cancelled before COMMAND_ACK")
        assert raw_ack is not None
        statuses = tuple(self.status_texts(since=since_wall))
        ack = replace(raw_ack, status_texts=statuses)
        with self._lock:
            if self._last_cmd_acks.get(command) is raw_ack:
                self._last_cmd_acks[command] = ack
        if check and not ack.accepted:
            raise CommandError(
                f"MAVLink command {command} rejected with {ack.result_name} (result={ack.result})"
                f"{_format_status_suffix(statuses)}",
                ack=ack,
            )
        return ack

    def send_command(
        self,
        command: int,
        *params: float,
        timeout: float = 5.0,
        sim: Sim | None = None,
        check: bool = True,
    ) -> CommandAck:
        """Send a ``COMMAND_LONG`` and wait for PX4's final ``COMMAND_ACK``.

        Drains queued messages on the pump thread before arming the waiter and sending the command,
        stops retransmitting once ``MAV_RESULT_IN_PROGRESS`` arrives while continuing to wait for a
        final result, retransmits with incrementing ``confirmation`` every 1 s while unacknowledged,
        and attaches ``STATUSTEXT`` messages received since the send to the returned
        :class:`CommandAck`. Because MAVLink ``COMMAND_ACK`` carries only the command identifier and
        no request token, concurrent synchronous calls for the same ``command`` fail with
        :class:`RuntimeError`; also avoid overlapping an unacknowledged fire-and-forget command with
        the same ``command`` identifier under link delay or lockstep.

        Args:
            command: MAVLink ``MAV_CMD`` integer (``0..65535``).
            *params: Up to seven float parameters (``param1`` through ``param7``); omitted trailing
                parameters default to ``0.0``.
            timeout: Seconds to wait for ``COMMAND_ACK`` (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.
            check: When ``True``, raise :class:`CommandError` if ``ack.accepted`` is ``False``.

        Returns:
            The final :class:`CommandAck` from PX4, with recent ``status_texts`` attached.

        Raises:
            ValueError: ``command``, ``params``, or ``timeout`` is invalid.
            RuntimeError: The client isn't connected, another call for ``command`` is active, or
                another call cancelled or closed the client while waiting.
            CommandError: ``check=True`` and PX4 refused or failed the command.
            TimeoutError: No final ``COMMAND_ACK`` arrived within ``timeout``.
        """
        return self._send_command_long(command, *params, timeout=timeout, sim=sim, check=check)

    def last_command_ack(self, command: int) -> CommandAck | None:
        """Return the most recent final ``COMMAND_ACK`` received for ``command``, or ``None``.

        Args:
            command: MAVLink ``MAV_CMD`` integer to look up.

        Returns:
            The most recent cached :class:`CommandAck` for ``command``, or ``None`` if none arrived.
        """
        with self._lock:
            return self._last_cmd_acks.get(command)

    def status_texts(self, since: float | None = None) -> list[StatusText]:
        """Return buffered ``STATUSTEXT`` messages received from PX4 in arrival order.

        Args:
            since: Optional monotonic host timestamp (for example from ``time.monotonic()`` or an
                earlier :attr:`StatusText.timestamp`). When given, returns entries with
                ``entry.timestamp >= since``.

        Returns:
            A list of :class:`StatusText` messages.
        """
        with self._lock:
            if self._status_chunks:
                self._flush_status_chunks_locked(time.monotonic())
            if since is None:
                return list(self._status_texts)
            return [entry for entry in self._status_texts if entry.timestamp >= since]

    def wait_status_text(
        self,
        pattern: str | re.Pattern[str],
        timeout: float = 5.0,
        *,
        since: float | None = None,
        sim: Sim | None = None,
    ) -> StatusText:
        """Wait for a buffered or incoming ``STATUSTEXT`` whose text matches ``pattern``.

        Args:
            pattern: Regular expression string or compiled pattern matched with ``re.search``.
            timeout: Seconds to wait (sim time if attached to a :class:`nexus_uav.Sim`,
                else wall time).
            since: Optional monotonic timestamp lower bound; pass ``time.monotonic()`` captured
                before an action to ignore older buffered messages. ``None`` checks the entire
                current buffer and incoming messages.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            The first matching :class:`StatusText`.

        Raises:
            TypeError: ``pattern`` isn't a string or compiled ``re.Pattern``.
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected or closed while waiting.
            TimeoutError: No matching ``STATUSTEXT`` arrived within ``timeout``.
        """
        if isinstance(pattern, str):
            regex = re.compile(pattern)
        elif isinstance(pattern, re.Pattern):
            regex = pattern
        else:
            raise TypeError(f"pattern must be a str or re.Pattern, got {type(pattern).__name__}")
        timeout_s = _check_timeout(timeout, "timeout")
        matched: list[StatusText] = []

        def found() -> bool:
            for entry in self.status_texts(since=since):
                if regex.search(entry.text):
                    matched.append(entry)
                    return True
            return False

        self._wait(
            found,
            timeout=timeout_s,
            sim=sim,
            timeout_message=lambda: (
                f"no STATUSTEXT matching {regex.pattern!r} within {timeout_s}s"
                f"{_format_status_suffix(self.status_texts(since=since))}"
            ),
        )
        return matched[0]

    def disarm(self) -> bool:
        """Send a single disarm command, fire-and-forget and not verified.

        Cancels any pending background or synchronous arm request before sending disarm so a
        retry can't re-arm after disarm.

        Returns:
            ``True`` once ``MAV_CMD_COMPONENT_ARM_DISARM`` has gone out.
        """
        with self._lock:
            was_gesture = self._arm_gesture
            self._want_arm = False  # drop any outstanding arm request, or the pump would undo this
            self._arm_gesture = False  # … and a dropped request must not leave the pump gesturing
            self._mission_arm_pending = False
            for waiter in self._cmd_waiters:
                if waiter.command == mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
                    waiter.cancelled = True
            if was_gesture:
                self._set_rc_locked(**_NEUTRAL_RC)
        self._notify_wake()
        self._cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0.0)
        return True

    def _set_rc_locked(self, *, roll: float = 0.0, pitch: float = 0.0, throttle: float = 0.5, yaw: float = 0.0) -> None:
        """Store a clamped ``MANUAL_CONTROL`` setpoint while holding ``self._lock``."""

        def clamp(v, lo, hi):
            return max(lo, min(hi, v))

        x = int(clamp(pitch, -1.0, 1.0) * 1000)
        y = int(clamp(roll, -1.0, 1.0) * 1000)
        z = int(clamp(throttle, 0.0, 1.0) * 1000)
        r = int(clamp(yaw, -1.0, 1.0) * 1000)
        self._rc = (x, y, z, r)

    def set_rc(self, *, roll: float = 0.0, pitch: float = 0.0, throttle: float = 0.5, yaw: float = 0.0) -> None:
        """Set the streamed MANUAL_CONTROL setpoint. roll/pitch/yaw in [-1,1]; throttle in [0,1].

        Stores the setpoint; the background pump streams it at ~20 Hz until changed or
        cleared with ``stop_rc``. This clamps the values to range, then scales them to the
        MANUAL_CONTROL integer fields.

        Args:
            roll: Roll stick, clamped to [-1, 1].
            pitch: Pitch stick, clamped to [-1, 1].
            throttle: Throttle stick, clamped to [0, 1]; 0.5 is mid-stick.
            yaw: Yaw stick, clamped to [-1, 1].
        """
        with self._lock:
            self._set_rc_locked(roll=roll, pitch=pitch, throttle=throttle, yaw=yaw)

    def stop_rc(self) -> None:
        """Stop streaming the MANUAL_CONTROL setpoint; the pump goes quiet until ``set_rc``."""
        with self._lock:
            self._rc = None

    def set_body_rates(
        self,
        *,
        roll_rate: float = 0.0,
        pitch_rate: float = 0.0,
        yaw_rate: float = 0.0,
        thrust: float = 0.0,
    ) -> None:
        """Stream a Collective Thrust and Body Rates (CTBR) ``SET_ATTITUDE_TARGET`` setpoint for PX4 Offboard mode.

        Validates that all four values are finite, clamps normalized collective thrust to ``[0, 1]``,
        stores the setpoint, and writes ``SET_ATTITUDE_TARGET`` with
        ``ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE`` right away when connected so unthrottled runs
        deliver every update without waiting on the pump's wall-clock interval. The background pump
        keeps re-sending the stored setpoint at ~50 Hz when idle until cleared with
        :meth:`stop_body_rates`.

        Args:
            roll_rate: Commanded body-X roll rate [rad/s] in Forward Right Down (FRD).
            pitch_rate: Commanded body-Y pitch rate [rad/s] in FRD.
            yaw_rate: Commanded body-Z yaw rate [rad/s] in FRD.
            thrust: Normalized collective thrust in ``[0, 1]``.

        Raises:
            ValueError: If any body rate or thrust is a bool, non-finite, or outside 32-bit float range.
        """
        values: list[float] = []
        for name, raw in (
            ("roll_rate", roll_rate),
            ("pitch_rate", pitch_rate),
            ("yaw_rate", yaw_rate),
            ("thrust", thrust),
        ):
            if isinstance(raw, (bool, np.bool_)):
                raise ValueError(f"{name} must be a finite number, not bool: {raw!r}")
            value = float(raw)
            if not math.isfinite(value) or abs(value) > _FLOAT32_MAX:
                raise ValueError(f"{name} must be a finite 32-bit float, got {value!r}")
            values.append(value)
        rr, pr, yr, thr = values
        rates = (rr, pr, yr, max(0.0, min(1.0, thr)))
        with self._lock:
            self._body_rates = rates
            self._send_body_rates_locked(rates, time.monotonic())

    def stop_body_rates(self) -> None:
        """Stop streaming the ``SET_ATTITUDE_TARGET`` body-rate setpoint."""
        with self._lock:
            self._body_rates = None

    def _wait_param_reply(
        self,
        *,
        name: str | None,
        raw_name: bytes,
        param_index: int = -1,
        send_fn: Callable[[], None] | None = None,
        timeout: float,
        sim: Sim | None = None,
        label: str,
    ) -> tuple[str, float | int, int]:
        """Send a parameter read or write and wait for PX4's matching ``PARAM_VALUE`` reply."""
        timeout_s = _check_timeout(timeout, "timeout")
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                raise RuntimeError(f"OffboardClient pump stopped before {label}")
            if any(
                not w.cancelled
                and (
                    (name is not None and w.name == name)
                    or (name is None and w.name is None and w.param_index == param_index)
                )
                for w in self._param_waiters
            ):
                raise RuntimeError(f"another operation for {label} is already in progress")
            session_id = self._session_id
            pending = _PendingParam(
                name=name,
                raw_name=raw_name,
                param_index=param_index,
                send_fn=send_fn,
                armed=not pump_alive,
                session_id=session_id,
            )
            self._param_waiters.append(pending)
            last_sent: float | None = None
            if not pump_alive:
                try:
                    if send_fn is not None:
                        send_fn()
                    else:
                        self._mav.mav.param_request_read_send(self._sysid, self._compid, raw_name, param_index)
                except BaseException:
                    self._param_waiters.remove(pending)
                    raise

        def retry(now: float) -> None:
            nonlocal last_sent
            with self._lock:
                if (
                    pending.reply is not None
                    or pending.cancelled
                    or not pending.armed
                    or self._session_id != session_id
                ):
                    return
                if last_sent is None:
                    last_sent = now
                    return
                if now - last_sent >= _PARAM_RETRY_SIM_S:
                    if self._mav is None or self._sysid is None or self._compid is None:
                        return
                    if send_fn is not None:
                        send_fn()
                    else:
                        self._mav.mav.param_request_read_send(self._sysid, self._compid, raw_name, param_index)
                    last_sent = now

        try:
            self._wait(
                lambda: pending.reply is not None or pending.cancelled,
                timeout=timeout_s,
                sim=sim,
                on_tick=retry,
                timeout_message=lambda: f"no PX4 reply for {label} within {timeout_s}s",
            )
        finally:
            with self._lock:
                if pending in self._param_waiters:
                    self._param_waiters.remove(pending)
                reply = pending.reply
                cancelled = pending.cancelled
                session_closed = self._session_id != session_id or self._mav is None
        if cancelled and reply is None:
            if session_closed:
                raise RuntimeError(f"OffboardClient closed while waiting for {label}")
            raise RuntimeError(f"{label} was superseded by a newer write")
        assert reply is not None
        pid, raw4, param_value, param_type = reply
        return pid, _decode_param_reply(pid, raw4, param_value, param_type), param_type

    def _supersede_param_writes_locked(self, name: str) -> bool:
        """Advance ``name``'s write generation and cancel any active verified write waiter for it."""
        self._param_write_gen[name] = self._param_write_gen.get(name, 0) + 1
        self._verified_params.pop(name, None)
        cancelled = False
        for waiter in self._param_waiters:
            if waiter.name == name and waiter.send_fn is not None and not waiter.cancelled:
                waiter.cancelled = True
                cancelled = True
        return cancelled

    def param_set(
        self,
        name: str,
        value: float,
        *,
        verify: bool = False,
        timeout: float = 5.0,
        sim: Sim | None = None,
        tol: float = 1e-4,
    ) -> float | None:
        """Set a REAL32 PX4 parameter, optionally waiting for PX4's ``PARAM_VALUE`` confirmation.

        Float-only on purpose: an integer parameter doesn't ride the wire as a float, so it gets
        its own verb rather than a type argument this one can't honour; see :meth:`param_set_int`.

        With the default ``verify=False``, this sends one fire-and-forget ``PARAM_SET`` and returns
        ``None``. With ``verify=True``, this waits for PX4's echoed ``PARAM_VALUE`` and raises
        :class:`RuntimeError` if PX4 rejected, clamped, or type-mismatched the write, or
        :class:`TimeoutError` if PX4 never replied (for example on an unknown parameter name).

        Args:
            name: Parameter name, for example ``"MIS_TAKEOFF_ALT"``.
            value: New value, sent as a 32-bit float.
            verify: When ``True``, wait for ``PARAM_VALUE`` and verify PX4 stored ``value``.
                Defaults to ``False``.
            timeout: Seconds to wait when ``verify=True``.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting when ``verify=True``.
            tol: Absolute float tolerance for verifying the returned 32-bit float value.

        Returns:
            ``None`` when ``verify=False``, or the confirmed ``float`` value when ``verify=True``.

        Raises:
            ValueError: ``verify=True`` and ``name``, ``value``, ``timeout``, or ``tol`` is invalid.
            RuntimeError: ``verify=True`` and the client isn't connected, or PX4 rejected or altered
                the parameter write.
            TimeoutError: ``verify=True`` and no ``PARAM_VALUE`` arrived within ``timeout``.
        """
        if not verify:
            with self._lock:
                cancelled = self._supersede_param_writes_locked(name)
                self._mav.mav.param_set_send(
                    self._sysid, self._compid, name.encode(), float(value), mavutil.mavlink.MAV_PARAM_TYPE_REAL32
                )
            if cancelled:
                self._notify_wake()
            return None

        raw_name = _validate_param_name(name)
        timeout_s = _check_timeout(timeout, "timeout")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError(f"parameter value for {name!r} must be a finite number, got {value!r}")
        value_f = float(value)
        if not math.isfinite(value_f) or abs(value_f) > _FLOAT32_MAX:
            raise ValueError(f"parameter value for {name!r} must be a finite 32-bit float, got {value!r}")
        if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, numbers.Real) or not math.isfinite(tol) or tol < 0:
            raise ValueError(f"tol must be a finite non-negative number, got {tol!r}")
        wire_val = struct.unpack("<f", struct.pack("<f", value_f))[0]
        sent_wall = time.monotonic()
        write_gen = [0]

        def _send() -> None:
            if write_gen[0] == 0:
                self._param_write_gen[name] = self._param_write_gen.get(name, 0) + 1
                write_gen[0] = self._param_write_gen[name]
                self._verified_params.pop(name, None)
            elif self._param_write_gen.get(name) != write_gen[0]:
                return
            self._mav.mav.param_set_send(
                self._sysid, self._compid, raw_name, wire_val, mavutil.mavlink.MAV_PARAM_TYPE_REAL32
            )

        _, got, param_type = self._wait_param_reply(
            name=name,
            raw_name=raw_name,
            send_fn=_send,
            timeout=timeout_s,
            sim=sim,
            label=f"parameter write {name!r}",
        )
        if (
            param_type not in _PARAM_FLOAT_TYPES
            or not isinstance(got, float)
            or not math.isclose(got, wire_val, rel_tol=0.0, abs_tol=float(tol))
        ):
            raise RuntimeError(
                f"PX4 rejected parameter write {name!r}: requested {wire_val!r}, "
                f"got {got!r} (type {param_type}){_format_status_suffix(self.status_texts(since=sent_wall))}"
            )
        with self._lock:
            if self._param_write_gen.get(name) == write_gen[0]:
                self._verified_params[name] = got
        return got

    def param_set_int(
        self,
        name: str,
        value: int,
        *,
        verify: bool = False,
        timeout: float = 5.0,
        sim: Sim | None = None,
    ) -> int | None:
        """Set an INT32 PX4 parameter, optionally waiting for PX4's ``PARAM_VALUE`` confirmation.

        PARAM_SET carries every value in one float field, and PX4 reads an integer parameter out of
        that field's **bits** rather than its numeric value. So this reinterprets the int rather than
        casting it: sending ``float(1)`` would have PX4 read 1065353216.

        With the default ``verify=False``, this sends one fire-and-forget ``PARAM_SET`` and returns
        ``None``. With ``verify=True``, this waits for PX4's echoed ``PARAM_VALUE`` and raises
        :class:`RuntimeError` if PX4 rejected or type-mismatched the write.

        Args:
            name: Parameter name, for example ``"COM_RC_IN_MODE"``.
            value: New value, sent as the INT32 bit pattern of the float field.
            verify: When ``True``, wait for ``PARAM_VALUE`` and verify PX4 stored ``value``.
                Defaults to ``False``.
            timeout: Seconds to wait when ``verify=True``.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting when ``verify=True``.

        Returns:
            ``None`` when ``verify=False``, or the confirmed ``int`` value when ``verify=True``.

        Raises:
            ValueError: ``verify=True`` and ``name``, ``value``, or ``timeout`` is invalid.
            RuntimeError: ``verify=True`` and the client isn't connected, or PX4 rejected or altered
                the parameter write.
            TimeoutError: ``verify=True`` and no ``PARAM_VALUE`` arrived within ``timeout``.
        """
        if not verify:
            bits = struct.unpack("<f", struct.pack("<i", int(value)))[0]
            with self._lock:
                cancelled = self._supersede_param_writes_locked(name)
                self._mav.mav.param_set_send(
                    self._sysid, self._compid, name.encode(), bits, mavutil.mavlink.MAV_PARAM_TYPE_INT32
                )
            if cancelled:
                self._notify_wake()
            return None

        raw_name = _validate_param_name(name)
        timeout_s = _check_timeout(timeout, "timeout")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
            raise ValueError(f"integer parameter value for {name!r} must be an int, got {value!r}")
        value_i = int(value)
        if not (_INT32_MIN <= value_i <= _INT32_MAX):
            raise ValueError(f"integer parameter value for {name!r} out of INT32 range: {value_i}")
        bits = struct.unpack("<f", struct.pack("<i", value_i))[0]
        sent_wall = time.monotonic()
        write_gen = [0]

        def _send() -> None:
            if write_gen[0] == 0:
                self._param_write_gen[name] = self._param_write_gen.get(name, 0) + 1
                write_gen[0] = self._param_write_gen[name]
                self._verified_params.pop(name, None)
            elif self._param_write_gen.get(name) != write_gen[0]:
                return
            self._mav.mav.param_set_send(
                self._sysid, self._compid, raw_name, bits, mavutil.mavlink.MAV_PARAM_TYPE_INT32
            )

        _, got, param_type = self._wait_param_reply(
            name=name,
            raw_name=raw_name,
            send_fn=_send,
            timeout=timeout_s,
            sim=sim,
            label=f"parameter write {name!r}",
        )
        if param_type not in _PARAM_INT_FORMATS or not isinstance(got, int) or got != value_i:
            raise RuntimeError(
                f"PX4 rejected parameter write {name!r}: requested {value_i!r}, "
                f"got {got!r} (type {param_type}){_format_status_suffix(self.status_texts(since=sent_wall))}"
            )
        with self._lock:
            if self._param_write_gen.get(name) == write_gen[0]:
                self._verified_params[name] = got
        return got

    def param_get(self, name: str, *, sim: Sim | None = None, timeout: float = 5.0) -> float | int:
        """Read a PX4 parameter by name, stepping ``sim`` until a fresh ``PARAM_VALUE`` arrives.

        Sends ``PARAM_REQUEST_READ`` every 0.5 s of sim time, decoding integer MAVLink types from
        raw little-endian wire bits and float types as ``float``. Before sending, the pump drains
        queued messages and ignores foreign or unrelated replies. Because MAVLink ``PARAM_VALUE``
        carries no request identifier, avoid overlapping an unacknowledged :meth:`param_set` of the
        same parameter under a link-delay fault.

        Args:
            name: Parameter name, up to 16 plain 7-bit characters, for example ``"RTL_RETURN_ALT"``.
            sim: Started run to step while waiting; defaults to the run from :meth:`connect`.
            timeout: Sim-time budget in seconds before raising :class:`TimeoutError`.

        Returns:
            The parameter's value as ``int`` or ``float``, matching PX4's parameter type.

        Raises:
            ValueError: ``name``, ``timeout``, or PX4's replied parameter type is invalid.
            RuntimeError: No ``Sim`` is available, or the client isn't connected or closes.
            TimeoutError: No matching ``PARAM_VALUE`` arrived within ``timeout`` sim seconds,
                including unknown parameter names because MAVLink ``common`` defines no
                parameter-error reply.
            RunError: The run lost a peer while stepping.
        """
        raw_name = _validate_param_name(name)
        timeout_s = _check_timeout(timeout, "timeout")
        with self._lock:
            target_sim = sim if sim is not None else self._sim
        if target_sim is None:
            raise RuntimeError("param_get needs a Sim: open with OffboardClient.connect(sim, ...) or pass sim=...")
        start_sim = target_sim.time
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            if self._thread is not None and not self._thread.is_alive():
                raise RuntimeError(f"OffboardClient pump stopped before reading parameter {name!r}")
            if any(not w.cancelled and w.name == name for w in self._param_waiters):
                raise RuntimeError(f"another operation for parameter {name!r} is already in progress")
            pump_alive = self._thread is not None
            session_id = self._session_id
            pending = _PendingParam(name=name, raw_name=raw_name, armed=not pump_alive, session_id=session_id)
            last_sent: float | None = None if pump_alive else start_sim
            self._param_waiters.append(pending)
            if not pump_alive:
                try:
                    self._mav.mav.param_request_read_send(self._sysid, self._compid, raw_name, -1)
                except BaseException:
                    self._param_waiters.remove(pending)
                    raise

        def answered() -> bool:
            nonlocal last_sent
            now_sim = target_sim.time
            with self._lock:
                if pending.reply is not None:
                    return True
                if (
                    pending.cancelled
                    or self._session_id != session_id
                    or self._mav is None
                    or self._sysid is None
                    or self._compid is None
                    or (pump_alive and (self._thread is None or not self._thread.is_alive()))
                ):
                    raise RuntimeError(f"OffboardClient closed while waiting for parameter {name!r}")
                if not pending.armed:
                    return False
                if last_sent is None:
                    last_sent = now_sim
                elif now_sim - start_sim < timeout_s and now_sim - last_sent >= _PARAM_RETRY_SIM_S:
                    self._mav.mav.param_request_read_send(self._sysid, self._compid, raw_name, -1)
                    last_sent = now_sim
            return False

        try:
            target_sim.wait_until(answered, sim_timeout=timeout_s)
        except TimeoutError:
            if target_sim.time - start_sim < timeout_s:
                raise TimeoutError(f"the run ended before PX4 replied for parameter {name!r}") from None
            raise TimeoutError(f"no PX4 reply for parameter {name!r} within {timeout_s}s of sim time") from None
        finally:
            with self._lock:
                if pending in self._param_waiters:
                    self._param_waiters.remove(pending)
                reply = pending.reply
        assert reply is not None
        pid, raw4, param_value, param_type = reply
        return _decode_param_reply(pid, raw4, param_value, param_type)

    def takeoff(self, alt_m: float) -> None:
        """Set the takeoff altitude, request Takeoff mode, then request arming. Returns at once.

        The ordering is load-bearing and this method owns it: telemetry confirms
        the ``DO_SET_MODE`` for Takeoff mode **before** the arm command, which is why an autonomous script never
        calls :meth:`arm` itself. PX4 climbs on arming; wait for the climb with :meth:`at_target`.

        Args:
            alt_m: Target takeoff altitude in meters, written to ``MIS_TAKEOFF_ALT``.
        """
        self.param_set("MIS_TAKEOFF_ALT", alt_m)
        self._want_restart = False  # a takeoff replaces any mission start still waiting on PX4
        self._target = _ClimbTarget(rel_alt=alt_m)
        self.set_mode("Takeoff")
        self.arm()

    def land(self) -> None:
        """Request Land mode to land the vehicle in place. Returns at once."""
        self._target = None  # nothing to arrive at; at_target goes False
        self._want_restart = False  # a landing replaces any mission start still waiting on PX4
        self.set_mode("Land")

    # ---- shared MAVLink mission protocol: missions, geofences, and rally points ----
    def cancel_transfer(self) -> None:
        """Cancel any active mission, geofence, or rally transfer and wake synchronous waiters."""
        with self._lock:
            if self._active_transfer is not None and self._active_transfer.active:
                self._active_transfer.active = False
                self._active_transfer.cancelled = True
        self._notify_wake()

    def _begin_transfer(
        self,
        mission_type: int,
        items: tuple[MissionItem, ...],
        *,
        clear: bool = False,
        synchronous: bool = False,
    ) -> _MissionTransfer:
        """Lodge one mission, geofence, or rally transfer in the shared protocol state machine."""
        with self._lock:
            current = self._active_transfer
            if current is not None and current.active:
                if synchronous or current.synchronous or current.mission_type != mission_type:
                    raise RuntimeError("another MAVLink mission-protocol transfer is already in progress")
                current.active = False
            pump_alive = self._thread is not None
            transfer = _MissionTransfer(
                mission_type=mission_type,
                items=items,
                clear=clear,
                synchronous=synchronous,
                require_open=synchronous or (mission_type in self._opened_mission_types),
                armed=not (synchronous and pump_alive),
                active=True,
                session_id=self._session_id,
            )
            self._transfers[mission_type] = transfer
            self._active_transfer = transfer
            return transfer

    def _wait_transfer(
        self,
        transfer: _MissionTransfer,
        *,
        label: str,
        timeout: float,
        sim: Sim | None,
    ) -> int:
        """Drive a lodged synchronous ``_MissionTransfer`` to ``MISSION_ACK`` on the wait clock."""
        timeout_s = _check_timeout(timeout, "timeout")
        sent_wall = time.monotonic()
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                transfer.active = False
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                transfer.active = False
                raise RuntimeError("OffboardClient pump stopped")
            if not pump_alive:
                self._send_transfer_open_locked(transfer)

        def _retry_transfer(now: float) -> None:
            with self._lock:
                self._maybe_retry_transfer_locked(transfer, now)

        try:
            self._wait(
                lambda: transfer.ack is not None or transfer.cancelled,
                timeout=timeout_s,
                sim=sim,
                on_tick=_retry_transfer,
                timeout_message=lambda: (
                    f"no MISSION_ACK for {label} within {timeout_s}s"
                    f"{_format_status_suffix(self.status_texts(since=sent_wall))}"
                ),
            )
        finally:
            with self._lock:
                transfer.active = False
                ack = transfer.ack
                cancelled = transfer.cancelled
        if cancelled and ack is None:
            raise RuntimeError(f"{label} was cancelled before MISSION_ACK")
        assert ack is not None
        if ack != mavutil.mavlink.MAV_MISSION_ACCEPTED:
            raise RuntimeError(
                f"PX4 rejected {label} with {_mission_result_name(ack)} (type={ack})"
                f"{_format_status_suffix(self.status_texts(since=sent_wall))}"
            )
        return ack

    def _transfer_for(self, mission_type: int) -> _MissionTransfer | None:
        return self._transfers.get(mission_type)

    def _cancel_mc_waiters_locked(self) -> bool:
        """Cancel any pending ``MISSION_SET_CURRENT`` waiters while holding ``self._lock``."""
        cancelled = False
        for waiter in self._mc_waiters:
            if not waiter.cancelled:
                waiter.cancelled = True
                cancelled = True
        return cancelled

    def upload_mission(self, plan: Plan | Sequence[MissionItem] | str | os.PathLike) -> None:
        """Upload a mission to PX4. Returns at once; wait for it with :meth:`mission_uploaded`.

        The items go on the wire **verbatim**, in the geodetic frame the ``.plan`` authored them in;
        nothing converts through the sim's world frame, so a plan flies where QGroundControl drew it.

        Upload is a handshake rather than a send: this lodges the items, the pump puts
        ``MISSION_COUNT`` on the wire, PX4 then asks for each item by ``seq``, and it ends with
        PX4's ``MISSION_ACK``. Re-uploading replaces the mission and resets the progress counters,
        so a second mission never reports the first one's arrivals.

        Args:
            plan: A :class:`~nexus_uav.px4.Plan`, a bare sequence of
                :class:`~nexus_uav.px4.MissionItem`, or a path to a ``.plan``
                file, read with :func:`~nexus_uav.px4.read_plan`.
        """
        if isinstance(plan, (str, os.PathLike)):
            plan = read_plan(plan)
        items = tuple(plan.items if isinstance(plan, Plan) else plan)
        self._begin_transfer(mavutil.mavlink.MAV_MISSION_TYPE_MISSION, items)
        with self._lock:
            cancelled = self._cancel_mc_waiters_locked()
            self._reached = -1
            self._mission_current = 0
            self._want_restart = False  # a new mission replaces any start still waiting on PX4
        if cancelled:
            self._notify_wake()

    def mission_uploaded(self) -> bool:
        """Report whether PX4 has accepted the uploaded mission.

        Returns:
            ``True`` once ``MISSION_ACK`` reported acceptance. Stays ``False`` while the handshake
            is in flight, and also when PX4 **rejected** the mission; check :meth:`mission_ack`
            to tell a "not yet" from a "refused" answer.
        """
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_MISSION)
        return transfer is not None and transfer.ack == mavutil.mavlink.MAV_MISSION_ACCEPTED

    def mission_ack(self) -> int | None:
        """Report PX4's ``MISSION_ACK`` result code for the flight mission.

        Returns:
            The MAV_MISSION_RESULT value, where ``0`` = accepted, or ``None`` if PX4 hasn't
            acknowledged an upload yet.
        """
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_MISSION)
        return None if transfer is None else transfer.ack

    def mission_count(self) -> int:
        """Report how many items are in the uploaded mission.

        Returns:
            The item count, or ``0`` before any upload.
        """
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_MISSION)
        return 0 if transfer is None else len(transfer.items)

    def mission_reached(self) -> int:
        """Report the highest mission item PX4 says it has reached.

        Returns:
            The sequence number from the most recent ``MISSION_ITEM_REACHED``, or ``-1`` if none has
            arrived yet. Never decreases within one mission.
        """
        return self._reached

    def mission_current(self) -> int:
        """Report the item PX4 is flying to.

        Returns:
            The sequence number from the most recent ``MISSION_CURRENT``, or ``0`` before the first.
        """
        return self._mission_current

    def set_current_mission_item(self, seq: int, timeout: float = 5.0, *, sim: Sim | None = None) -> int:
        """Set PX4's current mission item via ``MISSION_SET_CURRENT`` and wait for ``MISSION_CURRENT``.

        Clears any pending mission-start restart request so the pump doesn't override ``seq`` back
        to ``0``. Waits for a fresh ``MISSION_CURRENT`` reporting ``seq`` so a stale cached sequence
        never returns falsely.

        Args:
            seq: Zero-based mission item index (``0..65535``).
            timeout: Seconds to wait for confirmation (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            The confirmed mission sequence index ``seq``.

        Raises:
            ValueError: ``seq`` or ``timeout`` is invalid.
            RuntimeError: The client isn't connected or closed while waiting.
            TimeoutError: No fresh ``MISSION_CURRENT`` matching ``seq`` arrived within ``timeout``.
        """
        if isinstance(seq, bool) or not isinstance(seq, int) or not (0 <= seq <= 65535):
            raise ValueError(f"seq must be an integer in 0..65535, got {seq!r}")
        timeout_s = _check_timeout(timeout, "timeout")
        sent_wall = time.monotonic()
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                raise RuntimeError("OffboardClient pump stopped")
            # If start_mission() has a pending arm or restart, cancel both so the pump never arms
            # on the earlier sequence while selection runs or after it times out.
            if self._want_restart or self._mission_arm_pending:
                was_gesture = self._arm_gesture
                self._want_restart = False
                self._mission_arm_pending = False
                self._want_arm = False
                self._arm_gesture = False
                if was_gesture:
                    self._set_rc_locked(**_NEUTRAL_RC)
            session_id = self._session_id
            pending = _PendingMissionCurrent(seq=seq, armed=not pump_alive, session_id=session_id)
            self._mc_waiters.append(pending)
            if not pump_alive:
                try:
                    self._mav.mav.mission_set_current_send(self._sysid, self._compid, seq)
                except BaseException:
                    self._mc_waiters.remove(pending)
                    raise
        last_sent: float | None = None

        def _retry(now: float) -> None:
            nonlocal last_sent
            with self._lock:
                if (
                    pending.confirmed
                    or pending.cancelled
                    or not pending.armed
                    or self._session_id != session_id
                    or self._mav is None
                    or self._sysid is None
                    or self._compid is None
                ):
                    return
                if last_sent is None:
                    last_sent = now
                    return
                if now - last_sent < _MISSION_SET_CURRENT_RETRY_S:
                    return
                self._mav.mav.mission_set_current_send(self._sysid, self._compid, seq)
                last_sent = now

        def _confirmed() -> bool:
            with self._lock:
                return pending.confirmed or pending.cancelled

        try:
            self._wait(
                _confirmed,
                timeout=timeout_s,
                sim=sim,
                on_tick=_retry,
                timeout_message=lambda: (
                    f"no MISSION_CURRENT confirmation for seq {seq} within {timeout_s}s "
                    f"(last current={self._mission_current})"
                    f"{_format_status_suffix(self.status_texts(since=sent_wall))}"
                ),
            )
        finally:
            with self._lock:
                if pending in self._mc_waiters:
                    self._mc_waiters.remove(pending)
                confirmed = pending.confirmed
                cancelled = pending.cancelled
                session_closed = self._session_id != session_id or self._mav is None
        if cancelled and not confirmed:
            if session_closed:
                raise RuntimeError("OffboardClient closed while waiting for MISSION_CURRENT")
            raise RuntimeError(f"MISSION_SET_CURRENT for seq {seq} was superseded")
        return seq

    def mission_complete(self) -> bool:
        """Report whether the vehicle has reached the mission's last **waypoint**.

        Measured on the last ``NAV_WAYPOINT``, not the last item. A mission that ends in
        ``NAV_RETURN_TO_LAUNCH`` hands the flight to Return To Launch (RTL) instead of reporting an
        arrival there, so waiting on the final item could never return. Wait out the RTL tail with
        :meth:`landed_state` instead.

        Returns:
            ``True`` once the vehicle has reached the final waypoint; ``False`` with no uploaded
            mission, or one that carries no waypoint at all.
        """
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_MISSION)
        if transfer is None:
            return False
        last_wp = [it.seq for it in transfer.items if it.command == NAV_WAYPOINT]
        return bool(last_wp) and self._reached >= last_wp[-1]

    def upload_geofence(
        self,
        items: Sequence[MissionItem],
        *,
        timeout: float = 10.0,
        sim: Sim | None = None,
    ) -> int:
        """Upload geofence items to PX4 over ``MAV_MISSION_TYPE_FENCE`` and wait for ``MISSION_ACK``.

        Re-sequences ``items`` from ``0`` so callers can concatenate polygons from
        :func:`~nexus_uav.px4.geofence_polygon` and circles from
        :func:`~nexus_uav.px4.geofence_circle` directly.

        Args:
            items: Geofence :class:`~nexus_uav.px4.MissionItem` entries to upload.
            timeout: Seconds to wait for ``MISSION_ACK`` (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            ``MAV_MISSION_ACCEPTED`` (``0``).

        Raises:
            TypeError: An entry in ``items`` isn't a :class:`~nexus_uav.px4.MissionItem`.
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected, another transfer is active, or PX4 rejected
                the geofence.
            TimeoutError: No ``MISSION_ACK`` arrived within ``timeout``.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        sequenced = _resequence(items)
        transfer = self._begin_transfer(mavutil.mavlink.MAV_MISSION_TYPE_FENCE, sequenced, synchronous=True)
        return self._wait_transfer(transfer, label="geofence upload", timeout=timeout_s, sim=sim)

    def clear_geofence(self, *, timeout: float = 10.0, sim: Sim | None = None) -> int:
        """Clear PX4's geofence via ``MISSION_CLEAR_ALL`` (``MAV_MISSION_TYPE_FENCE``).

        Args:
            timeout: Seconds to wait for ``MISSION_ACK``.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            ``MAV_MISSION_ACCEPTED`` (``0``).

        Raises:
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected, another transfer is active, or PX4 rejected
                the clear command.
            TimeoutError: No ``MISSION_ACK`` arrived within ``timeout``.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        transfer = self._begin_transfer(mavutil.mavlink.MAV_MISSION_TYPE_FENCE, (), clear=True, synchronous=True)
        return self._wait_transfer(transfer, label="geofence clear", timeout=timeout_s, sim=sim)

    def geofence_ack(self) -> int | None:
        """Report PX4's last ``MISSION_ACK`` result code for the geofence, or ``None``."""
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_FENCE)
        return None if transfer is None else transfer.ack

    def geofence_count(self) -> int:
        """Report how many items are in the most recent geofence upload, or ``0``."""
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_FENCE)
        return 0 if transfer is None else len(transfer.items)

    def upload_rally_points(
        self,
        points: Sequence[MissionItem | tuple[float, float, float]],
        *,
        timeout: float = 10.0,
        sim: Sim | None = None,
    ) -> int:
        """Upload rally points to PX4 over ``MAV_MISSION_TYPE_RALLY`` and wait for ``MISSION_ACK``.

        Each entry can be a :class:`~nexus_uav.px4.MissionItem` (for example from
        :func:`~nexus_uav.px4.rally_point`) or a ``(lat, lon, alt_m)`` tuple in degrees and
        relative altitude meters.

        Args:
            points: Rally point items or ``(lat, lon, alt_m)`` coordinate tuples.
            timeout: Seconds to wait for ``MISSION_ACK`` (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            ``MAV_MISSION_ACCEPTED`` (``0``).

        Raises:
            TypeError: An entry isn't a :class:`~nexus_uav.px4.MissionItem` or a 3-tuple.
            ValueError: Invalid coordinates or ``timeout``.
            RuntimeError: The client isn't connected, another transfer is active, or PX4 rejected
                the rally points.
            TimeoutError: No ``MISSION_ACK`` arrived within ``timeout``.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        items: list[MissionItem] = []
        for idx, pt in enumerate(points):
            if isinstance(pt, MissionItem):
                items.append(pt)
            elif isinstance(pt, tuple) and len(pt) == 3:
                items.append(rally_point(pt[0], pt[1], pt[2]))
            else:
                raise TypeError(f"rally point {idx} must be a MissionItem or (lat, lon, alt_m) tuple, got {pt!r}")
        sequenced = _resequence(items)
        transfer = self._begin_transfer(mavutil.mavlink.MAV_MISSION_TYPE_RALLY, sequenced, synchronous=True)
        return self._wait_transfer(transfer, label="rally point upload", timeout=timeout_s, sim=sim)

    def clear_rally_points(self, *, timeout: float = 10.0, sim: Sim | None = None) -> int:
        """Clear PX4's rally points via ``MISSION_CLEAR_ALL`` (``MAV_MISSION_TYPE_RALLY``).

        Args:
            timeout: Seconds to wait for ``MISSION_ACK``.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            ``MAV_MISSION_ACCEPTED`` (``0``).

        Raises:
            ValueError: ``timeout`` isn't a finite positive number.
            RuntimeError: The client isn't connected, another transfer is active, or PX4 rejected
                the clear command.
            TimeoutError: No ``MISSION_ACK`` arrived within ``timeout``.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        transfer = self._begin_transfer(mavutil.mavlink.MAV_MISSION_TYPE_RALLY, (), clear=True, synchronous=True)
        return self._wait_transfer(transfer, label="rally point clear", timeout=timeout_s, sim=sim)

    def rally_ack(self) -> int | None:
        """Report PX4's last ``MISSION_ACK`` result code for rally points, or ``None``."""
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_RALLY)
        return None if transfer is None else transfer.ack

    def rally_count(self) -> int:
        """Report how many items are in the most recent rally point upload, or ``0``."""
        transfer = self._transfer_for(mavutil.mavlink.MAV_MISSION_TYPE_RALLY)
        return 0 if transfer is None else len(transfer.items)

    # ---- MAVLink shell (SERIAL_CONTROL) and autopilot reboot ----
    def shell_command(
        self,
        command: str,
        timeout: float = 5.0,
        *,
        sim: Sim | None = None,
        echo: bool = True,
    ) -> str:
        """Run a command on PX4's MAVLink shell over ``SERIAL_CONTROL`` and return its output.

        Synchronizes the shell session on first use and after an earlier timeout (closing the remote
        shell on timeout so late output can't bleed into the next call), sends ``command`` in
        70-byte ``SERIAL_CONTROL`` chunks to ``SERIAL_CONTROL_DEV_SHELL`` with
        ``SERIAL_CONTROL_FLAG_RESPOND | SERIAL_CONTROL_FLAG_EXCLUSIVE | SERIAL_CONTROL_FLAG_MULTI``,
        accumulates reply chunks until PX4 prints a shell prompt (``nsh>`` or ``pxh>``), and strips
        the echoed command line and trailing prompt.

        Args:
            command: Shell command line to run, for example ``"ver all"`` or
                ``"param show COM_DISARM_PRFLT"``.
            timeout: Seconds to wait for the shell prompt (sim time if attached to a
                :class:`nexus_uav.Sim`, else wall time).
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.
            echo: Expect PX4's standard input echo before accepting a trailing prompt, preventing
                startup prompts or late output from an earlier command from ending the call early.
                Set ``False`` only for custom non-echoing shells. Defaults to ``True``.

        Returns:
            Captured command output text with terminal escape codes, echoed input, and trailing
            prompt removed.

        Raises:
            TypeError: ``command`` isn't a string.
            ValueError: ``command`` is empty or has null bytes, or ``timeout`` is invalid.
            RuntimeError: The client isn't connected or closed while waiting.
            TimeoutError: No shell prompt arrived within ``timeout`` (including when PX4 turns off
                its MAVLink shell).
        """
        if not isinstance(command, str):
            raise TypeError(f"command must be a str, got {type(command).__name__}")
        if "\x00" in command:
            raise ValueError("command must not contain NUL bytes")
        clean_cmd = command.rstrip("\r\n")
        if not clean_cmd.strip():
            raise ValueError("command must not be empty")
        timeout_s = _check_timeout(timeout, "timeout")
        payload = (clean_cmd + "\n").encode("utf-8")
        flags = (
            mavutil.mavlink.SERIAL_CONTROL_FLAG_RESPOND
            | mavutil.mavlink.SERIAL_CONTROL_FLAG_EXCLUSIVE
            | mavutil.mavlink.SERIAL_CONTROL_FLAG_MULTI
        )

        sent_wall = time.monotonic()
        with self._lock:
            target_sim = sim if sim is not None else self._sim
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None
            if pump_alive and not self._thread.is_alive():
                raise RuntimeError("OffboardClient pump stopped")
            session_id = self._session_id

        def _now() -> float:
            return target_sim.time if target_sim is not None else time.monotonic()

        start_clock = _now()

        def _check_session() -> None:
            with self._lock:
                closed = (
                    self._session_id != session_id
                    or self._mav is None
                    or self._sysid is None
                    or self._compid is None
                    or (pump_alive and (self._thread is None or not self._thread.is_alive()))
                )
            if closed:
                raise RuntimeError("OffboardClient closed while waiting")

        def _remaining(msg_fn: Callable[[], str]) -> float:
            left = timeout_s - (_now() - start_clock)
            if left <= 0.0:
                raise TimeoutError(msg_fn())
            return left

        owner_token = object()
        acquired = False

        def _try_acquire_shell() -> bool:
            nonlocal acquired
            with self._lock:
                if self._shell_owner is None:
                    self._shell_owner = owner_token
                    acquired = True
                    return True
            return False

        if not _try_acquire_shell():
            self._wait(
                _try_acquire_shell,
                timeout=timeout_s,
                sim=sim,
                timeout_message=lambda: f"MAVLink shell busy for {timeout_s}s before running {clean_cmd!r}",
            )
        try:
            _check_session()

            def _send_shell_bytes_locked(data: bytes, send_flags: int) -> None:
                if not data:
                    self._mav.mav.serial_control_send(
                        mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL,
                        send_flags,
                        0,
                        0,
                        0,
                        [0] * _SERIAL_CONTROL_MAX_BYTES,
                    )
                    return
                for offset in range(0, len(data), _SERIAL_CONTROL_MAX_BYTES):
                    chunk = data[offset : offset + _SERIAL_CONTROL_MAX_BYTES]
                    padded = list(chunk.ljust(_SERIAL_CONTROL_MAX_BYTES, b"\x00"))
                    self._mav.mav.serial_control_send(
                        mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL,
                        send_flags,
                        0,
                        0,
                        len(chunk),
                        padded,
                    )

            def _timeout_msg() -> str:
                with self._lock:
                    raw = bytes(self._shell_buf)
                suffix = _format_status_suffix(self.status_texts(since=sent_wall))
                if not raw:
                    return (
                        f"no MAVLink shell response for {clean_cmd!r} within {timeout_s}s "
                        f"(shell may be disabled){suffix}"
                    )
                partial = _clean_shell_text(raw)
                return (
                    f"MAVLink shell command {clean_cmd!r} timed out after {timeout_s}s before prompt; "
                    f"partial output: {partial!r}{suffix}"
                )

            # Synchronize the shell on first use or after an earlier timeout so startup banners or
            # late output from a timed-out command can't complete this call.
            def _pre_send_timeout_msg() -> str:
                return f"MAVLink shell timed out after {timeout_s}s before running {clean_cmd!r}"

            if not self._shell_synced or self._shell_dirty:
                sync_timeout = _remaining(_pre_send_timeout_msg)
                sync_probe = b" \n" if echo else b"\n"
                with self._lock:
                    if (
                        self._session_id != session_id
                        or self._mav is None
                        or self._sysid is None
                        or self._compid is None
                    ):
                        raise RuntimeError("OffboardClient closed while waiting")
                    if self._shell_dirty:
                        _send_shell_bytes_locked(b"", 0)
                    self._shell_buf.clear()
                    self._shell_used = True
                    _send_shell_bytes_locked(sync_probe, flags)

                def _sync_ready() -> bool:
                    with self._lock:
                        raw = bytes(self._shell_buf)
                    if not raw:
                        return False
                    cleaned = _clean_shell_text(raw)
                    if echo:
                        return _extract_shell_output(cleaned, " ", require_echo=True) is not None
                    return _SHELL_PROMPT_RE.search(cleaned) is not None

                try:
                    self._wait(_sync_ready, timeout=sync_timeout, sim=sim, timeout_message=_timeout_msg)
                except TimeoutError:
                    self._shell_dirty = True
                    with self._lock:
                        if self._session_id == session_id and self._mav is not None and self._sysid is not None:
                            _send_shell_bytes_locked(b"", 0)
                    raise
                self._shell_synced = True
                self._shell_dirty = False

            cmd_timeout = _remaining(_pre_send_timeout_msg)
            with self._lock:
                if self._session_id != session_id or self._mav is None or self._sysid is None or self._compid is None:
                    raise RuntimeError("OffboardClient closed while waiting")
                self._shell_buf.clear()
                self._shell_used = True
                _send_shell_bytes_locked(payload, flags)

            captured: list[str] = []

            def _prompt_ready() -> bool:
                with self._lock:
                    raw = bytes(self._shell_buf)
                if not raw:
                    return False
                cleaned = _clean_shell_text(raw)
                extracted = _extract_shell_output(cleaned, clean_cmd, require_echo=echo)
                if extracted is None:
                    return False
                captured.append(extracted)
                return True

            try:
                self._wait(
                    _prompt_ready,
                    timeout=cmd_timeout,
                    sim=sim,
                    timeout_message=_timeout_msg,
                )
            except TimeoutError:
                self._shell_dirty = True
                with self._lock:
                    if self._session_id == session_id and self._mav is not None and self._sysid is not None:
                        _send_shell_bytes_locked(b"", 0)
                raise
            return captured[0]
        finally:
            if acquired:
                with self._lock:
                    if self._shell_owner is owner_token:
                        self._shell_owner = None
                self._notify_wake()

    def reboot(
        self,
        timeout: float = 30.0,
        *,
        heartbeat_gap: float = 2.0,
        verify_params: Mapping[str, float | int] | None = None,
        sim: Sim | None = None,
    ) -> CommandAck:
        """Reboot PX4 via ``MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN``, wait for return, and verify parameters.

        Sends ``MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN`` with ``param1=1.0`` (reboot autopilot without
        clearing parameters), checks ``COMMAND_ACK``, waits for the autopilot to drop heartbeats for
        ``heartbeat_gap`` seconds (or signal ``MAV_STATE_BOOT`` or a ``time_boot_ms`` reset) and
        then resume non-boot heartbeats, and finally verifies PX4 answers parameter reads with
        parameters intact.

        When the caller omits ``verify_params`` (``None``), this method reads back and checks every
        parameter written with ``param_set(..., verify=True)`` or ``param_set_int(..., verify=True)``
        in this session; when no verified writes exist, it probes parameter index ``0`` to confirm
        the parameter service responds. Pass ``verify_params={}`` to skip parameter verification
        after heartbeats resume.

        Args:
            timeout: Total seconds for acknowledgment, reboot cycle, and post-reboot verification
                (sim time if attached to a :class:`nexus_uav.Sim`, else wall time).
            heartbeat_gap: Silence interval in seconds that proves heartbeats stopped during reboot.
                Must be smaller than ``timeout``.
            verify_params: Optional mapping of parameter names to expected values to verify after
                reboot. ``None`` checks earlier verified parameter writes (or probes index ``0``);
                ``{}`` skips parameter checks.
            sim: Optional started :class:`nexus_uav.Sim` to step while waiting; defaults to the run
                from :meth:`connect`.

        Returns:
            The accepted :class:`CommandAck` for ``MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN``.

        Raises:
            ValueError: ``timeout``, ``heartbeat_gap``, or ``verify_params`` is invalid.
            RuntimeError: The client isn't connected, closed while waiting, or a verified parameter
                changed across the reboot.
            CommandError: PX4 refused the reboot command (for example while armed).
            TimeoutError: Acknowledgment, reboot cycle, or post-reboot parameter read timed out.
        """
        timeout_s = _check_timeout(timeout, "timeout")
        gap_s = _check_timeout(heartbeat_gap, "heartbeat_gap")
        if gap_s >= timeout_s:
            raise ValueError(f"heartbeat_gap ({gap_s}) must be smaller than timeout ({timeout_s})")
        expected_params: dict[str, float | int] = {}
        if verify_params is not None:
            if not isinstance(verify_params, Mapping):
                raise TypeError(f"verify_params must be a mapping or None, got {type(verify_params).__name__}")
            for pname, pval in verify_params.items():
                _validate_param_name(pname)
                if isinstance(pval, (bool, np.bool_)) or not isinstance(pval, numbers.Real):
                    raise ValueError(f"expected value for parameter {pname!r} must be a finite number, got {pval!r}")
                if isinstance(pval, numbers.Integral):
                    ival = int(pval)
                    if not (_INT32_MIN <= ival <= _INT32_MAX):
                        raise ValueError(f"expected value for parameter {pname!r} out of INT32 range: {ival}")
                    expected_params[pname] = ival
                else:
                    fval = float(pval)
                    if not math.isfinite(fval) or abs(fval) > _FLOAT32_MAX:
                        raise ValueError(
                            f"expected value for parameter {pname!r} must be a finite 32-bit float, got {pval!r}"
                        )
                    expected_params[pname] = fval
        else:
            with self._lock:
                expected_params = dict(self._verified_params)

        with self._lock:
            target_sim = sim if sim is not None else self._sim
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            prev_hb_clock = self._hb_sim_clock
            if target_sim is not None and self._sim is None:
                self._hb_sim_clock = target_sim

        try:

            def _now() -> float:
                return target_sim.time if target_sim is not None else time.monotonic()

            start_clock = _now()

            def _remaining(stage: str) -> float:
                left = timeout_s - (_now() - start_clock)
                if left <= 0.0:
                    raise TimeoutError(f"PX4 reboot timed out after {timeout_s}s during {stage}")
                return left

            self.cancel_mode()
            self.cancel_transfer()
            self._target = None
            baseline: dict[str, int | float] = {
                "boot_hb_seq": 0,
                "boot_reset_count": 0,
                "send_hb_seq": 0,
                "send_at": 0.0,
            }

            def _capture_reboot_baseline() -> None:
                # Called under self._lock immediately after draining queued packets and right before
                # MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN goes on the wire.
                baseline["boot_hb_seq"] = self._boot_hb_seq
                baseline["boot_reset_count"] = self._boot_reset_count
                baseline["send_hb_seq"] = self._hb_seq
                baseline["send_at"] = _now()

            ack = self._send_command_long(
                mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                1.0,
                timeout=min(_remaining("command acknowledgment"), 5.0),
                sim=sim,
                check=True,
                on_initial_send=_capture_reboot_baseline,
            )

            pre_boot_hb_seq = int(baseline["boot_hb_seq"])
            pre_boot_reset_count = int(baseline["boot_reset_count"])
            with self._lock:
                ack_hb_seq = self._hb_seq
            last_seen_seq = int(baseline["send_hb_seq"])
            last_seen_at = float(baseline["send_at"])
            went_down = False
            down_hb_seq = max(ack_hb_seq, last_seen_seq)
            boot_state = mavutil.mavlink.MAV_STATE_BOOT
            poweroff_state = mavutil.mavlink.MAV_STATE_POWEROFF

            def _clear_stale_telemetry() -> None:
                self._anchor = None
                self._target = None
                self._last_fail = 0.0
                self._reached = -1
                self._landed = "UNKNOWN"
                self._rel_alt = None
                self._lat = None
                self._lon = None
                self._amsl = None
                self._yaw = None

            def _back_online() -> bool:
                nonlocal last_seen_seq, last_seen_at, went_down, down_hb_seq
                now = _now()
                with self._lock:
                    hb_seq = self._hb_seq
                    hb_status = self._last_hb_status
                    boot_hb_seq = self._boot_hb_seq
                    boot_reset_count = self._boot_reset_count
                    boot_reset_hb_seq = self._boot_reset_hb_seq
                    new_hbs = [ev for ev in self._hb_events if ev[0] > last_seen_seq]
                for ev_seq, ev_wall, ev_sim, ev_status in new_hbs:
                    ev_at = ev_sim if target_sim is not None else ev_wall
                    if ev_at is None:
                        last_seen_seq = ev_seq
                        last_seen_at = max(last_seen_at, now)
                        continue
                    if not went_down and ev_at - last_seen_at >= gap_s:
                        went_down = True
                        down_hb_seq = ev_seq if ev_status in (boot_state, poweroff_state) else last_seen_seq
                        _clear_stale_telemetry()
                    last_seen_seq = ev_seq
                    last_seen_at = max(last_seen_at, ev_at)
                    if went_down and ev_seq > down_hb_seq and ev_status not in (boot_state, poweroff_state):
                        return True
                if not went_down:
                    if boot_hb_seq > pre_boot_hb_seq:
                        went_down = True
                        down_hb_seq = boot_hb_seq
                        _clear_stale_telemetry()
                    elif boot_reset_count > pre_boot_reset_count:
                        went_down = True
                        down_hb_seq = max(ack_hb_seq, boot_reset_hb_seq)
                        _clear_stale_telemetry()
                    elif now - last_seen_at >= gap_s:
                        went_down = True
                        down_hb_seq = hb_seq
                        _clear_stale_telemetry()
                if not went_down:
                    return False
                return hb_seq > down_hb_seq and hb_status not in (boot_state, poweroff_state)

            self._wait(
                _back_online,
                timeout=_remaining("reboot wait"),
                sim=sim,
                timeout_message=lambda: (
                    f"PX4 did not resume heartbeats after reboot within {timeout_s}s"
                    if went_down
                    else f"PX4 did not drop heartbeats or signal reboot within {timeout_s}s"
                ),
            )

            if expected_params:
                for pname, expected in expected_params.items():
                    _, got, _ = self._wait_param_reply(
                        name=pname,
                        raw_name=pname.encode("ascii"),
                        timeout=_remaining(f"post-reboot verification of {pname!r}"),
                        sim=sim,
                        label=f"post-reboot parameter {pname!r}",
                    )
                    if isinstance(got, int):
                        ok = (isinstance(expected, int) and got == expected) or (
                            isinstance(expected, float) and expected.is_integer() and int(expected) == got
                        )
                    else:
                        expected_f32 = struct.unpack("<f", struct.pack("<f", float(expected)))[0]
                        ok = isinstance(got, float) and math.isclose(got, expected_f32, rel_tol=0.0, abs_tol=1e-4)
                    if not ok:
                        raise RuntimeError(
                            f"parameter {pname!r} did not persist across reboot: expected {expected!r}, got {got!r}"
                        )
            elif verify_params is None:
                self._wait_param_reply(
                    name=None,
                    raw_name=b"",
                    param_index=0,
                    timeout=_remaining("post-reboot parameter probe"),
                    sim=sim,
                    label="post-reboot parameter probe",
                )
            return ack
        finally:
            with self._lock:
                if self._hb_sim_clock is target_sim:
                    self._hb_sim_clock = prev_hb_clock

    def start_mission(self) -> None:
        """Request the mission's first item, Mission mode, then arming. Returns at once.

        The ordering is load-bearing and this method owns it, exactly as :meth:`takeoff` does:
        telemetry confirms the ``DO_SET_MODE`` for Mission mode **before** the arm command, which is the proven
        headless recipe. PX4 flies the mission on arming, from the item it holds as current, so the
        arm also waits until PX4 reports item 0 current after ``MISSION_SET_CURRENT``: PX4 skips an
        upload that matches the mission it already holds, which after a finished flight sits at its
        last item, and would end the new flight on the ground.

        Upload the mission first and wait for :meth:`mission_uploaded`: PX4 refuses Mission mode
        while it has no valid mission, so engaging early just burns retries.
        """
        with self._lock:
            cancelled = self._cancel_mc_waiters_locked()
            self._want_restart = True
        if cancelled:
            self._notify_wake()
        self.set_mode("Mission")
        self.arm()
        self._mission_arm_pending = True

    def goto(self, setpoint: Setpoint, *, yaw: float | None = None) -> None:
        """Fly to a world-frame position. Returns at once; wait for it with :meth:`at_target`.

        Commanded as ``DO_REPOSITION``: the same guidance PX4 runs for a GCS "fly here" request, and
        what it latches until the next command, so this goes out once rather than streamed. The
        position is in **world axes**, Newton FLU and Z-up, the same tuples a mission in the loop
        takes, resolved against an anchor captured on the first call; see :meth:`_anchor_now`.

        Yaw is in world axes too, and this reflects it on the way out for the same reason it
        reflects the position: a right-handed yaw about world +z turns +x toward +y, which is north
        toward **west**, while PX4's North-East-Down (NED) heading is positive north toward
        **east**. Leaving the position in one frame and the heading in the other is the trap #61 was.

        Args:
            setpoint: The target: a ``PositionGoal`` or a bare
                ``(x, y, z)`` world-frame position in meters, with ``z`` over the launch point.
            yaw: Optional world heading in radians, right-handed about +z, so +90° faces +y =
                west; overrides a ``PositionGoal``'s own ``yaw``. ``None`` leaves the heading
                to PX4.

        Raises:
            RuntimeError: No position has arrived on the offboard link yet.
            TypeError: ``setpoint`` isn't a ``PositionGoal`` or an ``(x, y, z)`` position.
        """
        goal = as_position_goal(setpoint)
        x, y, z = goal.pos
        yaw_world = yaw if yaw is not None else goal.yaw
        yaw_px4 = None if yaw_world is None else _wrap_pi(-float(yaw_world))
        _, _, home_amsl = self._anchor_now()
        lat, lon = self._to_global(x, y)
        self._cmd_int(
            mavutil.mavlink.MAV_CMD_DO_REPOSITION,
            -1.0,  # p1 ground speed: -1 = default
            1.0,  # p2 bitmask: change to Hold on arrival
            0.0,  # p3 reserved
            float("nan") if yaw_px4 is None else yaw_px4,  # p4 yaw [rad], PX4 frame
            round(lat * 1e7),
            round(lon * 1e7),
            home_amsl + z,
        )
        # Store what went on the wire: ATTITUDE reports in PX4's frame, so at_target compares
        # PX4 against PX4 and never needs the conversion a second time.
        self._target = _GotoTarget(lat=lat, lon=lon, rel_alt=z, yaw=yaw_px4)

    def at_target(self) -> bool:
        """Report whether the vehicle has reached what the last verb commanded.

        Measured against **what PX4 reports**, the cached ``GLOBAL_POSITION_INT`` and ``ATTITUDE``,
        never the sim's ground truth. The client is a remote GCS; reading sim state here would
        let it see a position the autopilot doesn't have.

        Returns:
            ``True`` once inside the arrival tolerances; ``False`` while still en route, with no
            target, because no verb commanded one or the last verb was :meth:`land`, or before the
            first position report.
        """
        target = self._target
        if target is None or self._rel_alt is None:
            return False
        if isinstance(target, _ClimbTarget):
            return abs(self._rel_alt - target.rel_alt) <= self._alt_tol_m
        if self._lat is None or self._lon is None:
            return False
        lat0, _, _ = self._anchor_now()
        m_per_deg = math.pi / 180.0 * _R_EARTH
        d_n = (self._lat - target.lat) * m_per_deg
        d_e = (self._lon - target.lon) * m_per_deg * math.cos(math.radians(lat0))
        d_z = self._rel_alt - target.rel_alt
        if math.sqrt(d_n * d_n + d_e * d_e + d_z * d_z) >= self._arrive_m:
            return False
        if target.yaw is None:
            return True
        if self._yaw is None:
            return False
        return abs(_wrap_pi(self._yaw - target.yaw)) < self._yaw_tol_rad

    # ---- telemetry: the arm, mode and landed state the HIL link can't see ----
    def is_armed(self) -> bool:
        """Report the cached arming state from the most recent heartbeat.

        Returns:
            ``True`` if the vehicle's last heartbeat reported the safety-armed flag.
        """
        return self._armed

    def mode(self) -> str:
        """Report the cached flight mode decoded from the most recent heartbeat.

        Returns:
            The friendly mode name, for example ``"Takeoff"``, or a ``"main=...,sub=..."``
            string if the mode isn't in the known table.
        """
        return self._mode

    def landed_state(self) -> str:
        """Report the cached landed state from EXTENDED_SYS_STATE.

        Returns:
            ``"ON_GROUND"``, ``"IN_AIR"``, ``"TAKING_OFF"``, ``"LANDING"``, or
            ``"UNKNOWN"`` if not yet reported.
        """
        return self._landed

    def relative_altitude(self) -> float | None:
        """Report the cached altitude over the launch point, in meters.

        Returns:
            Relative altitude in meters from GLOBAL_POSITION_INT, or ``None`` if no
            position has arrived yet.
        """
        return self._rel_alt

    def battery_voltage(self) -> float | None:
        """Report the cached battery pack voltage in volts from PX4 telemetry.

        Reads PX4's own ``BATTERY_STATUS`` and ``SYS_STATUS`` messages (from ``MAV_COMP_ID_AUTOPILOT1``),
        never forwarded external sensor packets.

        Returns:
            Battery pack voltage in volts, or ``None`` before telemetry arrives.
        """
        return self._battery_voltage

    def battery_current(self) -> float | None:
        """Report the cached battery pack current in amperes from PX4 telemetry.

        Returns:
            Battery pack current in amperes, or ``None`` when unavailable or before telemetry arrives.
        """
        return self._battery_current

    def battery_remaining(self) -> float | None:
        """Report the cached remaining battery charge fraction from PX4 telemetry.

        Returns:
            Remaining charge fraction in ``[0, 1]``, or ``None`` when unavailable or before telemetry arrives.
        """
        return self._battery_remaining
