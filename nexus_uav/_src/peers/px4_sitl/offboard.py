"""OffboardClient: the host end of the PX4 Software In The Loop (SITL) peer's offboard link, a thin,
non-blocking pymavlink client. A background daemon thread keeps the MAVLink link alive: it sends
the Ground Control Station (GCS) heartbeat plus the current MANUAL_CONTROL setpoint, services the
outstanding mode, arm, mission, and parameter-read requests, and caches telemetry. Every flight
verb is a **request**: it returns immediately and the pump commands PX4 until telemetry confirms
it, so no flight verb ever blocks the thread that drives the sim. A script waits on the result
instead, ``sim.wait_until(op.at_target, …)``. :meth:`OffboardClient.connect` and
:meth:`OffboardClient.param_get` are the two synchronous helpers that step the sim until PX4
answers. The arm and mode recipe is the proven headless one: switch mode before arming, and wait
until armable before hammering arm.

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
import os
import struct
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from nexus_uav._src.core.errors import MissingExtraError, RunError
from nexus_uav._src.core.schema import Setpoint, as_position_goal

from . import OFFBOARD_PORT
from .qgc_plan import NAV_WAYPOINT, MissionItem, Plan, read_plan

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
    last_count: float = 0.0  # when MISSION_COUNT last went out, the mission upload handshake
    last_restart: float = 0.0  # when MISSION_SET_CURRENT last went out, starting a mission
    gesture_since: float = 0.0  # when the current stick phase started; 0.0 = nothing held yet
    gesture_held: bool = False  # True = streaming the gesture, False = streaming neutral


# Largest finite 32-bit float value accepted by MAVLink float wire fields.
_FLOAT32_MAX = float(np.finfo(np.float32).max)
# Window over which earlier unconfirmed DO_SET_MODE commands can still be in flight.
_MODE_IN_FLIGHT_WINDOW_S = 5.0
# Sim-time retry cadence and MAVLink wire formats for PARAM_REQUEST_READ and PARAM_VALUE.
_PARAM_RETRY_SIM_S = 0.5
_PARAM_INT_FORMATS = {
    mavutil.mavlink.MAV_PARAM_TYPE_UINT8: "<B",
    mavutil.mavlink.MAV_PARAM_TYPE_INT8: "<b",
    mavutil.mavlink.MAV_PARAM_TYPE_UINT16: "<H",
    mavutil.mavlink.MAV_PARAM_TYPE_INT16: "<h",
    mavutil.mavlink.MAV_PARAM_TYPE_UINT32: "<I",
    mavutil.mavlink.MAV_PARAM_TYPE_INT32: "<i",
}
_PARAM_FLOAT_TYPES = frozenset({mavutil.mavlink.MAV_PARAM_TYPE_REAL32, mavutil.mavlink.MAV_PARAM_TYPE_REAL64})


@dataclass
class _PendingParam:
    name: str
    raw_name: bytes
    armed: bool = False
    skip: int = 0
    reply: tuple[bytes | None, float, int] | None = None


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
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sysid = None
        self._compid = None
        self._sim: Sim | None = None
        self._param_waiters: list[_PendingParam] = []
        self._param_in_flight: dict[str, int] = {}
        # cached telemetry: the pump thread writes it, callers read it
        self._armed = False
        self._mode = ""
        self._hb_seq = 0  # count of target-system HEARTBEAT messages received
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
        self._arm_since = 0.0  # when the caller requested the arm; the settle window starts here
        # The local tangent-plane anchor, lat0 [deg], lon0 [deg] and home altitude over mean sea level
        # [m], captured lazily on the first goto, and the target the last verb commanded, which
        # at_target measures against.
        self._anchor: tuple[float, float, float] | None = None
        self._target: _ClimbTarget | _GotoTarget | None = None
        # The uploaded mission; see upload_mission. The upload is a *handshake*, not a send: this
        # client puts MISSION_COUNT on the wire and PX4 then asks for each item by seq, so the pump
        # drives it from _on_msg and the caller waits on mission_uploaded().
        self._mission_items: tuple[MissionItem, ...] = ()
        self._want_upload = False  # outstanding upload: keep re-sending MISSION_COUNT until acked
        self._mission_ack: int | None = None  # MISSION_ACK type; 0 = accepted, None = not settled
        self._reached = -1  # highest MISSION_ITEM_REACHED seq; -1 = none reached yet
        self._mission_current = 0  # most recent MISSION_CURRENT seq
        # Outstanding start from the first item: keep sending MISSION_SET_CURRENT 0 until PX4 reports
        # item 0 current, and hold the arm until then.
        self._want_restart = False

    # ---- lifecycle ----
    @classmethod
    def connect(cls, sim: Sim, timeout: float) -> OffboardClient:
        """Open a client on the run's offboard link and wait for PX4's heartbeat, stepping the sim.

        The client listens on the address the run's port map names, ``sim.ports["offboard"]``, and
        addresses the system it names. PX4 runs on the sim's clock, so the wait steps the sim, and
        ``timeout`` counts sim seconds. Call it once the sim has started; the client returned is open,
        and entering it as a context manager closes it on the way out::

            sim.start()
            with OffboardClient.connect(sim, 10.0) as op:
                op.takeoff(2.0)
                sim.wait_until(op.at_target, sim_timeout=60.0)

        Args:
            sim: The started run.
            timeout: Sim seconds to wait for PX4's first heartbeat.

        Returns:
            The open client, with PX4's heartbeat: :attr:`connected` is ``True``.

        Raises:
            KeyError: The run has no offboard link; the message says why, such as a run on the fake PX4.
            RunError: No heartbeat came within ``timeout``, naming the port, or the run lost a peer meanwhile;
                the client closes first.
        """
        link = sim.ports["offboard"]
        client = cls(f"udpin:0.0.0.0:{link['port']}", system_id=link["system_id"]).open()
        client._sim = sim
        try:
            sim.wait_until(lambda: client.connected, sim_timeout=timeout)
        except TimeoutError:
            client.close()
            raise RunError(
                f"no PX4 heartbeat on the offboard link, UDP port {link['port']}, within {timeout}s of sim time"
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
            self._param_waiters = []
            self._param_in_flight = {}
            if not self._want_upload:
                self._mission_items = ()
                self._mission_ack = None
            self._mav = mavutil.mavlink_connection(self._conn_str, source_system=255, source_component=240)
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
            if self._mav is not None:
                self._mav.close()
                self._mav = None
            self._sysid = None
            self._compid = None
            self._sim = None
            self._param_waiters.clear()
            self._param_in_flight.clear()
            self._body_rates = None
            self._last_rates_sent = -math.inf
            self._rc = None
            self._hb_seq = 0
            self._mode_cmds_sent = 0
            self._mode_ack_seq = 0
            self._last_mode_ack_hb = 0
            self._last_mode_ack_ok = False
            self._want_mode = None
            self._want_arm = False
            self._arm_gesture = False
            self._want_upload = False
            self._want_restart = False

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
                    self._mav.mav.manual_control_send(self._sysid, rc[0], rc[1], rc[2], rc[3], 0)
                last_rc = now
            with self._lock:
                rates = self._body_rates
                if rates is not None:
                    ts = time.monotonic()
                    if ts - self._last_rates_sent >= 0.02:  # ~50 Hz keepalive while idle
                        self._send_body_rates_locked(rates, ts)
            self._service_requests(now, state)
            self._service_param_waiters()
            msg = self._mav.recv_match(blocking=True, timeout=0.01)
            if msg is not None:
                self._on_msg(msg)

    def _service_param_waiters(self) -> None:
        """Drain queued messages before arming and sending new parameter reads."""
        with self._lock:
            unarmed = [w for w in self._param_waiters if not w.armed]
            if not unarmed or self._mav is None or self._sysid is None or self._compid is None:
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
            for waiter in unarmed:
                if waiter in self._param_waiters and not waiter.armed:
                    prior = self._param_in_flight.get(waiter.name, 0)
                    waiter.skip = prior
                    self._mav.mav.param_request_read_send(self._sysid, self._compid, waiter.raw_name, -1)
                    self._param_in_flight[waiter.name] = prior + 1
                    waiter.armed = True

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
        # The mission upload starts with MISSION_COUNT and PX4 drives the rest, so a lost
        # MISSION_COUNT stalls the whole handshake with nothing to retry it, hence the same
        # once-a-second resend the mode and arm requests use, until MISSION_ACK settles it.
        if self._want_upload and now - state.last_count > 1.0:
            with self._lock:
                self._mav.mav.mission_count_send(
                    self._sysid, self._compid, len(self._mission_items), mavutil.mavlink.MAV_MISSION_TYPE_MISSION
                )
            state.last_count = now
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
            if was_gesture:
                self.set_rc(**_NEUTRAL_RC)  # never leave the vehicle armed at throttle-down + full-right yaw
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
                self.set_rc(**_NEUTRAL_RC)  # a gesture PX4 can't act on burns the one edge it gets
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
                    self.set_rc(**_GESTURE_RC)  # the rising edge PX4 arms on
                    state.gesture_held, state.gesture_since = True, now
            elif state.gesture_held and phase_s >= _GESTURE_HOLD_S:
                self.set_rc(**_NEUTRAL_RC)  # denied: drop the edge so the next hold re-creates it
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

    def _on_msg(self, msg) -> None:
        t = msg.get_type()
        if t == "HEARTBEAT" and msg.get_srcSystem() == self._system_id:
            src_comp = msg.get_srcComponent() if hasattr(msg, "get_srcComponent") else 0
            # Ignore same-system peripheral heartbeats (for example a gimbal on component 154).
            if src_comp not in (0, mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1):
                return
            if self._sysid is None:
                with self._lock:
                    target_comp = src_comp or self._mav.target_component or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
                    self._sysid, self._compid = self._system_id, target_comp
            self._armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            self._mode = self._decode_mode(msg.custom_mode)
            self._hb_seq += 1
        elif t == "GLOBAL_POSITION_INT":
            self._rel_alt = msg.relative_alt / 1000.0
            self._lat = msg.lat / 1e7
            self._lon = msg.lon / 1e7
            self._amsl = msg.alt / 1000.0
        elif t == "ATTITUDE":
            self._yaw = msg.yaw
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
        elif (
            t == "COMMAND_ACK"
            and self._sysid is not None
            and msg.get_srcSystem() == self._system_id
            and msg.get_srcComponent() == (self._compid or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1)
            and msg.command == mavutil.mavlink.MAV_CMD_DO_SET_MODE
            and msg.result != mavutil.mavlink.MAV_RESULT_IN_PROGRESS
            and self._mode_ack_seq < self._mode_cmds_sent
        ):
            self._mode_ack_seq += 1
            self._last_mode_ack_hb = self._hb_seq
            self._last_mode_ack_ok = msg.result == mavutil.mavlink.MAV_RESULT_ACCEPTED
        elif (
            t == "PARAM_VALUE"
            and self._sysid is not None
            and msg.get_srcSystem() == self._system_id
            and msg.get_srcComponent() == (self._compid or mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1)
        ):
            with self._lock:
                if self._param_waiters or self._param_in_flight:
                    rid = msg.param_id
                    pid = (rid.decode("ascii", "ignore") if isinstance(rid, bytes) else str(rid)).split("\x00", 1)[0]
                    in_flight = self._param_in_flight.get(pid, 0)
                    if in_flight > 0:
                        if in_flight == 1:
                            del self._param_in_flight[pid]
                        else:
                            self._param_in_flight[pid] = in_flight - 1
                    ptype, reply = int(msg.param_type), None
                    for waiter in self._param_waiters:
                        if waiter.armed and waiter.name == pid and waiter.reply is None:
                            if waiter.skip > 0:
                                waiter.skip -= 1
                                continue
                            if reply is None:
                                raw4 = _param_value_bytes(msg) if ptype in _PARAM_INT_FORMATS else None
                                reply = (raw4, float(msg.param_value), ptype)
                            waiter.reply = reply
        elif t == "STATUSTEXT":
            txt = msg.text if isinstance(msg.text, str) else msg.text.decode(errors="ignore")
            if any(k in txt for k in ("Fail", "denied", "Denied", "reject", "interference")):
                self._last_fail = time.monotonic()
        elif t in ("MISSION_REQUEST_INT", "MISSION_REQUEST"):
            # PX4 pulls the mission item by item. It asks with the MISSION_REQUEST_INT form; the plain
            # form costs one name in this tuple and makes this client robust to a peer that doesn't.
            self._send_mission_item(msg.seq)
        elif t == "MISSION_ACK":
            # Settles the upload either way: on an error ack, stop resending MISSION_COUNT rather
            # than loop forever on a mission PX4 has already refused.
            self._mission_ack = msg.type
            if msg.type != mavutil.mavlink.MAV_MISSION_ACCEPTED:
                self._want_restart = False  # a refused mission has no first item to start at
            self._want_upload = False
        elif t == "MISSION_ITEM_REACHED":
            self._reached = max(self._reached, msg.seq)
        elif t == "MISSION_CURRENT":
            self._mission_current = msg.seq
            if msg.seq == 0:
                self._want_restart = False  # PX4 is at the first item: the mission can arm

    def _send_mission_item(self, seq: int) -> None:
        """Answer PX4's request for one mission item; a no-op outside an active connected upload."""
        with self._lock:
            if (
                not self._want_upload
                or self._mav is None
                or self._sysid is None
                or self._compid is None
                or not 0 <= seq < len(self._mission_items)
            ):
                return
            it = self._mission_items[seq]
            self._mav.mav.mission_item_int_send(
                self._sysid,
                self._compid,
                it.seq,
                it.frame,
                it.command,
                # current: the first item only. With no item marked, PX4 keeps the last
                # mission's current item, which survives a restart, so a new mission would start
                # where the last one ended.
                int(it.seq == 0),
                int(it.autocontinue),
                it.params[0],
                it.params[1],
                it.params[2],
                it.params[3],
                it.x,
                it.y,
                it.z,
                mavutil.mavlink.MAV_MISSION_TYPE_MISSION,
            )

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

    # ---- verbs: every one returns immediately; the caller waits on telemetry ----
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
            self._want_restart = False
        if was_gesture:
            self.set_rc(**_NEUTRAL_RC)

    def arm(self, *, gesture: bool = False) -> None:
        """Request arming. Returns at once; the pump arms once the vehicle is armable.

        Armable means telemetry has confirmed any pending mode change, PX4 is publishing a position
        estimate, so the EKF has converged, and it has been failure-free for the configured settle
        period. Observe the result with :meth:`is_armed`.

        Args:
            gesture: Arm with the pilot's throttle-down plus yaw-right **stick gesture** rather than
                ``MAV_CMD_COMPONENT_ARM_DISARM``: the manual path a real pilot flies. The pump
                holds neutral sticks until the vehicle is armable, then presents the gesture, so
                PX4 only ever gets an edge it can act on. Needs a live manual-control source, which
                this starts if none is running. The default, ``False``, is the command arm, which is
                what :meth:`takeoff` and every autonomous script use.
        """
        self._arm_since = time.monotonic()  # the settle window starts now
        self._want_arm = True
        self._arm_gesture = gesture
        if gesture and self._rc is None:
            self.set_rc(**_NEUTRAL_RC)  # PX4 needs a live manual-control source before a gesture can arm

    def disarm(self) -> bool:
        """Send a single disarm command, fire-and-forget and not verified.

        Returns:
            ``True`` once ``MAV_CMD_COMPONENT_ARM_DISARM`` has gone out.
        """
        self._want_arm = False  # drop any outstanding arm request, or the pump would undo this
        self._arm_gesture = False  # … and a dropped request must not leave the pump gesturing
        self._cmd(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0.0)
        return True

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

        def clamp(v, lo, hi):
            return max(lo, min(hi, v))

        x = int(clamp(pitch, -1.0, 1.0) * 1000)
        y = int(clamp(roll, -1.0, 1.0) * 1000)
        z = int(clamp(throttle, 0.0, 1.0) * 1000)
        r = int(clamp(yaw, -1.0, 1.0) * 1000)
        self._rc = (x, y, z, r)

    def stop_rc(self) -> None:
        """Stop streaming the MANUAL_CONTROL setpoint; the pump goes quiet until ``set_rc``."""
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

    def param_set(self, name: str, value: float) -> None:
        """Set a REAL32 PX4 parameter: a fire-and-forget ``PARAM_SET`` that awaits no acknowledgement.

        Float-only on purpose: an integer parameter doesn't ride the wire as a float, so it gets
        its own verb rather than a type argument this one can't honour; see :meth:`param_set_int`.

        Args:
            name: Parameter name, for example ``"MIS_TAKEOFF_ALT"``.
            value: New value, sent as a float.
        """
        key = name.split("\x00", 1)[0][:16]
        with self._lock:
            self._mav.mav.param_set_send(
                self._sysid, self._compid, name.encode(), float(value), mavutil.mavlink.MAV_PARAM_TYPE_REAL32
            )
            self._param_in_flight[key] = self._param_in_flight.get(key, 0) + 1

    def param_set_int(self, name: str, value: int) -> None:
        """Set an INT32 PX4 parameter: a fire-and-forget ``PARAM_SET`` that awaits no acknowledgement.

        PARAM_SET carries every value in one float field, and PX4 reads an integer parameter out of
        that field's **bits** rather than its numeric value. So this reinterprets the int rather than
        casting it: sending ``float(1)`` would have PX4 read 1065353216.

        Args:
            name: Parameter name, for example ``"COM_RC_IN_MODE"``.
            value: New value, sent as the INT32 bit pattern of the float field.
        """
        bits = struct.unpack("<f", struct.pack("<i", int(value)))[0]
        key = name.split("\x00", 1)[0][:16]
        with self._lock:
            self._mav.mav.param_set_send(
                self._sysid, self._compid, name.encode(), bits, mavutil.mavlink.MAV_PARAM_TYPE_INT32
            )
            self._param_in_flight[key] = self._param_in_flight.get(key, 0) + 1

    def param_get(self, name: str, *, sim: Sim | None = None, timeout: float = 5.0) -> float | int:
        """Read a PX4 parameter by name, stepping ``sim`` until a fresh ``PARAM_VALUE`` arrives.

        Sends ``PARAM_REQUEST_READ`` every 0.5 s of sim time, decoding integer MAVLink types from
        raw little-endian wire bits and float types as ``float``. Ignores stale and foreign replies.

        Args:
            name: Parameter name, up to 16 plain 7-bit characters, for example ``"RTL_RETURN_ALT"``.
            sim: Started run to step while waiting; defaults to the run from :meth:`connect`.
            timeout: Sim-time budget in seconds before raising :class:`TimeoutError`.

        Returns:
            The parameter's value as ``int`` or ``float``, matching PX4's parameter type.

        Raises:
            ValueError: ``name``, ``timeout``, or PX4's replied parameter type is invalid.
            RuntimeError: No ``Sim`` is available, or the client isn't connected or closes.
            TimeoutError: No matching ``PARAM_VALUE`` arrived within ``timeout`` sim seconds.
            RunError: The run lost a peer while stepping.
        """
        if not isinstance(name, str) or not (0 < len(name) <= 16) or "\x00" in name or not name.isascii():
            raise ValueError(f"parameter name must be 1..16 plain 7-bit characters, got {name!r}")
        raw_name = name.encode("ascii")
        if isinstance(timeout, (bool, np.bool_)):
            raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
        try:
            timeout_s = float(timeout)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"timeout must be a finite positive number, got {timeout!r}") from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
        with self._lock:
            target_sim = sim if sim is not None else self._sim
        if target_sim is None:
            raise RuntimeError("param_get needs a Sim: open with OffboardClient.connect(sim, ...) or pass sim=...")
        start_sim = target_sim.time
        with self._lock:
            if self._mav is None or self._sysid is None or self._compid is None:
                raise RuntimeError("OffboardClient is not connected to PX4")
            pump_alive = self._thread is not None and self._thread.is_alive()
            prior = self._param_in_flight.get(name, 0) if not pump_alive else 0
            pending = _PendingParam(name=name, raw_name=raw_name, armed=not pump_alive, skip=prior)
            last_sent: float | None = None if pump_alive else start_sim
            self._param_waiters.append(pending)
            if not pump_alive:
                try:
                    self._mav.mav.param_request_read_send(self._sysid, self._compid, raw_name, -1)
                except BaseException:
                    self._param_waiters.remove(pending)
                    raise
                self._param_in_flight[name] = prior + 1

        def answered() -> bool:
            nonlocal last_sent
            now_sim = target_sim.time
            with self._lock:
                if pending.reply is not None:
                    return True
                if (
                    self._mav is None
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
                    self._param_in_flight[name] = self._param_in_flight.get(name, 0) + 1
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
        raw4, param_value, param_type = reply
        fmt = _PARAM_INT_FORMATS.get(param_type)
        if fmt is not None and raw4 is not None:
            return int(struct.unpack_from(fmt, raw4, 0)[0])
        if param_type in _PARAM_FLOAT_TYPES:
            return float(param_value)
        raise ValueError(f"unsupported MAVLink parameter type {param_type!r} for {name!r}")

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

    # ---- the mission: a QGroundControl .plan, uploaded and flown in Mission mode ----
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
        self._mission_items = tuple(plan.items if isinstance(plan, Plan) else plan)
        self._mission_ack = None
        self._reached = -1
        self._mission_current = 0
        self._want_upload = True
        self._want_restart = False  # a new mission replaces any start still waiting on PX4

    def mission_uploaded(self) -> bool:
        """Report whether PX4 has accepted the uploaded mission.

        Returns:
            ``True`` once ``MISSION_ACK`` reported acceptance. Stays ``False`` while the handshake
            is in flight, and also when PX4 **rejected** the mission; check :meth:`mission_ack`
            to tell a "not yet" from a "refused" answer.
        """
        return self._mission_ack == mavutil.mavlink.MAV_MISSION_ACCEPTED

    def mission_ack(self) -> int | None:
        """Report PX4's ``MISSION_ACK`` result code.

        Returns:
            The MAV_MISSION_RESULT value, where ``0`` = accepted, or ``None`` if PX4 hasn't
            acknowledged an upload yet.
        """
        return self._mission_ack

    def mission_count(self) -> int:
        """Report how many items are in the uploaded mission.

        Returns:
            The item count, or ``0`` before any upload.
        """
        return len(self._mission_items)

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
        last_wp = [it.seq for it in self._mission_items if it.command == NAV_WAYPOINT]
        return bool(last_wp) and self._reached >= last_wp[-1]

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
        self._want_restart = True
        self.set_mode("Mission")
        self.arm()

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
