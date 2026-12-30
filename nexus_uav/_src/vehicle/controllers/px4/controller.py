"""Px4MavlinkController: the component that speaks the PX4 peer's link.

Its work is two host stages, ``truth`` and ``exchange``: ``exchange(t, timeout)`` is the blocking lockstep that
paces the loop: opens a tcpin TCP server on :4560, which PX4 dials into as client with no HEARTBEAT, serializes the
samples of the Inertial Measurement Unit (IMU), the magnetometer, the barometer and the
Global Positioning System (GPS), which its stage reads as signals, into HIL_SENSOR and HIL_GPS, and the base
body's true state, which ``truth`` reads, into HIL_STATE_QUATERNION, then blocks on HIL_ACTUATOR_CONTROLS with a
run-ending timeout. The sensors already give their samples in their own axes; this layer only encodes wire units
and moves bytes.

PX4 receives each sensor at the rate its schema declares. HIL_SENSOR goes out every tick, and marks a sensor's
fields updated in ``fields_updated`` only on a tick that brings a new sample of it, one whose time differs from
the last one sent, as PX4's Gazebo Classic bridge does. HIL_GPS, and HIL_STATE_QUATERNION with it, goes out with
each new GPS sample.

The autopilot itself is a peer of the run, not of this controller: the build starts the PX4
Software In The Loop (SITL) container, :class:`~nexus_uav._src.peers.px4_sitl.runner.Px4Sitl`,
when the vehicle declares that peer, and starts nothing when a layer drops the declaration, for an
autopilot started elsewhere that dials in. The build makes this controller the same way for both: it takes the run's
Hardware In The Loop (HIL) port and PX4's system id, listens, and speaks to whatever dials in.
"""

from __future__ import annotations

import errno
import glob
import math
import os
import socket
import time
from contextlib import suppress
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

if TYPE_CHECKING:
    from collections.abc import Callable

# Set the MAVLink 2 common dialect before importing mavutil, which reads it at import.
os.environ["MAVLINK20"] = "1"
os.environ["MAVLINK_DIALECT"] = "common"

from nexus_uav._src import transform
from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError, RunError

try:
    from pymavlink import mavutil
except ImportError as exc:
    raise MissingExtraError("MAVLink support requires the px4 extra; install nexus-uav[px4]") from exc
from nexus_uav._src.core import schema as _sc
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import BaroSample, GpsSample, ImuSample, MagSample, PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers.px4_sitl import HIL_PORT, OFFBOARD_PORT, PAYLOAD_PORT
from nexus_uav._src.vehicle.sensors import rate as due_rule

# What PX4 receives for a sensor the vehicle doesn't declare, as the sample its signal holds: a sample with no
# time, which is never new, so HIL_SENSOR marks none of its fields updated and no HIL_GPS goes out. Its values
# only fill HIL_SENSOR: an IMU and a magnetometer that read zero, and a barometer at 1013.25 hPa, 0 m and
# 25 degrees Celsius.
_NO_IMU = [(math.nan, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
_NO_MAG = [(math.nan, (0.0, 0.0, 0.0))]
_NO_BARO = [(math.nan, 1013.25, 0.0, 25.0)]
_NO_GPS = [(math.nan, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0, math.nan, 0)]

# The bits of HIL_SENSOR's fields_updated that each sensor's sample fills, as MAVLink's HIL_SENSOR_UPDATED_FLAGS
# number them: the IMU's accelerometer and gyroscope, the magnetometer, and the barometer's absolute pressure,
# pressure altitude and temperature. No sensor sets bit 10, differential pressure: PX4 takes it for an airspeed
# sensor's sample, and no vehicle has one. With all three new, the mask is 0x1BFF.
_IMU_FIELDS = 0x003F
_MAG_FIELDS = 0x01C0
_BARO_FIELDS = 0x1A00

# The accelerations PX4's SITL can hold, m/s^2. It stores each accel sample of the first accelerometer as an
# int16 count of g/2048 in standard gravity, src/modules/simulation/simulator_mavlink/SimulatorMavlink.cpp:207-224,
# so -32768 counts is -16 g and the top, 32767 counts, one count under +16 g. A value past either end wraps to the
# other side, so HIL_SENSOR sends each axis inside them, and PX4 flags a sample at either end as clipped.
_PX4_ACCEL_MIN = -16 * 9.80665
_PX4_ACCEL_MAX = 16 * 9.80665 * 32767 / 32768

# Wire bounds for dynamic MAVLink float32 and integer fields in HIL_SENSOR, HIL_GPS and HIL_STATE_QUATERNION so
# out-of-range values and infinities saturate cleanly. MAVLink reserves UINT16_MAX (65535) as "unknown" for
# HIL_GPS.vel and cog, so finite ground speed saturates at 65534 while cog carries the explicit 65535 sentinel.
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_FLOAT32_MIN = -_FLOAT32_MAX
_UINT8_MAX = 255
_INT16_MIN = -32768
_INT16_MAX = 32767
_UINT16_MAX = 65535
_UINT16_KNOWN_MAX = _UINT16_MAX - 1
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1
_OBSTACLE_BINS = 72

# Sim-time cadence [Hz] and wire encoding bounds for MAVLink BATTERY_STATUS sent to PX4's onboard payload port.
# PX4 sums voltages[0..cell_count-1] until the first UINT16_MAX (65535) sentinel, capping each slot at 65534 mV.
_BATTERY_RATE_HZ = 10.0
_BATTERY_MAX_CELLS = 10
_BATTERY_NOMINAL_CELL_MV = 4200
_BATTERY_MAX_TOTAL_MV = _BATTERY_MAX_CELLS * _UINT16_KNOWN_MAX
# Bounded poll slice [s] while waiting on HIL_ACTUATOR_CONTROLS so stop() and dead-peer checks wake promptly.
_EXCHANGE_POLL_S = 0.05


def _clamp_float(
    value: int | float,
    lo: float,
    hi: float,
    *,
    field: str = "value",
    owner: str = "Px4MavlinkController",
) -> float:
    """Clamp finite ``value`` inside ``[lo, hi]`` for MAVLink float32 wire packing.

    Raises:
        RunError: ``value`` is ``NaN`` or ``±inf``; the message names ``owner`` and ``field``.
    """
    out = float(value)
    if not math.isfinite(out):
        raise RunError(f"{owner}: non-finite wire value for {field}")
    if out <= lo:
        return lo
    if out >= hi:
        return hi
    return out


def _clamp_int(
    value: int | float,
    lo: int,
    hi: int,
    *,
    scale: float = 1.0,
    field: str = "value",
    owner: str = "Px4MavlinkController",
) -> int:
    """Scale finite ``value`` by ``scale`` and clamp inside integer ``[lo, hi]``.

    Clamps in source units before scaling so large finite values such as ``1e308`` saturate cleanly to ``lo`` or
    ``hi`` without overflowing ``value * scale`` to infinity.

    Raises:
        RunError: ``value`` is ``NaN`` or ``±inf``; the message names ``owner`` and ``field``.
    """
    if not isinstance(value, int) and not math.isfinite(value):
        raise RunError(f"{owner}: non-finite wire value for {field}")
    if scale == 1.0:
        if value <= lo:
            return lo
        if value >= hi:
            return hi
        return int(value)
    src_lo = lo / scale
    src_hi = hi / scale
    if value <= src_lo:
        return lo
    if value >= src_hi:
        return hi
    scaled = float(value) * scale
    if scaled <= lo:
        return lo
    if scaled >= hi:
        return hi
    return int(scaled)


def _clamp_round_int(
    value: int | float,
    lo: int,
    hi: int,
    *,
    scale: float = 1.0,
    field: str = "value",
    owner: str = "Px4MavlinkController",
) -> int:
    """Scale finite ``value`` by ``scale``, round to the nearest integer, and clamp inside ``[lo, hi]``."""
    if not isinstance(value, int) and not math.isfinite(value):
        raise RunError(f"{owner}: non-finite wire value for {field}")
    if scale == 1.0:
        if value <= lo:
            return lo
        if value >= hi:
            return hi
        return round(value)
    src_lo = lo / scale
    src_hi = hi / scale
    if value <= src_lo:
        return lo
    if value >= src_hi:
        return hi
    scaled = round(float(value) * scale)
    return lo if scaled < lo else (hi if scaled > hi else scaled)


def _encode_gps_yaw(yaw_rad: float, *, owner: str = "Px4MavlinkController") -> int:
    """Encode heading clockwise from North [rad] into ``HIL_GPS.yaw`` (``NaN -> 0``, North ``-> 36000``)."""
    value = float(yaw_rad)
    if math.isnan(value):
        return 0
    if not math.isfinite(value):
        raise RunError(f"{owner}: non-finite wire value for gps.yaw")
    cdeg = round(math.degrees(value % math.tau) * 100.0) % 36000
    return 36000 if cdeg == 0 else cdeg


def _is_unset_range(s) -> bool:
    return (float(s.time), float(s.distance), float(s.min_range), float(s.max_range), int(s.orientation)) == (0,) * 5


def _stage_lidar_metadata(stage, model) -> dict[str, tuple | None]:
    """Read rigid base-body mount rotations and authored range bounds for ``NexusLidarAPI`` prims."""
    if stage is None or model is None:
        return {}
    from pxr import Usd, UsdGeom

    labels = getattr(model, "body_label", None)
    base_body = str(labels[0]) if labels else None
    meta: dict[str, tuple | None] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if "NexusLidarAPI" not in prim.GetAppliedSchemas():
            continue
        parent = str(prim.GetParent().GetPath())
        if base_body is not None and parent != base_body and not base_body.endswith(parent):
            continue
        xform = UsdGeom.Xformable(prim).GetLocalTransformation()
        m3 = np.array([[float(xform[i][j]) for j in range(3)] for i in range(3)], dtype=np.float64)
        if not np.allclose(m3 @ m3.T, np.eye(3), atol=1e-4) or float(np.linalg.det(m3)) <= 0.0:
            continue
        q = xform.ExtractRotationQuat()
        im = q.GetImaginary()
        near, far = prim.GetAttribute("omni:sensor:Core:nearRangeM"), prim.GetAttribute("omni:sensor:Core:farRangeM")
        near_m = float(near.Get()) if near and near.HasAuthoredValueOpinion() else None
        far_m = float(far.Get()) if far and far.HasAuthoredValueOpinion() else None
        key = prim.GetName().lower()
        q4 = (float(im[0]), float(im[1]), float(im[2]), float(q.GetReal()))
        meta[key] = None if key in meta else (q4, near_m, far_m)
    return meta


def _encode_battery_voltages(
    voltage_v: float,
    *,
    min_cells: int | None = None,
    owner: str = "Px4MavlinkController",
) -> tuple[list[int], int]:
    """Encode pack ``voltage_v`` [V] into MAVLink ``BATTERY_STATUS.voltages`` (10 ``uint16`` millivolt slots).

    Distributes ``round(voltage_v * 1000)`` evenly across ``n_cells`` active slots (1..10, each ``<= 65534`` mV)
    and fills unused slots with ``UINT16_MAX`` (65535), so PX4's ``handle_message_battery_status`` sums the cells
    back to ``voltage_v`` within 1 mV up to 655.34 V without ``uint16`` overflow. ``min_cells`` keeps a pack's
    cell count stable as terminal voltage sags during discharge.
    """
    total_mv = _clamp_round_int(voltage_v, 0, _BATTERY_MAX_TOTAL_MV, scale=1000.0, field="battery.voltage", owner=owner)
    min_slots = max(1, (total_mv + _UINT16_KNOWN_MAX - 1) // _UINT16_KNOWN_MAX)
    inferred = min(
        _BATTERY_MAX_CELLS, max(min_slots, (total_mv + _BATTERY_NOMINAL_CELL_MV - 1) // _BATTERY_NOMINAL_CELL_MV)
    )
    n_cells = inferred if min_cells is None else min(_BATTERY_MAX_CELLS, max(min_slots, int(min_cells), inferred))
    base, rem = divmod(total_mv, n_cells)
    cells = [base + (1 if i < rem else 0) for i in range(n_cells)]
    cells.extend([_UINT16_MAX] * (_BATTERY_MAX_CELLS - n_cells))
    return cells, n_cells


def _listener(port: int) -> int | None:
    """The process that listens on TCP `port` on this machine, from Linux's `/proc`; `None` when it finds none."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as rows:
                next(rows)
                for row in rows:
                    fields = row.split()
                    if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:  # 0A: LISTEN
                        inodes.add(f"socket:[{fields[9]}]")
        except OSError:
            continue
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            if os.readlink(fd) in inodes:
                return int(fd.split("/")[2])
        except OSError:
            continue
    return None


class Px4MavlinkController(Component):
    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the PX4 controller from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        origin_arr = getattr(getattr(ctx.model, "nexus", None), "geodetic_origin", None)
        gravity_arr = getattr(ctx.model, "gravity", None)
        geodetic_origin = tuple(float(x) for x in origin_arr.numpy()[0]) if origin_arr is not None else None
        gravity = tuple(float(x) for x in gravity_arr.numpy()[0]) if gravity_arr is not None else (0.0, 0.0, -9.81)
        meta = _stage_lidar_metadata(ctx.stage, ctx.model)
        return cls(
            instance=ctx.run_instance, geodetic_origin=geodetic_origin, gravity=gravity, _lidar_meta=meta, **attrs
        )

    def __init__(
        self,
        *,
        instance: int = 0,
        ip: str = "0.0.0.0",
        sysid: int = 1,
        compid: int = 200,
        geodetic_origin: tuple[float, float, float] | None = None,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        battery_rate: float = _BATTERY_RATE_HZ,
        battery_host: str | None = None,
        battery_port: int | None = None,
        obstacle_distance: bool = False,
        obstacle_host: str | None = None,
        obstacle_port: int | None = None,
        _lidar_meta: dict[str, tuple | None] | None = None,
    ):
        """Configure the HIL link; nothing listens until ``connect``.

        Args:
            instance: The run's instance, which PX4 numbers its links from: the HIL server listens on the TCP
                port ``HIL_PORT`` plus it, which PX4 dials, and PX4's MAVLink system id is it plus 1. Instance 0
                for a run that starts no peer, whose autopilot runs elsewhere.
            ip: The address the HIL server binds.
            sysid: This end's MAVLink system id.
            compid: This end's MAVLink component id.
            geodetic_origin: World geodetic origin ``(lat_deg, lon_deg, alt_m)`` used to derive
                clean ``HIL_STATE_QUATERNION`` ground truth from the plant pose.
            gravity: World gravity vector ``(gx, gy, gz)`` in m/s^2 for ground-truth specific force.
            battery_rate: Sim-time rate in hertz for ``BATTERY_STATUS`` datagrams when a battery feeds the controller.
            battery_host: Destination IPv4 address for ``BATTERY_STATUS`` User Datagram Protocol (UDP) datagrams, or
                ``None`` to derive the destination from the accepted HIL Transmission Control Protocol (TCP) peer
                address (falling back to ``127.0.0.1`` when the link exposes no peer socket address).
            battery_port: Destination UDP port for ``BATTERY_STATUS`` datagrams; defaults to
                ``PAYLOAD_PORT + instance``.
            obstacle_distance: When ``True``, also read wired ``lidar`` :class:`PointCloud` signals and project
                their structured scans to ``OBSTACLE_DISTANCE`` datagrams.
            obstacle_host: Destination IPv4 address for ``OBSTACLE_DISTANCE`` UDP datagrams, or ``None`` to
                derive the destination from the accepted HIL TCP peer address.
            obstacle_port: Destination UDP port for ``OBSTACLE_DISTANCE`` datagrams; defaults to
                ``PAYLOAD_PORT + instance``.
        """
        self.instance = instance
        self.ip = ip
        self.port = HIL_PORT + instance
        self.sysid = sysid
        self.compid = compid
        self.target_system = instance + 1
        if isinstance(battery_rate, bool) or not math.isfinite(float(battery_rate)):
            raise ValueError(
                f"Px4MavlinkController: battery_rate must be finite and non-negative, got {battery_rate!r}"
            )
        self.battery_rate = due_rule.checked_rate(battery_rate, "Px4MavlinkController")
        if battery_host is not None and (not isinstance(battery_host, str) or not battery_host.strip()):
            raise ValueError(f"Px4MavlinkController: battery_host must be a non-empty string, got {battery_host!r}")
        self.battery_host = None if battery_host is None else battery_host.strip()
        if battery_port is None:
            resolved_bat_port = PAYLOAD_PORT + instance
        elif isinstance(battery_port, bool) or not isinstance(battery_port, int) or not (1 <= battery_port <= 65535):
            raise ValueError(f"Px4MavlinkController: battery_port must be an integer in 1..65535, got {battery_port!r}")
        else:
            resolved_bat_port = battery_port
        self.battery_port = resolved_bat_port
        if not isinstance(obstacle_distance, bool):
            raise ValueError(f"Px4MavlinkController: obstacle_distance must be a bool, got {obstacle_distance!r}")
        self.lidar_obstacle_distance = obstacle_distance
        if obstacle_host is not None and (not isinstance(obstacle_host, str) or not obstacle_host.strip()):
            raise ValueError(f"Px4MavlinkController: obstacle_host must be a non-empty string, got {obstacle_host!r}")
        self.obstacle_host = None if obstacle_host is None else obstacle_host.strip()
        if obstacle_port is not None and (
            isinstance(obstacle_port, bool) or not isinstance(obstacle_port, int) or not (1 <= obstacle_port <= 65535)
        ):
            raise ValueError(f"Px4MavlinkController: obstacle_port must be an int in 1..65535, got {obstacle_port!r}")
        self.obstacle_port = PAYLOAD_PORT + instance if obstacle_port is None else obstacle_port
        self._lidar_meta = dict(_lidar_meta or ())
        self.gps_fix_type = 3
        self._attitude = (1.0, 0.0, 0.0, 0.0)  # the base body's true attitude on North East Down (NED), [w, x, y, z]
        self._rates = (0.0, 0.0, 0.0)  # its true body rates, Forward Right Down (FRD), rad/s
        self._geodetic_origin = geodetic_origin
        self._gravity = np.asarray(gravity, dtype=np.float64)
        self._true_lla: tuple[float, float, float] | None = None
        self._true_vel_ned: tuple[float, float, float] | None = None
        self._true_accel_body: tuple[float, float, float] | None = None
        self._prev_vel: np.ndarray | None = None
        self._prev_t: float | None = None
        self.mav = None
        self.proto = None
        self._bat_sock: socket.socket | None = None
        self._bat_mav = None
        self._bat_start: int | None = None
        self._bat_sent: int = 0
        self._bat_cells: dict[int, int] = {}
        self._obs_sock: socket.socket | None = None
        self._obs_mav = None
        # The sensors' samples the exchange serializes, each a signal that holds its default when the vehicle
        # declares no such sensor.
        self.imu = Signal("imu", ImuSample, shape=(1,), default=_NO_IMU)
        self.mag = Signal("mag", MagSample, shape=(1,), default=_NO_MAG)
        self.baro = Signal("baro", BaroSample, shape=(1,), default=_NO_BARO)
        self.gps = Signal("gps", GpsSample, shape=(1,), default=_NO_GPS)
        self.rangefinder = Signal("rangefinder", list[_sc.RangeSample], shape=(1,), default=())
        self.obstacle_distance = Signal("obstacle_distance", list[_sc.ObstacleDistance], default=())
        self.lidar = Signal("lidar", list[_sc.PointCloud], default=()) if self.lidar_obstacle_distance else None
        # Optional battery pack telemetry signals: list inputs take every wired battery (or none on a battery-less
        # vehicle) without introducing unwritten defaulted inputs or failing on multi-battery vehicles.
        self.bus_voltage = Signal("bus_voltage", list[wp.float32], shape=(1,), default=())
        self.pack_current = Signal("pack_current", list[wp.float32], shape=(1,), default=())
        self.state_of_charge = Signal("state_of_charge", list[wp.float32], shape=(1,), default=())
        self.discharged_mah = Signal("discharged_mah", list[wp.float32], shape=(1,), default=())
        # The vehicle's true pose and twist, the plant's output for the base body: the ground truth the
        # exchange sends.
        self.pose = Signal("pose", PoseTwist, shape=(1,))
        # The controls PX4 sends back each exchange: HIL_ACTUATOR_CONTROLS carries 16 channels, so the signal is
        # 16 wide, and the command elements read the leading channels their rotors take.
        self.controls = Signal("controls", wp.float32, shape=(1, 16))
        self._cmd = np.zeros((1, 16), dtype=np.float32)
        # The time of the last sample of each sensor the exchange sent; a sample with another time is new.
        self._sent = dict.fromkeys(("imu", "mag", "baro", "gps"), math.nan)
        self._range_sent: dict[int, float] = {}
        self._obs_sent: dict[tuple[str, int], float] = {}

    @property
    def attached(self) -> bool:
        """Whether PX4 has dialed in: the HIL link accepted its connection.

        The accept is lazy, on the first receive, so this turns true during the exchange that meets
        PX4's connection. The preroll holds the sim clock until then, so PX4's first sensor stamp is
        near zero even when PX4 took long to dial in.
        """
        return self.mav is not None and self.mav.port is not None

    def ports(self) -> dict:
        """PX4's offboard link, which leaves the run: the port PX4 streams it to, ``OFFBOARD_PORT`` plus the run's
        instance, over the User Datagram Protocol (UDP), and PX4's MAVLink system id. A script opens
        ``nexus_uav.px4.OffboardClient`` on it, whether the run started PX4 or it runs elsewhere.
        """
        entry: dict[str, object] = {
            "protocol": "udp",
            "host": self.ip,
            "port": OFFBOARD_PORT + self.instance,
            "system_id": self.target_system,
            "direction": "push",
            "instance": self.instance,
        }
        peer_host = self._hil_peer_host()
        if peer_host is not None:
            entry["peer_host"] = peer_host
        elif self.ip not in ("", "0.0.0.0", "::"):
            entry["peer_host"] = self.ip
        return {"offboard": entry}

    def reserved_ports(self) -> dict[str, dict[str, object]]:
        """Return the internal HIL TCP listener port bound at :meth:`connect`."""
        return {"hil": {"protocol": "tcp", "host": self.ip, "port": self.port}}

    def connect(self, links) -> None:
        conn_string = f"tcpin:{self.ip}:{self.port}"
        logger.info(f"Waiting for PX4 connection on {conn_string}...")
        try:
            self.mav = mavutil.mavlink_connection(conn_string, source_system=self.sysid, source_component=self.compid)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            holder = _listener(self.port)
            raise RunError(
                f"the HIL port {self.port} is in use by {f'process {holder}' if holder else 'another process'}: "
                "a second run on this machine that flies an autopilot started elsewhere needs the first to end"
            ) from exc
        self.proto = self.mav.mav
        self.proto.srcSystem = self.sysid
        self.proto.srcComponent = self.compid
        self.mav.target_system = self.target_system
        self.mav.target_component = mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
        logger.info(
            f"MAVLink source {self.sysid}/{self.compid} -> target {self.target_system}/{self.mav.target_component}"
        )
        # Open the battery telemetry UDP socket only when a battery writes bus_voltage; battery-less vehicles keep zero
        # extra sockets and send no BATTERY_STATUS datagrams.
        if self._bat_sock is not None:
            try:
                self._bat_sock.close()
            except Exception:
                pass
            self._bat_sock = None
            self._bat_mav = None
        if self.bus_voltage.writers:
            self._bat_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._bat_mav = mavutil.mavlink.MAVLink(
                None, srcSystem=self.target_system, srcComponent=mavutil.mavlink.MAV_COMP_ID_BATTERY
            )
        if self._obs_sock is not None:
            with suppress(Exception):
                self._obs_sock.close()
            self._obs_sock = self._obs_mav = None
        if self.obstacle_distance.writers or (self.lidar is not None and self.lidar.writers):
            self._obs_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._obs_mav = mavutil.mavlink.MAVLink(
                None, srcSystem=self.target_system, srcComponent=mavutil.mavlink.MAV_COMP_ID_OBSTACLE_AVOIDANCE
            )
        for buf in self.rangefinder.buffer or ():
            if _is_unset_range(buf.list()[0]):
                buf.assign(np.asarray([(math.nan, 0.0, 0.0, 0.0, 0)], dtype=_sc.RangeSample.numpy_dtype()))
        # mavlink_connection("tcpin:") binds and *listens* in the constructor, and the accept is lazy,
        # on the first recv. The peer started at build, so PX4 might already be dialing: it retries that
        # connect forever, so the only real constraint is that it comes up inside the sim's preroll window.

    def stages(self):
        """The ``truth`` and ``exchange`` host stages: the MAVLink lockstep round-trip blocks on the peer, so
        it runs between graph replays. The ``truth`` stage reads the base body's pose, and the ``exchange``
        stage reads the sensor, optional avionics, and optional battery signals and writes the controls.
        """
        reads = (
            self.imu,
            self.mag,
            self.baro,
            self.gps,
            self.rangefinder,
            self.obstacle_distance,
            self.bus_voltage,
            self.pack_current,
            self.state_of_charge,
            self.discharged_mah,
            *((self.lidar,) if self.lidar is not None else ()),
        )
        return [
            Stage("truth", "host", self._truth, reads=(self.pose,)),
            Stage("exchange", "host", self._exchange, reads=reads, writes=(self.controls,)),
        ]

    def _exchange(self, tick) -> bool:
        """The exchange stage: one lockstep round trip, which writes the controls PX4 sent, or reports the peer
        gone by returning ``False``, which ends the run.
        """
        controls = self.exchange(tick.t, tick.timeout, should_stop=tick.should_stop)
        if controls is None:
            return False
        self._cmd[0, :] = controls
        self.controls.write(self._cmd)
        return True

    def on_reset(self, env_ids: object = None) -> None:
        """Clear finite-difference truth, battery decimation, and avionics freshness state when env 0 resets."""
        if env_ids is None or 0 in np.asarray(env_ids, dtype=int).reshape(-1):
            self._prev_vel = None
            self._prev_t = None
            self._bat_start = None
            self._bat_sent = 0
            self._bat_cells.clear()
            self._range_sent.clear()
            self._obs_sent.clear()

    def _truth(self, tick) -> None:
        """Copy the base body's true pose, rates, velocity, and specific force to the host in PX4's frames
        for ``HIL_STATE_QUATERNION``: read directly from the plant so injected sensor faults never shift
        ground truth.
        """
        pose = self.pose.read()
        q = transform.quat_from_xyzw(np.asarray(pose.orientation))
        omega_world = np.asarray(pose.angular_velocity)
        self._attitude = transform.body_quat_ned(q)
        self._rates = tuple(
            float(x) for x in transform.world_to_body(q, omega_world)
        )  # the body's axes point forward, right and down
        if self._geodetic_origin is not None:
            pos = np.asarray(pose.position, dtype=np.float64)
            vel = np.asarray(pose.linear_velocity, dtype=np.float64)
            ref_lat, ref_lon, ref_alt = self._geodetic_origin
            metres_per_degree = 111000.0
            inv_lon_scale = 1.0 / (metres_per_degree * math.cos(math.radians(ref_lat)))
            self._true_lla = (
                ref_lat + float(pos[0]) / metres_per_degree,
                ref_lon - float(pos[1]) * inv_lon_scale,
                ref_alt + float(pos[2]),
            )
            self._true_vel_ned = (float(vel[0]), -float(vel[1]), -float(vel[2]))
            t_now = float(tick.t.sim_time)
            if self._prev_vel is not None and self._prev_t is not None and t_now > self._prev_t:
                acc_world = (vel - self._prev_vel) / (t_now - self._prev_t)
            else:
                acc_world = np.zeros(3, dtype=np.float64)
            self._prev_vel = vel.copy()
            self._prev_t = t_now
            self._true_accel_body = tuple(float(x) for x in transform.world_to_body(q, acc_world - self._gravity))

    def _fresh(self, kind: str, sample) -> float | None:
        """The sample's timestamp when `sample` of `kind` is new, else ``None``.

        Pure read: ``exchange`` records the timestamp into ``self._sent`` only after every wire payload on the
        tick validates cleanly, so a bad reading transmits nothing and leaves ``_sent`` untouched.
        """
        t = float(sample.time)
        if math.isnan(t) or t == self._sent[kind]:
            return None
        return t

    def _owner_label(self) -> str:
        cls = type(self).__name__
        return f"{self.name} ({cls})" if self.name and self.name != cls else cls

    def _hil_peer_host(self) -> str | None:
        """Return the connected HIL TCP peer's IP address, or ``None`` before the autopilot attaches."""
        peer_sock = getattr(self.mav, "port", None)
        if peer_sock is not None and callable(getattr(peer_sock, "getpeername", None)):
            try:
                peer = peer_sock.getpeername()
                if isinstance(peer, tuple) and peer and isinstance(peer[0], str) and peer[0]:
                    host = peer[0]
                    return host[7:] if host.startswith("::ffff:") else host
            except OSError:
                pass
        return None

    def _resolve_battery_host(self) -> str:
        """Resolve the IPv4 destination for ``BATTERY_STATUS`` datagrams from ``battery_host`` or the HIL peer."""
        if self.battery_host is not None:
            return self.battery_host
        return self._hil_peer_host() or "127.0.0.1"

    def _hil_ready(self) -> bool:
        """Whether writes on the HIL link reach a connected peer (always true for portless test doubles)."""
        return self.mav is not None and (not hasattr(self.mav, "port") or self.mav.port is not None)

    def _rangefinder_messages(self, time_usec: int, owner: str) -> tuple[list[tuple[int, ...]], dict[int, float]]:
        """Build checked ``DISTANCE_SENSOR`` wire tuples for every fresh wired rangefinder sample."""
        if not self.rangefinder.writers:
            return [], {}
        t_ms = _clamp_int(time_usec // 1000, 0, _UINT32_MAX, field="time_boot_ms", owner=owner)
        laser = mavutil.mavlink.MAV_DISTANCE_SENSOR_LASER
        sends, updated = [], {}
        for idx, s in enumerate(self.rangefinder.read()):
            st = float(s.time)
            if math.isnan(st) or _is_unset_range(s) or st == self._range_sent.get(idx):
                continue
            if not math.isfinite(st):
                raise RunError(f"{owner}: non-finite wire value for rangefinder.time")
            vals = (("min_range", s.min_range), ("max_range", s.max_range), ("distance", s.distance))
            min_cm, max_cm, dist_cm = (
                _clamp_round_int(float(v), 0, _UINT16_MAX, scale=100.0, field=f"rangefinder.{f}", owner=owner)
                for f, v in vals
            )
            ori = _clamp_int(int(s.orientation), 0, _UINT8_MAX, field="rangefinder.orientation", owner=owner)
            sends.append((t_ms, min_cm, max_cm, dist_cm, laser, min(idx, _UINT8_MAX), ori, _UINT8_MAX))
            updated[idx] = st
        return sends, updated

    def _obstacle_packets(self, time_usec: int, owner: str) -> tuple[list[bytes], dict, int] | None:
        """Build checked ``OBSTACLE_DISTANCE`` UDP datagrams for fresh obstacle or lidar scan signals."""
        if self._obs_sock is None or self._obs_mav is None:
            return None
        p, fresh = "obstacle_distance", []

        def _take(key: tuple[str, int], raw_t: float) -> float | None:
            st = float(raw_t)
            if math.isnan(st) or st == self._obs_sent.get(key):
                return None
            if not math.isfinite(st):
                raise RunError(f"{owner}: non-finite wire value for {p}.time")
            return st

        for i, obs in enumerate(self.obstacle_distance.read() if self.obstacle_distance.writers else ()):
            if obs is not None and (st := _take(("obs", i), obs.time)) is not None:
                fresh.append((("obs", i), st, obs))
        for i, cloud in enumerate(self.lidar.read() if (self.lidar is not None and self.lidar.writers) else ()):
            if cloud is None or cloud.scan is None or (ct := _take(("lidar", i), cloud.time)) is None:
                continue
            w, scan = self.lidar.writers[i], cloud.scan
            m_q, m_min, m_max = self._lidar_meta.get(w) or (None, None, None)
            mq = m_q if scan.mount_quat_xyzw is None else scan.mount_quat_xyzw
            min_m = m_min if scan.min_range_m is None else scan.min_range_m
            max_m = m_max if scan.max_range_m is None else scan.max_range_m
            if mq is None or max_m is None:
                raise RunError(f"{owner}: lidar {w!r} lacks {'mount rotation' if mq is None else 'max range'} for {p}")
            try:
                proj = _sc.lidar_scan_to_obstacle_distance(
                    scan, time=ct, min_distance_m=min_m, max_distance_m=max_m, mount_quat_xyzw=mq
                )
            except ValueError as exc:
                raise RunError(f"{owner}: invalid lidar obstacle projection: {exc}") from exc
            fresh.append((("lidar", i), ct, proj))
        if not fresh:
            return None
        base_seq, packets, updated = self._obs_mav.seq, [], {}
        try:
            for offset, (key, st, obs) in enumerate(fresh):
                raw = np.asarray(obs.distances_cm)
                if raw.shape != (_OBSTACLE_BINS,):
                    raise RunError(f"{owner}: {p}.distances_cm must have shape ({_OBSTACLE_BINS},), got {raw.shape}")
                if raw.dtype == np.uint16:
                    dists = raw.tolist()
                else:
                    if np.issubdtype(raw.dtype, np.floating) and not np.all(np.isfinite(raw)):
                        raise RunError(f"{owner}: non-finite wire value for {p}.distances_cm")
                    dists = [
                        _clamp_round_int(float(d), 0, _UINT16_MAX, field=f"{p}.distances_cm", owner=owner) for d in raw
                    ]
                inc_f = _clamp_float(obs.increment_deg, 0.0, _FLOAT32_MAX, field=f"{p}.increment_deg", owner=owner)
                inc_i = _clamp_round_int(obs.increment_deg, 0, _UINT8_MAX, field=f"{p}.increment_deg", owner=owner)
                min_cm = _clamp_int(obs.min_distance_cm, 0, _UINT16_MAX, field=f"{p}.min_distance_cm", owner=owner)
                max_cm = _clamp_int(obs.max_distance_cm, 0, _UINT16_MAX, field=f"{p}.max_distance_cm", owner=owner)
                off_f = _clamp_float(
                    obs.angle_offset_deg, _FLOAT32_MIN, _FLOAT32_MAX, field=f"{p}.angle_offset_deg", owner=owner
                )
                frame = _clamp_int(obs.frame, 0, _UINT8_MAX, field=f"{p}.frame", owner=owner)
                msg = self._obs_mav.obstacle_distance_encode(
                    time_usec, 0, dists, inc_i, min_cm, max_cm, inc_f, off_f, frame
                )
                self._obs_mav.seq = (base_seq + offset) % 256
                packets.append(msg.pack(self._obs_mav))
                updated[key] = st
        finally:
            self._obs_mav.seq = base_seq
        return packets, updated, (base_seq + len(packets)) % 256

    def _battery_packets(self, t, owner: str) -> tuple[list[bytes], dict[int, int]] | None:
        """Build MAVLink ``BATTERY_STATUS`` datagrams when wired and due at ``self.battery_rate``."""
        if self._bat_sock is None or self._bat_mav is None or not self.bus_voltage.writers:
            return None
        now_ns = int(t.time_ns)
        elapsed_ns = 0 if self._bat_start is None else now_ns - self._bat_start
        if not due_rule.is_due(elapsed_ns, self._bat_sent, self.battery_rate):
            return None
        voltages = self.bus_voltage.read()
        currents = dict(zip(self.pack_current.writers, self.pack_current.read(), strict=True))
        socs = dict(zip(self.state_of_charge.writers, self.state_of_charge.read(), strict=True))
        consumed = dict(zip(self.discharged_mah.writers, self.discharged_mah.read(), strict=True))
        packets: list[bytes] = []
        updated_cells: dict[int, int] = {}
        for idx, writer in enumerate(self.bus_voltage.writers):
            cells, n_cells = _encode_battery_voltages(
                float(np.asarray(voltages[idx]).reshape(-1)[0]), min_cells=self._bat_cells.get(idx), owner=owner
            )
            cur_raw = currents.get(writer)
            current_ca = (
                -1
                if cur_raw is None
                else _clamp_round_int(
                    float(np.asarray(cur_raw).reshape(-1)[0]),
                    0,
                    _INT16_MAX,
                    scale=100.0,
                    field="battery.current",
                    owner=owner,
                )
            )
            soc_raw = socs.get(writer)
            remaining_pct = (
                -1
                if soc_raw is None
                else _clamp_round_int(
                    float(np.asarray(soc_raw).reshape(-1)[0]),
                    0,
                    100,
                    scale=100.0,
                    field="battery.remaining",
                    owner=owner,
                )
            )
            mah_raw = consumed.get(writer)
            consumed_mah = (
                -1
                if mah_raw is None
                else _clamp_round_int(
                    float(np.asarray(mah_raw).reshape(-1)[0]),
                    0,
                    _INT32_MAX,
                    scale=1.0,
                    field="battery.discharged_mah",
                    owner=owner,
                )
            )
            msg = self._bat_mav.battery_status_encode(
                id=min(idx, _UINT8_MAX),
                battery_function=mavutil.mavlink.MAV_BATTERY_FUNCTION_ALL,
                type=mavutil.mavlink.MAV_BATTERY_TYPE_LIPO,
                temperature=_INT16_MAX,
                voltages=cells,
                current_battery=current_ca,
                current_consumed=consumed_mah,
                energy_consumed=-1,
                battery_remaining=remaining_pct,
            )
            packets.append(msg.pack(self._bat_mav))
            updated_cells[idx] = n_cells
        return packets, updated_cells

    def _recv_controls(self, timeout: float | None, should_stop: Callable[[], bool] | None = None):
        """Wait for ``HIL_ACTUATOR_CONTROLS`` in bounded slices so stop and dead-peer checks wake promptly."""
        mav = self.mav
        assert mav is not None
        if timeout is not None and (should_stop is None or timeout <= _EXCHANGE_POLL_S):
            if should_stop is not None and should_stop():
                return None
            return mav.recv_match(type="HIL_ACTUATOR_CONTROLS", blocking=True, timeout=timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if should_stop is not None and should_stop():
                return None
            slice_s = _EXCHANGE_POLL_S if deadline is None else min(_EXCHANGE_POLL_S, deadline - time.monotonic())
            if slice_s <= 0.0:
                return None
            if (msg := mav.recv_match(type="HIL_ACTUATOR_CONTROLS", blocking=True, timeout=slice_s)) is not None:
                return msg

    def exchange(self, t, timeout: float | None, *, should_stop: Callable[[], bool] | None = None):
        owner = self._owner_label()
        time_usec = _clamp_int(t.time_usec, 0, _UINT64_MAX, field="time_usec", owner=owner)
        imu, mag, baro, gps = (signal.read() for signal in (self.imu, self.mag, self.baro, self.gps))
        # Clamp every wire field that this tick transmits (rejecting non-finite values with RunError) before
        # calling any MAVLink send so a bad sample emits zero partial packets and leaves _sent untouched.
        raw_acc = [float(x) for x in imu.accel]
        clamped_acc = [_clamp_float(a, _PX4_ACCEL_MIN, _PX4_ACCEL_MAX, field="imu.accel", owner=owner) for a in raw_acc]
        gyro = [_clamp_float(x, _FLOAT32_MIN, _FLOAT32_MAX, field="imu.gyro", owner=owner) for x in imu.gyro]
        field = [_clamp_float(x, _FLOAT32_MIN, _FLOAT32_MAX, field="mag.field", owner=owner) for x in mag.field]
        pressure = _clamp_float(baro.pressure, _FLOAT32_MIN, _FLOAT32_MAX, field="baro.pressure", owner=owner)
        altitude = _clamp_float(baro.altitude, _FLOAT32_MIN, _FLOAT32_MAX, field="baro.altitude", owner=owner)
        temperature = _clamp_float(baro.temperature, _FLOAT32_MIN, _FLOAT32_MAX, field="baro.temperature", owner=owner)

        updated: dict[str, float] = {}
        fields = 0
        for kind, sample, bits in (("imu", imu, _IMU_FIELDS), ("mag", mag, _MAG_FIELDS), ("baro", baro, _BARO_FIELDS)):
            sample_t = self._fresh(kind, sample)
            if sample_t is not None:
                updated[kind] = sample_t
                fields |= bits

        gps_args = None
        gps_yaw = 0
        state_args = None
        gps_t = self._fresh("gps", gps)
        if gps_t is not None:
            lat = _clamp_int(float(gps.lat), _INT32_MIN, _INT32_MAX, scale=1e7, field="gps.lat", owner=owner)
            lon = _clamp_int(float(gps.lon), _INT32_MIN, _INT32_MAX, scale=1e7, field="gps.lon", owner=owner)
            alt = _clamp_int(float(gps.alt), _INT32_MIN, _INT32_MAX, scale=1000.0, field="gps.alt", owner=owner)
            vn, ve, vd = (
                _clamp_int(float(v), _INT16_MIN, _INT16_MAX, scale=100.0, field="gps.velocity", owner=owner)
                for v in gps.velocity
            )
            vel = _clamp_int(
                float(gps.ground_speed), 0, _UINT16_KNOWN_MAX, scale=100.0, field="gps.ground_speed", owner=owner
            )
            gps_yaw = _encode_gps_yaw(float(gps.yaw), owner=owner) if int(gps.yaw_valid) != 0 else 0
            fix_type, eph, epv, sats = int(gps.fix_type), 100, 100, 10
            if self.gps_fix_type < 2:
                fix_type, eph, sats = 0, 9999, 0
            fix_type = _clamp_int(fix_type, 0, _UINT8_MAX, field="gps.fix_type", owner=owner)
            attitude = [
                _clamp_float(q, _FLOAT32_MIN, _FLOAT32_MAX, field="attitude", owner=owner) for q in self._attitude
            ]
            rates = [_clamp_float(r, _FLOAT32_MIN, _FLOAT32_MAX, field="rates", owner=owner) for r in self._rates]
            if self._true_lla is not None and self._true_vel_ned is not None and self._true_accel_body is not None:
                t_lat = _clamp_int(self._true_lla[0], _INT32_MIN, _INT32_MAX, scale=1e7, field="truth.lat", owner=owner)
                t_lon = _clamp_int(self._true_lla[1], _INT32_MIN, _INT32_MAX, scale=1e7, field="truth.lon", owner=owner)
                t_alt = _clamp_int(
                    self._true_lla[2], _INT32_MIN, _INT32_MAX, scale=1000.0, field="truth.alt", owner=owner
                )
                t_vn, t_ve, t_vd = (
                    _clamp_int(v, _INT16_MIN, _INT16_MAX, scale=100.0, field="truth.velocity", owner=owner)
                    for v in self._true_vel_ned
                )
                xacc_mg, yacc_mg, zacc_mg = (
                    _clamp_int(a, _INT16_MIN, _INT16_MAX, scale=1000.0 / 9.81, field="truth.accel", owner=owner)
                    for a in self._true_accel_body
                )
            else:
                t_lat, t_lon, t_alt = lat, lon, alt
                t_vn, t_ve, t_vd = vn, ve, vd
                xacc_mg, yacc_mg, zacc_mg = (
                    _clamp_int(a, _INT16_MIN, _INT16_MAX, scale=1000.0 / 9.81, field="imu.accel", owner=owner)
                    for a in raw_acc
                )
            # MAVLink unknown sentinel 65535 for cog: course over ground isn't reported.
            gps_args = (time_usec, fix_type, lat, lon, alt, eph, epv, vel, vn, ve, vd, _UINT16_MAX, sats)
            state_args = (
                time_usec,
                attitude,
                *rates,
                t_lat,
                t_lon,
                t_alt,
                t_vn,
                t_ve,
                t_vd,
                0,
                0,
                xacc_mg,
                yacc_mg,
                zacc_mg,
            )
            updated["gps"] = gps_t

        range_sends, updated_range = self._rangefinder_messages(time_usec, owner)
        obstacle_batch = self._obstacle_packets(time_usec, owner)
        battery_batch = self._battery_packets(t, owner)
        hil_ready = self._hil_ready()
        self._sent.update(updated)
        if hil_ready:
            self._range_sent.update(updated_range)
        # HIL_SENSOR every tick, which marks a sensor's fields updated only on a new sample of it, as PX4's Gazebo
        # Classic bridge does: PX4 publishes a sensor only on a message that marks its fields, so at its rate.
        self.proto.hil_sensor_send(
            time_usec,
            *clamped_acc,
            *gyro,
            *field,
            pressure,
            0.0,
            altitude,
            temperature,
            fields,
            0,
        )
        # HIL_GPS, plus the ground-truth HIL_STATE_QUATERNION, with each new sample of the receiver, so at its rate.
        if gps_args is not None:
            self.proto.hil_gps_send(*gps_args, id=0, yaw=gps_yaw)
            self.proto.hil_state_quaternion_send(*state_args)
        if hil_ready:
            for range_args in range_sends:
                self.proto.distance_sensor_send(*range_args)

        # Block for actuator controls, the lockstep. None on timeout or stop -> run ends.
        msg = self._recv_controls(timeout, should_stop)
        if msg is None:
            return None
        # Send UDP telemetry once the HIL peer connects so remote autopilots receive datagrams on their IP.
        if battery_batch is not None and self._bat_sock is not None:
            packets, updated_cells = battery_batch
            if self._bat_start is None:
                self._bat_start = int(t.time_ns)
            self._bat_sent += 1
            self._bat_cells.update(updated_cells)
            dest = (self._resolve_battery_host(), self.battery_port)
            for packet in packets:
                self._bat_sock.sendto(packet, dest)
        if obstacle_batch is not None and self._obs_sock is not None and self._obs_mav is not None:
            packets, updated_obs, next_seq = obstacle_batch
            self._obs_sent.update(updated_obs)
            self._obs_mav.seq = next_seq
            dest = (self.obstacle_host or self._hil_peer_host() or "127.0.0.1", self.obstacle_port)
            for packet in packets:
                self._obs_sock.sendto(packet, dest)
        controls = np.asarray(msg.controls, dtype=np.float32)
        # PX4 sends 0 on every channel while disarmed and at its lowest armed output alike, and only the armed flag
        # of the mode differs. While disarmed, every channel reads NaN, no output, so no rotor turns.
        if not msg.mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            controls[:] = np.nan
        return controls

    def close(self) -> None:
        # The peer is the run's to stop; this end only closes its sockets. It tolerates failure, the same
        # as every other teardown step: the loop still has to flush the recording.
        try:
            if self.mav is not None:
                self.mav.close()
        except Exception:
            pass
        try:
            if self._bat_sock is not None:
                self._bat_sock.close()
        except Exception:
            pass
        finally:
            self._bat_sock = None
            self._bat_mav = None
        if self._obs_sock is not None:
            with suppress(Exception):
                self._obs_sock.close()
        self._obs_sock = self._obs_mav = None
