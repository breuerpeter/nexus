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

import numpy as np
import warp as wp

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
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import BaroSample, GpsSample, ImuSample, MagSample, PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers.px4_sitl import HIL_PORT, OFFBOARD_PORT

# What PX4 receives for a sensor the vehicle doesn't declare, as the sample its signal holds: a sample with no
# time, which is never new, so HIL_SENSOR marks none of its fields updated and no HIL_GPS goes out. Its values
# only fill HIL_SENSOR: an IMU and a magnetometer that read zero, and a barometer at 1013.25 hPa, 0 m and
# 25 degrees Celsius.
_NO_IMU = [(math.nan, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))]
_NO_MAG = [(math.nan, (0.0, 0.0, 0.0))]
_NO_BARO = [(math.nan, 1013.25, 0.0, 25.0)]
_NO_GPS = [(math.nan, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, 0)]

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
_UINT64_MAX = (1 << 64) - 1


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
        return cls(instance=ctx.run_instance, geodetic_origin=geodetic_origin, gravity=gravity, **attrs)

    def __init__(
        self,
        *,
        instance: int = 0,
        ip: str = "0.0.0.0",
        sysid: int = 1,
        compid: int = 200,
        geodetic_origin: tuple[float, float, float] | None = None,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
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
        """
        self.instance = instance
        self.ip = ip
        self.port = HIL_PORT + instance
        self.sysid = sysid
        self.compid = compid
        self.target_system = instance + 1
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
        # The sensors' samples the exchange serializes, each a signal that holds its default when the vehicle
        # declares no such sensor.
        self.imu = Signal("imu", ImuSample, shape=(1,), default=_NO_IMU)
        self.mag = Signal("mag", MagSample, shape=(1,), default=_NO_MAG)
        self.baro = Signal("baro", BaroSample, shape=(1,), default=_NO_BARO)
        self.gps = Signal("gps", GpsSample, shape=(1,), default=_NO_GPS)
        # The vehicle's true pose and twist, the plant's output for the base body: the ground truth the
        # exchange sends.
        self.pose = Signal("pose", PoseTwist, shape=(1,))
        # The controls PX4 sends back each exchange: HIL_ACTUATOR_CONTROLS carries 16 channels, so the signal is
        # 16 wide, and the command elements read the leading channels their rotors take.
        self.controls = Signal("controls", wp.float32, shape=(1, 16))
        self._cmd = np.zeros((1, 16), dtype=np.float32)
        # The time of the last sample of each sensor the exchange sent; a sample with another time is new.
        self._sent = dict.fromkeys(("imu", "mag", "baro", "gps"), math.nan)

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
        return {"offboard": {"protocol": "udp", "port": OFFBOARD_PORT + self.instance, "system_id": self.target_system}}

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
        # mavlink_connection("tcpin:") binds and *listens* in the constructor, and the accept is lazy,
        # on the first recv. The peer started at build, so PX4 might already be dialing: it retries that
        # connect forever, so the only real constraint is that it comes up inside the sim's preroll window.

    def stages(self):
        """The ``truth`` and ``exchange`` host stages: the MAVLink lockstep round-trip blocks on the peer, so
        it runs between graph replays. The ``truth`` stage reads the base body's pose, and the ``exchange``
        stage reads the four sensors' samples and writes the controls.
        """
        reads = (self.imu, self.mag, self.baro, self.gps)
        return [
            Stage("truth", "host", self._truth, reads=(self.pose,)),
            Stage("exchange", "host", self._exchange, reads=reads, writes=(self.controls,)),
        ]

    def _exchange(self, tick) -> bool:
        """The exchange stage: one lockstep round trip, which writes the controls PX4 sent, or reports the peer
        gone by returning ``False``, which ends the run.
        """
        controls = self.exchange(tick.t, tick.timeout)
        if controls is None:
            return False
        self._cmd[0, :] = controls
        self.controls.write(self._cmd)
        return True

    def on_reset(self, env_ids: object = None) -> None:
        """Clear finite-difference truth state when environment 0 resets."""
        if env_ids is None or 0 in np.asarray(env_ids, dtype=int).reshape(-1):
            self._prev_vel = None
            self._prev_t = None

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

    def exchange(self, t, timeout):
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

        self._sent.update(updated)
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
            self.proto.hil_gps_send(*gps_args, id=0, yaw=0)
            self.proto.hil_state_quaternion_send(*state_args)

        # Block for actuator controls, the lockstep. None on timeout -> run ends.
        msg = self.mav.recv_match(type="HIL_ACTUATOR_CONTROLS", blocking=True, timeout=timeout)
        if msg is None:
            return None
        controls = np.asarray(msg.controls, dtype=np.float32)
        # PX4 sends 0 on every channel while disarmed and at its lowest armed output alike, and only the armed flag
        # of the mode differs. While disarmed, every channel reads NaN, no output, so no rotor turns.
        if not msg.mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
            controls[:] = np.nan
        return controls

    def close(self) -> None:
        # The peer is the run's to stop; this end only closes its socket. It tolerates failure, the same
        # as every other teardown step: the loop still has to flush the recording.
        try:
            if self.mav is not None:
                self.mav.close()
        except Exception:
            pass
