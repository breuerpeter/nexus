"""The neutral, typed vocabulary that flows between components.

A signal that lives on the device takes a Warp struct this module declares, or a Warp value type. The
hot-loop state is the physics backend's live ``newton.State``, which core never imports; the shared
``state.body_f`` device buffer realizes ``Wrench``, see the shared-buffer contract, so this module doesn't
re-express it as a value type. ``Controls`` and ``SimTime`` are the small marshalled values that cross
component boundaries on the host.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np
import warp as wp


@dataclass(slots=True)
class SimTime:
    """Sim-time and step index for the current tick.

    The single authoritative time source for ``HIL_*`` MAVLink timestamps and the sensors' due times,
    so every component shares one consistent clock derived from the simulation. The time is a whole
    number of nanoseconds, as gz-sim keeps it, so a time that falls on a tick compares exactly; a
    stage reads it in seconds.
    """

    time_ns: int = 0
    """Elapsed simulation time since reset, in whole nanoseconds."""
    step_index: int = 0
    """Zero-based index of the current simulation step (integer tick counter)."""

    @property
    def sim_time(self) -> float:
        """Elapsed simulation time since reset, in seconds."""
        return self.time_ns / 1e9

    @property
    def time_usec(self) -> int:
        """Simulation time in integer microseconds, the ``HIL_*`` timestamp unit."""
        return round(self.time_ns / 1e3)


@wp.struct
class PoseTwist:
    """The pose and twist of one body in world axes: what the plant writes per body, as the signal
    ``body/<label>`` of shape ``(1,)``, and the estimate an estimator writes, as the signal ``estimate``,
    which the guidance and the controllers read.
    """

    position: wp.vec3
    """The body's origin, metres."""
    orientation: wp.quat
    """The body's orientation, a quaternion in ``(x, y, z, w)`` order."""
    linear_velocity: wp.vec3
    """The velocity of the body's center of mass, m/s."""
    angular_velocity: wp.vec3
    """The body's angular velocity, rad/s."""


@wp.struct
class ImuSample:
    """The sample of an Inertial Measurement Unit (IMU), in the axes of its mount: body
    Forward Right Down (FRD) on an unturned mount. The signal ``imu`` carries it, of shape ``(1,)``.
    """

    time: wp.float64
    """The sim time of the sample, seconds."""
    accel: wp.vec3
    """The specific force, m/s^2."""
    gyro: wp.vec3
    """The angular rate, rad/s."""


@wp.struct
class MagSample:
    """A magnetometer's sample, in the axes of its mount: body Forward Right Down (FRD) on an unturned
    mount. The signal ``mag`` carries it, of shape ``(1,)``.
    """

    time: wp.float64
    """The sim time of the sample, seconds."""
    field: wp.vec3
    """The magnetic field, gauss."""


@wp.struct
class BaroSample:
    """A barometer's sample. The signal ``baro`` carries it, of shape ``(1,)``."""

    time: wp.float64
    """The sim time of the sample, seconds."""
    pressure: wp.float32
    """The static pressure, hPa."""
    altitude: wp.float32
    """The pressure altitude, metres."""
    temperature: wp.float32
    """The sensor's temperature, degrees Celsius."""


@wp.struct
class GpsSample:
    """A Global Positioning System (GPS) receiver's sample, on WGS84. The signal ``gps`` carries it, of shape
    ``(1,)``. Latitude, longitude and altitude are 64-bit: a 32-bit latitude loses about a metre.
    """

    time: wp.float64
    """The sim time of the sample, seconds."""
    lat: wp.float64
    """The latitude, degrees."""
    lon: wp.float64
    """The longitude, degrees."""
    alt: wp.float64
    """The altitude over mean sea level, metres."""
    velocity: wp.vec3
    """The velocity in North East Down (NED) axes, m/s."""
    ground_speed: wp.float32
    """The horizontal speed, m/s."""
    fix_type: wp.int32
    """The fix, as MAVLink's ``GPS_FIX_TYPE`` numbers it: 3 is a 3D fix."""
    yaw: wp.float32
    """The moving-baseline heading clockwise from North in NED, radians; valid only when ``yaw_valid`` is non-zero."""
    yaw_valid: wp.int32
    """Whether ``yaw`` holds a valid heading: 0 marks heading unavailable (including zero-initialized samples)."""


@wp.struct
class RangeSample:
    """A range sensor's sample. The signal ``rangefinder`` carries it, of shape ``(1,)``."""

    time: wp.float64
    """The sim time of the sample, seconds."""
    distance: wp.float32
    """The measured range, meters."""
    min_range: wp.float32
    """The sensor's minimum valid range, meters."""
    max_range: wp.float32
    """The sensor's maximum valid range, meters."""
    orientation: wp.int32
    """The sensor orientation, a MAVLink ``MAV_SENSOR_ORIENTATION`` value (25 is downward)."""


@wp.struct
class EscSample:
    """Telemetry sample for one Electronic Speed Controller (ESC) on ``esc`` or ``esc0``..``esc7`` (shape ``(1,)``).

    Fields: sim ``time`` [s], motor ``rpm`` (signed), ``voltage`` [V], ``current`` [A], ``temperature`` [degC]
    (``NaN`` when unavailable or offline), ``online`` (non-zero = online), ``failure_flags``, and ``error_count``.
    """

    time: wp.float64
    rpm: wp.float32
    voltage: wp.float32
    current: wp.float32
    temperature: wp.float32
    online: wp.int32
    failure_flags: wp.int32
    error_count: wp.int32


@cache
def joint_struct(nq: int, nqd: int) -> Any:
    """The Warp struct of a joint with ``nq`` coordinates and ``nqd`` velocities, what the plant writes per joint
    as the signal ``joints/<label>`` of shape ``(1,)``: ``q`` and ``qd`` as fixed vectors of float32. One type
    per width, so two joints of one width share it and its kernel, and a reader of a revolute joint declares
    ``joint_struct(1, 1)``.
    """
    fields = {
        "q": wp.types.vector(length=nq, dtype=wp.float32),
        "qd": wp.types.vector(length=nqd, dtype=wp.float32),
    }
    return wp.struct(type(f"Joint_{nq}_{nqd}", (), {"__annotations__": fields, "__module__": __name__}))


@dataclass(slots=True)
class Image:
    """A camera's frame, the host signal a camera writes when a frame arrives."""

    time: float
    """The sim time the frame shows, seconds."""
    pixels: np.ndarray
    """The image, ``(height, width, 3)`` 8-bit RGB."""


@dataclass(frozen=True, slots=True)
class LidarScan:
    """Structured sensor-frame multi-beam lidar scan on a regular ``(H, W)`` range grid.

    Preserves explicit ``0.0`` entries for misses and out-of-range beams alongside exact per-beam
    angles and per-column acquisition timestamps so downstream protocol peers can pack scans
    without extra raycasts or renderer coupling.
    """

    ranges_m: np.ndarray
    """Sensor-frame ranges, ``(H, W)`` float32 in meters; ``0.0`` marks a miss or out-of-range beam."""
    elevation_deg: np.ndarray
    """Per-channel beam elevation angles, ``(H,)`` float32 in degrees (positive upward in sensor FLU)."""
    azimuth_deg: np.ndarray
    """Per-column azimuth angles, ``(W,)`` float32 in degrees in sensor Forward Left Up (FLU) axes."""
    col_timestamps_ns: np.ndarray
    """Per-column acquisition timestamps, ``(W,)`` int64 in simulation nanoseconds."""
    azimuth_offset_deg: np.ndarray | None = None
    """Optional per-channel horizontal azimuth offsets, ``(H,)`` float32 in degrees."""
    intensity: np.ndarray | None = None
    """Optional return intensity or reflectivity grid, ``(H, W)`` float32 or uint16."""
    near_ir: np.ndarray | None = None
    """Optional near-infrared ambient grid, ``(H, W)`` uint16."""
    min_range_m: float | None = None
    """Optional minimum valid sensing range in meters."""
    max_range_m: float | None = None
    """Optional maximum valid sensing range in meters."""
    mount_quat_xyzw: tuple[float, float, float, float] | None = None
    """Optional rigid sensor-to-body Forward Right Down (FRD) rotation ``(x, y, z, w)``."""
    clear_mask: np.ndarray | None = None
    """Optional ``(H, W)`` boolean mask marking confirmed far-miss beams (distinct from below-min returns)."""
    ranges2_m: np.ndarray | None = None
    """Optional second-return ranges, ``(H, W)`` float32 in meters; ``0.0`` marks no second return."""
    intensities2: np.ndarray | None = None
    """Optional second-return reflectivity or intensity grid, ``(H, W)`` float32 or uint16."""
    signals2: np.ndarray | None = None
    """Optional second-return signal photon count grid, ``(H, W)`` float32 or uint16."""
    ambient: np.ndarray | None = None
    """Optional near-infrared ambient grid, ``(H, W)`` float32 or uint16."""

    def __post_init__(self) -> None:
        extras = (
            ("ranges2_m", self.ranges2_m),
            ("intensities2", self.intensities2),
            ("signals2", self.signals2),
            ("ambient", self.ambient),
        )
        if not any(val is not None for _, val in extras):
            return
        ranges = np.asarray(self.ranges_m)
        if ranges.ndim != 2:
            raise ValueError(
                f"LidarScan.ranges_m must be 2-D (H, W) when dual-return fields are set, got {ranges.shape}"
            )
        for name, val in extras:
            if val is not None and (shape := np.asarray(val).shape) != ranges.shape:
                raise ValueError(f"LidarScan.{name} shape {shape} disagrees with ranges_m shape {ranges.shape}")


@dataclass(slots=True)
class PointCloud:
    """A lidar's scan, the host signal a lidar writes when a scan arrives."""

    time: float
    """The sim time the scan shows, seconds."""
    points: np.ndarray
    """The points, ``(n, 3)``, in the frame the render stage hands them: world axes."""
    scan: LidarScan | None = None
    """Optional structured sensor-frame range grid populated by ray-traced lidar backends."""


_OBSTACLE_BINS = 72
_OBSTACLE_INCREMENT_DEG = 5.0
_OBSTACLE_MAX_DISTANCE_CM = 65533  # reserve max_distance_cm + 1 <= 65534 for clear sectors and 65535 for unknown
_OBSTACLE_UNKNOWN_CM = 65535
_MAV_FRAME_BODY_FRD = 12


@dataclass(slots=True)
class ObstacleDistance:
    """Horizontal 360-degree obstacle distance array for MAVLink ``OBSTACLE_DISTANCE``."""

    time: float
    """The sim time of the scan, seconds."""
    distances_cm: np.ndarray
    """Per-sector obstacle distances, ``(72,)`` uint16 cm; ``max_distance_cm + 1`` is clear and ``65535`` unknown."""
    min_distance_cm: int
    """The minimum valid range, centimeters."""
    max_distance_cm: int
    """The maximum valid range, centimeters."""
    increment_deg: float = _OBSTACLE_INCREMENT_DEG
    """Angular width of each sector, degrees."""
    angle_offset_deg: float = 0.0
    """Bearing of sector 0 relative to the frame forward axis, degrees."""
    frame: int = _MAV_FRAME_BODY_FRD
    """Coordinate frame of the bearings, a MAVLink ``MAV_FRAME`` value (12 is body FRD)."""


_FLU_TO_FRD_QUAT = (1.0, 0.0, 0.0, 0.0)


def _quat_xyzw_to_rot(q: tuple[float, float, float, float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)) or (norm := float(np.linalg.norm(arr))) <= 0.0:
        raise ValueError(f"mount_quat_xyzw must be 4 finite non-zero floats, got {q!r}")
    x, y, z, w = arr / norm
    m = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.array(m, dtype=np.float64)


def lidar_scan_to_obstacle_distance(
    scan: LidarScan,
    *,
    time: float | None = None,
    min_distance_m: float | None = None,
    max_distance_m: float | None = None,
    z_min_m: float = -1.0,
    z_max_m: float = 1.0,
    frame: int = _MAV_FRAME_BODY_FRD,
    mount_quat_xyzw: tuple[float, float, float, float] | None = None,
    clear_mask: np.ndarray | None = None,
) -> ObstacleDistance:
    """Project a sensor-frame :class:`LidarScan` onto 72 body Forward Right Down (FRD) ``OBSTACLE_DISTANCE`` bins."""
    bad_f = isinstance(frame, (bool, np.bool_)) or not isinstance(frame, numbers.Integral)
    if bad_f or int(frame) != _MAV_FRAME_BODY_FRD:
        raise ValueError(f"frame must be MAV_FRAME_BODY_FRD ({_MAV_FRAME_BODY_FRD}), got {frame!r}")
    frame = int(frame)
    raw_min = min_distance_m if min_distance_m is not None else (0.2 if scan.min_range_m is None else scan.min_range_m)
    raw_max = (
        max_distance_m if max_distance_m is not None else (100.0 if scan.max_range_m is None else scan.max_range_m)
    )
    bounds = (("min_distance_m", raw_min), ("max_distance_m", raw_max), ("z_min_m", z_min_m), ("z_max_m", z_max_m))
    for label, val in bounds:
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{label} must be finite, got {val!r}")
    min_m, max_m, z_lo, z_hi = float(raw_min), float(raw_max), float(z_min_m), float(z_max_m)
    if scan.max_range_m is not None and max_m > float(scan.max_range_m) + 1e-6:
        raise ValueError(f"max_distance_m ({max_m}) exceeds scan.max_range_m ({scan.max_range_m})")
    if not (0.0 <= min_m < max_m) or z_lo > z_hi:
        raise ValueError(f"invalid bounds: range=[{min_m}, {max_m}], z=[{z_lo}, {z_hi}]")
    min_cm, max_cm = round(min_m * 100.0), round(max_m * 100.0)
    if not (0 <= min_cm < max_cm <= _OBSTACLE_MAX_DISTANCE_CM):
        raise ValueError(f"centimeter bounds must satisfy 0 <= min < max <= {_OBSTACLE_MAX_DISTANCE_CM}")
    q = mount_quat_xyzw if mount_quat_xyzw is not None else (scan.mount_quat_xyzw or _FLU_TO_FRD_QUAT)
    rot = _quat_xyzw_to_rot(q)
    ranges = np.asarray(scan.ranges_m, dtype=np.float64)
    el_deg, az_deg = np.asarray(scan.elevation_deg, dtype=np.float64), np.asarray(scan.azimuth_deg, dtype=np.float64)
    if ranges.ndim != 2 or el_deg.shape != (ranges.shape[0],) or az_deg.shape != (ranges.shape[1],):
        raise ValueError(f"incompatible scan shapes: ranges={ranges.shape}, el={el_deg.shape}, az={az_deg.shape}")
    az_off = None if scan.azimuth_offset_deg is None else np.asarray(scan.azimuth_offset_deg, dtype=np.float64)
    if az_off is not None and az_off.shape != (ranges.shape[0],):
        raise ValueError(f"scan.azimuth_offset_deg shape {az_off.shape} != ({ranges.shape[0]},)")
    raw_cmask = scan.clear_mask if clear_mask is None else clear_mask
    cmask = None if raw_cmask is None else np.asarray(raw_cmask)
    if cmask is not None and (cmask.dtype != np.bool_ or cmask.shape != ranges.shape):
        raise ValueError(f"clear_mask must be bool of shape {ranges.shape}, got {cmask.dtype} {cmask.shape}")
    col_ts = np.asarray(scan.col_timestamps_ns, dtype=np.int64)
    sample_time = float(time) if time is not None else (float(col_ts.max()) * 1e-9 if col_ts.size > 0 else 0.0)
    distances_cm = np.full(_OBSTACLE_BINS, _OBSTACLE_UNKNOWN_CM, dtype=np.uint16)
    if ranges.size > 0:
        el_r = np.broadcast_to(np.deg2rad(el_deg)[:, None], ranges.shape)
        az_r = np.deg2rad(np.broadcast_to(az_deg[None, :], ranges.shape) + (0.0 if az_off is None else az_off[:, None]))
        ok = np.isfinite(ranges) & (ranges >= 0.0) & np.isfinite(el_r) & np.isfinite(az_r)
        if np.any(ok):
            r_ok, el_ok, az_ok = ranges[ok], el_r[ok], az_r[ok]
            ce = np.cos(el_ok)
            d_b = np.stack((ce * np.cos(az_ok), ce * np.sin(az_ok), np.sin(el_ok)), axis=-1) @ rot.T
            h_dir = np.hypot(d_b[:, 0], d_b[:, 1])
            has_az = h_dir > 1e-6
            if np.any(has_az):
                r_az, d_az, h_az = r_ok[has_az], d_b[has_az], h_dir[has_az]
                u_az = -d_az[:, 2]
                az_cw = np.rad2deg(np.arctan2(d_az[:, 1], d_az[:, 0])) % 360.0
                bins = np.floor(((az_cw + 2.5) % 360.0) / 5.0).astype(np.intp) % _OBSTACLE_BINS
                tol = 2e-6 * max(1.0, max_m)
                s_min = 0.0 if scan.min_range_m is None else max(0.0, float(scan.min_range_m))
                s_max = max_m if scan.max_range_m is None else float(scan.max_range_m)
                s_lo, s_hi = (
                    np.maximum(min_m / h_az, s_min),
                    np.minimum(max_m / h_az, np.where(r_az > 0.0, r_az, s_max)),
                )
                z_a, z_b = s_lo * u_az, s_hi * u_az
                in_band = (
                    (s_lo <= s_hi + tol) & (np.maximum(z_a, z_b) >= z_lo - tol) & (np.minimum(z_a, z_b) <= z_hi + tol)
                )
                horiz, z_up = r_az * h_az, r_az * u_az
                c_az = None if cmask is None else cmask[ok][has_az]
                far_ok = (r_az > 0.0) & (horiz > max_m + tol)
                clear = in_band & (far_ok | ((r_az == 0.0) & c_az if c_az is not None else False))
                if np.any(clear):
                    np.minimum.at(distances_cm, bins[clear], np.uint16(max_cm + 1))
                z_ok = (z_up >= z_lo - tol) & (z_up <= z_hi + tol)
                ambig_zero = in_band & (r_az == 0.0) & ((~c_az) if c_az is not None else True)
                sub_min = (r_az > 0.0) & z_ok & (horiz < min_m - tol)
                if np.any(suppress := ambig_zero | sub_min):
                    distances_cm[bins[suppress]] = _OBSTACLE_UNKNOWN_CM
                keep = (r_az > 0.0) & z_ok & (horiz >= min_m - tol) & (horiz <= max_m + tol)
                if np.any(keep):
                    cm = np.clip(np.rint(horiz[keep] * 100.0).astype(np.int64), min_cm, max_cm).astype(np.uint16)
                    np.minimum.at(distances_cm, bins[keep], cm)
    return ObstacleDistance(sample_time, distances_cm, min_cm, max_cm, _OBSTACLE_INCREMENT_DEG, 0.0, frame)


# --- Setpoint: the guidance→controller command vocabulary ----------------
#
# Each setpoint travels as the signal `setpoint`, which a guidance writes and a controller reads: a position
# goal as one `wp.vec3`, a reference trajectory as itself on the host, so the builder checks that the two
# agree before the capture. A guidance writes it in place between graph replays, never inside the captured
# region, so the next replay reads it with zero re-capture.


@dataclass(slots=True)
class PositionGoal:
    """A single move-to / hold goal in the world frame, Newton FLU / Z-up. Consumed by the
    state-feedback controllers, policy and pid: the guidance feeds one ``PositionGoal`` at a time and
    sequences a mission by advancing it on arrival; the controller is goal-relative, so each is a
    fresh single-goal problem. ``yaw`` is the optional heading [rad]; ``None`` = don't command yaw.

    The signal ``setpoint`` carries it on the device as one ``wp.vec3`` of the position, since no
    controller reads yaw.
    """

    pos: tuple[float, float, float]
    yaw: float | None = None


@dataclass(slots=True)
class Waypoints:
    """An ordered list of world-frame positions the *controller* holds and advances internally.
    Distinct from a mission the *guidance* sequences with ``PositionGoal``: here the whole path is the
    setpoint.
    """

    points: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass(slots=True)
class ReferenceTrajectory:
    """A full flat-state reference over time, for the acados NMPC: the guidance plans it, ruckig →
    differential-flatness, from waypoints and feeds it to the controller, which tracks it. The
    payload is a queryable reference object, for example the guidance's ``FlatnessReference``, the
    controller samples per horizon node, kept opaque here so core imports no controller backend.
    """

    reference: Any = None


# The neutral union of the setpoint types: a guidance writes one of them, and its controller declares
# the one it reads. Evaluated eagerly, as a real ``types.UnionType``, because the
# ``from __future__`` import only stringifies *annotations*, not this assignment, so it stays a usable
# runtime value: ``isinstance(sp, Setpoint)`` / ``typing.get_args(Setpoint)``.
Setpoint = PositionGoal | Waypoints | ReferenceTrajectory


def as_position_goal(sp) -> PositionGoal:
    """A :class:`PositionGoal` from what a caller passed: the goal itself, or a bare ``(x, y, z)``
    position, so a script can pass plain waypoints.

    Raises:
        TypeError: ``sp`` is neither a ``PositionGoal`` nor three numbers.
    """
    if isinstance(sp, PositionGoal):
        return sp
    arr = np.asarray(sp, dtype=float).reshape(-1)
    if arr.shape[0] != 3:
        raise TypeError(f"expected a PositionGoal or an (x, y, z) position, got {sp!r}")
    return PositionGoal(pos=(float(arr[0]), float(arr[1]), float(arr[2])))
