"""Sensors: Inertial Measurement Unit (IMU), magnetometer, barometer and Global Positioning
System (GPS), all **Warp-native**, each on a site of Newton's model.

A sensor's class takes the model and its site, the label of the site its prim loaded as, then its schema's
attributes as keywords, as Newton's own sensors do. It reads the body it rides, its mount and the body's
center of mass from the model's arrays, and the world's values, gravity, the magnetic field, the pressure
at sea level, the temperature and the geodetic origin, from the model's world attributes, which the scene's
``PhysicsScene`` authors. Nothing samples those per tick.

Each sensor's math is a ``@wp.kernel`` over the live ``newton.State``'s device arrays,
``body_q`` / ``body_qd``, the zero-copy Warp accessors, and its noise is the Warp Random Number
Generator (RNG), ``wp.rand``, so the sensor stages join a CUDA graph and uniform with
the rest of the device step: no host NumPy / ``math`` in the per-tick path. The kernels replicate the
canonical frame math from :mod:`nexus_uav._src.transform` **verbatim**.

Each sensor's :meth:`sample_wp` launches its kernel, which writes the sample, stamped with the tick's sim
time, to the sensor's output signal on the device, with no readback, so it joins a CUDA graph. The kernel
writes a sample only on a tick that the sensor's declared rate makes due, and the check runs on the device
too, so between two samples the signal holds the last one, and its time marks a new one. A reader takes the
sample there: an estimator, or the PX4 controller, which serialises it to MAVLink for its peer in a host
stage.

**Determinism, re-baselined onto the Warp RNG.** Noise comes from ``wp.rand_init(seed, step*16 + axis)``
with a per-sensor seed, which the builder derives from the run's seed and the sensor's prim and passes as
the keyword ``seed``, and the sample's index ``step``, which the sensor counts on the device, so each graph
replay draws fresh noise: an independent, reproducible noise field per sensor, the same bits run to run.
Each sensor draws its own sequence, not one shared ``random.Random`` stream, and a tick with no new sample
draws none.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp
from newton import ShapeFlags

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import BaroSample, GpsSample, ImuSample, MagSample
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import _match_labels, _order_by_world

from .rate import checked_rate, due

STANDARD_GRAVITY = 9.80665  # m/s^2: the g a datasheet states an accelerometer's range in, not the world's gravity


def _validate_site(flags: np.ndarray, shape_body: np.ndarray, index: int, site: str) -> int:
    """Check that shape ``index`` is a site mounted on a rigid body and return its body index."""
    if not flags[index] & ShapeFlags.SITE:
        raise ValueError(f"{site}: the shape with this label is no site; apply the sensor's schema to it")
    body = int(shape_body[index])
    if body < 0:
        raise ValueError(f"{site}: the site sits on no body; put the sensor's prim under the body it rides")
    return body


def site_indices(model, site: str, *, num_envs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Find every copy of the site labelled ``site`` across environments in ``model``.

    Matches exact, prefixed, and same-depth renamed-root shape labels across the model, falling
    back to root-replaced multi-segment mounts only when no direct match exists. Orders matches
    by world index ``0..world_count-1`` when the model carries multi-world metadata.

    Args:
        model: Finalized Newton model.
        site: Prim path of the sensor site in the vehicle Universal Scene Description (USD) stage.
        num_envs: Expected number of environment copies, or ``None`` to accept any positive count.

    Returns:
        Two ``int32`` NumPy arrays of shape ``(num_envs,)``: ``(sites, bodies)``.

    Raises:
        ValueError: No shape matches ``site``, the match count disagrees with ``num_envs``, a
            matched shape isn't a site, a site sits on no rigid body, or a multi-world model does
            not hold one site per world.
    """
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
    labels = [str(label) for label in model.shape_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    matched = _match_labels(labels, site, world_count)
    if not matched:
        raise ValueError(
            f"{site}: no site of the model has this label; a sensor's prim is a geometry prim with the sensor's "
            "schema applied, which Newton loads as a site"
        )
    flags = model.shape_flags.numpy()
    shape_body = model.shape_body.numpy()
    for index in matched:
        _validate_site(flags, shape_body, index, site)
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    if world_count > 1 and body_worlds is not None:
        shape_worlds = np.where(shape_body >= 0, body_worlds[np.maximum(shape_body, 0)], -1)
        matched = _order_by_world(matched, shape_worlds, world_count, site, "site")
    bodies = [int(shape_body[index]) for index in matched]
    if num_envs is not None and len(matched) != num_envs:
        raise ValueError(f"{site}: found {len(matched)} matching sites for num_envs={num_envs}")
    return np.asarray(matched, dtype=np.int32), np.asarray(bodies, dtype=np.int32)


def site_index(model, site: str) -> int:
    """The index of the site of `model` labelled `site`, the path of the prim Newton loaded it from.

    Prefers an exact label match when present, falling back to clone matching via
    :func:`site_indices` for prefixed or renamed-root single-world models.

    Raises:
        ValueError: No shape of the model carries the label, or the shape is no site; the message names
            the label.
    """
    labels = [str(label) for label in model.shape_label]
    for index, label in enumerate(labels):
        if label == site:
            _validate_site(model.shape_flags.numpy(), model.shape_body.numpy(), index, site)
            return index
    sites, _bodies = site_indices(model, site)
    return int(sites[0])


@wp.kernel
def _reset_rate_state(
    env_ids: wp.array(dtype=wp.int32),
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
):
    """Reset rate-decimation state for indexed environments."""
    e = env_ids[wp.tid()]
    start[e] = wp.int64(0)
    taken[e] = 0


@wp.kernel
def _reset_imu_state(
    env_ids: wp.array(dtype=wp.int32),
    prev_lin: wp.array(dtype=wp.vec3),
    prev_ang: wp.array(dtype=wp.vec3),
    prev_t: wp.array(dtype=wp.float64),
):
    """Reset IMU finite-difference velocity history for indexed environments."""
    e = env_ids[wp.tid()]
    prev_lin[e] = wp.vec3(0.0)
    prev_ang[e] = wp.vec3(0.0)
    prev_t[e] = wp.float64(0.0)


class DeviceSensor(Component):
    """A sensor whose work is one device stage, named after the sensor, over ``sample_wp``, batched across
    all ``num_envs`` copies of its site. The stage reads the tick's sim time, the signals ``time`` and
    ``time_ns``, and writes each environment's sample to ``out`` on a due tick.

    Args:
        output: The name of the output signal, such as ``imu``.
        sample: The output's type, a Warp struct whose first field is the sample's time.
        model: Newton's model, which holds the sensor's site and the world's values.
        site: The label of the sensor's site: the path of the prim that declares it.
        rate: How often the sensor gives a new sample, hertz: 0 gives one every tick, as does a rate faster
            than the tick rate.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: The model has no site of that label, the site sits on no body, or the rate is negative;
            the message names the site.
    """

    role = "sensor"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the device sensor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, seed=ctx.seed, num_envs=ctx.num_envs, **attrs)

    def __init__(self, output: str, sample, model, site: str, rate: float = 0.0, *, num_envs: int | None = None):
        sites, bodies = site_indices(model, site, num_envs=num_envs)
        self.num_envs = len(sites)
        device = getattr(model, "device", None)
        self.time = Signal("time", wp.float64, shape=(1,))
        self.time_ns = Signal("time_ns", wp.int64, shape=(1,))
        self.out = Signal(output, sample, shape=(self.num_envs,))
        self.model = model
        self.path = site
        self.site = int(sites[0])
        self.body = int(bodies[0])
        self._sites = wp.array(sites, dtype=wp.int32, device=device)
        self._bodies = wp.array(bodies, dtype=wp.int32, device=device)
        self.rate = checked_rate(rate, site)
        self._start = wp.zeros(self.num_envs, dtype=wp.int64, device=device)  # first sample time per env, ns
        self._taken = wp.zeros(self.num_envs, dtype=int, device=device)  # sample count taken per env

    def _reset_rate_ids(self, ids: wp.array | None) -> None:
        """Reset rate-decimation counters using already normalized and bounds-checked environment indices."""
        if ids is None:
            self._start.zero_()
            self._taken.zero_()
        elif len(ids) > 0:
            wp.launch(
                _reset_rate_state,
                dim=len(ids),
                inputs=(ids,),
                outputs=(self._start, self._taken),
                device=self._taken.device,
            )

    def on_reset(self, env_ids=None) -> None:
        """Reset rate-decimation counters for the indexed environments."""
        ids = as_env_ids(env_ids, device=self._taken.device, num_envs=self.num_envs)
        self._reset_rate_ids(ids)

    def stages(self) -> list[Stage]:
        return [
            Stage(
                self.name,
                "device",
                lambda tick: self.sample_wp(tick.state, tick.t),
                reads=(self.time, self.time_ns),
                writes=(self.out,),
            )
        ]


def _at_body_origin(sensor: DeviceSensor, kind: str) -> None:
    """Fail a sensor that models no mount offset when any environment's site sits off its body's origin.

    Raises:
        ValueError: A site's translation isn't zero; the message names the site.
    """
    transforms = sensor.model.shape_transform.numpy()
    for idx in sensor._sites.numpy():
        mount = tuple(float(x) for x in transforms[int(idx)][:3])
        if any(abs(x) > 1e-6 for x in mount):  # the importer's composed transform carries rounding
            raise ValueError(
                f"{sensor.path}: a {kind} models no mount offset, and this prim sits {mount} from its body's origin; "
                "author it at the origin"
            )


@wp.func
def _env_seed(seed: int, env: int) -> int:
    """Derive a per-environment noise seed using unsigned mixing, preserving ``seed`` bit-exact at env 0."""
    return wp.int32(wp.uint32(seed) ^ (wp.uint32(env) * wp.uint32(2654435761)))


@wp.func
def _noise(seed: int, step: int, axis: int, sigma: float) -> float:
    """Reproducible Gaussian noise for one (sensor seed, sample, axis): ``sigma * N(0,1)``."""
    r = wp.rand_init(seed, step * 16 + axis)
    return sigma * wp.randn(r)


@wp.func
def _due(
    env: int,
    now: wp.int64,
    rate: wp.float64,
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
) -> bool:
    """Whether a sample is due for environment ``env`` at sim time ``now``, in nanoseconds, by every sensor's
    rule, :func:`.rate.due`; a due sample counts toward the next one's due time.

    The first sample's time and the count ``taken`` live on the device per environment, so a graph replay
    counts too, and the count indexes each sample's noise.
    """
    k = taken[env]
    if not due(now - start[env], k, rate):
        return False
    if k == 0:
        start[env] = now
    taken[env] = k + 1
    return True


@wp.func
def _world(body_world: wp.array(dtype=int), body: int) -> int:
    """The world the body is in, which indexes the model's world values; a body in no world reads the first."""
    return wp.max(body_world[body], 0)


@wp.kernel
def imu_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    gravity: wp.array(dtype=wp.vec3),  # the model's gravity, per world
    body_world: wp.array(dtype=int),
    body_com: wp.array(dtype=wp.vec3),  # each body's center of mass, in its axes
    shape_transform: wp.array(dtype=wp.transform),  # each shape's transform in its body's axes
    sites: wp.array(dtype=wp.int32),  # (N,) each env's sensor site shape index
    bodies: wp.array(dtype=wp.int32),  # (N,) each env's body index
    seed: int,
    sigma_acc: float,
    sigma_gyro: float,
    acc_limit: float,  # the accelerometer's full-scale range, m/s^2: each axis reads at most this either way
    prev_lin: wp.array(dtype=wp.vec3),
    prev_ang: wp.array(dtype=wp.vec3),
    prev_t: wp.array(dtype=wp.float64),  # the sim time of the last sample per env
    time: wp.array(dtype=wp.float64),
    time_ns: wp.array(dtype=wp.int64),
    rate: wp.float64,
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
    sample: wp.array(dtype=ImuSample),
):
    env = wp.tid()
    if not _due(env, time_ns[0], rate, start, taken):
        return
    site = sites[env]
    body = bodies[env]
    st = taken[env]
    env_seed = _env_seed(seed, env)
    q = wp.transform_get_rotation(body_q[body])
    vlin = wp.spatial_top(body_qd[body])  # world, at COM
    vang = wp.spatial_bottom(body_qd[body])  # world
    if st == 1:  # the first sample: seed the finite difference so acceleration starts at zero
        prev_lin[env] = vlin
        prev_ang[env] = vang
        prev_t[env] = time[0]
    # The time since the last sample, over which the velocity changed. A sample at the time of the last one
    # reads no acceleration.
    interval = wp.float32(time[0] - prev_t[env])
    acc_com = wp.vec3(0.0)
    alpha = wp.vec3(0.0)
    if interval > 0.0:
        acc_com = (vlin - prev_lin[env]) / interval
        alpha = (vang - prev_ang[env]) / interval
    prev_lin[env] = vlin
    prev_ang[env] = vang
    prev_t[env] = time[0]
    mount = shape_transform[site]
    # lever arm: a_mount = a_com + alpha x r + omega x (omega x r), r = R(q)*r_body
    r_w = wp.quat_rotate(q, wp.transform_get_translation(mount) - body_com[body])
    acc_mount = acc_com + wp.cross(alpha, r_w) + wp.cross(vang, wp.cross(vang, r_w))
    q_sensor = q * wp.transform_get_rotation(mount)  # the mount's axes in the world
    g = gravity[_world(body_world, body)]
    acc_s = wp.quat_rotate_inv(q_sensor, acc_mount - g)  # specific force
    gyro_s = wp.quat_rotate_inv(q_sensor, vang)
    s = ImuSample()
    s.time = time[0]
    # A real part clips its noisy output, so each axis saturates after the noise.
    s.accel = wp.vec3(
        wp.clamp(acc_s[0] + _noise(env_seed, st, 0, sigma_acc), -acc_limit, acc_limit),
        wp.clamp(acc_s[1] + _noise(env_seed, st, 1, sigma_acc), -acc_limit, acc_limit),
        wp.clamp(acc_s[2] + _noise(env_seed, st, 2, sigma_acc), -acc_limit, acc_limit),
    )
    s.gyro = wp.vec3(
        gyro_s[0] + _noise(env_seed, st, 3, sigma_gyro),
        gyro_s[1] + _noise(env_seed, st, 4, sigma_gyro),
        gyro_s[2] + _noise(env_seed, st, 5, sigma_gyro),
    )
    sample[env] = s


@wp.kernel
def mag_kernel(
    body_q: wp.array(dtype=wp.transform),
    magnetic_field: wp.array(dtype=wp.vec3),  # the model's field in the world's axes, per world
    body_world: wp.array(dtype=int),
    shape_transform: wp.array(dtype=wp.transform),  # each shape's transform in its body's axes
    offset: wp.vec3,
    seed: int,
    sigma: wp.vec3,
    sites: wp.array(dtype=wp.int32),  # (N,) each env's sensor site shape index
    bodies: wp.array(dtype=wp.int32),  # (N,) each env's body index
    time: wp.array(dtype=wp.float64),
    time_ns: wp.array(dtype=wp.int64),
    rate: wp.float64,
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
    sample: wp.array(dtype=MagSample),
):
    env = wp.tid()
    if not _due(env, time_ns[0], rate, start, taken):
        return
    site = sites[env]
    body = bodies[env]
    st = taken[env]
    env_seed = _env_seed(seed, env)
    q = wp.transform_get_rotation(body_q[body])
    q_sensor = q * wp.transform_get_rotation(shape_transform[site])  # the mount's axes in the world
    # The field is in the world's axes, X north, Y west, Z up, a PROPER rotation of North East Down;
    # the frame contract lives in ``nexus_uav._src.transform``. The old Y=+E map was a reflection, GH #61.
    mag_s = wp.quat_rotate_inv(q_sensor, magnetic_field[_world(body_world, body)])
    s = MagSample()
    s.time = time[0]
    s.field = wp.vec3(
        mag_s[0] + offset[0] + _noise(env_seed, st, 0, sigma[0]),
        mag_s[1] + offset[1] + _noise(env_seed, st, 1, sigma[1]),
        mag_s[2] + offset[2] + _noise(env_seed, st, 2, sigma[2]),
    )
    sample[env] = s


@wp.kernel
def baro_kernel(
    body_q: wp.array(dtype=wp.transform),
    sea_level_pressure: wp.array(dtype=float),  # the model's pressure at mean sea level, hPa, per world
    temperature: wp.array(dtype=float),  # the model's air temperature, degrees Celsius, per world
    body_world: wp.array(dtype=int),
    seed: int,
    sigma: float,
    bodies: wp.array(dtype=wp.int32),  # (N,) each env's body index
    time: wp.array(dtype=wp.float64),
    time_ns: wp.array(dtype=wp.int64),
    rate: wp.float64,
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
    sample: wp.array(dtype=BaroSample),
):
    env = wp.tid()
    if not _due(env, time_ns[0], rate, start, taken):
        return
    body = bodies[env]
    st = taken[env]
    env_seed = _env_seed(seed, env)
    world = _world(body_world, body)
    alt = wp.transform_get_translation(body_q[body])[2]  # z up in sim
    s = BaroSample()
    s.time = time[0]
    s.pressure = sea_level_pressure[world] * wp.pow(1.0 - 2.25577e-5 * alt, 5.25588) + _noise(env_seed, st, 0, sigma)
    s.altitude = alt + _noise(env_seed, st, 1, sigma)
    s.temperature = temperature[world]
    sample[env] = s


@wp.kernel
def gps_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    geodetic_origin: wp.array(dtype=wp.vec3d),  # the model's origin: latitude, longitude, altitude, per world
    body_world: wp.array(dtype=int),
    bodies: wp.array(dtype=wp.int32),  # (N,) each env's body index
    fix_type: int,
    seed: int,
    report_heading: int,
    heading_noise: float,
    time: wp.array(dtype=wp.float64),
    time_ns: wp.array(dtype=wp.int64),
    rate: wp.float64,
    start: wp.array(dtype=wp.int64),
    taken: wp.array(dtype=int),
    sample: wp.array(dtype=GpsSample),
):
    env = wp.tid()
    if not _due(env, time_ns[0], rate, start, taken):
        return
    body = bodies[env]
    origin = geodetic_origin[_world(body_world, body)]
    ref_lat = origin[0]
    ref_lon = origin[1]
    ref_alt = origin[2]
    p = wp.transform_get_translation(body_q[body])
    v = wp.spatial_top(body_qd[body])  # world linear vel
    # lat/lon/alt in float64: a float32 ``ref_lat (~47.6) + small offset`` would lose ~1e-5 deg,
    # about 1 m, which PX4 then quantizes to degE7, so the geodetic mapping must be double precision.
    # World -> geodetic uses the same axis map as everything else: north = +x, east = -y, down =
    # -z, the frame contract in ``nexus_uav._src.transform``. Position and velocity must share
    # it; when they disagreed, PX4's EKF reset in a loop and east guidance ran away, GH #61.
    metres_per_degree = wp.float64(111000.0)
    inv_lon_scale = wp.float64(1.0) / (metres_per_degree * wp.cos(wp.radians(ref_lat)))
    s = GpsSample()
    s.time = time[0]
    s.lat = ref_lat + wp.float64(p[0]) / metres_per_degree
    s.lon = ref_lon - wp.float64(p[1]) * inv_lon_scale
    s.alt = ref_alt + wp.float64(p[2])
    s.velocity = wp.vec3(v[0], -v[1], -v[2])  # north, east and down: world +y is west
    s.ground_speed = wp.sqrt(v[0] * v[0] + v[1] * v[1])
    s.fix_type = fix_type
    if report_heading != 0:
        # Rotate body +X (nose) to world (X north, Y west, Z up): North East Down (NED) yaw is atan2(-y, x).
        q = wp.transform_get_rotation(body_q[body])
        nose_w = wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
        yaw = wp.atan2(-nose_w[1], nose_w[0])
        if heading_noise > 0.0:
            yaw = yaw + _noise(_env_seed(seed, env), taken[env], 0, heading_noise)
        s.yaw = yaw
        s.yaw_valid = 1
    else:
        s.yaw = wp.nan
        s.yaw_valid = 0
    sample[env] = s


class ImuSensor(DeviceSensor):
    """Accelerometer, which reads specific force, and gyroscope, in the axes of the sensor's site:
    Warp kernel + Warp RNG.

    The mount is the sensor's site on the body it rides: its translation and its rotation in the body's
    axes, from the model. The accelerometer adds the lever arm ``alpha x r + omega x (omega x r)``, where
    ``r`` runs from the body's center of mass to the site, as Newton's ``SensorIMU`` does.

    The accelerometer finite-differences the body's velocity over the sim time since its last sample, so it
    reports the mean acceleration over the sample interval before, half an interval late, on purpose:
    PX4's estimator integrates delta velocity over each sample interval, and the interval's mean is that
    integral over its length. Newton's ``SensorIMU`` reads the solver's acceleration at the tick's end instead.

    Each accelerometer axis saturates at the full-scale range, as a real part does: a ground strike past it
    reads the range's edge with the strike's sign.

    The sensor reports no attitude: the vehicle's true state isn't a sensor reading.

    Args:
        model: Newton's model, which holds the site, the body's center of mass and gravity.
        site: The label of the sensor's site: the path of the prim that declares it.
        seed: The sensor's noise seed, which the builder derives from the run's seed and the prim.
        acc_noise: Standard deviation of the accelerometer's white noise, m/s^2.
        acc_range: The accelerometer's full-scale range, in standard gravity, 9.80665 m/s^2: each axis reads
            at most this either way.
        gyro_noise: Standard deviation of the gyroscope's white noise, rad/s.
        rate: How often the sensor gives a new sample, hertz: 0 gives one every tick, as does a rate faster
            than the tick rate.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: The model has no site of that label, the rate is negative, or the range is zero or less;
            the message names the site.
    """

    name = "imu"  # the instance name, which the builder sets from the prim for a declared sensor

    def __init__(
        self,
        model,
        site: str,
        *,
        seed: int = 0,
        acc_noise: float = 0.02,
        acc_range: float = 16.0,
        gyro_noise: float = 0.02,
        rate: float = 0.0,
        num_envs: int | None = None,
    ):
        super().__init__("imu", ImuSample, model, site, rate, num_envs=num_envs)
        if acc_range <= 0:
            raise ValueError(f"{site}: the accelerometer's range is {acc_range} g; author a range above 0")
        self.seed = int(seed)
        self.acc_noise = float(acc_noise)
        self.acc_range = float(acc_range)
        self.gyro_noise = float(gyro_noise)
        self._acc_limit = self.acc_range * STANDARD_GRAVITY  # the range in m/s^2, which the kernel clamps to
        device = self._bodies.device
        self._prev_lin = wp.zeros(self.num_envs, dtype=wp.vec3, device=device)
        self._prev_ang = wp.zeros(self.num_envs, dtype=wp.vec3, device=device)
        self._prev_t = wp.zeros(self.num_envs, dtype=wp.float64, device=device)  # last sample time per env

    def on_reset(self, env_ids=None) -> None:
        """Reset rate counters and finite-difference velocity history for the indexed environments."""
        ids = as_env_ids(env_ids, device=self._prev_lin.device, num_envs=self.num_envs)
        self._reset_rate_ids(ids)
        if ids is None:
            self._prev_lin.zero_()
            self._prev_ang.zero_()
            self._prev_t.zero_()
        elif len(ids) > 0:
            wp.launch(
                _reset_imu_state,
                dim=len(ids),
                inputs=(ids,),
                outputs=(self._prev_lin, self._prev_ang, self._prev_t),
                device=self._prev_lin.device,
            )

    def sample_wp(self, state, t) -> None:
        """Launch the IMU kernel into the sample signal's buffer across all ``num_envs`` copies, with no
        host readback, so it joins a captured graph.
        """
        wp.launch(
            imu_kernel,
            dim=self.num_envs,
            inputs=(
                state.body_q,
                state.body_qd,
                self.model.gravity,
                self.model.body_world,
                self.model.body_com,
                self.model.shape_transform,
                self._sites,
                self._bodies,
                self.seed,
                self.acc_noise,
                self.gyro_noise,
                self._acc_limit,
                self._prev_lin,
                self._prev_ang,
                self._prev_t,
                self.time.buffer,
                self.time_ns.buffer,
                self.rate,
                self._start,
                self._taken,
            ),
            outputs=(self.out.buffer,),
            device=self._bodies.device,
        )


class MagSensor(DeviceSensor):
    """Magnetometer at the origin of the body it rides: the model's magnetic field in the axes of
    the sensor's site, with an offset and white noise.

    The mount rotation comes from the sensor's site on the body it rides, as :class:`ImuSensor`
    reads it; a non-zero translation still fails the build.

    Args:
        model: Newton's model, which holds the site and the field.
        site: The label of the sensor's site: the path of the prim that declares it.
        seed: The sensor's noise seed.
        offset: A constant offset on each sensor axis, gauss.
        noise: Standard deviation of the white noise on each sensor axis, gauss. The default,
            0.02/0.02/0.03, is the bridge value, about ten times a real magnetometer's, and against PX4's
            strict per-sample World Magnetic Model (WMM) strength check it trips the "magnetic interference"
            check now and then, so the shipped vehicles author a lower sigma.
        rate: How often the sensor gives a new sample, hertz.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: The model has no site of that label, the site sits off its body's origin, or the rate is
            negative; the message names the site.
    """

    name = "mag"

    def __init__(
        self,
        model,
        site: str,
        *,
        seed: int = 0,
        offset=(0.0, 0.0, 0.0),
        noise=(0.02, 0.02, 0.03),
        rate: float = 0.0,
        num_envs: int | None = None,
    ):
        super().__init__("mag", MagSample, model, site, rate, num_envs=num_envs)
        _at_body_origin(self, "magnetometer")
        self.seed = int(seed)
        self.offset = tuple(float(x) for x in offset)
        self.noise = tuple(float(x) for x in noise)
        self._offset = wp.vec3(*self.offset)
        self._sigma = wp.vec3(*self.noise)

    def sample_wp(self, state, t) -> None:
        wp.launch(
            mag_kernel,
            dim=self.num_envs,
            inputs=(
                state.body_q,
                self.model.nexus.magnetic_field,
                self.model.body_world,
                self.model.shape_transform,
                self._offset,
                self.seed,
                self._sigma,
                self._sites,
                self._bodies,
                self.time.buffer,
                self.time_ns.buffer,
                self.rate,
                self._start,
                self._taken,
            ),
            outputs=(self.out.buffer,),
            device=self._bodies.device,
        )


class BaroSensor(DeviceSensor):
    """Barometer at the origin of the body it rides: the model's pressure at sea level brought to the body's
    altitude through the standard atmosphere, with white noise, and the model's temperature.

    Args:
        model: Newton's model, which holds the site, the pressure at sea level and the temperature.
        site: The label of the sensor's site: the path of the prim that declares it.
        seed: The sensor's noise seed.
        noise: Standard deviation of the white noise on the pressure, hPa, and on the altitude, metres.
        rate: How often the sensor gives a new sample, hertz.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: The model has no site of that label, the site sits off its body's origin, or the rate is
            negative; the message names the site.
    """

    name = "baro"

    def __init__(
        self,
        model,
        site: str,
        *,
        seed: int = 0,
        noise: float = 0.02,
        rate: float = 0.0,
        num_envs: int | None = None,
    ):
        super().__init__("baro", BaroSample, model, site, rate, num_envs=num_envs)
        _at_body_origin(self, "barometer")
        self.seed = int(seed)
        self.noise = float(noise)

    def sample_wp(self, state, t) -> None:
        wp.launch(
            baro_kernel,
            dim=self.num_envs,
            inputs=(
                state.body_q,
                self.model.nexus.sea_level_pressure,
                self.model.nexus.temperature,
                self.model.body_world,
                self.seed,
                self.noise,
                self._bodies,
                self.time.buffer,
                self.time_ns.buffer,
                self.rate,
                self._start,
                self._taken,
            ),
            outputs=(self.out.buffer,),
            device=self._bodies.device,
        )


class GpsSensor(DeviceSensor):
    """GPS receiver at the origin of the body it rides: the body's position and velocity from the model's
    geodetic origin, where the world's origin sits on Earth, plus optional moving-baseline heading.

    Args:
        model: Newton's model, which holds the site and the origin.
        site: The label of the sensor's site: the path of the prim that declares it.
        seed: The sensor's noise seed, drawn on when ``report_heading`` and ``heading_noise`` are active.
        fix_type: The fix the receiver reports, a MAVLink ``GPS_FIX_TYPE`` value: 3 is a 3D fix.
        rate: How often the sensor gives a new sample, hertz.
        report_heading: Whether to report North East Down (NED) moving-baseline heading in ``GpsSample.yaw``.
            When ``False``, ``yaw`` is ``NaN``.
        heading_noise: Standard deviation of Gaussian white noise added to ``yaw``, radians.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.

    Raises:
        ValueError: The model has no site of that label, the site sits off its body's origin, ``rate`` is
            negative, ``report_heading`` isn't a boolean, or ``heading_noise`` is negative or non-finite;
            the message names the site.
    """

    name = "gps"

    def __init__(
        self,
        model,
        site: str,
        *,
        seed: int = 0,
        fix_type: int = 3,
        rate: float = 0.0,
        report_heading: bool = False,
        heading_noise: float = 0.0,
        num_envs: int | None = None,
    ):
        super().__init__("gps", GpsSample, model, site, rate, num_envs=num_envs)
        _at_body_origin(self, "GPS receiver")
        if not isinstance(report_heading, bool):
            raise ValueError(f"{site}: report_heading must be a bool, got {report_heading!r}")
        if (
            isinstance(heading_noise, bool)
            or not isinstance(heading_noise, (int, float))
            or not math.isfinite(float(heading_noise))
            or float(heading_noise) < 0.0
        ):
            raise ValueError(f"{site}: heading_noise must be finite and non-negative, got {heading_noise!r}")
        self.seed = int(seed)
        self.fix_type = int(fix_type)
        self.report_heading = report_heading
        self.heading_noise = float(heading_noise)

    def sample_wp(self, state, t) -> None:
        wp.launch(
            gps_kernel,
            dim=self.num_envs,
            inputs=(
                state.body_q,
                state.body_qd,
                self.model.nexus.geodetic_origin,
                self.model.body_world,
                self._bodies,
                self.fix_type,
                self.seed,
                1 if self.report_heading else 0,
                self.heading_noise,
                self.time.buffer,
                self.time_ns.buffer,
                self.rate,
                self._start,
                self._taken,
            ),
            outputs=(self.out.buffer,),
            device=self._bodies.device,
        )
