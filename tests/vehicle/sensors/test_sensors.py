"""Warp-native sensors: math parity compared to the canonical ``transform`` oracle with noise
off, and run-to-run determinism on the Warp random number generator, the per-sensor
noise field.
"""

import math

import numpy as np
import pytest

pytest.importorskip("warp")
import warp as wp

# the canonical host reference / oracle
from nexus_uav._src import transform
from nexus_uav._src.core.schema import SimTime
from nexus_uav._src.core.seedtree import SeedTree
from nexus_uav._src.vehicle.sensors import BaroSensor, GpsSensor, ImuSensor, MagSensor
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")


class _WarpView:
    """Minimal state stand-in exposing body_q/body_qd for one body."""

    def __init__(self, pos, quat_xyzw, lin, ang):
        bq = np.array([[*pos, *quat_xyzw]], dtype=np.float32)
        bqd = np.array([[*lin, *ang]], dtype=np.float32)
        self.body_q = wp.array(bq, dtype=wp.transform)
        self.body_qd = wp.array(bqd, dtype=wp.spatial_vector)


# a non-trivial, normalized attitude so the world<->body rotation is actually exercised
_Q = list(np.array([0.1, -0.2, 0.3, 0.9], dtype=np.float64) / np.linalg.norm([0.1, -0.2, 0.3, 0.9]))
# The world's values every sensor here takes: gravity along world -Z, a field in North East Down (NED) gauss.
_GRAVITY_WORLD = (0.0, 0.0, -9.81)
_MAG_NED = sv.FIELD_NED
_SEED = SeedTree(42).seed_for("sensor")


def _on(body: int = 0, **world) -> tuple:
    """The model each sensor here takes, with the world's values `world` set by hand, and the label of
    the site on body `body`: ``cls(*_on(), ...)``.
    """
    model, sites = sv.model(bodies=body + 1, **world)
    return model, sites[body]


def _sample(sensor, view, t: SimTime | None = None):
    """What `sensor`, wired, writes to its output signal when it samples the state `view` at sim time `t`, the
    start by default: the signal `time` holds `t` when it samples.
    """
    if t is not None:
        sensor.time.write([t.sim_time])
    sensor.sample_wp(view, t or SimTime(0, 0))
    return sensor.out.read()


def test_imu_gyro_parity():
    view = _WarpView((0.0, 0.0, 1.0), _Q, (0.0, 0.0, 0.0), (0.3, -0.4, 0.5))
    sample = _sample(sv.wired(ImuSensor(*_on(), seed=_SEED, acc_noise=0.0, gyro_noise=0.0)), view)
    q = transform.quat_from_xyzw(_Q)
    gyro_ref = transform.world_to_body(q, (0.3, -0.4, 0.5))
    np.testing.assert_allclose(sample.gyro, gyro_ref, atol=1e-5)


def test_imu_accel_finite_diff_parity():
    s = sv.wired(ImuSensor(*_on(), seed=_SEED, acc_noise=0.0, gyro_noise=0.0))
    v1, v2 = (0.0, 0.0, 0.0), (0.04, -0.02, 0.06)  # velocity change over one tick
    _sample(s, _WarpView((0, 0, 1), _Q, v1, (0.3, -0.4, 0.5)))  # first: accel 0
    sample = _sample(s, _WarpView((0, 0, 1), _Q, v2, (0.3, -0.4, 0.5)), SimTime(4_000_000, 1))
    q = transform.quat_from_xyzw(_Q)
    acc_com = (np.array(v2) - np.array(v1)) / 0.004
    grav_b = transform.world_to_body(q, _GRAVITY_WORLD)
    acc_b = transform.world_to_body(q, acc_com)  # zero mount -> no lever arm
    ref = [acc_b[i] - grav_b[i] for i in range(3)]
    np.testing.assert_allclose(sample.accel, ref, atol=1e-4)


def test_an_imu_with_no_declared_range_reads_16_g_past_either_edge_and_its_other_axes_as_before():
    """An Inertial Measurement Unit (IMU) axis past either edge of its range reads that edge, ±16 g in standard gravity, ±156.906 m/s², when its prim declares no range, and its other axes read what they read today.

    Given an IMU with no declared range on a level body whose x velocity drops and z velocity rises 2.2 m/s
    between two 4 ms samples, when it samples, then x reads −16 × 9.80665 m/s², z reads +16 × 9.80665 m/s²,
    and y reads 0, as an IMU with no range reads it.
    """
    s = sv.wired(ImuSensor(*_on(), seed=_SEED, acc_noise=0.0, gyro_noise=0.0))
    level, still = (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
    _sample(s, _WarpView((0, 0, 1), level, still, still))  # first: seeds the earlier velocity
    sample = _sample(s, _WarpView((0, 0, 1), level, (-2.2, 0.0, 2.2), still), SimTime(4_000_000, 1))

    np.testing.assert_allclose(sample.accel, [-156.9064, 0.0, 156.9064], atol=1e-3)


def test_mag_parity():
    view = _WarpView((0, 0, 1), _Q, (0, 0, 0), (0, 0, 0))
    sample = _sample(sv.wired(MagSensor(*_on(), seed=_SEED, offset=(0.01, -0.02, 0.0), noise=(0.0, 0.0, 0.0))), view)
    q = transform.quat_from_xyzw(_Q)
    mag_b = transform.world_to_body(q, transform.mag_ned_to_world(_MAG_NED))
    ref = [mag_b[0] + 0.01, mag_b[1] - 0.02, mag_b[2] + 0.0]
    np.testing.assert_allclose(sample.field, ref, atol=1e-5)


def test_baro_and_gps_parity():
    pos = (12.0, -7.0, 30.0)
    view = _WarpView(pos, _Q, (1.5, -0.5, 0.2), (0, 0, 0))
    baro = _sample(sv.wired(BaroSensor(*_on(), seed=_SEED, noise=0.0)), view)
    gps = _sample(sv.wired(GpsSensor(*_on(), seed=_SEED)), view)
    assert float(baro.pressure) == pytest.approx(1013.25 * (1 - 2.25577e-5 * 30.0) ** 5.25588, abs=1e-3)
    assert float(baro.altitude) == pytest.approx(30.0, abs=1e-4)
    lat, lon, alt = transform.gps_from_local(47.6, -122.3, 5.0, pos)
    assert (float(gps.lat), float(gps.lon), float(gps.alt)) == pytest.approx((lat, lon, alt), abs=1e-6)
    # world -> North East Down (NED): ve = -vy, vd = -vz
    assert [float(v) for v in gps.velocity] == pytest.approx((1.5, 0.5, -0.2))
    assert float(gps.ground_speed) == pytest.approx(math.hypot(1.5, -0.5), abs=1e-5)


def test_world_to_ned_is_a_proper_rotation():
    """The NED basis images recovered *from* the sensors must obey n x e = d.

    Read out of the Global Positioning System (GPS) position map, cross-checked against the GPS
    velocity map and the magnetometer, so a sign flip in any single one of the three breaks this,
    see GH #61.
    """
    ref_lat, ref_lon, ref_alt = 47.6, -122.3, 5.0
    inv_lon_scale = 1.0 / (111000.0 * math.cos(math.radians(ref_lat)))

    def gps_at(pos, vel=(0.0, 0.0, 0.0)):
        return _sample(sv.wired(GpsSensor(*_on(), seed=_SEED)), _WarpView(pos, (0.0, 0.0, 0.0, 1.0), vel, (0, 0, 0)))

    # The world offset that moves one metre along each NED axis, read out of the position map.
    assert float(gps_at((1.0, 0.0, 0.0)).lat) == pytest.approx(ref_lat + 1.0 / 111000.0, abs=1e-12)  # n = +x
    assert float(gps_at((0.0, -1.0, 0.0)).lon) == pytest.approx(ref_lon + inv_lon_scale, abs=1e-12)  # e = -y
    assert float(gps_at((0.0, 0.0, -1.0)).alt) == pytest.approx(ref_alt - 1.0, abs=1e-9)  # d = -z
    n_world, e_world, d_world = (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)

    # The velocity map's east axis must be the position map's, or the Extended Kalman Filter (EKF) gets
    # GPS position and GPS velocity disagreeing in sign: the #61 runaway.
    assert float(gps_at((0.0, 0.0, 0.0), vel=e_world).velocity[1]) == pytest.approx(1.0, abs=1e-9)

    # The mag map's basis images, read out of the magnetometer at identity attitude.
    for ned, want in ((n_world, n_world), ((0.0, 1.0, 0.0), e_world), ((0.0, 0.0, 1.0), d_world)):
        mag = sv.wired(MagSensor(*_on(field_ned=ned), seed=_SEED, noise=(0.0, 0.0, 0.0)))
        sample = _sample(mag, _WarpView((0, 0, 1), (0.0, 0.0, 0.0, 1.0), (0, 0, 0), (0, 0, 0)))
        np.testing.assert_allclose(sample.field, want, atol=1e-6)

    np.testing.assert_allclose(np.cross(n_world, e_world), d_world, atol=1e-12)


def test_a_magnetometer_barometer_and_gps_read_the_body_their_site_sits_on():
    """A magnetometer, a barometer and a GPS receiver read the body their site sits on, not body 0.

    Given two bodies, the first at the origin and level, the second 30 m up and yawed 90 degrees, and each
    sensor built on the second body's site, when sampled, then the barometer and the receiver report 30 m,
    and the magnetometer the field in the second body's axes.
    """
    s2 = math.sqrt(2.0) / 2.0
    view = _WarpView((0, 0, 0), (0.0, 0.0, 0.0, 1.0), (0, 0, 0), (0, 0, 0))
    view.body_q = wp.array(
        np.array([[0, 0, 0, 0, 0, 0, 1], [0, 0, 30, 0, 0, s2, s2]], dtype=np.float32), dtype=wp.transform
    )
    view.body_qd = wp.array(np.zeros((2, 6), dtype=np.float32), dtype=wp.spatial_vector)
    mag, baro, gps = (
        _sample(sensor, view)
        for sensor in (
            sv.wired(MagSensor(*_on(body=1), seed=_SEED, noise=(0.0, 0.0, 0.0))),
            sv.wired(BaroSensor(*_on(body=1), seed=_SEED, noise=0.0)),
            sv.wired(GpsSensor(*_on(body=1), seed=_SEED)),
        )
    )

    # The field in body 1's axes, as in the known-attitude case that follows: (-0.05, -0.21, -0.43).
    np.testing.assert_allclose(
        [float(baro.altitude), float(gps.alt), *mag.field], [30.0, 35.0, -0.05, -0.21, -0.43], atol=1e-5
    )


def test_a_barometer_whose_site_sits_off_its_bodys_origin_fails_and_names_the_site():
    """A sensor that models no mount offset fails when its site sits off its body's origin, and names the site."""
    model, site = _on(mount=(0.1, 0.0, 0.0))

    with pytest.raises(ValueError, match=site):
        BaroSensor(model, site)


@pytest.mark.parametrize("cls", [ImuSensor, MagSensor, BaroSensor, GpsSensor])
def test_an_analytic_sensor_whose_rate_is_negative_fails_and_names_the_site(cls):
    """An analytic sensor whose declared rate is negative fails, and names the site."""
    model, site = _on()

    with pytest.raises(ValueError, match=site):
        cls(model, site, rate=-1.0)


@pytest.mark.parametrize("cls", [ImuSensor, MagSensor, BaroSensor, GpsSensor])
def test_an_analytic_sensor_on_a_label_that_is_no_site_of_the_model_fails_and_names_it(cls):
    """An analytic sensor built on a label no site of the model carries fails, and names the label.

    Given a one-body model with one site, when a sensor takes the label of a prim the model never loaded,
    then it fails and the message names that label.
    """
    model, _ = _on()

    with pytest.raises(ValueError, match="/vehicle/body/Nowhere"):
        cls(model, "/vehicle/body/Nowhere")


def test_mag_known_attitude():
    """One hand-computed case, no oracle: 90° about world +z, so the map can't drift with it."""
    s2 = math.sqrt(2.0) / 2.0
    view = _WarpView((0, 0, 1), (0.0, 0.0, s2, s2), (0, 0, 0), (0, 0, 0))  # yaw 90° about +z
    sample = _sample(sv.wired(MagSensor(*_on(), seed=_SEED, noise=(0.0, 0.0, 0.0))), view)
    # mag_ned (0.21, 0.05, 0.43) -> world (n, -e, -d) = (0.21, -0.05, -0.43); R(q)^-1 maps
    # (x, y, z) -> (y, -x, z), giving body (-0.05, -0.21, -0.43).
    np.testing.assert_allclose(sample.field, [-0.05, -0.21, -0.43], atol=1e-6)


def test_mag_rotated_mount_known_cases():
    """A magnetometer on a rotated mount reports the field in the mount's axes, hand-computed.

    Given a level body and the default world field (0.21, -0.05, -0.43), when a 90-degree yaw about
    +z or a 180-degree roll about +x rotates the magnetometer site, it reports (-0.05, -0.21, -0.43)
    or (0.21, 0.05, 0.43), while an unrotated mount reports the world field unchanged.
    """
    s2 = math.sqrt(2.0) / 2.0
    level = _WarpView((0, 0, 1), (0.0, 0.0, 0.0, 1.0), (0, 0, 0), (0, 0, 0))
    for rotation, expected in (
        ((0.0, 0.0, 0.0, 1.0), [0.21, -0.05, -0.43]),
        ((0.0, 0.0, s2, s2), [-0.05, -0.21, -0.43]),
        ((1.0, 0.0, 0.0, 0.0), [0.21, 0.05, 0.43]),
    ):
        sample = _sample(sv.wired(MagSensor(*_on(rotation=rotation), seed=_SEED, noise=(0.0, 0.0, 0.0))), level)
        np.testing.assert_allclose(sample.field, expected, atol=1e-6)


@pytest.mark.parametrize(
    ("body_q", "mount_q"),
    [
        (_Q, (0.0, 0.0, 0.0, 1.0)),
        (_Q, (0.0, 0.0, math.sqrt(2.0) / 2.0, math.sqrt(2.0) / 2.0)),
        (_Q, (1.0, 0.0, 0.0, 0.0)),
        (
            (0.0, math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0))),
            tuple(
                (np.array([-0.3, 0.5, -0.2, 0.8], dtype=np.float64) / np.linalg.norm([-0.3, 0.5, -0.2, 0.8])).tolist()
            ),
        ),
    ],
)
def test_mag_rotated_mount_matches_sensor_from_body_from_world(body_q, mount_q):
    """A magnetometer on any body attitude and mount rotation matches R_sensor_from_body @ R_body_from_world @ B_world."""
    offset = (0.01, -0.02, 0.03)
    view = _WarpView((0, 0, 1), body_q, (0, 0, 0), (0, 0, 0))
    sensor = sv.wired(MagSensor(*_on(rotation=mount_q), seed=_SEED, offset=offset, noise=(0.0, 0.0, 0.0)))
    sample = _sample(sensor, view)

    b_world = transform.mag_ned_to_world(_MAG_NED)
    b_body = transform.world_to_body(transform.quat_from_xyzw(body_q), b_world)
    b_sensor = transform.world_to_body(transform.quat_from_xyzw(mount_q), b_body)
    expected = [b_sensor[i] + offset[i] for i in range(3)]
    np.testing.assert_allclose(sample.field, expected, atol=1e-5)


def test_mag_rotated_mount_batched_across_envs_and_usd(tmp_path):
    """Batched magnetometers honor each environment's Universal Scene Description (USD) mount rotation and body attitude."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from nexus_uav._src.core import TickEngine
    from nexus_uav._src.core.clock import Clock
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
    from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs

    num_envs = 3
    mount_ops = (
        "float3 nexus:noise = (0, 0, 0)\n"
        "float xformOp:rotateZ = 90\n"
        "float xformOp:rotateX = 180\n"
        'uniform token[] xformOpOrder = ["xformOp:rotateZ", "xformOp:rotateX"]'
    )
    vehicle_path = sv.vehicle(tmp_path, sv.prim("mag", "NexusMagAPI", mount_ops))
    cfg = {
        "physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}},
        "scene_usd_path": sv.SCENE,
    }
    physics = NewtonPhysics(
        vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
        cfg=cfg,
        num_envs=num_envs,
        env_spacing=(5.0, 5.0, 0.0),
    )
    (mag,) = build_sensors(
        sensor_specs(vehicle_path),
        usd_path=vehicle_path,
        build_ctx=BuildContext(model=physics.model, num_envs=num_envs),
    )
    assert isinstance(mag, MagSensor) and mag.num_envs == num_envs

    # Give each environment a distinct body attitude and step once via TickEngine (with capture()).
    body_quats = [
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, math.sqrt(2.0) / 2.0, math.sqrt(2.0) / 2.0),
        tuple(_Q),
    ]
    engine = TickEngine(clock=Clock(0.004), physics=physics, sensors=[mag], num_envs=num_envs)
    engine.build()
    engine.run_start()
    engine.capture()

    state = physics.current_state
    bq = state.body_q.numpy().copy()
    bodies = mag._bodies.numpy()
    sites = mag._sites.numpy()
    for e, q_xyzw in enumerate(body_quats):
        bq[int(bodies[e]), 3:7] = q_xyzw
    state.body_q.assign(bq)

    mag.time.write([0.004])
    mag.time_ns.write([4_000_000])
    mag.sample_wp(state, SimTime(4_000_000, 1))
    samples = mag.out.read()

    shape_xforms = physics.model.shape_transform.numpy()
    fields_w = physics.model.nexus.magnetic_field.numpy()
    body_worlds = physics.model.body_world.numpy()
    for e, q_xyzw in enumerate(body_quats):
        world_idx = max(int(body_worlds[int(bodies[e])]), 0)
        b_world = tuple(float(v) for v in fields_w[world_idx])
        mount_q_xyzw = tuple(float(v) for v in shape_xforms[int(sites[e]), 3:7])
        b_body = transform.world_to_body(transform.quat_from_xyzw(q_xyzw), b_world)
        b_sensor = transform.world_to_body(transform.quat_from_xyzw(mount_q_xyzw), b_body)
        np.testing.assert_allclose(samples[e].field, b_sensor, atol=1e-5)

    # Also verify a live captured engine step produces matching rotated output for every env.
    assert engine.step_once().answered is True
    stepped = mag.out.read()
    bq_after = physics.current_state.body_q.numpy()
    for e in range(num_envs):
        world_idx = max(int(body_worlds[int(bodies[e])]), 0)
        b_world = tuple(float(v) for v in fields_w[world_idx])
        body_q_after = tuple(float(v) for v in bq_after[int(bodies[e]), 3:7])
        mount_q_xyzw = tuple(float(v) for v in shape_xforms[int(sites[e]), 3:7])
        b_body = transform.world_to_body(transform.quat_from_xyzw(body_q_after), b_world)
        b_sensor = transform.world_to_body(transform.quat_from_xyzw(mount_q_xyzw), b_body)
        np.testing.assert_allclose(stepped[e].field, b_sensor, atol=1e-5)


def test_mag_rotated_mount_with_nonzero_translation_still_fails():
    """A magnetometer with a mount translation still fails the build even when rotated."""
    s2 = math.sqrt(2.0) / 2.0
    model, site = _on(mount=(0.1, 0.0, 0.0), rotation=(0.0, 0.0, s2, s2))
    with pytest.raises(ValueError, match=site):
        MagSensor(model, site)


def test_seed_for_is_deterministic_and_named():
    a, b = SeedTree(42), SeedTree(42)
    assert a.seed_for("imu") == b.seed_for("imu")  # reproducible across runs
    assert a.seed_for("imu") != a.seed_for("mag")  # independent per consumer
    assert SeedTree(7).seed_for("imu") != SeedTree(8).seed_for("imu")  # depends on root seed


def test_imu_noise_is_run_to_run_bit_identical():
    view = _WarpView((0, 0, 1), _Q, (0.04, 0.0, 0.0), (0.3, -0.4, 0.5))

    def run():
        s = sv.wired(ImuSensor(*_on(), seed=_SEED))  # default noise on
        _sample(s, view)
        sample = _sample(s, view, SimTime(4_000_000, 1))
        return (*np.asarray(sample.accel).tolist(), *np.asarray(sample.gyro).tolist())

    assert run() == run()  # same seed + step -> bit-for-bit the same Warp noise


@pytest.mark.parametrize("cls", [ImuSensor, MagSensor, BaroSensor, GpsSensor])
def test_each_analytic_sensors_sample_carries_the_sim_time_the_signal_time_holds(cls):
    """Each analytic sensor's sample carries the sim time the signal `time` holds when it samples.

    Given an Inertial Measurement Unit (IMU), a magnetometer, a barometer or a Global Positioning System (GPS)
    receiver, wired alone with the tick's sim time at 1.25 s, when it samples a body at rest, then its sample's
    time is 1.25 s.
    """
    view = _WarpView((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sensor = sv.wired(cls(*_on(), seed=_SEED), time=1.25)
    sensor.sample_wp(view, SimTime(1_250_000_000, 0))

    assert float(sensor.out.read().time) == 1.25


def _sample_times(sensor, view, ticks: int) -> list[float]:
    """The time of the sample `sensor`, wired, holds on each of `ticks` ticks of 4 ms from 0 s, as it samples `view`
    on each. The tick's time is the tick count times 4 ms, in whole nanoseconds, as the device clock keeps it.
    """
    held = []
    for tick in range(ticks):
        now = tick * 4_000_000 / 1e9
        sensor.time_ns.write([tick * 4_000_000])
        sensor.time.write([now])
        sensor.sample_wp(view, SimTime(tick * 4_000_000, tick))
        held.append(float(sensor.out.read().time))
    return held


@pytest.mark.parametrize("cls", [ImuSensor, MagSensor, BaroSensor, GpsSensor])
def test_each_analytic_sensor_at_a_declared_rate_samples_only_on_its_due_ticks(cls):
    """Each analytic sensor at a declared rate takes a sample only on a due tick, and its signal holds it until the next.

    Given an IMU, a magnetometer, a barometer or a GPS receiver at 50 Hz, wired alone, when it samples a body at
    rest on ten 4 ms ticks from 0 s, then its signal holds the sample of 0 s on the first five ticks and the sample
    of 0.02 s on the other five.
    """
    view = _WarpView((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    held = _sample_times(sv.wired(cls(*_on(), seed=_SEED, rate=50.0)), view, 10)

    assert held == pytest.approx([0.0] * 5 + [0.02] * 5, abs=1e-12)


def test_a_sensor_whose_rate_divides_the_tick_rate_samples_every_nth_tick():
    """A sensor whose rate divides the tick rate samples every n-th tick.

    Given a barometer at 50 Hz, wired alone, when it samples a body at rest on 2000 ticks of 4 ms, 8 s, then it
    takes a new sample on every fifth tick and on no other.
    """
    view = _WarpView((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    held = _sample_times(sv.wired(BaroSensor(*_on(), seed=_SEED, rate=50.0)), view, 2000)

    new = [tick for tick in range(len(held)) if tick == 0 or held[tick] != held[tick - 1]]
    assert new == list(range(0, 2000, 5))


def test_an_imu_slower_than_the_tick_differences_the_velocity_over_the_time_since_its_last_sample():
    """An IMU slower than the tick finite-differences the velocity over the time since its last sample.

    Given an IMU at 125 Hz with no noise, wired alone, on a level body that falls from rest, when it samples on
    three 4 ms ticks, then its sample on the third reads zero specific force: the velocity change of two ticks
    over the time of two ticks.
    """
    sensor = sv.wired(ImuSensor(*_on(), seed=_SEED, acc_noise=0.0, gyro_noise=0.0, rate=125.0))
    for tick in range(3):
        fall = (0.0, 0.0, _GRAVITY_WORLD[2] * 0.004 * tick)  # the velocity after `tick` ticks of free fall
        sensor.time_ns.write([tick * 4_000_000])
        sensor.time.write([0.004 * tick])
        sample = _sample(
            sensor, _WarpView((0, 0, 1), (0.0, 0.0, 0.0, 1.0), fall, (0, 0, 0)), SimTime(4_000_000 * tick, tick)
        )

    np.testing.assert_allclose(sample.accel, [0.0, 0.0, 0.0], atol=1e-4)


def test_mag_sample_docstring_describes_mount_axes():
    """``MagSample`` documents that its reading sits in mount axes, matching ``ImuSample``."""
    from nexus_uav._src.core.schema import MagSample

    doc = MagSample.__doc__ or ""
    assert "axes of its mount" in doc and "unturned" in doc


def _ned_body_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """World-frame ``body_q`` quaternion ``(x, y, z, w)`` for a Forward Right Down (FRD) body."""
    r, p, y = (math.radians(a) for a in (roll_deg, pitch_deg, yaw_deg))
    q = (
        wp.quat(1.0, 0.0, 0.0, 0.0)
        * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), y)
        * wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), p)
        * wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), r)
    )
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def test_gps_heading_default_nan_and_cardinal_ned_angles():
    """``GpsSensor`` writes ``NaN`` by default and exact NED heading when ``report_heading=True``."""
    level_n = _WarpView((0.0, 0.0, 1.0), _ned_body_quat(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert math.isnan(float(_sample(sv.wired(GpsSensor(*_on(), seed=_SEED)), level_n).yaw))

    cases = ((0.0, 0.0, 0.0), (0.0, 0.0, 90.0), (0.0, 0.0, 180.0), (0.0, 0.0, 270.0), (20.0, -15.0, 135.0))
    for roll, pitch, yaw_deg in cases:
        view = _WarpView((0.0, 0.0, 1.0), _ned_body_quat(roll, pitch, yaw_deg), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        sensor = sv.wired(GpsSensor(*_on(), seed=_SEED, report_heading=True))
        assert math.degrees(float(_sample(sensor, view).yaw)) % 360.0 == pytest.approx(yaw_deg % 360.0, abs=1e-3)


def test_gps_heading_noise_distribution_and_validation():
    """``GpsSensor`` heading noise is zero-mean Gaussian, deterministic per seed, and validates arguments."""
    sigma = 0.05
    view = _WarpView((0.0, 0.0, 1.0), _ned_body_quat(0.0, 0.0, 90.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    s1 = sv.wired(GpsSensor(*_on(), seed=_SEED, report_heading=True, heading_noise=sigma))
    s2 = sv.wired(GpsSensor(*_on(), seed=_SEED, report_heading=True, heading_noise=sigma))
    d1 = [float(_sample(s1, view, SimTime(k * 4_000_000, k)).yaw) for k in range(400)]
    d2 = [float(_sample(s2, view, SimTime(k * 4_000_000, k)).yaw) for k in range(400)]
    assert d1 == d2 and float(np.mean(d1)) == pytest.approx(math.pi / 2.0, abs=0.015)
    assert float(np.std(d1)) == pytest.approx(sigma, abs=0.01)

    model, site = _on()
    bad_args = (
        {"report_heading": 1},
        {"heading_noise": -0.01},
        {"heading_noise": math.nan},
        {"heading_noise": math.inf},
        {"heading_noise": True},
    )
    for bad in bad_args:
        with pytest.raises(ValueError, match=site):
            GpsSensor(model, site, **bad)
