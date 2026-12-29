"""A vehicle declares each analytic sensor with one applied schema on its mount prim, and the build makes it.

Real builds on the Warp CPU backend of the local fixture vehicle in ``tests/usd/sensor_vehicle.py``,
with the sensor prims a test adds and, where a test reads what a sensor wrote, a stand-in estimator that
keeps what each signal it reads holds. Skipped without newton or pxr.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import warp as wp

from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.schema import BaroSample, GpsSample, ImuSample, MagSample, SimTime
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")

ROOT = Path(__file__).resolve().parents[2]
STAND_IN = ROOT / "tests" / "usd" / "stand_in"

ZURICH = (47.3769, 8.5417, 408.0)
# The World Magnetic Model (WMM) field as a North East Down (NED) vector in gauss, from PX4's coarse
# table: Zurich declination 2.6°, inclination 63.2°, strength 0.481; Woodinville, the default origin, declination
# 15.5°, inclination 69.4°, strength 0.539. The
# vehicle rests level with its nose north, so its Forward Right Down (FRD) body axes are the NED axes.
ZURICH_NED = (0.216, 0.010, 0.429)
WOODINVILLE_NED = (0.182, 0.051, 0.504)
WOODINVILLE_ALT = 5.02
FIELD_TOL = 0.015

IMU = sv.prim("Imu0", "NexusImuAPI", "float nexus:accNoise = 0.07")
MAG = sv.prim("Mag0", "NexusMagAPI", "float3 nexus:noise = (0.004, 0.005, 0.006)")
BARO = sv.prim("Baro0", "NexusBaroAPI", "float nexus:noise = 0.09")
GPS = sv.prim("Gps0", "NexusGpsAPI", "int nexus:fixType = 5")
# The same suite with no noise, so a reading is the value the world and the body give it.
QUIET = (
    sv.prim("Imu0", "NexusImuAPI", "float nexus:accNoise = 0\nfloat nexus:gyroNoise = 0")
    + sv.prim("Mag0", "NexusMagAPI", "float3 nexus:noise = (0, 0, 0)")
    + sv.prim("Baro0", "NexusBaroAPI", "float nexus:noise = 0")
    + sv.prim("Gps0", "NexusGpsAPI")
)
QUIET_OFF_BASE = (
    sv.prim("Mag0", "NexusMagAPI", "float3 nexus:noise = (0, 0, 0)")
    + sv.prim("Baro0", "NexusBaroAPI", "float nexus:noise = 0")
    + sv.prim("Gps0", "NexusGpsAPI")
)


def _signals(*names: str) -> list[Signal]:
    """The signals of the analytic sensors called `names`, each of its sensor's sample type, as a reader reads them."""
    types = {"imu": ImuSample, "mag": MagSample, "baro": BaroSample, "gps": GpsSample}
    return [Signal(name, types[name], shape=(1,)) for name in names]


def _record(sample) -> np.void:
    """A sample, an instance of its struct, as one numpy record of its fields."""
    return np.array(sample.numpy_value(), dtype=sample.numpy_dtype())[()]


def _flat(sample, name: str) -> list[float]:
    """The field `name` of a sensor's sample, as a flat list of floats."""
    return [float(x) for x in np.ravel(getattr(sample, name))]


def _reading(tmp_path, body: str = "", *, signals: list[Signal], ticks: int, **kw) -> tuple:
    """A run of the fixture with the prims `body` under its base body and a stand-in estimator that reads
    `signals`: the loop, after `ticks` ticks, and what the estimator kept. `kw` goes to the vehicle and to the
    build: `mast` to the vehicle, the rest to the build.
    """
    reader = sv.estimator(*signals)
    path = sv.vehicle(tmp_path, body, mast=kw.pop("mast", None), estimator="")
    loop = sv.build(path, components=sv.components(StandInEstimatorAPI=reader), **kw)
    sv.steps(loop, ticks)
    return loop, reader.kept


def test_each_analytic_sensor_schema_on_an_xform_under_a_body_builds_that_sensor_with_its_authored_values(tmp_path):
    """An Inertial Measurement Unit (IMU), magnetometer, barometer or Global Positioning System (GPS) schema on an Xform under a body builds that sensor with its authored values.

    Given a fixture vehicle with one Xform per kind under the base body, each applying its schema with a
    distinctive value, when the run builds it, then the loop holds one sensor per prim, in the prims'
    order, and each carries its authored value under its keyword's name.
    """
    loop = sv.build(sv.vehicle(tmp_path, IMU + MAG + BARO + GPS))
    built = [type(s).__name__ for s in loop.sensors]
    imu, mag, baro, gps = loop.sensors if len(loop.sensors) == 4 else (None,) * 4
    values = [imu.acc_noise, *mag.noise, baro.noise, gps.fix_type]
    loop.close()

    assert (built, values) == (
        ["ImuSensor", "MagSensor", "BaroSensor", "GpsSensor"],
        pytest.approx([0.07, 0.004, 0.005, 0.006, 0.09, 5]),
    )


def test_a_sensor_built_from_a_schema_gets_the_runs_site_values(tmp_path):
    """A sensor built from a schema gets the scene's world values.

    Given the fixture with every noise at zero and a scene whose PhysicsScene authors Zurich as its origin,
    when the run steps once, then the Global Positioning System (GPS) reports the origin, the magnetometer the field at Zurich, and the
    barometer the standard pressure a quarter of a metre over mean sea level, where the base body rests.
    """
    scene = tmp_path / "zurich.usda"
    scene.write_text(Path(sv.SCENE).read_text().replace("(47.747944, -122.163917, 5.02)", repr(tuple(ZURICH))))
    signals = _signals("gps", "mag", "baro")
    _, kept = _reading(tmp_path, QUIET, signals=signals, ticks=1, scene=str(scene))
    (_, gps, mag, baro) = kept[-1]

    assert (
        _flat(gps, "lat") + _flat(gps, "lon") == pytest.approx(ZURICH[:2], abs=1e-4),
        _flat(mag, "field") == pytest.approx(ZURICH_NED, abs=FIELD_TOL),
        _flat(baro, "pressure") == pytest.approx([1013.22], abs=0.03),
    ) == (True, True, True), kept[-1]


def _samples(tmp_path, name: str, seed: int) -> list[tuple]:
    """Every sensor sample an estimator reads in the start and 100 ticks of the fixture with noise on, built with
    `seed`.
    """
    folder = tmp_path / name
    folder.mkdir()
    signals = _signals("imu", "mag", "baro", "gps")
    _, kept = _reading(folder, IMU + MAG + BARO + GPS, signals=signals, ticks=100, seed=seed)
    # Each field's bits, not the sample's: a struct's padding holds no value.
    records = [[_record(sample) for sample in row[1:]] for row in kept]
    return [tuple(record[name].tobytes() for record in row for name in record.dtype.names) for row in records]


def test_two_runs_with_one_seed_give_equal_sensor_samples_and_another_seed_gives_different_ones(tmp_path):
    """Two runs with one seed give equal sensor samples, and another seed gives different ones.

    Given the fixture with noise on, when two runs with seed 7 and a third with seed 8 each step 100
    ticks, then the first two agree sample for sample, the start's included, and the third differs.
    """
    first, second, other = _samples(tmp_path, "a", 7), _samples(tmp_path, "b", 7), _samples(tmp_path, "c", 8)

    assert (len(first), first == second, first == other) == (101, True, False)


def test_a_vehicle_with_two_magnetometers_builds_both_and_each_draws_its_own_noise(tmp_path):
    """A vehicle can declare two sensors of one kind: both build, and each draws its own noise.

    Given the fixture with two magnetometer prims that author offsets of 0.1 and 0.2 gauss on the forward axis
    and the same noise, and a stand-in estimator that reads every magnetometer as a list, when the run steps,
    then the loop holds two magnetometers, the first reads the field plus 0.1 gauss forward, and their readings
    less their offsets differ.
    """
    noise = "float3 nexus:noise = (0.003, 0.003, 0.003)"
    mags = sv.prim("MagA", "NexusMagAPI", f"float3 nexus:offset = (0.1, 0, 0)\n{noise}") + sv.prim(
        "MagB", "NexusMagAPI", f"float3 nexus:offset = (0.2, 0, 0)\n{noise}"
    )
    loop, kept = _reading(tmp_path, mags, signals=[Signal("mag", list[MagSample], shape=(1,))], ticks=1)
    (_, samples) = kept[-1]
    first, second = [_flat(sample, "field") for sample in samples] if len(samples) == 2 else ([0.0] * 3,) * 2
    first_noise = (first[0] - 0.1, first[1], first[2])
    second_noise = (second[0] - 0.2, second[1], second[2])

    assert (
        [type(s).__name__ for s in loop.sensors],
        first[0] == pytest.approx(WOODINVILLE_NED[0] + 0.1, abs=FIELD_TOL),
        first_noise != pytest.approx(second_noise, abs=1e-5),
    ) == (["MagSensor", "MagSensor"], True, True), samples


def test_a_magnetometer_barometer_or_gps_reads_its_parent_body_not_body_0(tmp_path):
    """A magnetometer, barometer or Global Positioning System (GPS) reads its parent body, not body 0.

    Given a fixture with a second body 1 m over the base, rolled 180 degrees, with the three sensors
    under it and their noise at zero, when the run steps, then the barometer and the GPS report an
    altitude 1 m over the base body's, and the magnetometer the field in the second body's axes: north,
    west and up, where the base body's are north, east and down.
    """
    loop, kept = _reading(tmp_path, signals=_signals("mag", "baro", "gps"), ticks=1, mast=QUIET_OFF_BASE)
    base_z = float(loop.physics.current_state.body_q.numpy()[0, 2])  # the base body, at rest on the ground
    (_, mag, baro, gps) = kept[-1]
    north, east, down = WOODINVILLE_NED
    (altitude,), (alt,) = _flat(baro, "altitude"), _flat(gps, "alt")

    assert (
        altitude - base_z == pytest.approx(1.0, abs=0.05),
        alt - WOODINVILLE_ALT - base_z == pytest.approx(1.0, abs=0.05),
        _flat(mag, "field") == pytest.approx((north, -east, -down), abs=FIELD_TOL),
    ) == (True, True, True), (altitude, alt, base_z, _flat(mag, "field"))


def test_a_barometer_prim_with_a_non_zero_translation_fails_the_build_and_names_the_prim(tmp_path):
    """A magnetometer, barometer or Global Positioning System (GPS) prim with a non-zero translation fails the build and names the prim.

    Given the fixture with the barometer's Xform moved 0.1 m from its body's origin, when built, then the
    build fails naming the prim path.
    """
    moved = sv.prim("Baro0", "NexusBaroAPI", translate=(0.1, 0, 0))

    with pytest.raises(ValueError) as err:
        sv.build(sv.vehicle(tmp_path, moved)).close()

    assert f"{sv.BODY}/Baro0" in str(err.value)


def test_a_sensor_schema_on_a_prim_outside_any_rigid_body_fails_the_build_and_names_the_prim(tmp_path):
    """A sensor schema with no rigid-body ancestor fails the build and names the prim, while an intervening
    rigid mount Xform under a rigid body builds cleanly (and rejects non-rigid scale on the intervening Xform).
    """
    # Intervening plain Xform under the rigid body (such as a mounted payload bracket) succeeds.
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    bracket = 'def Xform "Bracket"\n{\n' + sv.prim("Gps", "NexusGpsAPI") + "}\n"
    loop = sv.build(sv.vehicle(ok_dir, bracket))
    loop.close()

    # Scaling an intervening mount Xform breaks rigid attachment and fails naming the sensor prim.
    scaled_dir = tmp_path / "scaled"
    scaled_dir.mkdir()
    scaled_bracket = (
        'def Xform "ScaledBracket"\n{\n'
        "    float3 xformOp:scale = (2, 2, 2)\n"
        '    uniform token[] xformOpOrder = ["xformOp:scale"]\n' + sv.prim("Imu0", "NexusImuAPI") + "}\n"
    )
    with pytest.raises(ValueError) as scaled_err:
        sv.build(sv.vehicle(scaled_dir, scaled_bracket)).close()
    assert f"{sv.BODY}/ScaledBracket/Imu0" in str(scaled_err.value)

    # A sensor prim outside any rigid body fails the build naming the prim.
    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    orphan_veh = orphan_dir / "orphan_sensor.usda"
    orphan_veh.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "vehicle"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        f"    subLayers = [@{sv.BASE.resolve()}@]\n"
        ")\n\n"
        'over "vehicle"\n'
        "{\n"
        '    def Xform "FloatingBracket"\n'
        "    {\n" + sv.prim("Gps", "NexusGpsAPI") + "    }\n"
        "}\n"
    )
    with pytest.raises(ValueError) as err:
        sv.build(str(orphan_veh)).close()

    assert "/vehicle/FloatingBracket/Gps" in str(err.value)


def test_an_imu_prim_whose_transform_scales_fails_the_build_and_names_the_prim(tmp_path):
    """An Inertial Measurement Unit (IMU) prim whose transform scales or shears fails the build and names the prim.

    Given the fixture with a scale of 2 on the IMU's prim, when built, then the build fails naming the prim
    path.
    """
    scaled = sv.prim(
        "Imu0", "NexusImuAPI", 'float3 xformOp:scale = (2, 2, 2)\nuniform token[] xformOpOrder = ["xformOp:scale"]'
    )

    with pytest.raises(ValueError) as err:
        sv.build(sv.vehicle(tmp_path, scaled)).close()

    assert f"{sv.BODY}/Imu0" in str(err.value)


class _Moving:
    """Every body of a model of `bodies` bodies level, 1 m up, at the linear velocity `velocity`: the state a built
    sensor samples by hand.
    """

    def __init__(self, bodies: int, velocity):
        self.body_q = wp.array(np.tile([0, 0, 1, 0, 0, 0, 1], (bodies, 1)).astype(np.float32), dtype=wp.transform)
        self.body_qd = wp.array(np.tile([*velocity, 0, 0, 0], (bodies, 1)).astype(np.float32), dtype=wp.spatial_vector)


def test_an_imu_prim_that_declares_a_full_scale_range_saturates_at_that_range(tmp_path):
    """An Inertial Measurement Unit (IMU) prim that declares a full-scale range saturates at ± that range.

    Given the fixture with an IMU prim that declares 8 g and no noise, when the built IMU samples a level body
    whose x velocity drops and z velocity rises 2.2 m/s over 4 ms, then x reads −8 × 9.80665 m/s² and z reads
    +8 × 9.80665 m/s².
    """
    ranged = sv.prim(
        "Imu0", "NexusImuAPI", "float nexus:accNoise = 0\nfloat nexus:gyroNoise = 0\nfloat nexus:accRange = 8"
    )
    loop = sv.build(sv.vehicle(tmp_path, ranged))
    (imu,) = loop.sensors
    bodies = loop.physics.model.body_count
    sv.wired(imu)  # its signals wired as a run wires them, to sample it outside the run
    imu.sample_wp(_Moving(bodies, (0.0, 0.0, 0.0)), SimTime(0, 0))  # first: seeds the earlier velocity
    imu.time.write([0.004])
    imu.sample_wp(_Moving(bodies, (-2.2, 0.0, 2.2)), SimTime(4_000_000, 1))
    accel = np.asarray(imu.out.read().accel)
    loop.close()

    assert accel[[0, 2]] == pytest.approx([-78.4532, 78.4532], abs=1e-3)


def test_an_imu_prim_that_declares_a_range_of_zero_or_less_fails_the_build_and_names_the_prim(tmp_path):
    """An Inertial Measurement Unit (IMU) prim that declares a range of zero or less fails the build, and the message names the prim.

    Given the fixture with an IMU prim that declares a range of 0, when built, then the build fails naming the
    prim path.
    """
    zero = sv.prim("Imu0", "NexusImuAPI", "float nexus:accRange = 0")

    with pytest.raises(ValueError) as err:
        sv.build(sv.vehicle(tmp_path, zero)).close()

    assert f"{sv.BODY}/Imu0" in str(err.value)


@pytest.mark.xdist_group("px4_ports")  # binds or dials PX4's ports, with the other tests that do
def test_the_ground_truth_px4_receives_is_the_base_bodys_whatever_the_imus_mount_and_body(tmp_path):
    """The ground truth PX4 receives is the base body's attitude and rates in PX4's frames, whatever the Inertial Measurement Unit's (IMU) mount and body.

    Given the fixture vehicle level and nose north, the IMU's prim turned 90 degrees about z under the
    second body with a gyro noise of 0.5 rad/s, a Global Positioning System (GPS) receiver on the base body
    and the PX4 Software In The Loop (SITL) peer mapped to its fake, when the run steps 100 ticks, then the last
    `HIL_STATE_QUATERNION` the fake receives carries the identity attitude, the base body's Forward Right
    Down (FRD) axes on North East Down (NED), and body rates under 1e-3 rad/s.
    """
    turned = sv.prim(
        "Imu0",
        "NexusImuAPI",
        'float nexus:gyroNoise = 0.5\nfloat xformOp:rotateZ = 90\nuniform token[] xformOpOrder = ["xformOp:rotateZ"]',
    )
    path = sv.vehicle(tmp_path, sv.prim("Gps0", "NexusGpsAPI"), mast=turned, px4=True)
    loop = sv.build(path, components=Registry(), peers={"px4_sitl": Px4Fake})
    fake = loop.peers[0]

    n = 0
    while n < 100 and loop.step():
        n += 1
    state = fake.last.get("HIL_STATE_QUATERNION")
    loop.close()
    q = list(state.attitude_quaternion) if state else [0.0] * 4
    q = [-x for x in q] if q[0] < 0 else q  # q and -q are one attitude
    rate = max(abs(state.rollspeed), abs(state.pitchspeed), abs(state.yawspeed)) if state else 1.0

    assert (n, q == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-3), rate < 1e-3) == (100, True, True), (q, rate)


def test_a_vehicle_that_declares_no_sensor_builds(tmp_path):
    """A vehicle that declares no sensor builds.

    Given the fixture with every sensor prim deactivated and none added, when built, then the build
    succeeds and the loop holds no sensor.
    """
    loop = sv.build(sv.vehicle(tmp_path))
    sensors = list(loop.sensors)
    loop.close()

    assert sensors == []


def test_a_registry_handed_to_the_builder_decides_an_analytic_and_an_rtx_sensors_class(tmp_path):
    """A registry handed to the builder decides every sensor's class, analytic and RTX.

    Given a registry that maps the Global Positioning System (GPS) schema and the camera schema to a stand-in, and a fixture with an
    Inertial Measurement Unit (IMU), a GPS and a camera, when built, then the loop holds the IMU and one stand-in for each of the
    other two prims.
    """
    prims = IMU + sv.prim("Gps0", "NexusGpsAPI") + sv.prim("Cam", "NexusCameraAPI", kind="Camera")
    registry = sv.components(NexusGpsAPI=sv.StandInSensor, NexusCameraAPI=sv.StandInSensor)

    loop = sv.build(sv.vehicle(tmp_path, prims), components=registry)
    built = sorted(type(s).__name__ for s in loop.sensors)
    loop.close()

    assert built == ["ImuSensor", "StandInSensor", "StandInSensor"]


def test_a_projects_own_sensor_schema_builds_its_class_on_the_model_and_its_prim_and_the_loop_samples_it(tmp_path):
    """A project's own sensor schema builds its class on the model and its prim's path, with its seed, and the loop samples it.

    Given the stand-in package under `tests/usd/stand_in`, installed with a sensor schema and an entry
    in the entry-point group, when runs with seeds 7, 7 and 8 build a fixture applying the schema with a
    gain of 2.5 and step two ticks, then the class gets the prim's path, the same seed in the first two
    runs and another in the third, and its stage writes the gain, which a stand-in estimator reads. A child
    process, so the installed package changes no module state here.
    """
    site = tmp_path / "site"
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--target", str(site), str(STAND_IN)],
        check=True,
        capture_output=True,
    )
    code = f"""
import pathlib
import warp as wp
import nexus_uav
from nexus_uav._src.core.signals import Signal
from nexus_stand_in.sensor import Gain
from tests.usd import sensor_vehicle as sv

prims = sv.prim("Own", "StandInSensorAPI", "float nexus:gain = 2.5")
seeds, paths, gains = [], [], []
with wp.ScopedDevice("cpu"):
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        folder = pathlib.Path({str(tmp_path)!r}) / name
        folder.mkdir()
        reader = sv.estimator(Signal("gain", Gain, shape=(1,)))
        path = sv.vehicle(folder, prims, estimator="")
        loop = sv.build(path, seed=seed, components=sv.components(StandInEstimatorAPI=reader))
        (own,) = loop.sensors
        seeds.append(own.seed)
        paths.append(own.path)
        sv.steps(loop, 2)
        gains.append(float(reader.kept[-1][1].value))
print(">", type(own).__module__, seeds[0] == seeds[1], seeds[0] != seeds[2], paths, gains)
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)])}
    r = subprocess.run([sys.executable, "-c", code], check=False, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    (line,) = [line[2:] for line in r.stdout.splitlines() if line.startswith("> ")]

    assert (
        line
        == "nexus_stand_in.sensor True True ['/vehicle/body/Own', '/vehicle/body/Own', '/vehicle/body/Own'] [2.5, 2.5, 2.5]"
    )


def test_a_projects_own_sensor_writes_its_output_as_a_signal_of_the_projects_own_type_and_an_estimator_reads_it(
    tmp_path,
):
    """A project's own sensor, declared by its schema, writes its output as a signal of a type the project defines, and an estimator reads it.

    Given the stand-in package under `tests/usd/stand_in`, installed with its sensor schema and a signal type
    of its own, and the fixture applying the schema with a gain of 2.5, when the run steps two ticks, then a
    stand-in estimator that reads that sensor's signal reads 2.5 on both, and 0 in the start, which leaves a
    sensor's host stage out. A child process, so the installed package changes no module state here.
    """
    site = tmp_path / "site"
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--target", str(site), str(STAND_IN)],
        check=True,
        capture_output=True,
    )
    code = f"""
import pathlib
import warp as wp
import nexus_uav
from nexus_uav._src.core.signals import Signal
from nexus_stand_in.sensor import Gain
from tests.usd import sensor_vehicle as sv

prims = sv.prim("Own", "StandInSensorAPI", "float nexus:gain = 2.5")
reader = sv.estimator(Signal("gain", Gain, shape=(1,)))
with wp.ScopedDevice("cpu"):
    path = sv.vehicle(pathlib.Path({str(tmp_path)!r}), prims, estimator="")
    loop = sv.build(path, components=sv.components(StandInEstimatorAPI=reader))
    sv.steps(loop, 2)
print(">", [float(gain.value) for _, gain in reader.kept])
"""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)])}
    r = subprocess.run([sys.executable, "-c", code], check=False, cwd=tmp_path, env=env, capture_output=True, text=True)
    lines = [line[2:] for line in r.stdout.splitlines() if line.startswith("> ")]

    assert lines == ["[0.0, 2.5, 2.5]"], r.stderr[-2000:]
