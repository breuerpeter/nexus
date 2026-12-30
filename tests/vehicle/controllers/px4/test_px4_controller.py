"""The PX4 controller's end of the Hardware In The Loop (HIL) link: it listens on the port the run
gives it, addresses the system id the run gives it, owns no peer, and marks each
sensor's fields as updated only on a new sample of it.
"""

import math
import socket
import types

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core.clock import DeviceClock
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import BaroSample, GpsSample, ImuSample, MagSample, PoseTwist, SimTime
from nexus_uav._src.core.signals import Signal, wire
from nexus_uav._src.core.stages import Bound
from nexus_uav._src.vehicle.controllers.px4 import controller as ctrl
from nexus_uav._src.vehicle.sensors import BaroSensor, GpsSensor, ImuSensor
from tests.usd import sensor_vehicle as sv


class _FakeMav:
    mav = type("proto", (), {"srcSystem": 0, "srcComponent": 0})()
    target_system = 0
    target_component = 0

    def close(self):
        pass


@pytest.fixture
def bind(monkeypatch):
    """Replace the MAVLink bind with a recorder, so nothing listens on a real port."""
    binds = []

    def connection(conn, **kw):
        binds.append(conn)
        return _FakeMav()

    monkeypatch.setattr(ctrl.mavutil, "mavlink_connection", connection)
    return binds


class _Link:
    """The far end of the HIL link, the network boundary: it keeps the arguments of each `HIL_SENSOR`, `HIL_GPS`
    and `HIL_STATE_QUATERNION` the controller sends, by kind, and answers each exchange with one
    `HIL_ACTUATOR_CONTROLS`.
    """

    def hil_sensor_send(self, *args):
        self.sent["HIL_SENSOR"].append(args)

    def hil_gps_send(self, *args, **kw):
        self.sent["HIL_GPS"].append(args)

    def hil_state_quaternion_send(self, *args):
        self.sent["HIL_STATE_QUATERNION"].append(args)

    def __init__(self, armed: bool = True):
        self.mav = self  # the protocol object the controller sends through
        self.target_system = self.target_component = 0
        self.sent: dict[str, list[tuple]] = {"HIL_SENSOR": [], "HIL_GPS": [], "HIL_STATE_QUATERNION": []}
        # PX4's HIL_ACTUATOR_CONTROLS mode: the custom-mode flag, and the armed flag once PX4 arms.
        self.mode = 1 | (128 if armed else 0)
        self.controls = [0.5 if armed else 0.0] * 16

    def recv_match(self, **kw):
        return types.SimpleNamespace(controls=self.controls, mode=self.mode)

    def close(self):
        pass


@pytest.fixture
def link(monkeypatch):
    """Replace the MAVLink bind with a far end that keeps what the controller sends."""
    far = _Link()
    monkeypatch.setattr(ctrl.mavutil, "mavlink_connection", lambda conn, **kw: far)
    return far


def _on():
    """A one-body model with one site, which each sensor here takes, and the site: the world's origin at
    47.6, -122.3, 5 m.
    """
    return sv.mounted()


class _AtRest:
    """One body at rest, level, 1 m up: the state each sensor here samples."""

    def __init__(self):
        self.body_q = wp.array(np.array([[0, 0, 1, 0, 0, 0, 1]], dtype=np.float32), dtype=wp.transform)
        self.body_qd = wp.array(np.zeros((1, 6), dtype=np.float32), dtype=wp.spatial_vector)


class _Plant(Component):
    """A stand-in plant whose `state` stage writes the base body's pose, `body/body`: at rest, level, 1 m up."""

    base_body = "body"

    def __init__(self):
        self.body = Signal("body/body", PoseTwist, shape=(1,))

    def stages(self):
        return [Stage("state", "device", lambda tick: None, writes=(self.body,))]


def _exchange(
    *sensors,
    ticks: int,
    pose=((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    controller=None,
):
    """Wire a PX4 controller, connected, to `sensors` as a run wires them, with the tick's sim time on the device
    in a clock's signal, and run `ticks` ticks of 4 ms from 0 s: on each, every sensor samples a body at rest,
    then the controller exchanges. The tick's time is the tick count times 4 ms, as the device clock keeps it.
    Returns the controls of the last exchange.
    """
    clock, plant = DeviceClock(0.004), _Plant()
    if controller is None:
        controller = ctrl.Px4MavlinkController()
    pairs = [
        (clock, "clock"),
        (plant, "physics"),
        *((sensor, "sensor") for sensor in sensors),
        (controller, "controller"),
    ]
    ring = [Bound(stage, component, role) for component, role in pairs for stage in component.stages()]
    wire(ring, [(controller, "pose", plant, "body/body")])  # the link the loop adds for an unconnected pose
    plant.body.write([pose])
    next(stage for stage in controller.stages() if stage.name == "truth").run(None)
    controller.connect({})
    state = _AtRest()
    for tick in range(ticks):
        t = SimTime(tick * 4_000_000, tick)
        clock.set(t)
        for sensor in sensors:
            sensor.sample_wp(state, t)
        controls = controller.exchange(t, timeout=0.1)
    return controls


def test_hil_sensor_marks_a_sensors_fields_updated_only_on_an_exchange_with_a_new_sample_of_it(link, warp_cpu):
    """`HIL_SENSOR` marks a sensor's fields updated only on an exchange that brings a new sample of it.

    Given the controller wired to an Inertial Measurement Unit (IMU) that samples every tick and a barometer at
    125 Hz, and no magnetometer, when four 4 ms ticks each sample the sensors and exchange, then the four
    `HIL_SENSOR` mark the IMU's fields updated on each, and the barometer's pressure fields on the first and
    the third: `0x1A3F, 0x3F, 0x1A3F, 0x3F`.
    """
    _exchange(ImuSensor(*_on()), BaroSensor(*_on(), rate=125.0), ticks=4)

    assert [args[-2] for args in link.sent["HIL_SENSOR"]] == [0x1A3F, 0x3F, 0x1A3F, 0x3F]


def test_hil_gps_and_the_true_state_go_out_with_each_new_gps_sample_and_on_no_other_exchange(link, warp_cpu):
    """`HIL_GPS` and `HIL_STATE_QUATERNION` go out with each new sample of the GPS receiver, and on no other exchange.

    Given the controller wired to a Global Positioning System (GPS) receiver at 125 Hz, when four 4 ms ticks each
    sample it and exchange, then one `HIL_GPS` and one `HIL_STATE_QUATERNION` go out on the first and on the third,
    stamped 0 and 8 ms.
    """
    _exchange(GpsSensor(*_on(), rate=125.0), ticks=4)

    stamps = [[args[0] for args in link.sent[kind]] for kind in ("HIL_GPS", "HIL_STATE_QUATERNION")]
    assert stamps == [[0, 8000], [0, 8000]]


class _Readings(Component):
    """A stand-in Inertial Measurement Unit (IMU): its sample on tick k reads the k-th of `xs` on its x axis, m/s²."""

    def __init__(self, xs):
        self.xs = xs
        self.out = Signal("imu", ImuSample, shape=(1,))

    def stages(self):
        return [Stage("sample", "device", lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t):
        self.out.write([(t.sim_time, (self.xs[t.step_index], 0.0, 0.0), (0.0, 0.0, 0.0))])


def test_hil_sensor_carries_each_accel_axis_inside_px4s_16_g_fifo(link, warp_cpu):
    """The PX4 controller sends each accel axis inside the ±16 g that PX4's simulated accelerometer holds: a reading at or past +16 g goes out as 16 × 9.80665 × 32767/32768 m/s², one at or past −16 g as −16 × 9.80665 m/s².

    Given IMU readings on x of +16 g, +24 g, −24 g and +3 g, in standard gravity, when the controller exchanges
    on four ticks, then `HIL_SENSOR`'s `xacc` carries the top edge twice, the bottom edge, and the +3 g reading
    unchanged.
    """
    _exchange(_Readings([156.9064, 235.3596, -235.3596, 29.41995]), ticks=4)

    xacc = [args[1] for args in link.sent["HIL_SENSOR"]]
    assert xacc == pytest.approx([156.90161, 156.90161, -156.9064, 29.41995], abs=1e-3)


class _AccelReadings(Component):
    """A stand-in Inertial Measurement Unit (IMU): its sample on tick k reads the k-th accel and gyro vectors."""

    def __init__(self, accels, gyros=None):
        self.accels = accels
        self.gyros = gyros or [(0.0, 0.0, 0.0)] * len(accels)
        self.out = Signal("imu", ImuSample, shape=(1,))

    def stages(self):
        return [Stage("sample", "device", lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t):
        self.out.write([(t.sim_time, self.accels[t.step_index], self.gyros[t.step_index])])


class _MagReadings(Component):
    """A stand-in magnetometer writing one fixed magnetic field sample each tick."""

    def __init__(self, field=(0.0, 0.0, 0.0)):
        self.field = field
        self.out = Signal("mag", MagSample, shape=(1,))

    def stages(self):
        return [Stage("sample", "device", lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t):
        self.out.write([(t.sim_time, self.field)])


class _BaroReadings(Component):
    """A stand-in barometer writing one fixed sample each tick."""

    def __init__(self, *, pressure=1013.25, altitude=0.0, temperature=25.0):
        self.pressure = pressure
        self.altitude = altitude
        self.temperature = temperature
        self.out = Signal("baro", BaroSample, shape=(1,))

    def stages(self):
        return [Stage("sample", "device", lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t):
        self.out.write([(t.sim_time, self.pressure, self.altitude, self.temperature)])


class _GpsReadings(Component):
    """A stand-in Global Positioning System (GPS) receiver writing one fixed sample each tick."""

    def __init__(
        self, *, lat=47.6, lon=-122.3, alt=5.0, velocity=(0.0, 0.0, 0.0), ground_speed=0.0, fix_type=3, yaw=math.nan
    ):
        self.lat = lat
        self.lon = lon
        self.alt = alt
        self.velocity = velocity
        self.ground_speed = ground_speed
        self.fix_type = fix_type
        self.yaw = yaw
        self.out = Signal("gps", GpsSample, shape=(1,))

    def stages(self):
        return [Stage("sample", "device", lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t):
        self.out.write(
            [(t.sim_time, self.lat, self.lon, self.alt, self.velocity, self.ground_speed, self.fix_type, self.yaw)]
        )


def test_hil_state_quaternion_clamps_impact_accel_to_int16_and_packs_cleanly(link, warp_cpu):
    """`HIL_STATE_QUATERNION` clamps its int16 milli-g accel fields to [-32768, 32767] so high-g impacts pack
    without `struct.error`, #371.

    Given IMU readings of (+500, -500, +9.81) m/s² (> 50 g on x and y, +1 g on z) with a GPS sample, when the
    controller exchanges, then `HIL_STATE_QUATERNION` receives (32767, -32768, 1000) and real pymavlink encodes
    and packs the message cleanly.
    """
    _exchange(_AccelReadings([(500.0, -500.0, 9.81)]), _GpsReadings(), ticks=1)

    args = link.sent["HIL_STATE_QUATERNION"][0]
    assert args[-3:] == (32767, -32768, 1000)
    mav = ctrl.mavutil.mavlink.MAVLink(None)
    packet = mav.hil_state_quaternion_encode(*args).pack(mav)
    assert len(packet) > 0


def test_hil_gps_and_state_clamp_extreme_velocities_and_pack_cleanly(link, warp_cpu):
    """`HIL_GPS` and `HIL_STATE_QUATERNION` clamp velocity fields to int16 and known uint16 bounds on spikes.

    Given GPS velocities of (+500, -500, +10) m/s and ground speed 900 m/s, when the controller exchanges, then
    `vn`, `ve`, `vd` clamp to (32767, -32768, 1000), `vel` saturates at 65534 (below MAVLink's 65535 unknown
    sentinel), `cog` stays 65535, and real pymavlink packs both messages without `struct.error`.
    """
    _exchange(_GpsReadings(velocity=(500.0, -500.0, 10.0), ground_speed=900.0), ticks=1)

    gps_args = link.sent["HIL_GPS"][0]
    state_args = link.sent["HIL_STATE_QUATERNION"][0]
    assert (gps_args[7], gps_args[8:11], gps_args[11], state_args[8:11]) == (
        65534,
        (32767, -32768, 1000),
        65535,
        (32767, -32768, 1000),
    )
    mav = ctrl.mavutil.mavlink.MAVLink(None)
    assert len(mav.hil_gps_encode(*gps_args, id=0, yaw=0).pack(mav)) > 0
    assert len(mav.hil_state_quaternion_encode(*state_args).pack(mav)) > 0


def test_clamp_helpers_reject_non_finite_values_and_clamp_large_finites():
    """`_clamp_int` and `_clamp_float` reject `NaN` and `±inf` with `RunError` and saturate out-of-range finite values."""
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(RunError, match=r"Px4MavlinkController.*gps\.alt"):
            ctrl._clamp_int(bad, ctrl._INT32_MIN, ctrl._INT32_MAX, scale=1000.0, field="gps.alt")
        with pytest.raises(RunError, match=r"Px4MavlinkController.*imu\.gyro"):
            ctrl._clamp_float(bad, ctrl._FLOAT32_MIN, ctrl._FLOAT32_MAX, field="imu.gyro")

    assert (
        ctrl._clamp_int(1e308, ctrl._INT32_MIN, ctrl._INT32_MAX, scale=1000.0, field="gps.alt"),
        ctrl._clamp_int(-1e308, ctrl._INT32_MIN, ctrl._INT32_MAX, scale=1000.0, field="gps.alt"),
        ctrl._clamp_int(1e308, 0, ctrl._UINT16_KNOWN_MAX, scale=100.0, field="gps.ground_speed"),
        ctrl._clamp_int(-1e308, 0, ctrl._UINT16_KNOWN_MAX, scale=100.0, field="gps.ground_speed"),
        ctrl._clamp_int(1e308, ctrl._INT16_MIN, ctrl._INT16_MAX, scale=100.0, field="gps.velocity"),
        ctrl._clamp_int(-1e308, ctrl._INT16_MIN, ctrl._INT16_MAX, scale=100.0, field="gps.velocity"),
        ctrl._clamp_float(1e308, ctrl._FLOAT32_MIN, ctrl._FLOAT32_MAX, field="imu.gyro"),
        ctrl._clamp_float(-1e308, ctrl._FLOAT32_MIN, ctrl._FLOAT32_MAX, field="imu.gyro"),
    ) == (
        ctrl._INT32_MAX,
        ctrl._INT32_MIN,
        ctrl._UINT16_KNOWN_MAX,
        0,
        ctrl._INT16_MAX,
        ctrl._INT16_MIN,
        ctrl._FLOAT32_MAX,
        ctrl._FLOAT32_MIN,
    )


def test_hil_gps_and_sensor_clamp_large_finite_values_and_pack_cleanly(link, warp_cpu):
    """Large finite values (`±1e38` on float32 sensor fields, `1e308` on float64 GPS altitude) saturate to each
    field's wire bounds before scaling so pymavlink packs all three messages cleanly.
    """
    _exchange(
        _AccelReadings([(1e38, -1e38, 9.81)], gyros=[(3e38, -3e38, 0.0)]),
        _MagReadings((3e38, -3e38, 0.0)),
        _BaroReadings(pressure=3e38, altitude=-3e38, temperature=3e38),
        _GpsReadings(alt=1e308, velocity=(1e38, -1e38, 1.0), ground_speed=1e38),
        ticks=1,
    )

    sensor_args = link.sent["HIL_SENSOR"][0]
    gps_args = link.sent["HIL_GPS"][0]
    state_args = link.sent["HIL_STATE_QUATERNION"][0]
    assert sensor_args[1:3] == pytest.approx((ctrl._PX4_ACCEL_MAX, ctrl._PX4_ACCEL_MIN), abs=1e-3)
    assert sensor_args[4:6] == pytest.approx((3e38, -3e38), rel=1e-6)
    assert (gps_args[4], gps_args[7], gps_args[8:11], state_args[-3:]) == (
        ctrl._INT32_MAX,
        ctrl._UINT16_KNOWN_MAX,
        (ctrl._INT16_MAX, ctrl._INT16_MIN, 100),
        (ctrl._INT16_MAX, ctrl._INT16_MIN, 1000),
    )
    mav = ctrl.mavutil.mavlink.MAVLink(None)
    assert len(mav.hil_sensor_encode(*sensor_args).pack(mav)) > 0
    assert len(mav.hil_gps_encode(*gps_args, id=0, yaw=0).pack(mav)) > 0
    assert len(mav.hil_state_quaternion_encode(*state_args).pack(mav)) > 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize(
    ("gps_kwargs", "field"),
    [
        ({"lat": None}, "gps.lat"),
        ({"lon": None}, "gps.lon"),
        ({"alt": None}, "gps.alt"),
        ({"ground_speed": None}, "gps.ground_speed"),
        ({"velocity": None}, "gps.velocity"),
    ],
    ids=["lat", "lon", "alt", "speed", "vel"],
)
def test_hil_gps_raises_run_error_on_non_finite_without_sending_any_packet(link, warp_cpu, bad, gps_kwargs, field):
    """Non-finite (`NaN`/`±inf`) GPS readings raise `RunError`, send zero packets, and leave `_sent` untouched."""
    kwargs = {k: (bad, 0.0, 0.0) if k == "velocity" else bad for k in gps_kwargs}
    controller = ctrl.Px4MavlinkController()
    controller.connect({})
    before_sent = dict(controller._sent)
    with pytest.raises(RunError, match=f"Px4MavlinkController.*{field.replace('.', '\\.')}"):
        _exchange(_GpsReadings(**kwargs), ticks=1, controller=controller)

    assert link.sent == {"HIL_SENSOR": [], "HIL_GPS": [], "HIL_STATE_QUATERNION": []}
    assert controller._sent == before_sent


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize("with_gps", [False, True], ids=["non-gps-tick", "fresh-gps-tick"])
@pytest.mark.parametrize(
    ("make_sensors", "field"),
    [
        (lambda v: [_AccelReadings([(v, 0.0, 0.0)])], "imu.accel"),
        (lambda v: [_AccelReadings([(0.0, 0.0, 0.0)], gyros=[(0.0, v, 0.0)])], "imu.gyro"),
        (lambda v: [_MagReadings((0.0, 0.0, v))], "mag.field"),
        (lambda v: [_BaroReadings(pressure=v)], "baro.pressure"),
        (lambda v: [_BaroReadings(altitude=v)], "baro.altitude"),
        (lambda v: [_BaroReadings(temperature=v)], "baro.temperature"),
    ],
    ids=["accel", "gyro", "mag", "baro-p", "baro-alt", "baro-t"],
)
def test_non_finite_sensor_raises_run_error_atomically_before_any_send(
    link, warp_cpu, bad, with_gps, make_sensors, field
):
    """Non-finite (`NaN`/`±inf`) sensor values raise `RunError` naming controller and field with zero sends and
    unchanged `_sent` timestamps on both non-GPS and fresh-GPS ticks.
    """
    sensors = make_sensors(bad)
    if with_gps:
        sensors.append(_GpsReadings())
    controller = ctrl.Px4MavlinkController()
    controller.connect({})
    before_sent = dict(controller._sent)
    with pytest.raises(RunError, match=f"Px4MavlinkController.*{field.replace('.', '\\.')}"):
        _exchange(*sensors, ticks=1, controller=controller)

    assert link.sent == {"HIL_SENSOR": [], "HIL_GPS": [], "HIL_STATE_QUATERNION": []}
    assert controller._sent == before_sent


@pytest.mark.parametrize(
    ("pose", "field"),
    [
        (((0.0, 0.0, 1.0), (math.nan, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), "attitude"),
        (((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, math.nan, 0.0)), "rates"),
    ],
    ids=["nan-quat", "nan-rates"],
)
def test_nan_state_raises_run_error_on_fresh_gps_tick_and_is_ignored_without_gps(link, warp_cpu, pose, field):
    """`NaN` attitude or rates raise `RunError` before `hil_sensor_send` on fresh-GPS ticks, while a GPS-less
    tick doesn't fail on unsent `HIL_STATE_QUATERNION` fields.
    """
    with pytest.raises(RunError, match=f"Px4MavlinkController.*{field}"):
        _exchange(_GpsReadings(), ticks=1, pose=pose)
    assert link.sent == {"HIL_SENSOR": [], "HIL_GPS": [], "HIL_STATE_QUATERNION": []}

    _exchange(ticks=1, pose=pose)
    assert (len(link.sent["HIL_SENSOR"]), link.sent["HIL_GPS"], link.sent["HIL_STATE_QUATERNION"]) == (1, [], [])


@pytest.mark.parametrize(("raw_fix_type", "expected_fix_type"), [(256, 255), (-1, 0)])
def test_hil_gps_clamps_out_of_range_fix_type_and_packs_cleanly(link, warp_cpu, raw_fix_type, expected_fix_type):
    """`HIL_GPS` clamps `fix_type` to uint8 `[0, 255]` so out-of-range samples pack without `struct.error`.

    Given a GPS sample whose `fix_type` is 256 or negative, when the controller exchanges, then `HIL_GPS`
    carries the clamped uint8 value and real pymavlink encodes and packs the message cleanly.
    """
    _exchange(_GpsReadings(fix_type=raw_fix_type), ticks=1)

    gps_args = link.sent["HIL_GPS"][0]
    assert gps_args[1] == expected_fix_type
    mav = ctrl.mavutil.mavlink.MAVLink(None)
    assert len(mav.hil_gps_encode(*gps_args, id=0, yaw=0).pack(mav)) > 0


def test_connect_listens_on_the_runs_hil_port(bind):
    """The HIL server listens on the HIL port of the run's instance: 4560 plus 3 on instance 3."""
    c = ctrl.Px4MavlinkController(instance=3)
    c.connect({})
    assert bind == ["tcpin:0.0.0.0:4563"]


def test_connect_addresses_the_runs_px4_system_id(bind):
    """PX4's system id is the run's instance plus 1: 4 on instance 3."""
    c = ctrl.Px4MavlinkController(instance=3)
    c.connect({})
    assert c.mav.target_system == 4


def test_close_closes_the_link_and_tolerates_a_closed_one():
    """A daemon that has gone away is the peer's problem; this end closes its socket and the
    loop still flushes the recording.
    """
    closed = []

    class Mav:
        def close(self):
            closed.append("mav")

    c = ctrl.Px4MavlinkController()
    c.mav = Mav()

    c.close()
    c.close()  # a second close finds the same socket and must not raise
    assert closed == ["mav", "mav"]


def test_the_px4_controller_declares_its_controls_signal_16_wide():
    """PX4's controller declares its controls signal with the 16 channels `HIL_ACTUATOR_CONTROLS` carries.

    Given the controller, when a reader lists its stages, then the one signal they write is `controls` of shape
    `(1, 16)`.
    """
    written = [signal for stage in ctrl.Px4MavlinkController().stages() for signal in stage.writes]

    assert [(signal.name, signal.shape) for signal in written] == [("controls", (1, 16))]


def test_while_px4_is_disarmed_every_control_reads_nan(monkeypatch, warp_cpu):
    """While PX4 reports itself disarmed, every control reads NaN, PX4's no output, so no rotor turns.

    Given a far end whose `HIL_ACTUATOR_CONTROLS` carries 0 on every channel and no armed flag in its mode, as PX4
    sends before arming, when the controller exchanges, then all 16 controls read NaN.
    """
    far = _Link(armed=False)
    monkeypatch.setattr(ctrl.mavutil, "mavlink_connection", lambda conn, **kw: far)

    controls = _exchange(ticks=1)

    assert np.isnan(controls).all()


class _BatteryReadings(Component):
    """A stand-in battery pack writing device battery telemetry signals on each tick."""

    def __init__(
        self,
        *,
        name: str = "battery",
        voltage: float = 22.456,
        current: float | None = 15.32,
        soc: float | None = 0.734,
        discharged_mah: float | None = 420.6,
    ):
        self.name = name
        self.voltage_val = voltage
        self.current_val = current
        self.soc_val = soc
        self.mah_val = discharged_mah
        self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(1,))
        self.pack_current = None if current is None else Signal("pack_current", wp.float32, shape=(1,))
        self.state_of_charge = None if soc is None else Signal("state_of_charge", wp.float32, shape=(1,))
        self.discharged_mah = None if discharged_mah is None else Signal("discharged_mah", wp.float32, shape=(1,))

    def stages(self):
        writes = tuple(
            s for s in (self.bus_voltage, self.pack_current, self.state_of_charge, self.discharged_mah) if s is not None
        )
        return [Stage("battery", "device", lambda tick: None, writes=writes)]

    def sample_wp(self, state, t):
        self.bus_voltage.write(np.array([self.voltage_val], dtype=np.float32))
        if self.pack_current is not None:
            self.pack_current.write(np.array([self.current_val], dtype=np.float32))
        if self.state_of_charge is not None:
            self.state_of_charge.write(np.array([self.soc_val], dtype=np.float32))
        if self.discharged_mah is not None:
            self.discharged_mah.write(np.array([self.mah_val], dtype=np.float32))


def _drain_udp(rx: socket.socket) -> list:
    """Read and parse every pending MAVLink packet from a local User Datagram Protocol (UDP) test socket."""
    rx.setblocking(False)
    parser = ctrl.mavutil.mavlink.MAVLink(None)
    msgs = []
    while True:
        try:
            data, _ = rx.recvfrom(65535)
        except BlockingIOError:
            break
        msgs.extend(parser.parse_buffer(data) or ())
    return msgs


def test_battery_less_vehicle_opens_no_battery_socket_and_sends_zero_packets(link, warp_cpu):
    """A battery-less vehicle opens no battery UDP socket and transmits zero ``BATTERY_STATUS`` packets."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        controller = ctrl.Px4MavlinkController(battery_port=rx.getsockname()[1])
        try:
            _exchange(ticks=30, controller=controller)
            assert controller._bat_sock is None
            assert controller._bat_mav is None
            assert _drain_udp(rx) == []
        finally:
            controller.close()


def test_battery_telemetry_encodes_decimates_latches_cells_and_closes_socket(link, warp_cpu):
    """A wired battery sends decimated ``BATTERY_STATUS`` packets with exact millivolt sum and closes cleanly."""
    bat = _BatteryReadings(voltage=22.456, current=15.32, soc=0.734, discharged_mah=420.6)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        controller = ctrl.Px4MavlinkController(instance=2, battery_port=rx.getsockname()[1])
        try:
            _exchange(bat, ticks=51, controller=controller)  # 0.000..0.200 s at 4 ms -> 3 packets at 10 Hz
            sock = controller._bat_sock
            assert sock is not None and sock.fileno() >= 0
            msgs = _drain_udp(rx)
            assert len(msgs) == 3
            for msg in msgs:
                assert msg.get_type() == "BATTERY_STATUS"
                assert msg.get_srcSystem() == 3  # instance + 1 == target_system
                assert msg.get_srcComponent() == ctrl.mavutil.mavlink.MAV_COMP_ID_BATTERY
                assert msg.id == 0
                cells = [v for v in msg.voltages if v < 65535]
                assert len(cells) == 6
                assert sum(cells) == 22456
                assert msg.voltages[6:] == [65535] * 4
                assert msg.current_battery == 1532
                assert msg.battery_remaining == 73
                assert msg.current_consumed == 421
                assert msg.temperature == 32767
                assert msg.energy_consumed == -1

            # Sagging down to 20.5 V and then cutoff (0.0 V) preserves the latched 6-cell count.
            bat.voltage_val, bat.current_val, bat.soc_val, bat.mah_val = 20.5, 20.0, 0.25, 1500.0
            bat.sample_wp(_AtRest(), SimTime(300_000_000, 75))
            controller.exchange(SimTime(300_000_000, 75), timeout=0.1)
            bat.voltage_val, bat.current_val, bat.soc_val, bat.mah_val = 0.0, 0.0, 0.0, 2000.0
            bat.sample_wp(_AtRest(), SimTime(400_000_000, 100))
            controller.exchange(SimTime(400_000_000, 100), timeout=0.1)
            sag, cutoff = _drain_udp(rx)
            assert ([v for v in sag.voltages if v < 65535], sum(v for v in sag.voltages if v < 65535)) == (
                [3417, 3417, 3417, 3417, 3416, 3416],
                20500,
            )
            assert (cutoff.voltages, cutoff.current_battery, cutoff.battery_remaining, cutoff.current_consumed) == (
                [0] * 6 + [65535] * 4,
                0,
                0,
                2000,
            )

            # Reset clears decimation timing so t = 0 immediately emits a fresh packet.
            controller.on_reset([0])
            bat.voltage_val = 25.2
            bat.sample_wp(_AtRest(), SimTime(0, 0))
            controller.exchange(SimTime(0, 0), timeout=0.1)
            after_reset = _drain_udp(rx)
            assert len(after_reset) == 1 and sum(v for v in after_reset[0].voltages if v < 65535) == 25200
        finally:
            controller.close()
        assert sock.fileno() == -1
        assert controller._bat_sock is None
        controller.close()  # idempotent second close


def test_battery_voltage_encoding_handles_cutoff_high_voltage_and_saturation():
    """``_encode_battery_voltages`` encodes zero, standard, >65 V, and >400 V packs accurately without uint16 overflow."""
    mav = ctrl.mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=ctrl.mavutil.mavlink.MAV_COMP_ID_BATTERY)
    for volts, expected_mv, expected_cells in (
        (0.0, 0, 1),
        (-3.0, 0, 1),
        (25.2, 25200, 6),
        (72.0, 72000, 10),
        (100.555, 100555, 10),
        (420.0, 420000, 10),
        (655.34, 655340, 10),
        (900.0, 655340, 10),
        (1e308, 655340, 10),
    ):
        cells, n_cells = ctrl._encode_battery_voltages(volts)
        active = [v for v in cells if v < 65535]
        assert len(cells) == 10 and n_cells == expected_cells and len(active) == expected_cells
        assert all(0 <= v <= 65534 for v in active)
        assert sum(active) == expected_mv
        pkt = mav.battery_status_encode(0, 0, 1, 32767, cells, 0, 0, -1, 100).pack(mav)
        assert len(pkt) > 0


def test_partial_battery_writer_sends_unknown_sentinels_for_missing_signals(link, warp_cpu):
    """A battery writing only voltage and state of charge encodes current and consumed mAh as ``-1``."""
    bat = _BatteryReadings(voltage=24.0, current=None, soc=0.80, discharged_mah=None)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        controller = ctrl.Px4MavlinkController(battery_port=rx.getsockname()[1])
        try:
            _exchange(bat, ticks=1, controller=controller)
            (msg,) = _drain_udp(rx)
            assert sum(v for v in msg.voltages if v < 65535) == 24000
            assert (msg.current_battery, msg.current_consumed, msg.battery_remaining) == (-1, -1, 80)
        finally:
            controller.close()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf], ids=["nan", "+inf", "-inf"])
@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"voltage": None}, "battery.voltage"),
        ({"current": None}, "battery.current"),
        ({"soc": None}, "battery.remaining"),
        ({"discharged_mah": None}, "battery.discharged_mah"),
    ],
    ids=["voltage", "current", "remaining", "discharged_mah"],
)
def test_non_finite_battery_signal_raises_run_error_atomically_before_any_send(link, warp_cpu, bad, kwargs, field):
    """Non-finite battery values raise ``RunError`` with zero HIL or UDP packets sent and unchanged decimation state."""
    bat_kw = dict.fromkeys(kwargs, bad)
    bat = _BatteryReadings(**bat_kw)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        controller = ctrl.Px4MavlinkController(battery_port=rx.getsockname()[1])
        try:
            with pytest.raises(RunError, match=f"Px4MavlinkController.*{field.replace('.', '\\.')}"):
                _exchange(bat, ticks=1, controller=controller)
            assert link.sent == {"HIL_SENSOR": [], "HIL_GPS": [], "HIL_STATE_QUATERNION": []}
            assert _drain_udp(rx) == []
            assert (controller._bat_start, controller._bat_sent) == (None, 0)
        finally:
            controller.close()


@pytest.mark.xdist_group("px4_ports")
def test_sim_with_battery_and_px4_fake_emits_battery_status_over_udp(tmp_path, warp_cpu):
    """An end-to-end ``Sim`` with ``NexusBatteryAPI`` and ``Px4Fake`` sends matching ``BATTERY_STATUS`` datagrams."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import nexus_uav as nx
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    bat_scope = sv.prim(
        "Battery",
        "NexusBatteryAPI",
        "float nexus:capacity = 2.0\n"
        "float nexus:internalResistance = 0.05\n"
        "float2[] nexus:ocvCurve = [(0.0, 19.8), (0.5, 22.8), (1.0, 25.2)]\n"
        "float nexus:initialCharge = 0.5\n",
        kind="Scope",
    )
    veh = sv.vehicle(tmp_path, root=bat_scope, px4=True)

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        rx_port = rx.getsockname()[1]

        class _TestPx4Controller(ctrl.Px4MavlinkController):
            def __init__(self, **kw):
                super().__init__(battery_port=rx_port, **kw)

        registry = Registry({"NexusPx4SitlAPI": Px4Fake, "NexusPx4API_1": _TestPx4Controller})
        with nx.Sim(veh, scene=sv.SCENE, device="cpu", max_steps=60, registry=registry) as sim:
            sim.run()
            v_last = float(sim["vehicle/commands/battery/bus_voltage"].history()["bus_voltage"][-1])
            s_last = float(sim["vehicle/commands/battery/state_of_charge"].history()["state_of_charge"][-1])
            i_last = float(sim["vehicle/commands/battery/pack_current"].history()["pack_current"][-1])
            m_last = float(sim["vehicle/commands/battery/discharged_mah"].history()["discharged_mah"][-1])

        msgs = _drain_udp(rx)
        assert len(msgs) >= 2
        last = msgs[-1]
        assert last.get_type() == "BATTERY_STATUS"
        assert last.get_srcComponent() == ctrl.mavutil.mavlink.MAV_COMP_ID_BATTERY
        assert sum(v for v in last.voltages if v < 65535) / 1000.0 == pytest.approx(v_last, abs=0.15)
        assert last.current_battery / 100.0 == pytest.approx(i_last, abs=0.5)
        assert last.battery_remaining == pytest.approx(round(s_last * 100.0), abs=1)
        assert last.current_consumed == pytest.approx(round(m_last), abs=5)


def test_battery_host_derives_from_hil_peer_socket_and_validates_overrides(link, monkeypatch, warp_cpu):
    """Unset ``battery_host`` routes ``BATTERY_STATUS`` to the connected HIL peer IP and validates overrides."""

    class _RemotePort:
        def __init__(self, ip: str) -> None:
            self._ip = ip

        def getpeername(self):
            return (self._ip, 54321)

    class _CaptureSock:
        def __init__(self) -> None:
            self.sent: list[tuple[bytes, tuple[str, int]]] = []

        def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
            self.sent.append((data, addr))
            return len(data)

        def close(self) -> None:
            pass

    capture = _CaptureSock()
    monkeypatch.setattr(ctrl.socket, "socket", lambda *a, **kw: capture)
    bat = _BatteryReadings(voltage=24.0, current=10.0, soc=0.8, discharged_mah=100.0)
    controller = ctrl.Px4MavlinkController(instance=1)
    try:
        link.port = _RemotePort("192.0.2.42")
        _exchange(bat, ticks=1, controller=controller)
        assert len(capture.sent) == 1
        assert capture.sent[0][1] == ("192.0.2.42", ctrl.PAYLOAD_PORT + 1)

        # IPv4-mapped IPv6 peer addresses unwrap cleanly, and explicit battery_host overrides peer lookup.
        link.port = _RemotePort("::ffff:198.51.100.7")
        assert controller._resolve_battery_host() == "198.51.100.7"
        explicit = ctrl.Px4MavlinkController(battery_host="10.20.30.40")
        explicit.mav = link
        assert explicit._resolve_battery_host() == "10.20.30.40"
    finally:
        controller.close()

    for bad_kw in (
        {"battery_host": ""},
        {"battery_host": "   "},
        {"battery_rate": True},
        {"battery_rate": float("inf")},
        {"battery_port": True},
        {"battery_port": 0},
        {"battery_port": 70000},
    ):
        with pytest.raises(ValueError):
            ctrl.Px4MavlinkController(**bad_kw)


def test_offboard_ports_matches_hil_bind_ip_and_narrows_peer_host_on_hil_attach():
    """``ports()['offboard']`` advertises ``host=self.ip``, omits ``peer_host`` on wildcards until HIL attaches,
    and reports the connected HIL peer IP once attached.
    """

    class _RemotePort:
        def __init__(self, ip: str) -> None:
            self._ip = ip

        def getpeername(self):
            return (self._ip, 45601)

    wildcard = ctrl.Px4MavlinkController(instance=2)
    before = wildcard.ports()["offboard"]
    assert before["host"] == "0.0.0.0"
    assert before["port"] == ctrl.OFFBOARD_PORT + 2
    assert "peer_host" not in before

    # Once a remote autopilot connects over HIL, ports() reports its IP as peer_host.
    wildcard.mav = types.SimpleNamespace(port=_RemotePort("192.0.2.42"))
    after = wildcard.ports()["offboard"]
    assert after["host"] == "0.0.0.0"
    assert after["peer_host"] == "192.0.2.42"

    # Explicit non-wildcard ip advertises both host and peer_host even before HIL attaches.
    loopback = ctrl.Px4MavlinkController(ip="127.0.0.1", instance=1)
    lo_entry = loopback.ports()["offboard"]
    assert lo_entry["host"] == "127.0.0.1"
    assert lo_entry["peer_host"] == "127.0.0.1"


@pytest.mark.xdist_group("px4_ports")
def test_lockstep_exchange_timeout_none_pauses_once_and_wakes_on_stop_or_peer_death(monkeypatch, warp_cpu):
    """``exchange_timeout=None`` pauses past the default timeout with single HIL/GPS sends and wakes cleanly."""
    import signal
    import threading
    import time

    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.clock import Clock
    from nexus_uav._src.core.loop import Loop
    from nexus_uav._src.peers.containers import ContainerPeer

    pose0 = ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    class _PausePlant(_Plant):
        def reset(self):
            return {}

        def stages(self):
            return [
                *(Stage(n, "device", lambda tick: None) for n in ("clear", "step")),
                Stage("state", "device", lambda tick: self.body.write([pose0]), writes=(self.body,)),
            ]

    class _FreshGps(Component):
        name = "gps"

        def __init__(self):
            self.out = Signal("gps", GpsSample, shape=(1,))

        def stages(self):
            return [
                Stage(
                    "sample",
                    "device",
                    lambda tk: self.out.write([(tk.t.sim_time, 47.6, -122.3, 5.0, (0.0, 0.0, 0.0), 0.0, 3, math.nan)]),
                    writes=(self.out,),
                )
            ]

    class _PauseLink(_Link):
        def __init__(self, *, on_reply=None):
            super().__init__(armed=True)
            self.port, self.paused, self.release, self.timeouts = object(), threading.Event(), threading.Event(), []
            self._on_reply = on_reply

        def recv_match(self, **kw):
            self.timeouts.append(kw.get("timeout"))
            if len(self.sent["HIL_SENSOR"]) == 2:
                self.paused.set()
                if self._on_reply is not None:
                    self._on_reply()
                    self._on_reply = None
                elif not self.release.wait(timeout=kw.get("timeout") or 0.05):
                    return None
            return super().recv_match(**kw)

    def _make_sim(pause_link: _PauseLink, *, peer=None, exchange_timeout: float | None = None) -> Sim:
        monkeypatch.setattr(ctrl.mavutil, "mavlink_connection", lambda conn, **kw: pause_link)
        return Sim._from_loop(Loop(clock=Clock(0.004), physics=_PausePlant(), sensors=[_FreshGps()], controllers=[ctrl.Px4MavlinkController()], peers=[peer] if peer else (), exchange_timeout=exchange_timeout))  # fmt: skip

    def _paused_step(trigger, *, peer=None, exchange_timeout: float | None = None, on_reply=None, out=None):
        holder: list[Sim] = []
        link = _PauseLink(on_reply=(lambda: on_reply(holder[0])) if on_reply is not None else None)
        with _make_sim(link, peer=peer, exchange_timeout=exchange_timeout) as sim:
            holder.append(sim)
            assert sim.step() is True
            fired = [0.0]

            def _run_trigger() -> None:
                if link.paused.wait(timeout=2.0):
                    fired[0] = time.monotonic()
                    trigger(sim, link)

            t = threading.Thread(target=_run_trigger)
            t.start()
            t0 = time.monotonic()
            try:
                res = sim.step()
                wake_s = time.monotonic() - (fired[0] or t0)
                hist_t = float(sim["vehicle/body/body"].history()["t"][-1])
                gps_t = float(sim.read("vehicle/sensors/gps/gps").time)
                return res, wake_s, link, sim, hist_t, gps_t
            except BaseException:
                if out is not None:
                    out["wake_s"], out["sim"] = time.monotonic() - (fired[0] or t0), sim
                    out["gps_t"] = float(sim.read("vehicle/sensors/gps/gps").time)
                    out["hist_t"] = float(sim["vehicle/body/body"].history()["t"][-1])
                raise
            finally:
                t.join(timeout=2.0)

    # 1. Pauses past the 2.0 s default with single HIL_SENSOR/HIL_GPS/HIL_STATE_QUATERNION sends and resumes cleanly.
    res1, elapsed1, link1, sim1, _, gps_t1 = _paused_step(lambda _s, lnk: (time.sleep(2.1), lnk.release.set()))
    assert res1 is True and elapsed1 >= 2.0 and sim1.results()["control_steps"] == 2 and gps_t1 == pytest.approx(0.008)
    assert (len(link1.sent["HIL_SENSOR"]), len(link1.sent["HIL_GPS"]), len(link1.sent["HIL_STATE_QUATERNION"])) == (
        2,
        2,
        2,
    )
    assert sum(t == ctrl._EXCHANGE_POLL_S for t in link1.timeouts) >= 20
    with pytest.raises(RunError, match=r"within 0\.15s"):
        _paused_step(lambda _s, _lnk: None, exchange_timeout=0.15)

    # 2. Cross-thread sim.stop() wakes <= 0.25 s and restores sim.time, live reads, history, and control_steps.
    res2, elapsed2, link2, sim2, hist_t2, gps_t2 = _paused_step(lambda s, _lnk: s.stop())
    assert res2 is False and elapsed2 <= 0.25
    assert sim2.time == pytest.approx(hist_t2) == pytest.approx(gps_t2) == pytest.approx(0.004)
    assert (
        sim2.results()["control_steps"] == 1 and len(link2.sent["HIL_SENSOR"]) == 2 and len(link2.sent["HIL_GPS"]) == 2
    )

    # 3. sim.stop() racing with a delayed reply finishes teardown before step() returns.
    res_race, _, _, sim_race, _, _ = _paused_step(lambda _s, _lnk: None, on_reply=lambda s: s.stop())
    assert res_race is False and sim_race._orch._ended is True and sim_race.results()["control_steps"] == 2

    # 4. Ctrl-C (SIGINT) interrupts pause within <= 0.25 s, runs teardown, and preserves completed tick state.
    sig_out: dict[str, object] = {}
    with pytest.raises(KeyboardInterrupt):
        _paused_step(lambda _s, _lnk: signal.raise_signal(signal.SIGINT), out=sig_out)
    sig_sim = sig_out["sim"]
    assert sig_out["wake_s"] <= 0.25 and sig_sim._orch._ended is True  # type: ignore[operator,attr-defined]
    assert sig_sim.time == pytest.approx(sig_out["hist_t"]) == pytest.approx(sig_out["gps_t"]) == pytest.approx(0.004)  # type: ignore[attr-defined]
    assert sig_sim.results()["control_steps"] == 1  # type: ignore[attr-defined]

    # 5. Degraded ContainerPeer fallback watcher at max backoff detects exit and wakes <= 0.25 s with RunError.
    reloads = threading.Event()
    reload_count = [0]

    class _DegradedContainer:
        status = "running"

        def wait(self, **kw):
            raise OSError("wait stream dropped")

        def reload(self):
            reload_count[0] += 1
            if reload_count[0] >= 3:
                reloads.set()

        def remove(self, force=False):
            pass

    cpeer = ContainerPeer.__new__(ContainerPeer)
    cpeer.name, cpeer.container, cpeer.stop_grace = "px4_sitl", "fake-px4", None
    cpeer._container, cpeer._watcher, cpeer._lost_reason, cpeer._stopped = _DegradedContainer(), None, None, False
    cpeer._watch(cpeer._container)
    assert reloads.wait(timeout=2.0)  # watcher reached _WATCH_POLL_MAX before simulating container exit
    peer_out: dict[str, object] = {}
    with pytest.raises(RunError, match="px4_sitl exited mid-run"):
        _paused_step(lambda _s, _lnk: setattr(cpeer._container, "status", "exited"), peer=cpeer, out=peer_out)
    assert peer_out["wake_s"] <= 0.25 and cpeer._container is None  # type: ignore[operator]
