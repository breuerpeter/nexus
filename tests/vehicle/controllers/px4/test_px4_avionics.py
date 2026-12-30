"""Wire-level and unit tests for PX4 MAVLink avionics bridges.

Covers moving-baseline Global Positioning System (GPS) heading in ``HIL_GPS.yaw``,
``DISTANCE_SENSOR`` on the Hardware In The Loop (HIL) Transmission Control Protocol (TCP) link,
and ``OBSTACLE_DISTANCE`` (plus ``LidarScan`` projection) over User Datagram Protocol (UDP).
"""

from __future__ import annotations

import math
import select
import socket
import threading
import time
import types

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core import schema as sc
from nexus_uav._src.core.clock import DeviceClock
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, wire
from nexus_uav._src.core.stages import Bound
from nexus_uav._src.vehicle.controllers.px4 import controller as ctrl
from nexus_uav._src.vehicle.sensors import GpsSensor
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.usefixtures("warp_cpu")


def _drain_udp(rx: socket.socket) -> list:
    rx.setblocking(False)
    parser, msgs = ctrl.mavutil.mavlink.MAVLink(None), []
    while True:
        try:
            msgs.extend(parser.parse_buffer(rx.recvfrom(65535)[0]) or ())
        except BlockingIOError:
            return msgs


class _Producer(Component):
    """Stand-in component writing a per-tick sequence to a named signal."""

    def __init__(self, sig_name: str, sig_type, values: list, *, shape=None, name: str | None = None) -> None:
        self.name, self.values = name or sig_name, values
        self.out = Signal(sig_name, sig_type, shape=shape)
        self._kind = "device" if shape is not None else "host"

    def stages(self):
        return [Stage("sample", self._kind, lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t) -> None:
        if t.step_index < len(self.values) and self.values[t.step_index] is not None:
            val = self.values[t.step_index]
            self.out.write([val] if self._kind == "device" else val)


def _wire_controller(controller: ctrl.Px4MavlinkController, *producers, yaw_deg: float = 0.0):
    q_w = wp.quat(1.0, 0.0, 0.0, 0.0) * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(yaw_deg))
    q4 = tuple(float(q_w[i]) for i in range(4))
    clock, plant = DeviceClock(0.004), _Producer("body/body", sc.PoseTwist, [], shape=(1,), name="plant")
    pairs = [(clock, "clock"), (plant, "physics"), *((p, "sensor") for p in producers), (controller, "controller")]
    wire([Bound(s, c, r) for c, r in pairs for s in c.stages()], [(controller, "pose", plant, "body/body")])
    plant.out.write([((0.0, 0.0, 1.0), q4, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
    next(s for s in controller.stages() if s.name == "truth").run(None)
    bq = wp.array(np.array([[0, 0, 1, *q4]], dtype=np.float32), dtype=wp.transform)
    bqd = wp.array(np.zeros((1, 6), dtype=np.float32), dtype=wp.spatial_vector)
    return clock, types.SimpleNamespace(body_q=bq, body_qd=bqd)


def _run_wire(
    *producers, ticks: int, controller: ctrl.Px4MavlinkController, yaw_deg: float = 0.0, kind: str | None = None
) -> list[object]:
    """Run ``controller`` over loopback TCP against a real pymavlink mock peer and return decoded TCP messages."""
    clock, state = _wire_controller(controller, *producers, yaw_deg=yaw_deg)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        controller.port = int(probe.getsockname()[1])
    controller.connect({})
    messages: list[object] = []
    stop = threading.Event()

    def _serve() -> None:
        sock = None
        while not stop.is_set() and sock is None:
            try:
                sock = socket.create_connection(("127.0.0.1", controller.port), timeout=0.5)
            except OSError:
                stop.wait(0.01)
        if sock is None:
            return
        mv = ctrl.mavutil.mavlink
        mav = mv.MAVLink(sock.makefile("wb", buffering=0), srcSystem=1, srcComponent=1)
        armed = mv.MAV_MODE_FLAG_SAFETY_ARMED | mv.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        try:
            while not stop.is_set():
                if not select.select([sock], [], [], 0.02)[0]:
                    continue
                if not (data := sock.recv(65536)):
                    return
                for msg in mav.parse_buffer(data) or ():
                    messages.append(msg)
                    if msg.get_type() == "HIL_SENSOR":
                        mav.hil_actuator_controls_send(msg.time_usec, [0.5] * 16, armed, 0)
        except OSError:
            pass
        finally:
            sock.close()

    peer = threading.Thread(target=_serve, daemon=True)
    peer.start()
    try:
        deadline = time.monotonic() + 2.0
        while not controller.attached and time.monotonic() < deadline:
            controller.mav.recv_match(blocking=False)
            time.sleep(0.005)
        assert controller.attached
        for tick in range(ticks):
            t = sc.SimTime(tick * 4_000_000, tick)
            clock.set(t)
            for prod in producers:
                prod.sample_wp(state, t)
            assert controller.exchange(t, timeout=2.0) is not None
        controller.close()
    finally:
        peer.join(timeout=2.0)
        stop.set()
        peer.join(timeout=3.0)
        controller.close()
    return messages if kind is None else [m for m in messages if m.get_type() == kind]


def _scan(ranges, el, az, ts_ns: int = 0, off=None) -> sc.LidarScan:
    r = np.asarray(ranges, dtype=np.float32)
    off_arr = None if off is None else np.asarray(off, dtype=np.float32)
    ts = np.full(r.shape[1], ts_ns, np.int64)
    return sc.LidarScan(r, np.asarray(el, np.float32), np.asarray(az, np.float32), ts, off_arr)


def test_encode_gps_yaw_and_real_tcp_hil_gps_wire():
    """``HIL_GPS.yaw`` encodes ``NaN`` as 0, wraps North to 36000, rejects ``±inf``, and matches real TCP frames."""
    enc = ctrl._encode_gps_yaw
    got = [enc(x) for x in (math.nan, 0.0, -1e-9, math.radians(0.01), math.radians(359.99))]
    assert got == [0, 36000, 36000, 1, 35999] and 1 <= enc(1e308) <= 36000
    for bad in (math.inf, -math.inf):
        with pytest.raises(RunError, match=r"Px4MavlinkController.*gps\.yaw"):
            enc(bad)

    c0 = ctrl.Px4MavlinkController(ip="127.0.0.1")
    gps_off = _run_wire(GpsSensor(*sv.mounted()), ticks=2, controller=c0, yaw_deg=90.0, kind="HIL_GPS")
    assert len(gps_off) == 2 and all(m.yaw == 0 for m in gps_off)

    for yaw_deg, want in ((0.0, 36000), (90.0, 9000), (180.0, 18000), (270.0, 27000)):
        c = ctrl.Px4MavlinkController(ip="127.0.0.1")
        gps_sensor = GpsSensor(*sv.mounted(), report_heading=True)
        (gps_msg,) = _run_wire(gps_sensor, ticks=1, controller=c, yaw_deg=yaw_deg, kind="HIL_GPS")
        assert gps_msg.yaw == want


def test_distance_sensor_bridge_wire_cadence_saturation_and_multi_sensor():
    """``RangeSample`` emits ``DISTANCE_SENSOR`` on fresh timestamps with exact cm conversion, clamping, and ids."""
    rows = [
        (math.nan, 1.0, 0.2, 50.0, 25),
        (0.004, 2.346, 0.2, 50.0, 25),
        (0.004, 9.99, 0.2, 50.0, 25),
        (0.012, 900.0, -1.0, 700.0, 0),
    ]
    down = _Producer("rangefinder", sc.RangeSample, rows, shape=(1,), name="range_down")
    fwd = _Producer("rangefinder", sc.RangeSample, [(0.0, 4.2, 0.3, 30.0, 0)], shape=(1,), name="range_fwd")
    c = ctrl.Px4MavlinkController(ip="127.0.0.1")
    d0, d1, d2 = _run_wire(down, fwd, ticks=4, controller=c, kind="DISTANCE_SENSOR")
    got0 = (d0.time_boot_ms, d0.id, d0.current_distance, d0.orientation, d0.type, d0.covariance)
    got1 = (d1.time_boot_ms, d1.id, d1.min_distance, d1.max_distance, d1.current_distance, d1.orientation)
    got2 = (d2.time_boot_ms, d2.id, d2.min_distance, d2.max_distance, d2.current_distance)
    assert (got0, got1, got2) == ((0, 1, 420, 0, 0, 255), (4, 0, 20, 5000, 235, 25), (12, 0, 0, 65535, 65535))


def test_lidar_scan_to_obstacle_distance_projection_filtering_and_validation():
    """``lidar_scan_to_obstacle_distance`` projects Forward Left Up (FLU) scans to 72 Forward Right Down (FRD) bins."""
    proj = sc.lidar_scan_to_obstacle_distance
    empty = _scan(np.zeros((2, 72)), [-5.0, 5.0], np.linspace(0.0, 360.0, 72, endpoint=False), ts_ns=250_000_000)
    out = proj(empty, min_distance_m=0.2, max_distance_m=50.0)
    assert out.time == pytest.approx(0.25) and out.distances_cm.dtype == np.uint16 and np.all(out.distances_cm == 5001)
    assert (out.min_distance_cm, out.max_distance_cm, out.increment_deg, out.frame) == (20, 5000, 5.0, 12)
    assert np.all(proj(_scan(np.zeros((0, 0)), [], []), max_distance_m=20.0).distances_cm == 2001)

    r = np.zeros((3, 5), dtype=np.float32)
    r[0, 0], r[0, 4], r[0, 1], r[0, 2], r[0, 3] = 4.5, 2.0, 3.0, 6.0, 5.0
    r[1, 3], r[2, 2], r[1, 0], r[2, 0], r[2, 1] = 1.6, 3.0, math.nan, math.inf, 0.05
    obs = proj(_scan(r, [0.0, 30.0, -45.0], [0.0, 90.0, 180.0, 270.0, 1.0]))
    want18 = round(160.0 * math.cos(math.radians(30.0)))
    assert [int(obs.distances_cm[i]) for i in (0, 18, 36, 54)] == [200, want18, 600, 300]
    assert np.all(np.delete(obs.distances_cm, [0, 18, 36, 54]) == 10001)
    assert proj(_scan([[4.0]], [0.0], [0.0], off=[-90.0])).distances_cm[18] == 400
    for bad in ({"max_distance_m": 700.0}, {"z_min_m": 2.0, "z_max_m": 1.0}, {"frame": 300}):
        with pytest.raises(ValueError):
            proj(empty, **bad)


def test_obstacle_distance_udp_bridge_direct_lidar_and_unwired():
    """``Px4MavlinkController`` streams ``OBSTACLE_DISTANCE`` over UDP when wired and opens no socket otherwise."""
    scan, pts = _scan([[3.5]], [0.0], [270.0], ts_ns=4_000_000), np.zeros((0, 3), dtype=np.float32)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        rx_port = rx.getsockname()[1]

        c_idle = ctrl.Px4MavlinkController(ip="127.0.0.1", obstacle_port=rx_port)
        _run_wire(_Producer("lidar", sc.PointCloud, [sc.PointCloud(0.0, pts, scan=scan)]), ticks=1, controller=c_idle)
        assert c_idle._obs_sock is None and _drain_udp(rx) == []

        obs0 = sc.lidar_scan_to_obstacle_distance(scan, time=0.0, max_distance_m=40.0)
        obs_dup = sc.lidar_scan_to_obstacle_distance(scan, time=0.0, max_distance_m=40.0)
        c_dir = ctrl.Px4MavlinkController(ip="127.0.0.1", obstacle_port=rx_port)
        _run_wire(_Producer("obstacle_distance", sc.ObstacleDistance, [obs0, obs_dup]), ticks=2, controller=c_dir)
        (m,) = _drain_udp(rx)
        got = (m.increment, m.increment_f, m.min_distance, m.max_distance, m.angle_offset, m.frame)
        assert m.get_type() == "OBSTACLE_DISTANCE" and m.get_srcComponent() == 196
        assert got == (5, 5.0, 20, 4000, 0.0, 12) and m.distances[18] == 350 and m.distances[0] == 4001

        c_lid = ctrl.Px4MavlinkController(ip="127.0.0.1", obstacle_distance=True, obstacle_port=rx_port)
        clouds = [sc.PointCloud(0.0, pts), sc.PointCloud(0.004, pts, scan=scan)]
        _run_wire(_Producer("lidar", sc.PointCloud, clouds), ticks=2, controller=c_lid)
        (ml,) = _drain_udp(rx)
        assert ml.distances[18] == 350 and ml.distances[0] == 10001


def test_non_finite_rangefinder_and_obstacle_fail_atomically_and_reset():
    """Invalid rangefinder or obstacle payloads raise ``RunError`` before any send, and ``on_reset`` clears state."""
    sent: list[str] = []
    no_send = types.SimpleNamespace(
        target_system=0,
        target_component=0,
        hil_sensor_send=lambda *a: sent.append("HIL_SENSOR"),
        distance_sensor_send=lambda *a: sent.append("DISTANCE_SENSOR"),
        recv_match=lambda **kw: (_ for _ in ()).throw(AssertionError("must fail before recv_match")),
    )
    no_send.mav = no_send

    bad_r = _Producer("rangefinder", sc.RangeSample, [(0.0, math.nan, 0.2, 50.0, 25)], shape=(1,))
    bad_o = _Producer(
        "obstacle_distance", sc.ObstacleDistance, [sc.ObstacleDistance(0.0, np.zeros(10, np.uint16), 20, 4000)]
    )
    c = ctrl.Px4MavlinkController()
    _wire_controller(c, bad_r, bad_o)
    c.mav, c.proto = no_send, no_send
    c._obs_sock, c._obs_mav = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ctrl.mavutil.mavlink.MAVLink(None)
    try:
        bad_r.sample_wp(None, sc.SimTime(0, 0))
        with pytest.raises(RunError, match=r"Px4MavlinkController.*rangefinder\.distance"):
            c.exchange(sc.SimTime(0, 0), timeout=0.1)
        assert sent == [] and c._range_sent == {}

        bad_r.out.write([(math.nan, 1.0, 0.2, 50.0, 25)])
        bad_o.sample_wp(None, sc.SimTime(0, 0))
        with pytest.raises(RunError, match=r"Px4MavlinkController.*distances_cm"):
            c.exchange(sc.SimTime(0, 0), timeout=0.1)
        assert sent == [] and c._obs_sent == {}
        c._range_sent[0], c._obs_sent[("obs", 0)] = 0.0, 0.0
        c.on_reset([0])
        assert c._range_sent == {} and c._obs_sent == {}
    finally:
        c.close()
