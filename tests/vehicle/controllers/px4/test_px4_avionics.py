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
from contextlib import suppress
from dataclasses import replace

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

pytestmark = [pytest.mark.usefixtures("warp_cpu"), pytest.mark.xdist_group("px4_ports")]
_PTS0 = np.zeros((0, 3), np.float32)


def _ctrl(**kw) -> ctrl.Px4MavlinkController:
    return ctrl.Px4MavlinkController(ip="127.0.0.1", **kw)


def _drain_udp(rx: socket.socket) -> list:
    rx.setblocking(False)
    parser, msgs = ctrl.mavutil.mavlink.MAVLink(None), []
    while True:
        try:
            msgs.extend(parser.parse_buffer(rx.recvfrom(65535)[0]) or ())
        except BlockingIOError:
            return msgs


class _Producer(Component):
    def __init__(self, sig: str, typ, vals: list, *, shape=None, name: str | None = None) -> None:
        self.name, self.vals = name or sig, vals
        self.out = Signal(sig, typ, shape=shape)
        self._kind = "device" if shape is not None else "host"

    def stages(self):
        return [Stage("sample", self._kind, lambda tick: None, writes=(self.out,))]

    def sample_wp(self, state, t) -> None:
        if t.step_index < len(self.vals) and self.vals[t.step_index] is not None:
            v = self.vals[t.step_index]
            self.out.write([v] if self._kind == "device" else v)


def _wire_ctrl(controller: ctrl.Px4MavlinkController, *producers, yaw_deg: float = 0.0):
    q = wp.quat(1.0, 0.0, 0.0, 0.0) * wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(yaw_deg))
    q4 = tuple(float(q[i]) for i in range(4))
    clock, plant = DeviceClock(0.004), _Producer("body/body", sc.PoseTwist, [], shape=(1,), name="plant")
    pairs = [(clock, "clock"), (plant, "physics"), *((p, "sensor") for p in producers), (controller, "controller")]
    wire([Bound(s, c, r) for c, r in pairs for s in c.stages()], [(controller, "pose", plant, "body/body")])
    plant.out.write([((0.0, 0.0, 1.0), q4, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
    next(s for s in controller.stages() if s.name == "truth").run(None)
    bq = wp.array(np.array([[0, 0, 1, *q4]], np.float32), dtype=wp.transform)
    bqd = wp.array(np.zeros((1, 6), np.float32), dtype=wp.spatial_vector)
    return clock, types.SimpleNamespace(body_q=bq, body_qd=bqd)


def _run_wire(
    *producers, ticks: int, controller=None, yaw_deg: float = 0.0, kind=None, pre_attach=True, state=None, raw_out=None
):
    c = _ctrl() if controller is None else controller
    clock, default_state = _wire_ctrl(c, *producers, yaw_deg=yaw_deg)
    sim_state = default_state if state is None else state
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        c.port = int(probe.getsockname()[1])
    c.connect({})
    had_obs_sock, messages, stop = c._obs_sock is not None, [], threading.Event()

    def _serve() -> None:
        with suppress(OSError), socket.create_connection(("127.0.0.1", c.port), timeout=1.0) as sock:
            mv = ctrl.mavutil.mavlink
            mav = mv.MAVLink(sock.makefile("wb", buffering=0), srcSystem=1, srcComponent=1)
            armed = mv.MAV_MODE_FLAG_SAFETY_ARMED | mv.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
            while not stop.is_set():
                if not select.select([sock], [], [], 0.02)[0]:
                    continue
                if not (data := sock.recv(65536)):
                    return
                if raw_out is not None:
                    raw_out.extend(data)
                for msg in mav.parse_buffer(data) or ():
                    messages.append(msg)
                    if msg.get_type() == "HIL_SENSOR":
                        mav.hil_actuator_controls_send(msg.time_usec, [0.5] * 16, armed, 0)

    peer = threading.Thread(target=_serve, daemon=True)
    peer.start()
    try:
        if pre_attach:
            deadline = time.monotonic() + 2.0
            while not c.attached and time.monotonic() < deadline:
                c.mav.recv_match(blocking=False)
                time.sleep(0.005)
            assert c.attached
        for tick in range(ticks):
            t = sc.SimTime(tick * 4_000_000, tick)
            clock.set(t)
            for prod in producers:
                (prod.sample_wp if hasattr(prod, "sample_wp") else prod.sample)(sim_state, t)
            attached = c.attached
            ans = c.exchange(t, timeout=2.0 if attached else 0.25)
            assert not attached or ans is not None
        c.close()
    finally:
        peer.join(timeout=2.0)
        stop.set()
        peer.join(timeout=3.0)
        c.close()
    return (messages if kind is None else [m for m in messages if m.get_type() == kind]), had_obs_sock


def _scan(ranges, el, az, ts_ns: int = 0, **kw) -> sc.LidarScan:
    r = np.asarray(ranges, np.float32)
    ts = np.full(r.shape[1], ts_ns, np.int64)
    return sc.LidarScan(r, np.asarray(el, np.float32), np.asarray(az, np.float32), ts, **kw)


def test_gps_yaw_encoding_zero_init_and_tcp_wire():
    """``HIL_GPS.yaw`` maps ``NaN`` or zero-init samples to 0, wraps North to 36000, and rejects ``±inf``."""
    enc = ctrl._encode_gps_yaw
    vals = (math.nan, 0.0, -1e-9, math.radians(0.01), math.radians(359.99))
    assert [enc(x) for x in vals] == [0, 36000, 36000, 1, 35999] and 1 <= enc(1e308) <= 36000
    for bad in (math.inf, -math.inf):
        with pytest.raises(RunError, match=r"Px4MavlinkController.*gps\.yaw"):
            enc(bad)

    z = np.zeros(1, dtype=sc.GpsSample.numpy_dtype())
    z["lat"], z["lon"], z["alt"], z["fix_type"] = 47.6, -122.3, 5.0, 3
    gps_z, _ = _run_wire(_Producer("gps", sc.GpsSample, [tuple(z[0].tolist())], shape=(1,)), ticks=1, kind="HIL_GPS")
    gps_off, _ = _run_wire(GpsSensor(*sv.mounted()), ticks=2, yaw_deg=90.0, kind="HIL_GPS")
    assert len(gps_z) == 1 and gps_z[0].yaw == 0 and len(gps_off) == 2 and all(m.yaw == 0 for m in gps_off)

    for yaw_deg, want in ((0.0, 36000), (90.0, 9000), (180.0, 18000), (270.0, 27000)):
        (gm,), _ = _run_wire(GpsSensor(*sv.mounted(), report_heading=True), ticks=1, yaw_deg=yaw_deg, kind="HIL_GPS")
        assert gm.yaw == want


def test_distance_sensor_cadence_delayed_first_and_preroll_attach():
    """``RangeSample`` skips unwritten zero buffers, retains startup samples until attach, and clamps cm."""
    rows = [None, (0.004, 2.346, 0.2, 50.0, 25), (0.004, 9.99, 0.2, 50.0, 25), (0.012, 900.0, -1.0, 700.0, 0)]
    down = _Producer("rangefinder", sc.RangeSample, rows, shape=(1,), name="range_down")
    fwd = _Producer("rangefinder", sc.RangeSample, [(0.0, 4.2, 0.3, 30.0, 0)], shape=(1,), name="range_fwd")
    (d0, d1, d2), _ = _run_wire(down, fwd, ticks=4, kind="DISTANCE_SENSOR")
    assert (d0.time_boot_ms, d0.id, d0.current_distance, d0.orientation, d0.type) == (0, 1, 420, 0, 0)
    assert d0.covariance == 255 and d1.orientation == 25
    assert (d1.time_boot_ms, d1.id, d1.min_distance, d1.max_distance, d1.current_distance) == (4, 0, 20, 5000, 235)
    assert (d2.time_boot_ms, d2.min_distance, d2.max_distance, d2.current_distance) == (12, 0, 65535, 65535)
    p0 = _Producer("rangefinder", sc.RangeSample, [(0.0, 3.1, 0.2, 50.0, 25), (0.004, 2.9, 0.2, 50.0, 25)], shape=(1,))
    pr, _ = _run_wire(p0, ticks=2, kind="DISTANCE_SENSOR", pre_attach=False)
    assert [(m.time_boot_ms, m.current_distance) for m in pr] == [(0, 310), (4, 290)]


def test_lidar_scan_projection_mounts_and_validation():
    """Project Forward Left Up (FLU) and rotated mounts onto 72 body Forward Right Down (FRD) bins."""
    proj = sc.lidar_scan_to_obstacle_distance
    empty = _scan(np.zeros((2, 72)), [-5.0, 5.0], np.linspace(0.0, 360.0, 72, endpoint=False), ts_ns=250_000_000)
    assert np.all(proj(empty, min_distance_m=0.2, max_distance_m=50.0).distances_cm == 65535)
    out = proj(empty, min_distance_m=0.2, max_distance_m=50.0, clear_mask=np.ones((2, 72), bool))
    assert out.time == pytest.approx(0.25) and out.distances_cm.dtype == np.uint16 and np.all(out.distances_cm == 5001)
    assert (out.min_distance_cm, out.max_distance_cm, out.increment_deg, out.frame) == (20, 5000, 5.0, 12)
    assert np.all(proj(_scan(np.zeros((0, 0)), [], []), max_distance_m=20.0).distances_cm == 65535)

    az36 = np.linspace(0.0, 360.0, 36, endpoint=False)
    coarse = proj(_scan(np.zeros((1, 36)), [0.0], az36, clear_mask=np.ones((1, 36), bool)), max_distance_m=50.0)
    assert np.all(coarse.distances_cm[0::2] == 5001) and np.all(coarse.distances_cm[1::2] == 65535)
    # Near-occlusion overrides clear, slant-range caps vertical reach, and float32 boundary hits stay valid.
    occ = proj(_scan(np.zeros((2, 1)), [0.0, 5.0], [0.0], clear_mask=np.array([[False], [True]])), max_distance_m=50.0)
    s_sl = _scan([[0.0]], [30.0], [0.0], max_range_m=4.0, clear_mask=np.array([[True]]))
    assert occ.distances_cm[0] == 65535 and proj(s_sl, z_min_m=2.1, z_max_m=2.4).distances_cm[0] == 65535
    assert proj(_scan([[10.1]], [0.0], [0.0], max_range_m=10.1), max_distance_m=10.1).distances_cm[0] == 1010
    assert proj(_scan([[0.3]], [0.0], [0.0]), min_distance_m=0.3, max_distance_m=10.0).distances_cm[0] == 30
    assert proj(_scan([[45.0]], [0.0], [0.0]), max_distance_m=40.0).distances_cm[0] == 4001

    r = np.zeros((3, 5), np.float32)
    r[0, 0], r[0, 4], r[0, 1], r[0, 2], r[0, 3] = 4.5, 2.0, 3.0, 6.0, 5.0
    r[1, 3], r[2, 2], r[1, 0], r[2, 0], r[2, 1] = 1.6, 3.0, math.nan, math.inf, 0.05
    obs = proj(_scan(r, [0.0, 30.0, -45.0], [0.0, 90.0, 180.0, 270.0, 1.0]))
    want = [200, round(160.0 * math.cos(math.radians(30.0))), 600, 300]
    assert [int(obs.distances_cm[i]) for i in (0, 18, 36, 54)] == want
    assert np.all(np.delete(obs.distances_cm, [0, 18, 36, 54]) == 65535)
    id_obs = proj(_scan([[3.0]], [0.0], [90.0], max_range_m=40.0), mount_quat_xyzw=(0.0, 0.0, 0.0, 1.0))
    assert id_obs.distances_cm[18] == 300 and id_obs.distances_cm[54] == 65535
    bad_kw = [("max_distance_m", 700.0), ("z_min_m", 2.0), ("frame", 0), ("frame", 300), ("mount_quat_xyzw", (0,) * 4)]
    bad_kw += [("clear_mask", np.ones((1, 72), bool)), ("clear_mask", np.ones((2, 72), int))]
    for key, val in bad_kw:
        with pytest.raises(ValueError):
            proj(empty, **{key: val})
    with pytest.raises(ValueError, match="exceeds"):
        proj(_scan([[3.0]], [0.0], [0.0], max_range_m=40.0), max_distance_m=100.0)


def test_obstacle_distance_udp_mounted_warp_lidar_and_seq_increment():
    """UDP ``OBSTACLE_DISTANCE`` increments MAVLink sequence numbers and handles mounted ``WarpLidarSensor`` scans."""
    newton, pxr = pytest.importorskip("newton"), pytest.importorskip("pxr")
    from nexus_uav._src.vehicle.sensors.warp_lidar import WarpLidarSensor

    class _TaggedLidar(WarpLidarSensor):
        def sample(self, state, t) -> None:
            super().sample(state, t)
            if (pc := self.out.buffer.value) is not None and pc.scan is not None:
                q = wp.transform_get_rotation(self._mount_xform)
                q4 = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                m = {"min_range_m": self.min_range, "max_range_m": self.max_range, "mount_quat_xyzw": q4}
                self.out.write(
                    sc.PointCloud(pc.time, pc.points, scan=replace(pc.scan, clear_mask=pc.scan.ranges_m == 0.0, **m))
                )

    mb = newton.ModelBuilder()
    for label, pos, quat, mass, (hx, hy, hz) in (
        ("/v/body", wp.vec3(0, 0, 1.5), wp.quat(1, 0, 0, 0), 1.0, (0.05, 0.05, 0.05)),
        ("/w/r", wp.vec3(0, -3.0, 1.5), wp.quat_identity(), 0.0, (4.0, 0.05, 2.0)),
        ("/w/f", wp.vec3(45.0, 0, 1.5), wp.quat_identity(), 0.0, (0.05, 8.0, 2.0)),
    ):
        b = mb.add_body(xform=wp.transform(pos, quat), mass=mass, label=label)
        mb.add_shape_box(body=b, hx=hx, hy=hy, hz=hz)
    model = mb.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        rx_port = rx.getsockname()[1]
        scan = _scan([[3.5]], [0.0], [270.0], ts_ns=4_000_000, max_range_m=40.0, mount_quat_xyzw=(1.0, 0.0, 0.0, 0.0))
        p_idle = _Producer("lidar", sc.PointCloud, [sc.PointCloud(0.0, _PTS0, scan=scan)])
        _, had_idle = _run_wire(p_idle, ticks=1, controller=_ctrl(obstacle_port=rx_port))
        assert not had_idle and _drain_udp(rx) == []

        obs0 = sc.lidar_scan_to_obstacle_distance(scan, time=0.0, max_distance_m=40.0)
        p_dir = _Producer("obstacle_distance", sc.ObstacleDistance, [obs0, obs0])
        _, had_dir = _run_wire(p_dir, ticks=2, controller=_ctrl(obstacle_port=rx_port))
        (md,) = _drain_udp(rx)
        assert had_dir and md.distances[18] == 350 and md.distances[0] == 65535 and md.get_srcComponent() == 196

        for mount_yaw in (0.0, 90.0):
            stage = pxr.Usd.Stage.CreateInMemory()
            lp = pxr.UsdGeom.Xform.Define(stage, "/v/body/Lidar").GetPrim()
            pxr.UsdGeom.Xformable(lp).AddTranslateOp().Set(pxr.Gf.Vec3d(0.0, 0.0, -0.1))
            if mount_yaw:
                pxr.UsdGeom.Xformable(lp).AddRotateZOp().Set(mount_yaw)
            kw = {"stage": stage, "channels": 1, "azimuth_steps": 72, "fov_v": (0.0, 0.0), "min_range": 0.2}
            lidar = _TaggedLidar(model, "/v/body/Lidar", max_range=40.0, rate=0.0, acquisition_time=False, **kw)
            c_obs = _ctrl(obstacle_distance=True, obstacle_port=rx_port)
            assert _run_wire(lidar, ticks=2, controller=c_obs, state=state)[1]
            m0, m1 = _drain_udp(rx)
            assert (m0.get_seq(), m1.get_seq(), m0.get_srcComponent(), m0.max_distance) == (0, 1, 196, 4000)
            assert (m0.distances[0], m0.distances[54]) == (4001, 4001) and 285 <= m0.distances[18] <= 305


def test_atomic_failures_missing_lidar_metadata_and_reset():
    """Invalid rangefinder, obstacle, or unconfigured lidar payloads fail atomically without advancing sequence."""
    sent: list[str] = []

    def _no_recv(**kw):
        raise AssertionError("must fail before recv_match")

    ns = types.SimpleNamespace(target_system=0, target_component=0, recv_match=_no_recv)
    ns.hil_sensor_send, ns.distance_sensor_send, ns.mav = lambda *a: sent.append("H"), lambda *a: sent.append("D"), ns
    obs_bad = sc.ObstacleDistance(0.0, np.zeros(10, np.uint16), 20, 4000)
    bad_r = _Producer("rangefinder", sc.RangeSample, [(0.0, math.nan, 0.2, 50.0, 25)], shape=(1,))
    bad_o = _Producer("obstacle_distance", sc.ObstacleDistance, [obs_bad])
    bad_l = _Producer("lidar", sc.PointCloud, [sc.PointCloud(0.0, _PTS0, scan=_scan([[3.0]], [0.0], [0.0]))])
    c = ctrl.Px4MavlinkController(obstacle_distance=True)
    _wire_ctrl(c, bad_r, bad_o, bad_l)
    c.mav, c.proto = ns, ns
    c._obs_sock, c._obs_mav = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ctrl.mavutil.mavlink.MAVLink(None)
    t0 = sc.SimTime(0, 0)
    d72 = np.full(72, 65535, np.uint16)
    pc_nomax = sc.PointCloud(0.0, _PTS0, scan=_scan([[3.0]], [0.0], [0.0], mount_quat_xyzw=(1.0, 0.0, 0.0, 0.0)))
    try:
        od = sc.ObstacleDistance
        steps = [
            (lambda: bad_r.sample_wp(None, t0), r"Px4MavlinkController.*rangefinder\.distance"),
            (lambda: bad_r.out.write([(math.nan, 1.0, 0.2, 50.0, 25)]), r"rangefinder\.time"),
            (lambda: (bad_r.out.write([(math.nan, 0.0, 0.0, 0.0, 0)]), bad_o.sample_wp(None, t0)), r"distances_cm"),
            (lambda: bad_o.out.write(od(0.0, d72, 20, 4000, frame=0)), r"\.frame"),
            (lambda: bad_o.out.write(od(0.0, d72, 20, 4000, increment_deg=-5.0)), r"increment_deg"),
            (lambda: bad_o.out.write(od(0.0, d72, 20, 4000, increment_deg=10.0)), r"increment_deg"),
            (lambda: bad_o.out.write(od(0.0, d72, 4000, 4000)), r"bounds"),
            (lambda: (bad_o.out.write(None), bad_l.sample_wp(None, t0)), r"lacks mount rotation"),
            (lambda: bad_l.out.write(pc_nomax), r"lacks max range"),
        ]
        for setup, pat in steps:
            setup()
            with pytest.raises(RunError, match=pat):
                c.exchange(t0, timeout=0.1)
        assert not (sent or c._range_sent or c._range_pending or c._obs_sent or c._obs_mav.seq)
        c._range_pending.append((0, 0.0, (0, 20, 5000, 310, 0, 0, 25, 255)))
        c._range_sent[0], c._obs_sent[("obs", 0)] = 3.2, 3.2
        c.on_reset([0])
        assert c._range_pending == [] and c._range_sent[0] == 3.2 and c._obs_sent[("obs", 0)] == 3.2
    finally:
        c.close()
