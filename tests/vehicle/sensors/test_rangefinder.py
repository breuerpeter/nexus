"""Tests for ``RangefinderSensor`` raycasting on CPU and CUDA and PX4 ``DISTANCE_SENSOR`` wiring."""

from __future__ import annotations

import math

import newton
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Usd, UsdGeom

from nexus_uav._src.core.schema import SimTime
from nexus_uav._src.core.signals import wire
from nexus_uav._src.core.stages import Bound
from nexus_uav._src.vehicle.sensors import RangefinderSensor
from tests.vehicle.controllers.px4.test_px4_avionics import _run_wire


def _scene(
    pos=(0.0, 0.0, 5.0),
    *,
    dev="cpu",
    quat=(0.0, 0.0, 0.0, 1.0),
    ground=True,
    vis=True,
    box=None,
    mesh_z=None,
    self_box=True,
):
    mb = newton.ModelBuilder()
    if ground:
        mb.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(is_visible=vis))
    drone = mb.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat(*quat)), mass=1.0, label="/v/body")
    if self_box:
        mb.add_shape_box(body=drone, hx=0.1, hy=0.1, hz=0.05)
    if box is not None:
        obs = mb.add_body(xform=wp.transform(wp.vec3(*box[0]), wp.quat_identity()), mass=0.0, label="/w/box")
        mb.add_shape_box(body=obs, hx=box[1][0], hy=box[1][1], hz=box[1][2])
    if mesh_z is not None:
        v = np.array([[-2, -2, mesh_z], [2, -2, mesh_z], [2, 2, mesh_z], [-2, 2, mesh_z]], np.float32)
        mb.add_shape_mesh(body=-1, mesh=newton.Mesh(v, np.array([0, 1, 2, 0, 2, 3], np.int32)))
    m = mb.finalize(device=dev)
    s = m.state()
    newton.eval_fk(m, m.joint_q, m.joint_qd, s)
    return m, s


@pytest.mark.usefixtures("warp_cpu")
def test_rangefinder_ground_box_mesh_mounts_bounds_rate_and_noise() -> None:
    """Covers self-body skip, planes, tilt, boxes, meshes, mounts, bounds, 50 Hz rate, noise, and validation."""
    q30 = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(30.0))
    cases = (
        (_scene((0.0, 0.0, 5.0), vis=True), 5.0),
        (_scene((0.0, 0.0, 4.2), vis=False), 4.2),  # collision-only plane -> analytic plane path
        (_scene((0.0, 0.0, 3.0), quat=tuple(float(q30[i]) for i in range(4))), 3.0 / math.cos(math.radians(30.0))),
        (_scene((0.0, 0.0, 5.0), box=((0.0, 0.0, 2.0), (1.0, 1.0, 0.5))), 2.5),
        (_scene((0.0, 0.0, 5.0), mesh_z=3.2), 1.8),
    )
    for (m, s), want in cases:
        assert RangefinderSensor(m, "/v/body/Rf").measure(s) == pytest.approx(want, abs=2e-3)

    # Rotated Universal Scene Description (USD) forward mount + bounds (< min -> 0, > max / miss -> max + 1).
    m_w, s_w = _scene((0.0, 0.0, 2.0), box=((3.0, 0.0, 2.0), (0.1, 2.0, 2.0)))
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/v/body")
    p = UsdGeom.Xform.Define(st, "/v/body/Fwd")
    p.AddTranslateOp().Set(Gf.Vec3d(0.2, 0.0, 0.0))
    p.AddRotateYOp().Set(-90.0)
    rf_f = RangefinderSensor(m_w, "/v/body/Fwd", stage=st, orientation=0)
    assert rf_f.orientation == 0 and rf_f.measure(s_w) == pytest.approx(2.7, abs=2e-3)

    for (m, s), kw, want in (
        (_scene((0.0, 0.0, 0.1), self_box=False), {"min_range": 0.2}, 0.0),
        (_scene((0.0, 0.0, 60.0), self_box=False), {"max_range": 50.0}, 51.0),
        (_scene((0.0, 0.0, 5.0), ground=False, self_box=False), {"max_range": 25.0}, 26.0),
    ):
        assert RangefinderSensor(m, "/v/body/Rf", **kw).measure(s) == pytest.approx(want)

    m_v, s_v = cases[0][0]
    rf = RangefinderSensor(m_v, "/v/body/Rf", rate=50.0, noise=0.05, seed=7)
    wire([Bound(s, rf, "sensor") for s in rf.stages()])
    rows = []
    for k in range(11):
        rf.sample(s_v, SimTime(k * 4_000_000, k))
        out = rf.out.read()
        rows.append((float(out.time), float(out.distance)))
    assert [t for t, _ in rows] == [0.0] * 5 + [0.02] * 5 + [0.04]
    assert rows[0][1] != rows[5][1] and all(0.2 <= d <= 50.0 for _, d in rows)
    rf.on_reset()
    rf.sample(s_v, SimTime(0, 0))
    assert float(rf.out.read().distance) == pytest.approx(rows[0][1], abs=1e-7)
    bad = ({"min_range": 5.0, "max_range": 5.0}, {"min_range": -0.1}, {"noise": -0.01}, {"rate": -1.0})
    bad += ({"orientation": 256}, {"orientation": True}, {"bore_axis": (0, 0, 0)}, {"quat": (0, 0, 0, 0)})
    for kw in bad:
        with pytest.raises(ValueError):
            RangefinderSensor(m_v, "/v/body/Rf", **kw)


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.xdist_group("px4_ports")
def test_rangefinder_feeds_px4_distance_sensor_over_tcp() -> None:
    """End-to-end ``RangefinderSensor`` -> ``Px4MavlinkController`` streams MAVLink ``DISTANCE_SENSOR`` bytes."""
    m, s = _scene((0.0, 0.0, 3.45), box=((0.0, 0.0, 1.0), (1.0, 1.0, 0.2)))
    rf = RangefinderSensor(m, "/v/body/Rangefinder", rate=50.0, min_range=0.2, max_range=40.0, orientation=25)
    msgs, _ = _run_wire(rf, ticks=6, kind="DISTANCE_SENSOR", state=s)
    got = [(x.time_boot_ms, x.min_distance, x.max_distance, x.current_distance, x.orientation) for x in msgs]
    assert got == [(0, 20, 4000, 225, 25), (20, 20, 4000, 225, 25)]


@pytest.mark.gpu
def test_rangefinder_cuda_matches_cpu() -> None:
    """CUDA execution matches CPU rangefinder readings across ground plane, box obstacle, and self-body skip."""
    vals = []
    for dev in ("cuda:0", "cpu"):
        with wp.ScopedDevice(dev):
            m, s = _scene((0.0, 0.0, 5.0), dev=dev, box=((0.0, 0.0, 2.0), (1.0, 1.0, 0.5)))
            rf = RangefinderSensor(m, "/v/body/Rangefinder", rate=50.0, noise=0.05, seed=11)
            wire([Bound(st, rf, "sensor") for st in rf.stages()])
            rf.sample(s, SimTime(0, 0))
            if dev != "cpu":
                wp.synchronize()
            vals.append((rf.measure(s), float(rf.out.read().distance)))
    assert vals[0][0] == pytest.approx(2.5, abs=1e-3) and vals[0][0] == pytest.approx(vals[1][0], abs=1e-3)
    assert vals[0][1] == pytest.approx(vals[1][1], abs=1e-3)
