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


def _scene(pos=(0.0, 0.0, 5.0), **opt):
    mb = newton.ModelBuilder()
    if opt.get("ground", True):
        mb.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(is_visible=opt.get("vis", True)))
    if opt.get("decoy"):
        mb.add_body(xform=wp.transform(wp.vec3(0, 0, 9), wp.quat_identity()), mass=1.0, label="/v_1/body")
    pfx, quat = opt.get("prefix", ""), opt.get("quat", (0, 0, 0, 1))
    dr = mb.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat(*quat)), mass=1.0, label=f"{pfx}/v/body")
    for k in range(opt.get("self_boxes", 1)):
        xf = wp.transform(wp.vec3(0, 0, -0.05 * k), wp.quat_identity())
        mb.add_shape_box(body=dr, xform=xf, hx=0.2, hy=0.2, hz=0.01)
    if opt.get("self_plane"):
        mb.add_shape_plane(body=dr, xform=wp.transform(wp.vec3(0, 0, -0.3), wp.quat_identity()), width=1.0, length=1.0)
    if (site := opt.get("site")) is not None:
        mb.add_site(body=dr, xform=wp.transform(wp.vec3(*site[0]), wp.quat(*site[1])), label=f"{pfx}/v/body/Rf")
    if (box := opt.get("box")) is not None:
        obs = mb.add_body(xform=wp.transform(wp.vec3(*box[0]), wp.quat_identity()), mass=0.0, label="/w/box")
        mb.add_shape_box(body=obs, hx=box[1][0], hy=box[1][1], hz=box[1][2])
    if (mz := opt.get("mesh_z")) is not None:
        v = np.array([[-2, -2, mz], [2, -2, mz], [2, 2, mz], [-2, 2, mz]], np.float32)
        mb.add_shape_mesh(body=-1, mesh=newton.Mesh(v, np.array([0, 1, 2, 0, 2, 3], np.int32)))
    m = mb.finalize(device=opt.get("dev", "cpu"))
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

    # Rotated Universal Scene Description (USD) forward mount + inclusive bounds and out-of-range encoding.
    m_w, s_w = _scene((0, 0, 2), box=((3, 0, 2), (0.1, 2, 2)))
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/v/body")
    p = UsdGeom.Xform.Define(st, "/v/body/Fwd")
    p.AddTranslateOp().Set(Gf.Vec3d(0.2, 0, 0))
    p.AddRotateYOp().Set(-90.0)
    rf_f = RangefinderSensor(m_w, "/v/body/Fwd", stage=st, orientation=0)
    assert rf_f.orientation == 0 and rf_f.measure(s_w) == pytest.approx(2.7, abs=2e-3)
    bkw = {"min_range": 0.7, "max_range": 10.1}
    for pos_z, skw, rkw, want in (
        (0.1, {}, {"min_range": 0.2}, 0.0),
        (0.7, {"vis": False}, bkw, 0.7),
        (0.69, {"vis": False}, bkw, 0.0),
        (10.1, {"vis": False}, bkw, 10.1),
        (10.11, {"vis": False}, bkw, 11.1),
        (60.0, {}, {"max_range": 50.0}, 51.0),
        (5.0, {"ground": False}, {"max_range": 25.0}, 26.0),
    ):
        m_b, s_b = _scene((0, 0, pos_z), self_boxes=0, **skw)
        assert RangefinderSensor(m_b, "/v/body/Rf", **rkw).measure(s_b) == pytest.approx(want)

    # Stacked parent shapes (>5 surfaces) and parent plane skip cleanly; exact parent and rotated clone site resolve.
    q30t = tuple(float(q30[i]) for i in range(4))
    m_st, s_st = _scene((0, 0, 5), vis=False, box=((0, 0, 2), (1, 1, 0.5)), self_boxes=6, self_plane=True, decoy=True)
    m_cl, s_cl = _scene((0, 0, 4), vis=False, self_boxes=0, self_plane=True, prefix="/env_0", site=((0, 0, -0.5), q30t))
    assert RangefinderSensor(m_st, "/v/body/Rf").measure(s_st) == pytest.approx(2.5, abs=2e-3)
    assert RangefinderSensor(m_cl, "/v/body/Rf").measure(s_cl) == pytest.approx(
        3.5 / math.cos(math.radians(30)), abs=2e-3
    )

    m_v, s_v = cases[0][0]
    rf = RangefinderSensor(m_v, "/v/body/Rf", rate=50.0, noise=0.05, seed=7)
    wire([Bound(s, rf, "sensor") for s in rf.stages()])
    rows = [(rf.sample(s_v, SimTime(k * 4_000_000, k)), rf.out.read()) for k in range(11)]
    assert [float(r.time) for _, r in rows] == [0.0] * 5 + [0.02] * 5 + [0.04]
    d0 = float(rows[0][1].distance)
    assert d0 != float(rows[5][1].distance) and all(0.2 <= float(r.distance) <= 50.0 for _, r in rows)
    rf.on_reset()
    rf.sample(s_v, SimTime(0, 0))
    assert float(rf.out.read().distance) == pytest.approx(d0, abs=1e-7)
    bad = ({"min_range": 5, "max_range": 5}, {"min_range": -0.1}, {"noise": -0.01}, {"rate": -1})
    for kw in (*bad, {"orientation": 256}, {"orientation": True}, {"bore_axis": (0, 0, 0)}, {"quat": (0, 0, 0, 0)}):
        with pytest.raises(ValueError):
            RangefinderSensor(m_v, "/v/body/Rf", **kw)


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.xdist_group("px4_ports")
def test_rangefinder_feeds_px4_distance_sensor_over_tcp() -> None:
    """End-to-end ``RangefinderSensor`` -> ``Px4MavlinkController`` streams MAVLink ``DISTANCE_SENSOR`` bytes."""
    m, s = _scene((0, 0, 3.45), box=((0, 0, 1), (1, 1, 0.2)))
    rf = RangefinderSensor(m, "/v/body/Rangefinder", rate=50.0, min_range=0.2, max_range=40.0, orientation=25)
    msgs, _ = _run_wire(rf, ticks=6, kind="DISTANCE_SENSOR", state=s)
    assert [(x.time_boot_ms, x.min_distance, x.max_distance, x.current_distance, x.orientation) for x in msgs] == [
        (0, 20, 4000, 225, 25),
        (20, 20, 4000, 225, 25),
    ]


@pytest.mark.gpu
def test_rangefinder_cuda_matches_cpu() -> None:
    """CUDA execution matches CPU rangefinder readings across ground plane, box obstacle, and self-body skip."""
    vals = []
    for dev in ("cuda:0", "cpu"):
        with wp.ScopedDevice(dev):
            m, s = _scene((0, 0, 5), dev=dev, box=((0, 0, 2), (1, 1, 0.5)))
            rf = RangefinderSensor(m, "/v/body/Rangefinder", rate=50.0, noise=0.05, seed=11)
            wire([Bound(st, rf, "sensor") for st in rf.stages()])
            rf.sample(s, SimTime(0, 0))
            if dev != "cpu":
                wp.synchronize()
            vals.append((rf.measure(s), float(rf.out.read().distance)))
    assert vals[0][0] == pytest.approx(2.5, abs=1e-3) and vals[0] == pytest.approx(vals[1], abs=1e-3)
