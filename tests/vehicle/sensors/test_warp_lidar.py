"""Tests for ``WarpLidarSensor`` on CPU and CUDA, including acquisition-time rolling sweeps.

Covers live Bounding Volume Hierarchy (BVH) refitting on CPU and CUDA.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Usd, UsdGeom

import nexus_uav as nx
from nexus_uav._src.core.schema import SimTime
from nexus_uav._src.vehicle.sensors.warp_lidar import WarpLidarSensor

ROOT = Path(__file__).resolve().parents[3]


def _wall_model_and_state(*, body_pos: tuple[float, float, float] = (0.0, 0.0, 1.5)) -> tuple:
    """Build a Newton model with a drone body at ``body_pos`` and a vertical wall box at ``x = 5.0``."""
    mb = newton.ModelBuilder()
    mb.add_ground_plane()
    drone = mb.add_body(
        xform=wp.transform(wp.vec3(*body_pos), wp.quat_identity()),
        mass=1.0,
        label="/vehicle/body",
    )
    mb.add_shape_box(body=drone, hx=0.1, hy=0.1, hz=0.05)
    wall = mb.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 1.5), wp.quat_identity()), mass=0.0, label="/world/wall")
    mb.add_shape_box(body=wall, hx=0.1, hy=10.0, hz=4.0)
    gate = mb.add_body(
        xform=wp.transform(wp.vec3(200.0, 200.0, 1.5), wp.quat_identity()), mass=0.0, label="/world/gate"
    )
    mb.add_shape_box(body=gate, hx=0.1, hy=2.0, hz=2.0)
    model = mb.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, state


def _mounted_stage(offset: tuple[float, float, float] = (0.0, 0.0, 0.0), yaw_deg: float = 0.0) -> Usd.Stage:
    """Author an in-memory Universal Scene Description (USD) stage with ``/vehicle/body/Lidar``."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    prim = UsdGeom.Xform.Define(stage, "/vehicle/body/Lidar")
    if any(offset):
        prim.AddTranslateOp().Set(Gf.Vec3d(*offset))
    if yaw_deg:
        prim.AddRotateZOp().Set(float(yaw_deg))
    return stage


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_snapshot_hits_wall_at_exact_world_plane_and_filters_self_hits() -> None:
    """Snapshot scan hits the front wall plane at ``x = 4.9`` and filters hits closer than ``min_range``."""
    model, state = _wall_model_and_state()
    stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=stage,
        channels=8,
        azimuth_steps=64,
        fov_v=(-10.0, 10.0),
        min_range=0.3,
        max_range=50.0,
        acquisition_time=False,
    )
    pts = lidar.scan_snapshot(state)
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0

    # No point should lie inside min_range around the sensor origin (0, 0, 1.6).
    origin = np.array([0.0, 0.0, 1.6], dtype=np.float32)
    dists = np.linalg.norm(pts - origin, axis=1)
    assert float(dists.min()) >= 0.3 - 1e-4

    # Include a close obstacle at x = 0.4 m (front face x = 0.35 m) to prove min_range actually filters close returns.
    mb_close = newton.ModelBuilder()
    drone_c = mb_close.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()), mass=1.0, label="/vehicle/body"
    )
    mb_close.add_shape_box(body=drone_c, hx=0.1, hy=0.1, hz=0.05)
    close_box = mb_close.add_body(
        xform=wp.transform(wp.vec3(0.4, 0.0, 1.6), wp.quat_identity()), mass=0.0, label="/world/close"
    )
    mb_close.add_shape_box(body=close_box, hx=0.05, hy=0.2, hz=0.2)
    wall_c = mb_close.add_body(
        xform=wp.transform(wp.vec3(5.0, 0.0, 1.5), wp.quat_identity()), mass=0.0, label="/world/wall"
    )
    mb_close.add_shape_box(body=wall_c, hx=0.1, hy=10.0, hz=4.0)
    close_model = mb_close.finalize()
    close_state = close_model.state()
    newton.eval_fk(close_model, close_model.joint_q, close_model.joint_qd, close_state)
    lidar_unfiltered = WarpLidarSensor(
        close_model,
        "/vehicle/body/Lidar",
        stage=stage,
        channels=8,
        azimuth_steps=64,
        fov_v=(-10.0, 10.0),
        min_range=0.1,
        max_range=50.0,
        acquisition_time=False,
    )
    unfiltered_pts = lidar_unfiltered.scan_snapshot(close_state)
    close_hits = unfiltered_pts[(unfiltered_pts[:, 0] > 0.25) & (unfiltered_pts[:, 0] < 0.45)]
    assert len(close_hits) >= 1 and np.allclose(close_hits[:, 0], 0.35, atol=1e-3)
    lidar_filtered = WarpLidarSensor(
        close_model,
        "/vehicle/body/Lidar",
        stage=stage,
        channels=8,
        azimuth_steps=64,
        fov_v=(-10.0, 10.0),
        min_range=0.5,
        max_range=50.0,
        acquisition_time=False,
    )
    filtered_pts = lidar_filtered.scan_snapshot(close_state)
    assert len(filtered_pts[(filtered_pts[:, 0] > 0.25) & (filtered_pts[:, 0] < 0.45)]) == 0
    assert len(filtered_pts[(filtered_pts[:, 0] > 4.0) & (filtered_pts[:, 2] > 0.2)]) >= 1

    # Forward beams hit the front face of the wall at x = 4.9 m.
    wall_hits = pts[(pts[:, 0] > 4.0) & (pts[:, 2] > 0.2)]
    assert len(wall_hits) >= 8
    assert np.allclose(wall_hits[:, 0], 4.9, atol=1e-3)

    # Moving the wall and the drone updates BVH transforms with zero stale wall or ghost drone hits.
    body_q = state.body_q.numpy().copy()
    body_q[0] = [-2.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]
    body_q[1] = [10.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]
    state.body_q.assign(body_q)
    pts_moved = lidar.scan_snapshot(state)
    moved_wall = pts_moved[(pts_moved[:, 0] > 9.0) & (pts_moved[:, 2] > 0.2)]
    assert len(moved_wall) >= 8
    assert np.allclose(moved_wall[:, 0], 9.9, atol=1e-3)
    ghost_hits = pts_moved[(pts_moved[:, 0] > -0.5) & (pts_moved[:, 0] < 5.5) & (pts_moved[:, 2] > 0.5)]
    assert len(ghost_hits) == 0

    # Moving an initially far off-beam obstacle into the beam proves _sync_bvh refreshes BVH bounds.
    body_q[0] = [0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]
    body_q[2] = [3.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]
    state.body_q.assign(body_q)
    pts_gate = lidar.scan_snapshot(state)
    gate_hits = pts_gate[(pts_gate[:, 0] > 2.5) & (pts_gate[:, 0] < 3.5) & (pts_gate[:, 2] > 0.2)]
    assert len(gate_hits) >= 8
    assert np.allclose(gate_hits[:, 0], 2.9, atol=1e-3)


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_min_range_zero_noise_yaw_reset_and_optix_bvh(monkeypatch) -> None:
    """Covers min_range=0 miss filtering, range noise, mount yaw, mid-sweep reset, cloned body, and optix BVH."""
    # min_range=0.0 on a zero-shape scene must emit zero points (clear_depth=-1 filters misses).
    mb_empty = newton.ModelBuilder()
    mb_empty.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()), mass=1.0, label="/env_0/vehicle/body"
    )
    empty_model = mb_empty.finalize()
    empty_state = empty_model.state()
    lidar_empty = WarpLidarSensor(
        empty_model,
        "/vehicle/body/Lidar",
        channels=2,
        azimuth_steps=8,
        min_range=0.0,
        max_range=50.0,
        rate=0.0,
        acquisition_time=False,
    )
    assert len(lidar_empty.scan_snapshot(empty_state)) == 0

    # Mount yaw (+90 deg) rotates column 0 (+X sensor) onto world +Y, so placing a wall on +Y proves yaw works.
    mb_yaw = newton.ModelBuilder()
    drone_y = mb_yaw.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()), mass=1.0, label="/vehicle/body"
    )
    mb_yaw.add_shape_box(body=drone_y, hx=0.05, hy=0.05, hz=0.05)
    wall_y = mb_yaw.add_body(
        xform=wp.transform(wp.vec3(0.0, 5.0, 1.5), wp.quat_identity()), mass=0.0, label="/world/wall_y"
    )
    mb_yaw.add_shape_box(body=wall_y, hx=10.0, hy=0.1, hz=4.0)
    yaw_model = mb_yaw.finalize()
    yaw_state = yaw_model.state()
    newton.eval_fk(yaw_model, yaw_model.joint_q, yaw_model.joint_qd, yaw_state)

    lidar_clean = WarpLidarSensor(
        yaw_model,
        "/vehicle/body/Lidar",
        stage=_mounted_stage(offset=(0.0, 0.0, 0.1), yaw_deg=90.0),
        channels=8,
        azimuth_steps=16,
        fov_v=(-10.0, 10.0),
        min_range=0.3,
        max_range=50.0,
        range_noise_sigma=0.0,
        rate=10.0,
        acquisition_time=True,
    )
    # Column 0 alone hits the +Y wall at y = 4.9 when yaw = +90 deg (ignoring yaw would miss it).
    col0_hits = lidar_clean._trace_columns(yaw_state, 0, 1)
    assert len(col0_hits) == 8 and np.allclose(col0_hits[:, 1], 4.9, atol=1e-3)

    # Seeded range noise perturbs returns relative to the noiseless scan and is reproducible.
    lidar_rot = WarpLidarSensor(
        yaw_model,
        "/vehicle/body/Lidar",
        stage=_mounted_stage(offset=(0.0, 0.0, 0.1), yaw_deg=90.0),
        channels=8,
        azimuth_steps=16,
        fov_v=(-10.0, 10.0),
        min_range=0.3,
        max_range=50.0,
        range_noise_sigma=0.05,
        seed=7,
        rate=10.0,
        acquisition_time=True,
    )
    lidar_rot.out.buffer = lidar_rot.out._allocate()
    clean_pts = lidar_clean.scan_snapshot(yaw_state)
    noisy_pts = lidar_rot.scan_snapshot(yaw_state)
    assert noisy_pts.shape == clean_pts.shape and len(noisy_pts) > 8
    assert not np.allclose(noisy_pts[:, 1], clean_pts[:, 1], atol=1e-3)
    assert float(np.std(noisy_pts[:, 1] - clean_pts[:, 1])) > 0.01
    lidar_rot.on_reset()
    assert np.allclose(lidar_rot.scan_snapshot(yaw_state), noisy_pts)

    # Start a rolling sweep, prove pre-reset chunks actually contain hits, then reset mid-sweep.
    lidar_rot.sample(yaw_state, SimTime(time_ns=0, step_index=0))
    lidar_rot.sample(yaw_state, SimTime(time_ns=25_000_000, step_index=1))
    assert len(lidar_rot._chunks) > 0 and sum(len(c) for c in lidar_rot._chunks) > 0
    lidar_rot.on_reset()
    assert lidar_rot._chunks == [] and lidar_rot._total_col == 0 and lidar_rot._sweep_origin_ns is None

    # Complete two revolutions, then reset and confirm the stale PointCloud clears while writes counter stays intact.
    lidar_rot.sample(yaw_state, SimTime(time_ns=0, step_index=0))
    lidar_rot.sample(yaw_state, SimTime(time_ns=100_000_000, step_index=2))
    assert lidar_rot.out.buffer.writes == 1 and lidar_rot.out.read() is not None
    lidar_rot.sample(yaw_state, SimTime(time_ns=200_000_000, step_index=3))
    assert lidar_rot.out.buffer.writes == 2 and lidar_rot.out.read() is not None
    lidar_rot.on_reset()
    assert lidar_rot.out.read() is None
    assert lidar_rot.out.buffer.writes == 2

    # Verify _sync_bvh builds optix_shapes once and refits on later calls.
    calls: list[tuple[str, str]] = []
    lidar_rot.backend = "optix"
    monkeypatch.setattr(yaw_model, "optix_shapes", None, raising=False)
    monkeypatch.setattr(
        yaw_model,
        "bvh_build_shapes",
        lambda st, *, backend="warp", **kw: (
            calls.append(("build", backend)),
            setattr(yaw_model, "optix_shapes", object()),
        ),
    )
    monkeypatch.setattr(yaw_model, "bvh_refit_shapes", lambda st, *, backend="warp": calls.append(("refit", backend)))
    lidar_rot._sync_bvh(yaw_state)
    lidar_rot._sync_bvh(yaw_state)
    assert calls == [("build", "optix"), ("refit", "optix")]


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_acquisition_time_rolling_sweep_captures_mid_sweep_motion() -> None:
    """Rolling-shutter acquisition traces azimuth slices at each tick's live pose before emitting the full scan."""
    # Place walls on both +X (x = 4.9) and -X (x = -4.9) so azimuth 0 hits +X and azimuth pi hits -X.
    mb = newton.ModelBuilder()
    drone = mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()), mass=1.0, label="/vehicle/body")
    mb.add_shape_box(body=drone, hx=0.05, hy=0.05, hz=0.05)
    for x_pos, name in ((5.0, "/world/wall_pos"), (-5.0, "/world/wall_neg")):
        w = mb.add_body(xform=wp.transform(wp.vec3(x_pos, 0.0, 1.5), wp.quat_identity()), mass=0.0, label=name)
        mb.add_shape_box(body=w, hx=0.1, hy=10.0, hz=4.0)
    model = mb.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=stage,
        rate=10.0,
        channels=1,
        azimuth_steps=4,  # columns: 0 -> +X, 1 -> +Y, 2 -> -X, 3 -> -Y
        fov_v=(0.0, 0.0),
        min_range=0.3,
        max_range=50.0,
        acquisition_time=True,
    )
    lidar.out.buffer = lidar.out._allocate()

    # Start revolution at t = 0.0 s with drone at z = 1.5 m.
    lidar.sample(state, SimTime(time_ns=0, step_index=0))
    assert lidar.out.buffer.writes == 0

    # At t = 25 ms, trace col 0 (+X wall) while drone is at z = 1.5 m.
    lidar.sample(state, SimTime(time_ns=25_000_000, step_index=1))
    assert lidar.out.buffer.writes == 0

    # Climb the drone by +1.0 m to z = 2.5 m mid-sweep before the -X column traces.
    body_q = state.body_q.numpy().copy()
    body_q[0] = [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]
    state.body_q.assign(body_q)

    # At t = 75 ms, trace cols 1..2 (-X wall) while drone is at z = 2.5 m.
    lidar.sample(state, SimTime(time_ns=75_000_000, step_index=2))
    assert lidar.out.buffer.writes == 0

    # At t = 100 ms, finish revolution and emit one PointCloud carrying both acquisition poses.
    lidar.sample(state, SimTime(time_ns=100_000_000, step_index=3))
    assert lidar.out.buffer.writes == 1
    cloud = lidar.out.read()
    assert cloud.time == pytest.approx(0.1)
    pos_hit = cloud.points[cloud.points[:, 0] > 0.0]
    neg_hit = cloud.points[cloud.points[:, 0] < 0.0]
    assert len(pos_hit) == 1 and len(neg_hit) == 1
    assert pos_hit[0] == pytest.approx([4.9, 0.0, 1.6], abs=1e-3)
    assert neg_hit[0] == pytest.approx([-4.9, 0.0, 2.6], abs=1e-3)


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_exact_cadence_and_boundary_overflow_pose() -> None:
    """Rolling sweeps obey exact fixed-origin cadence (15 Hz) and trace boundary-crossing overflow at the live pose."""
    # Exact cadence: at 15 Hz on a 250 Hz (4 ms) loop, the third scan completes at exactly 200 ms (not 204 ms).
    model, state = _wall_model_and_state()
    lidar_15 = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=_mounted_stage(offset=(0.0, 0.0, 0.1)),
        rate=15.0,
        channels=1,
        azimuth_steps=16,
        fov_v=(0.0, 0.0),
        acquisition_time=True,
    )
    lidar_15.out.buffer = lidar_15.out._allocate()
    emit_times_ms: list[int] = []
    prev_writes = 0
    for step in range(52):
        ms = step * 4
        lidar_15.sample(state, SimTime(time_ns=ms * 1_000_000, step_index=step))
        if lidar_15.out.buffer.writes > prev_writes:
            prev_writes = lidar_15.out.buffer.writes
            emit_times_ms.append(ms)
    assert emit_times_ms == [68, 136, 200]

    # Boundary-crossing overflow: at 20 Hz on a 250 Hz loop, the tick at 52 ms finishes rev 0 and covers cols [0, 40)
    # of rev 1 (1024 cols/rev). Moving the drone after 52 ms must leave those overflow cols at the 52 ms pose.
    lidar_20 = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=_mounted_stage(offset=(0.0, 0.0, 0.1)),
        rate=20.0,
        channels=1,
        azimuth_steps=1024,
        fov_v=(0.0, 0.0),
        acquisition_time=True,
    )
    lidar_20.out.buffer = lidar_20.out._allocate()
    lidar_20.sample(state, SimTime(time_ns=0, step_index=0))
    lidar_20.sample(state, SimTime(time_ns=48_000_000, step_index=12))
    assert lidar_20.out.buffer.writes == 0
    # At 52 ms, drone is at z = 1.5 m (sensor z = 1.6 m); rev 0 emits and rev 1 traces cols [0, 40) including col 0 (+X).
    lidar_20.sample(state, SimTime(time_ns=52_000_000, step_index=13))
    assert lidar_20.out.buffer.writes == 1
    assert lidar_20._total_col == 1064
    # Climb the drone by +1.0 m BEFORE the 56 ms tick and finish rev 1 at 100 ms.
    body_q = state.body_q.numpy().copy()
    body_q[0] = [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]
    state.body_q.assign(body_q)
    lidar_20.sample(state, SimTime(time_ns=56_000_000, step_index=14))
    lidar_20.sample(state, SimTime(time_ns=100_000_000, step_index=25))
    assert lidar_20.out.buffer.writes == 2
    rev1_pts = lidar_20.out.read().points
    wall_hits = rev1_pts[(rev1_pts[:, 0] > 4.0) & (rev1_pts[:, 2] > 0.5)]
    # Cols 0..39 (y in [0, 4.9 * tan(39 * 2*pi / 1024)] ~= [0, 1.20 m]) trace at 52 ms (z = 1.6 m),
    # while col 40 onward (y > 1.21 m and negative-y tail) trace after the climb (z = 2.6 m).
    early_hits = wall_hits[(wall_hits[:, 1] >= 0.0) & (wall_hits[:, 1] < 1.21)]
    late_hits = wall_hits[(wall_hits[:, 1] > 1.21) | (wall_hits[:, 1] < -0.5)]
    assert len(early_hits) == 40 and np.allclose(early_hits[:, 2], 1.6, atol=1e-3)
    assert len(late_hits) >= 40 and np.allclose(late_hits[:, 2], 2.6, atol=1e-3)


@pytest.mark.gpu
def test_warp_lidar_cuda_rolling_sweep_bvh_refit_and_no_ovrtx() -> None:
    """CUDA ray-tracing refits moved obstacles and runs rolling-shutter sweeps without ``ovrtx`` or ``ovstage``."""
    had_ovrtx = "ovrtx" in sys.modules
    had_ovstage = "ovstage" in sys.modules
    with wp.ScopedDevice("cuda"):
        model, state = _wall_model_and_state()
        lidar = WarpLidarSensor(
            model,
            "/vehicle/body/Lidar",
            stage=_mounted_stage(offset=(0.0, 0.0, 0.1)),
            rate=10.0,
            channels=8,
            azimuth_steps=64,
            fov_v=(-10.0, 10.0),
            acquisition_time=True,
        )
        lidar.out.buffer = lidar.out._allocate()
        lidar.sample(state, SimTime(time_ns=0, step_index=0))
        lidar.sample(state, SimTime(time_ns=50_000_000, step_index=1))
        body_q = state.body_q.numpy().copy()
        body_q[1] = [8.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]
        state.body_q.assign(body_q)
        lidar.sample(state, SimTime(time_ns=100_000_000, step_index=2))
        assert lidar.out.buffer.writes == 1
        pts = lidar.out.read().points
        wall_hits = pts[(pts[:, 0] > 4.0) & (pts[:, 2] > 0.2)]
        assert len(wall_hits) >= 8
        # Rolling sweep captures pre-move wall hits at x = 4.9 and post-move wall hits at x = 7.9 in one cloud.
        assert np.any(np.isclose(wall_hits[:, 0], 4.9, atol=1e-3))
        assert np.any(np.isclose(wall_hits[:, 0], 7.9, atol=1e-3))
        # A full snapshot after the wall moves hits only x = 7.9.
        snap = lidar.scan_snapshot(state)
        moved_wall = snap[(snap[:, 0] > 4.0) & (snap[:, 2] > 0.2)]
        assert len(moved_wall) >= 8 and np.allclose(moved_wall[:, 0], 7.9, atol=1e-3)
        # on_reset normalizes Warp GPU arrays via as_env_ids.
        lidar.sample(state, SimTime(time_ns=150_000_000, step_index=3))
        assert lidar._sweep_origin_ns is not None
        lidar.on_reset(wp.array([1], dtype=wp.int32, device="cuda:0"))
        assert lidar._sweep_origin_ns is not None
        lidar.on_reset(wp.array([0], dtype=wp.int32, device="cuda:0"))
        assert lidar._sweep_origin_ns is None and lidar._total_col == 0 and lidar.out.read() is None
    if not had_ovrtx:
        assert "ovrtx" not in sys.modules
    if not had_ovstage:
        assert "ovstage" not in sys.modules


@pytest.mark.gpu
def test_optix_lidar_live_hits() -> None:
    """Live ``OptixLidarSensor`` traces real hits against the wall model on CUDA."""
    try:
        import warp_optix  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"warp_optix unavailable: {exc}")
    with wp.ScopedDevice("cuda:0"):
        model, state = _wall_model_and_state()
        lidar = nx.OptixLidarSensor(
            model,
            "/vehicle/body/Lidar",
            stage=_mounted_stage(offset=(0.0, 0.0, 0.1)),
            rate=10.0,
            channels=4,
            azimuth_steps=16,
        )
        pts = lidar.scan_snapshot(state)
    assert len(pts) > 0 and np.any(np.isclose(pts[:, 0], 4.9, atol=5e-2))


_SIM_CPU_WARP_LIDAR = """
import json, sys, numpy as np
from pathlib import Path
from nexus_uav import PointCloud, Registry, Sim, WarpLidarSensor
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.usd import sensor_vehicle as sv
tmp = Path(sys.argv[1])
elevs = ", ".join(f"{v:.2f}" for v in np.linspace(-15.0, 15.0, 16))
attrs = (
    "float nexus:rate = 25.0\\n"
    'token omni:sensor:Core:scanType = "ROTARY"\\n'
    'token omni:sensor:Core:rotationDirection = "CW"\\n'
    "uint omni:sensor:Core:numberOfChannels = 16\\n"
    f"float[] omni:sensor:Core:emitterState:s001:elevationDeg = [{elevs}]\\n"
    "uint omni:sensor:Core:reportRateBaseHz = 800\\n"
    "uint omni:sensor:Core:scanRateBaseHz = 25\\n"
    "float omni:sensor:Core:nearRangeM = 0.2\\n"
    "float omni:sensor:Core:farRangeM = 40.0"
)
vehicle = sv.vehicle(
    tmp,
    sv.prim("Lidar", "NexusLidarAPI", attrs, kind="OmniLidar", translate=(0.0, 0.0, 1.0)),
)
class _Sink:
    def __init__(self): self.frames = []; self.sensors = ()
    def on_start(self, *, settings=None, sensors=()): self.sensors = tuple(sensors)
    def write_block(self, histories, start, stop=None): pass
    def log_frame(self, path, frame, *, metadata=None): self.frames.append((path, frame, metadata))
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {}
sink = _Sink()
reg = Registry({"NexusLidarAPI": WarpLidarSensor})
with Sim(vehicle, scene=sv.SCENE, device="cpu", log=False, sink=sink, preset="sitl", peers=[Px4Fake()], registry=reg, run_dir=tmp / "run", max_steps=40) as sim:
    sim.run()
    cloud = sim.read("vehicle/sensors/lidar/lidar")
    lidar = next(c for c in sim._orch.sensors if isinstance(c, WarpLidarSensor))
    geom = {
        "channels": lidar.channels,
        "azimuth_steps": lidar.azimuth_steps,
        "fov_v": list(lidar.fov_v),
        "min_range": lidar.min_range,
        "max_range": lidar.max_range,
    }
meta = next(m for m in sink.sensors if m.get("kind") == "lidar")
forbidden = ("ovnewton", "ovrtx", "ovstage", "rerun", "nexus_uav._src.vehicle.sensors.rtx")
loaded = sorted(m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden))
ok = isinstance(cloud, PointCloud) and cloud.points.ndim == 2 and cloud.points.shape[1] == 3 and len(sink.frames) >= 1
print("RESULT:" + json.dumps({
    "loaded": loaded,
    "frames": len(sink.frames),
    "points": int(len(cloud.points)),
    "geom": geom,
    "local_translation": meta.get("local_translation"),
    "has_mat3": "local_mat3_rows" in meta,
    "ok": bool(ok),
}))
"""


@pytest.mark.xdist_group("px4_ports")
def test_sim_flies_lidar_vehicle_on_cpu_with_warp_lidar_and_zero_rtx_or_rerun(tmp_path) -> None:
    """End-to-end ``Sim`` honors authored ``OmniLidar`` geometry and mount metadata on CPU with zero RTX or Rerun."""
    proc = subprocess.run(
        [sys.executable, "-c", _SIM_CPU_WARP_LIDAR, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT:"))[7:])
    assert payload["loaded"] == []
    assert payload["frames"] >= 1
    assert payload["geom"] == {
        "channels": 16,
        "azimuth_steps": 32,
        "fov_v": [-15.0, 15.0],
        "min_range": pytest.approx(0.2),
        "max_range": pytest.approx(40.0),
    }
    assert payload["local_translation"] == pytest.approx([0.0, 0.0, 1.0])
    assert payload["has_mat3"] is True
    assert payload["ok"] is True


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_validation_and_public_export() -> None:
    """Invalid and non-finite parameters raise ``ValueError`` and ``WarpLidarSensor`` exports lazily."""
    assert nx.WarpLidarSensor is WarpLidarSensor
    model, _state = _wall_model_and_state()
    with pytest.raises(ValueError, match="finalized Newton model"):
        WarpLidarSensor(None, "/vehicle/body/Lidar")
    with pytest.raises(ValueError, match="channels and azimuth_steps"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", channels=0)
    with pytest.raises(ValueError, match="fov_v"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", fov_v=(10.0, -10.0))
    with pytest.raises(ValueError, match="fov_v"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", fov_v=(float("nan"), 10.0))
    with pytest.raises(ValueError, match="min_range"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", min_range=5.0, max_range=5.0)
    with pytest.raises(ValueError, match="min_range"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", min_range=float("nan"), max_range=10.0)
    with pytest.raises(ValueError, match="range_noise_sigma"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", range_noise_sigma=float("nan"))
    with pytest.raises(ValueError, match="rate"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", rate=float("inf"))
    with pytest.raises(ValueError, match="backend"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="isn't a rigid body"):
        WarpLidarSensor(model, "/vehicle/missing/Lidar")
    with pytest.raises(ValueError, match="prim not found on stage"):
        WarpLidarSensor(model, "/vehicle/body/MissingLidar", stage=_mounted_stage())
    # Exact parent match wins even when a cloned sibling sits earlier in body_label.
    mb_order = newton.ModelBuilder()
    mb_order.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), label="/quad_1/body")
    mb_order.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="/quad/body")
    order_lidar = WarpLidarSensor(mb_order.finalize(), "/quad/body/Lidar", channels=4, azimuth_steps=16)
    assert order_lidar.body == 1

    # Unsupported authored OmniLidar patterns fail loudly rather than silently falling back to defaults.
    from pxr import Sdf

    bad_scan = _mounted_stage()
    bad_scan.GetPrimAtPath("/vehicle/body/Lidar").CreateAttribute(
        "omni:sensor:Core:scanType", Sdf.ValueTypeNames.Token
    ).Set("SOLID_STATE")
    with pytest.raises(ValueError, match="unsupported OmniLidar scanType"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", stage=bad_scan)

    bad_multi = _mounted_stage()
    bad_multi.GetPrimAtPath("/vehicle/body/Lidar").CreateAttribute(
        "omni:sensor:Core:emitterState:s002:elevationDeg", Sdf.ValueTypeNames.FloatArray
    ).Set([0.0])
    with pytest.raises(ValueError, match="multiple emitter states"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", stage=bad_multi)

    bad_window = _mounted_stage()
    prim_w = bad_window.GetPrimAtPath("/vehicle/body/Lidar")
    prim_w.CreateAttribute("omni:sensor:Core:validStartAzimuthDeg", Sdf.ValueTypeNames.Float).Set(-45.0)
    prim_w.CreateAttribute("omni:sensor:Core:validEndAzimuthDeg", Sdf.ValueTypeNames.Float).Set(45.0)
    with pytest.raises(ValueError, match="partial OmniLidar azimuth window"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", stage=bad_window)

    bad_mismatch = _mounted_stage()
    prim_m = bad_mismatch.GetPrimAtPath("/vehicle/body/Lidar")
    prim_m.CreateAttribute("omni:sensor:Core:numberOfChannels", Sdf.ValueTypeNames.UInt).Set(16)
    prim_m.CreateAttribute("omni:sensor:Core:emitterState:s001:elevationDeg", Sdf.ValueTypeNames.FloatArray).Set(
        [-5.0, 0.0, 5.0]
    )
    with pytest.raises(ValueError, match="numberOfChannels"):
        WarpLidarSensor(model, "/vehicle/body/Lidar", stage=bad_mismatch)

    # Slice buffer cache stays bounded across many distinct slice widths (no quadratic memory growth).
    bounded = WarpLidarSensor(model, "/vehicle/body/Lidar", channels=4, azimuth_steps=64)
    for width in range(1, 12):
        bounded._slice_buffers(width)
    assert len(bounded._slice_cache) <= 4


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_honors_usd_azimuth_without_elevation_and_cw_nonuniform_world_hits() -> None:
    """Authored ``azimuthDeg`` works without ``elevationDeg``, and CW nonuniform scans hit expected world coordinates."""
    from pxr import Sdf

    model, state = _wall_model_and_state()

    # Case 1: emitterState azimuthDeg authored without elevationDeg still sets channel count and horizontal offsets.
    az_stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    az_prim = az_stage.GetPrimAtPath("/vehicle/body/Lidar")
    az_prim.CreateAttribute("omni:sensor:Core:emitterState:s001:azimuthDeg", Sdf.ValueTypeNames.FloatArray).Set(
        [0.0, 15.0]
    )
    az_lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=az_stage,
        azimuth_steps=4,  # base azimuths 0, 90, 180, 270 deg -> only col 0 hits the wall at x = 4.9 m
        fov_v=(0.0, 0.0),
        acquisition_time=False,
    )
    assert az_lidar.channels == 2
    pts = az_lidar.scan_snapshot(state)
    wall = pts[(pts[:, 0] > 4.0) & (pts[:, 2] > 0.5)]
    # Channel 0 shoots at 0 deg (y = 0); channel 1 shoots at +15 deg (y = 4.9 * tan(15 deg) ~= 1.313 m).
    ys = np.sort(wall[:, 1])
    assert len(ys) == 2
    assert ys[0] == pytest.approx(0.0, abs=1e-3)
    assert ys[1] == pytest.approx(4.9 * np.tan(np.deg2rad(15.0)), abs=5e-3)

    # Case 2: CW rolling sweep with nonuniform elevationDeg and startAzimuthOffsetDeg hits expected world coordinates.
    cw_stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    cw_prim = cw_stage.GetPrimAtPath("/vehicle/body/Lidar")
    cw_prim.CreateAttribute("omni:sensor:Core:rotationDirection", Sdf.ValueTypeNames.Token).Set("CW")
    cw_prim.CreateAttribute("omni:sensor:Core:startAzimuthOffsetDeg", Sdf.ValueTypeNames.Float).Set(10.0)
    cw_prim.CreateAttribute("omni:sensor:Core:emitterState:s001:elevationDeg", Sdf.ValueTypeNames.FloatArray).Set(
        [-5.0, 0.0, 12.0]
    )
    cw_lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=cw_stage,
        rate=10.0,
        azimuth_steps=36,  # 10 deg per column: CW col 0 = +10 deg, col 1 = 0 deg, col 2 = -10 deg
        acquisition_time=True,
    )
    cw_lidar.out.buffer = cw_lidar.out._allocate()
    # Trace first half of CW revolution (cols 0..17, covering +10, 0, -10 deg -> y > 0, y = 0, y < 0) at z = 1.6 m.
    cw_lidar.sample(state, SimTime(time_ns=0, step_index=0))
    cw_lidar.sample(state, SimTime(time_ns=50_000_000, step_index=1))
    # Climb the drone by +1.0 m before the second half (cols 18..35, behind the drone, then back toward +20 deg).
    body_q = state.body_q.numpy().copy()
    body_q[0] = [0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]
    state.body_q.assign(body_q)
    cw_lidar.sample(state, SimTime(time_ns=100_000_000, step_index=2))
    assert cw_lidar.out.buffer.writes == 1
    cw_pts = cw_lidar.out.read().points
    cw_wall = cw_pts[(cw_pts[:, 0] > 4.0) & (cw_pts[:, 2] > 0.2)]
    # Col 1 (0 deg, y ~= 0) traces in the first half (sensor z = 1.6 m) across nonuniform elevations [-5, 0, +12] deg.
    center_col = cw_wall[np.abs(cw_wall[:, 1]) < 0.05]
    expected_z = np.sort(1.6 + 4.9 * np.tan(np.deg2rad([-5.0, 0.0, 12.0])))
    assert len(center_col) == 3
    assert np.allclose(np.sort(center_col[:, 2]), expected_z, atol=5e-3)
    # In CW order, negative-y columns (-10 deg, col 2) trace in the first half (z = 1.6 m at el = 0),
    # while +20 deg (col 35) traces in the second half after the climb (z = 2.6 m at el = 0).
    neg_y_col = cw_wall[np.isclose(cw_wall[:, 1], -4.9 * np.tan(np.deg2rad(10.0)), atol=0.05)]
    pos20_col = cw_wall[np.isclose(cw_wall[:, 1], 4.9 * np.tan(np.deg2rad(20.0)), atol=0.05)]
    assert len(neg_y_col) == 3 and np.any(np.isclose(neg_y_col[:, 2], 1.6, atol=5e-3))
    assert len(pos20_col) == 3 and np.any(np.isclose(pos20_col[:, 2], 2.6, atol=5e-3))


@pytest.mark.usefixtures("warp_cpu")
def test_optix_lidar_subclass_extent_and_bvh_dedup(monkeypatch, caplog) -> None:
    """``OptixLidarSensor`` defaults to ``optix`` with ``optix_extent`` and shares per-tick BVH refit dedup."""
    import logging
    from types import SimpleNamespace

    from nexus_uav import BuildContext, OptixLidarSensor, Registry, WarpCameraSensor
    from nexus_uav._src.core.signals import HostBuffer

    p = "/vehicle/body/Lidar"
    assert nx.OptixLidarSensor is OptixLidarSensor and issubclass(OptixLidarSensor, WarpLidarSensor)
    assert Registry({"NexusLidarAPI": OptixLidarSensor}).resolve("NexusLidarAPI") is OptixLidarSensor
    with pytest.raises(ValueError, match="OptixLidarSensor"):
        OptixLidarSensor(None, p)
    model, state = _wall_model_and_state()
    monkeypatch.setitem(sys.modules, "warp_optix", None)
    with pytest.raises(RuntimeError, match=r"(?i)optix"):
        OptixLidarSensor(model, p, channels=2, azimuth_steps=8)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="optix_extent"):
            WarpLidarSensor(model, p, channels=2, azimuth_steps=8, optix_extent=bad)  # type: ignore[arg-type]

    backends, real_sc = [], __import__("newton.sensors", fromlist=["SensorCamera"]).SensorCamera

    class _MockSC(real_sc):
        def __init__(self, m, **kw):
            backends.append(str(kw.get("backend")))
            super().__init__(m, **{**kw, "backend": "warp"})

    monkeypatch.setattr("newton.sensors.SensorCamera", _MockSC)
    ctx = BuildContext(stage=_mounted_stage(), model=model, num_envs=1, prim_path=p, seed=0)
    optix_lidar = OptixLidarSensor.from_usd(ctx, {"rate": 10.0})
    assert (optix_lidar.backend, optix_lidar.optix_extent, backends[-1]) == ("optix", 500.0, "optix")
    assert optix_lidar.recording_metadata()["source"] == "OptixLidarSensor"

    extents: list[float | None] = []
    fake_optix = SimpleNamespace(extent=500.0, out_of_cell=wp.array([1], dtype=wp.int32, device="cpu"))
    monkeypatch.setattr(model, "optix_shapes", None, raising=False)
    monkeypatch.setattr(
        model,
        "bvh_build_shapes",
        lambda st, *, backend="warp", optix_extent=None, **kw: (
            extents.append(optix_extent),
            setattr(model, "optix_shapes", fake_optix),
        ),
    )
    with caplog.at_level(logging.WARNING, logger="nexus"):
        optix_lidar._sync_bvh(state)
    assert extents == [500.0] and any("optix_extent" in r.message for r in caplog.records)

    refits, orig_refit = [0], model.bvh_refit_shapes
    monkeypatch.setattr(
        model,
        "bvh_refit_shapes",
        lambda st, *, backend="warp": (refits.__setitem__(0, refits[0] + 1), orig_refit(st, backend=backend))[1],
    )
    cam = WarpCameraSensor(model, "/vehicle/body/Cam", width=8, height=6, rate=0.0)
    lidar = WarpLidarSensor(model, p, channels=2, azimuth_steps=8, rate=0.0, acquisition_time=False)
    cam.out.buffer, lidar.out.buffer = HostBuffer(), lidar.out._allocate()
    t1 = SimTime(time_ns=4_000_000, step_index=1)
    cam.sample(state, t1)
    lidar.sample(state, t1)
    assert refits[0] == 1
    lidar.scan_snapshot(state)
    assert refits[0] == 2

    # Unsupported OmniLidar patterns name OptixLidarSensor when raised through OptixLidarSensor.
    from pxr import Sdf

    bad_scan = _mounted_stage()
    bad_scan.GetPrimAtPath(p).CreateAttribute("omni:sensor:Core:scanType", Sdf.ValueTypeNames.Token).Set("SOLID_STATE")
    with pytest.raises(ValueError, match="OptixLidarSensor supports 'ROTARY' only"):
        OptixLidarSensor(model, p, stage=bad_scan)
    bad_multi = _mounted_stage()
    bad_multi.GetPrimAtPath(p).CreateAttribute(
        "omni:sensor:Core:emitterState:s002:elevationDeg", Sdf.ValueTypeNames.FloatArray
    ).Set([0.0])
    with pytest.raises(ValueError, match="OptixLidarSensor supports single-state rotary patterns"):
        OptixLidarSensor(model, p, stage=bad_multi)
    bad_win = _mounted_stage()
    prim_w = bad_win.GetPrimAtPath(p)
    prim_w.CreateAttribute("omni:sensor:Core:validStartAzimuthDeg", Sdf.ValueTypeNames.Float).Set(0.0)
    prim_w.CreateAttribute("omni:sensor:Core:validEndAzimuthDeg", Sdf.ValueTypeNames.Float).Set(180.0)
    with pytest.raises(ValueError, match="OptixLidarSensor sweeps a full 360-degree revolution"):
        OptixLidarSensor(model, p, stage=bad_win)


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_populates_structured_lidar_scan_for_snapshot_and_rolling_sweeps() -> None:
    """``WarpLidarSensor`` populates ``PointCloud.scan`` with zero no-hits and monotonic rolling timestamps."""
    from pxr import Sdf

    from nexus_uav import LidarScan

    model, state = _wall_model_and_state()

    # 1. Snapshot mode: preserves (H, W) shape, explicit 0.0 misses, exact wall range, and uniform timestamps.
    snap_lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=_mounted_stage(offset=(0.0, 0.0, 0.1)),
        rate=0.0,
        channels=4,
        azimuth_steps=16,
        fov_v=(-10.0, 10.0),
        min_range=0.3,
        max_range=50.0,
        acquisition_time=False,
    )
    snap_lidar.out.buffer = snap_lidar.out._allocate()
    snap_lidar.sample(state, SimTime(time_ns=12_000_000, step_index=3))
    snap_cloud = snap_lidar.out.read()
    assert isinstance(snap_cloud.scan, LidarScan)
    scan = snap_cloud.scan
    assert scan.ranges_m.shape == (4, 16) and scan.ranges_m.dtype == np.float32
    assert scan.elevation_deg.shape == (4,) and scan.azimuth_deg.shape == (16,)
    assert scan.col_timestamps_ns.shape == (16,) and scan.col_timestamps_ns.dtype == np.int64
    assert np.all(scan.col_timestamps_ns == 12_000_000)
    # Forward beams (col 0) hit the wall at x = 4.9 m; rear/sky beams miss with exact 0.0 range.
    assert np.all(scan.ranges_m[:, 0] > 4.8)
    assert np.any(scan.ranges_m == 0.0)
    assert int(np.count_nonzero(scan.ranges_m > 0.0)) == len(snap_cloud.points)

    # 2. Rolling-sweep mode (CW + authored elevationDeg): per-column timestamps are monotonic and non-aliasing.
    cw_stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    cw_prim = cw_stage.GetPrimAtPath("/vehicle/body/Lidar")
    cw_prim.CreateAttribute("omni:sensor:Core:rotationDirection", Sdf.ValueTypeNames.Token).Set("CW")
    cw_prim.CreateAttribute("omni:sensor:Core:emitterState:s001:elevationDeg", Sdf.ValueTypeNames.FloatArray).Set(
        [-5.0, 0.0, 5.0]
    )
    cw_prim.CreateAttribute("omni:sensor:Core:emitterState:s001:azimuthDeg", Sdf.ValueTypeNames.FloatArray).Set(
        [-1.0, 0.0, 1.0]
    )
    roll_lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=cw_stage,
        rate=10.0,
        azimuth_steps=16,
        min_range=0.3,
        max_range=50.0,
        acquisition_time=True,
    )
    roll_lidar.out.buffer = roll_lidar.out._allocate()
    for step in range(26):  # 0 ms .. 100 ms at 4 ms ticks (complete one 10 Hz revolution)
        roll_lidar.sample(state, SimTime(time_ns=step * 4_000_000, step_index=step))
    assert roll_lidar.out.buffer.writes == 1
    roll_cloud = roll_lidar.out.read()
    assert isinstance(roll_cloud.scan, LidarScan)
    rscan = roll_cloud.scan
    assert rscan.ranges_m.shape == (3, 16)
    assert np.allclose(rscan.elevation_deg, [-5.0, 0.0, 5.0])
    assert rscan.azimuth_offset_deg is not None and np.allclose(rscan.azimuth_offset_deg, [-1.0, 0.0, 1.0])
    # CW azimuth steps decrease from 0 deg.
    assert rscan.azimuth_deg[0] == pytest.approx(0.0) and rscan.azimuth_deg[1] < 0.0
    # Center elevation (row 1, el=0, az_offset=0) at col 0 hits wall at exact 4.9 m.
    assert rscan.ranges_m[1, 0] == pytest.approx(4.9, abs=2e-3)
    assert np.any(rscan.ranges_m == 0.0)
    # Per-column timestamps are monotonically non-decreasing across control ticks.
    assert np.all(np.diff(rscan.col_timestamps_ns) >= 0)
    assert int(rscan.col_timestamps_ns[0]) > 0
    assert int(rscan.col_timestamps_ns[-1]) > int(rscan.col_timestamps_ns[0])
    assert int(np.count_nonzero(rscan.ranges_m > 0.0)) == len(roll_cloud.points)

    # Copy the emitted scan array so a later reset or sweep leaves it unchanged.
    saved_ranges = rscan.ranges_m.copy()
    roll_lidar.on_reset()
    assert np.array_equal(rscan.ranges_m, saved_ranges)
    assert np.all(roll_lidar._sweep_ranges == 0.0) and np.all(roll_lidar._sweep_col_ts == 0)


_WALL_HX, _WALL_HY, _WALL_HZ = 0.1, 20.0, 5.0
_WALL_D0, _WALL_V_RAD = 6.0, -10.0
_WALL_PHI0_RAD, _WALL_OMEGA_RAD = math.radians(15.0), math.radians(300.0)
_WALL_T0_NS = 5_000_000_000  # > 2^32 ns to exercise full 64-bit timestamps


def _rotating_wall_sweep(
    *,
    clockwise: bool,
    start_az_deg: float = 0.0,
    rate: float = 10.0,
    revolutions: int = 1,
    acquisition_time: bool = True,
    channels: int = 4,
    width: int = 64,
    t0_ns: int = _WALL_T0_NS,
) -> tuple[list[nx.PointCloud], Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Run ``WarpLidarSensor`` against a rotating and approaching vertical wall and return scans and range truth."""
    from pxr import Sdf

    sensor_z = 1.6
    elev_deg = np.linspace(-9.0, 9.0, channels, dtype=np.float32)
    el_rad = np.deg2rad(elev_deg.astype(np.float64))

    mb = newton.ModelBuilder()
    drone = mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.5), wp.quat_identity()), mass=1.0, label="/vehicle/body")
    mb.add_shape_box(body=drone, hx=0.05, hy=0.05, hz=0.05)
    wall_xf = wp.transform(wp.vec3(_WALL_D0 + _WALL_HX, 0.0, sensor_z), wp.quat_identity())
    wall = mb.add_body(xform=wall_xf, mass=0.0, label="/world/wall")
    mb.add_shape_box(body=wall, hx=_WALL_HX, hy=_WALL_HY, hz=_WALL_HZ)
    model = mb.finalize()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)

    stage = _mounted_stage(offset=(0.0, 0.0, 0.1))
    prim = stage.GetPrimAtPath("/vehicle/body/Lidar")
    t_names = Sdf.ValueTypeNames
    prim.CreateAttribute("omni:sensor:Core:rotationDirection", t_names.Token).Set("CW" if clockwise else "CCW")
    if start_az_deg != 0.0:
        prim.CreateAttribute("omni:sensor:Core:startAzimuthOffsetDeg", t_names.Float).Set(float(start_az_deg))
    prim.CreateAttribute("omni:sensor:Core:emitterState:s001:elevationDeg", t_names.FloatArray).Set(elev_deg.tolist())
    lidar = WarpLidarSensor(
        model,
        "/vehicle/body/Lidar",
        stage=stage,
        rate=rate,
        azimuth_steps=width,
        min_range=0.3,
        max_range=50.0,
        acquisition_time=acquisition_time,
    )
    lidar.out.buffer = lidar.out._allocate()

    def _set_wall_pose(elapsed_s: float) -> None:
        phi, d = _WALL_PHI0_RAD + _WALL_OMEGA_RAD * elapsed_s, _WALL_D0 + _WALL_V_RAD * elapsed_s
        r_c = d + _WALL_HX
        q = state.body_q.numpy().copy()
        q[1] = [r_c * math.cos(phi), r_c * math.sin(phi), sensor_z, 0.0, 0.0, math.sin(0.5 * phi), math.cos(0.5 * phi)]
        state.body_q.assign(q)

    def _analytic_range(az_rad: np.ndarray, t_s: np.ndarray) -> np.ndarray:
        elapsed = t_s - t0_ns * 1e-9
        phi, d = _WALL_PHI0_RAD + _WALL_OMEGA_RAD * elapsed, _WALL_D0 + _WALL_V_RAD * elapsed
        rel = az_rad - phi
        cos_rel = np.cos(rel)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(cos_rel[None, :] > 1e-6, d[None, :] / (np.cos(el_rad)[:, None] * cos_rel[None, :]), 0.0)
        y_loc, z_loc = d[None, :] * np.tan(rel)[None, :], r * np.sin(el_rad)[:, None]
        inside = (cos_rel[None, :] > 1e-6) & (np.abs(y_loc) < _WALL_HY - 1e-3) & (np.abs(z_loc) < _WALL_HZ - 1e-3)
        return np.where(inside & (r >= 0.3) & (r <= 50.0), r, 0.0)

    if not acquisition_time:
        _set_wall_pose(0.1)
        lidar.sample(state, SimTime(time_ns=t0_ns + 100_000_000, step_index=25))
        return [lidar.out.read()], _analytic_range

    clouds: list[nx.PointCloud] = []
    steps = round(revolutions * 1000.0 / (rate * 4.0))
    prev_writes = 0
    for step in range(steps + 1):
        elapsed_ns = step * 4_000_000
        _set_wall_pose(elapsed_ns * 1e-9)
        lidar.sample(state, SimTime(time_ns=t0_ns + elapsed_ns, step_index=step))
        if lidar.out.buffer.writes > prev_writes:
            prev_writes = lidar.out.buffer.writes
            clouds.append(lidar.out.read())
    assert len(clouds) == revolutions
    return clouds, _analytic_range


@pytest.mark.usefixtures("warp_cpu")
def test_warp_lidar_rolling_sweep_matches_analytic_rotating_wall() -> None:
    """Rolling-sweep ranges, world hits, and per-column timestamps match an analytic rotating wall."""
    width = 64

    def _assert_world_points_on_wall(cloud: nx.PointCloud, hits: np.ndarray, col_ts: np.ndarray) -> None:
        edges = [0, *(np.flatnonzero(np.diff(col_ts) != 0) + 1).tolist(), len(col_ts)]
        hit_cols = np.concatenate([np.where(hits[:, c0:c1])[1] + c0 for c0, c1 in pairwise(edges)])
        assert len(hit_cols) == len(cloud.points)
        elapsed_h = (col_ts[hit_cols] - _WALL_T0_NS).astype(np.float64) * 1e-9
        phi_h = _WALL_PHI0_RAD + _WALL_OMEGA_RAD * elapsed_h
        plane_dist = cloud.points[:, 0] * np.cos(phi_h) + cloud.points[:, 1] * np.sin(phi_h)
        assert float(np.max(np.abs(plane_dist - (_WALL_D0 + _WALL_V_RAD * elapsed_h)))) < 1e-4

    # Check clockwise and counter-clockwise 10 Hz rolling sweeps at 4 ms ticks with 64-bit timestamps (> 2^32 ns).
    for clockwise, start_az_deg in ((True, 0.0), (False, 10.0)):
        clouds, analytic = _rotating_wall_sweep(
            clockwise=clockwise, start_az_deg=start_az_deg, rate=10.0, revolutions=1, width=width
        )
        cloud = clouds[0]
        scan = cloud.scan
        assert scan is not None
        col_ts = scan.col_timestamps_ns
        assert np.all(np.diff(col_ts) >= 0) and len(np.unique(col_ts)) == 25
        assert int(col_ts[0]) == _WALL_T0_NS + 4_000_000 and int(col_ts[-1]) == _WALL_T0_NS + 100_000_000

        az_rad = np.deg2rad(scan.azimuth_deg.astype(np.float64))
        r_exact = analytic(az_rad, col_ts.astype(np.float64) * 1e-9)
        r_static = analytic(az_rad, np.full(width, cloud.time))
        hits = scan.ranges_m > 0.0
        both_static = hits & (r_static > 0.0)
        assert np.array_equal(hits, r_exact > 0.0) and int(hits.sum()) >= 80 and int(both_static.sum()) >= 40
        assert float(np.max(np.abs(scan.ranges_m[hits] - r_exact[hits]))) < 1e-4
        assert float(np.max(np.abs(scan.ranges_m[both_static] - r_static[both_static]))) > 5.0
        _assert_world_points_on_wall(cloud, hits, col_ts)

    # Snapshot contrast at end-of-frame T matches the static wall formula to sub-millimeter precision.
    snap_clouds, snap_analytic = _rotating_wall_sweep(clockwise=True, rate=0.0, acquisition_time=False, width=width)
    snap = snap_clouds[0].scan
    assert snap is not None and np.all(snap.col_timestamps_ns == _WALL_T0_NS + 100_000_000)
    r_snap = snap_analytic(np.deg2rad(snap.azimuth_deg.astype(np.float64)), np.full(width, snap_clouds[0].time))
    snap_hits = snap.ranges_m > 0.0
    assert np.array_equal(snap_hits, r_snap > 0.0)
    assert float(np.max(np.abs(snap.ranges_m[snap_hits] - r_snap[snap_hits]))) < 1e-4

    # Boundary-crossing overflow (20 Hz at 4 ms ticks): rev 1 starts at +52 ms and completes at +100 ms.
    fast_clouds, fast_analytic = _rotating_wall_sweep(clockwise=True, rate=20.0, revolutions=2, width=width)
    rev1 = fast_clouds[1]
    assert rev1.scan is not None
    rev1_ts = rev1.scan.col_timestamps_ns
    assert int(rev1_ts[0]) == _WALL_T0_NS + 52_000_000 and int(rev1_ts[-1]) == _WALL_T0_NS + 100_000_000
    az_fast = np.deg2rad(rev1.scan.azimuth_deg.astype(np.float64))
    r_rev1 = fast_analytic(az_fast, rev1_ts.astype(np.float64) * 1e-9)
    r_rev1_static = fast_analytic(az_fast, np.full(width, rev1.time))
    rev1_hits = rev1.scan.ranges_m > 0.0
    rev1_both = rev1_hits & (r_rev1_static > 0.0)
    assert np.array_equal(rev1_hits, r_rev1 > 0.0) and int(rev1_both.sum()) >= 40
    assert float(np.max(np.abs(rev1.scan.ranges_m[rev1_hits] - r_rev1[rev1_hits]))) < 1e-4
    assert float(np.max(np.abs(rev1.scan.ranges_m[rev1_both] - r_rev1_static[rev1_both]))) > 1.0
    _assert_world_points_on_wall(rev1, rev1_hits, rev1_ts)


@pytest.mark.usefixtures("warp_cpu")
def test_enclosing_body_prefers_exact_ancestor_over_cloned_child_body() -> None:
    """Exact ancestors across the full prim hierarchy take precedence over cloned child body labels."""
    from pxr import Gf, Usd, UsdGeom

    from nexus_uav._src.usd.reader import resolve_enclosing_body
    from nexus_uav._src.vehicle.sensors._warp_bvh import match_enclosing_bodies_with_path
    from nexus_uav._src.vehicle.sensors.warp_camera import WarpCameraSensor

    mb = newton.ModelBuilder()
    mb.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), label="/quad_1/body/Pod")
    mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="/quad/body")
    model = mb.finalize()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/quad")
    UsdGeom.Xform.Define(stage, "/quad/body")
    pod = UsdGeom.Xform.Define(stage, "/quad/body/Pod")
    pod.AddTranslateOp().Set(Gf.Vec3d(0.3, 0.0, 0.2))
    lidar_prim = UsdGeom.Xform.Define(stage, "/quad/body/Pod/Lidar")
    lidar_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))
    cam_prim = UsdGeom.Camera.Define(stage, "/quad/body/Pod/Cam")
    cam_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))

    bodies = [str(label) for label in model.body_label]
    assert resolve_enclosing_body("/quad/body/Pod/Lidar", bodies) == ("/quad/body", [1])
    body_path, body_arr, _worlds = match_enclosing_bodies_with_path(model, "/quad/body/Pod/Cam", num_envs=1)
    assert body_path == "/quad/body"
    assert body_arr.tolist() == [1]

    lidar = WarpLidarSensor(model, "/quad/body/Pod/Lidar", stage=stage, channels=4, azimuth_steps=16)
    assert lidar.body == 1
    np.testing.assert_allclose(np.array(lidar._mount_xform.p), [0.3, 0.1, 0.2], atol=1e-6)

    cam = WarpCameraSensor(model, "/quad/body/Pod/Cam", stage=stage, width=16, height=12)
    assert cam.body == 1
    np.testing.assert_allclose(np.array(cam._mount_xform.p), [0.3, 0.1, 0.2], atol=1e-6)


@pytest.mark.usefixtures("warp_cpu")
def test_enclosing_body_prefers_prefixed_clone_over_root_replaced_child_and_preserves_mount_transform() -> None:
    """Prefixed clone matches on a higher ancestor beat root-replaced suffix matches on a lower ancestor."""
    from pxr import Gf, Usd, UsdGeom

    from nexus_uav._src.usd.reader import resolve_enclosing_body
    from nexus_uav._src.vehicle.sensors._warp_bvh import match_enclosing_bodies_with_path
    from nexus_uav._src.vehicle.sensors.warp_camera import WarpCameraSensor

    mb = newton.ModelBuilder()
    mb.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), label="/World/env_0/Other/body/Pod")
    mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="/World/env_0/quad/body")
    model = mb.finalize()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/quad")
    UsdGeom.Xform.Define(stage, "/quad/body")
    pod = UsdGeom.Xform.Define(stage, "/quad/body/Pod")
    pod.AddTranslateOp().Set(Gf.Vec3d(0.3, 0.0, 0.2))
    mount = UsdGeom.Xform.Define(stage, "/quad/body/Pod/Mount")
    mount.AddTranslateOp().Set(Gf.Vec3d(0.1, -0.2, 0.05))
    cam_prim = UsdGeom.Camera.Define(stage, "/quad/body/Pod/Mount/Camera")
    cam_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))

    bodies = [str(label) for label in model.body_label]
    assert resolve_enclosing_body("/quad/body/Pod/Mount/Camera", bodies) == ("/quad/body", [1])
    body_path, body_arr, _worlds = match_enclosing_bodies_with_path(model, "/quad/body/Pod/Mount/Camera", num_envs=1)
    assert body_path == "/quad/body"
    assert body_arr.tolist() == [1]

    cam = WarpCameraSensor(model, "/quad/body/Pod/Mount/Camera", stage=stage, width=16, height=12)
    assert cam.body == 1
    np.testing.assert_allclose(np.array(cam._mount_xform.p), [0.4, -0.1, 0.25], atol=1e-6)


@pytest.mark.usefixtures("warp_cpu")
@pytest.mark.parametrize(
    "distractor_label",
    ["/World/env_0/Robot/quad_motor", "/World/env_0/Robot/quad_1", "/World/env_0/Robot/quad"],
)
def test_enclosing_body_prefers_root_replaced_body_over_unrelated_quad_child(distractor_label: str) -> None:
    """Mounted sensors bind to ``/World/env_0/Robot/body`` instead of an unrelated ``quad_*`` descendant."""
    from pxr import Gf, Usd, UsdGeom

    from nexus_uav._src.usd.reader import resolve_enclosing_body
    from nexus_uav._src.vehicle.sensors._warp_bvh import match_enclosing_bodies_with_path
    from nexus_uav._src.vehicle.sensors.warp_camera import WarpCameraSensor

    mb = newton.ModelBuilder()
    mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="/World/env_0/Robot/body")
    mb.add_body(xform=wp.transform(wp.vec3(0.2, 0.2, 1.0), wp.quat_identity()), label=distractor_label)
    model = mb.finalize()

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/quad")
    UsdGeom.Xform.Define(stage, "/quad/body")
    pod = UsdGeom.Xform.Define(stage, "/quad/body/Pod")
    pod.AddTranslateOp().Set(Gf.Vec3d(0.25, -0.15, 0.1))
    lidar_prim = UsdGeom.Xform.Define(stage, "/quad/body/Pod/Lidar")
    lidar_prim.AddTranslateOp().Set(Gf.Vec3d(0.05, 0.0, 0.05))
    cam_prim = UsdGeom.Camera.Define(stage, "/quad/body/Pod/Camera")
    cam_prim.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.05, 0.1))

    bodies = [str(label) for label in model.body_label]
    assert resolve_enclosing_body("/quad/body/Pod/Camera", bodies) == ("/quad/body", [0])
    body_path, body_arr, _worlds = match_enclosing_bodies_with_path(model, "/quad/body/Pod/Lidar", num_envs=1)
    assert body_path == "/quad/body"
    assert body_arr.tolist() == [0]

    lidar = WarpLidarSensor(model, "/quad/body/Pod/Lidar", stage=stage, channels=4, azimuth_steps=16)
    assert lidar.body == 0
    np.testing.assert_allclose(np.array(lidar._mount_xform.p), [0.3, -0.15, 0.15], atol=1e-6)

    cam = WarpCameraSensor(model, "/quad/body/Pod/Camera", stage=stage, width=16, height=12)
    assert cam.body == 0
    np.testing.assert_allclose(np.array(cam._mount_xform.p), [0.25, -0.1, 0.2], atol=1e-6)
