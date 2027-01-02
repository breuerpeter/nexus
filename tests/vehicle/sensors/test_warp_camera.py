"""Unit, geometric, and end-to-end tests for :class:`nexus_uav.WarpCameraSensor`.

Covers live Bounding Volume Hierarchy (BVH) refitting on CPU and CUDA.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import newton
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Usd, UsdGeom

from nexus_uav import Image, SimTime, WarpCameraSensor
from nexus_uav._src.core.signals import HostBuffer

ROOT = Path(__file__).resolve().parents[3]


def _box_scene(device: str):
    """Build a Newton model with a ground plane, a moving camera body, and a red target box at +X."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        cam_body = builder.add_body(
            xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()),
            label="/vehicle/body",
        )
        builder.add_shape_box(cam_body, hx=0.05, hy=0.05, hz=0.05)
        target_body = builder.add_body(
            xform=wp.transform((3.0, 0.0, 1.0), wp.quat_identity()),
            label="/target",
        )
        builder.add_shape_box(target_body, hx=0.5, hy=0.5, hz=0.5)
        model = builder.finalize()
        colors = model.shape_color.numpy()
        colors[-1] = (1.0, 0.0, 0.0)
        model.shape_color.assign(colors)
        state = model.state()
    return model, state


def _forward_camera_stage():
    """Author an in-memory Universal Scene Description (USD) stage with ``/vehicle/body/FpvCam`` along body ``+X``."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    cam = UsdGeom.Camera.Define(stage, "/vehicle/body/FpvCam")
    cam.GetFocalLengthAttr().Set(18.0)
    cam.GetHorizontalApertureAttr().Set(36.0)
    cam.GetVerticalApertureAttr().Set(27.0)
    # USD camera looks along -Z with +Y up and +X right -> point -Z along body +X, +Y along body +Z.
    mount = Gf.Matrix4d(
        0, -1, 0, 0,
        0, 0, 1, 0,
        -1, 0, 0, 0,
        0.2, 0, 0, 1,
    )  # fmt: skip
    cam.AddTransformOp().Set(mount)
    return stage


@pytest.mark.usefixtures("warp_cpu")
def test_warp_camera_renders_scene_geometry_tracks_body_motion_and_reports_metadata():
    """``WarpCameraSensor`` ray-traces the red box along its mounted +X sightline and reacts when the body turns."""
    model, state = _box_scene("cpu")
    stage = _forward_camera_stage()
    cam = WarpCameraSensor(
        model,
        "/vehicle/body/FpvCam",
        stage=stage,
        width=64,
        height=48,
        rate=25.0,
        backend="warp",
        clear_color=(10, 20, 240),
    )
    cam.out.buffer = HostBuffer()
    assert cam.requires == ()
    assert [(st.name, st.kind, st.writes) for st in cam.stages()] == [("fpvcam", "host", (cam.out,))]

    meta = cam.recording_metadata()
    assert (meta["kind"], meta["name"], meta["source"]) == ("cameras", "fpvcam", "WarpCameraSensor")
    assert meta["image_feed"] is True
    assert (meta["width"], meta["height"], meta["focal_length_mm"]) == (64, 48, 18.0)
    assert meta["local_translation"] == pytest.approx([0.2, 0.0, 0.0])

    # Facing +X toward the red target box: center pixel hits red box, top corner hits blue sky clear color.
    cam.sample(state, SimTime(time_ns=4_000_000, step_index=1))
    frame_facing = cam.out.read()
    assert isinstance(frame_facing, Image)
    assert frame_facing.pixels.shape == (48, 64, 3) and frame_facing.pixels.dtype == np.uint8
    center_rgb = frame_facing.pixels[24, 32]
    corner_rgb = frame_facing.pixels[0, 0]
    assert int(center_rgb[0]) > 50 and int(center_rgb[1]) == 0 and int(center_rgb[2]) == 0
    assert tuple(int(c) for c in corner_rgb) == (10, 20, 240)

    # Move the red target box out of view and verify BVH refit updates the rendered frame immediately.
    body_q_moved = state.body_q.numpy()
    body_q_moved[1] = (-10.0, 10.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state.body_q.assign(body_q_moved)
    moved = cam.render_frame(state)
    assert tuple(int(c) for c in moved[23, 32]) == (10, 20, 240)
    assert int(moved[24, 32, 0]) < 50 and not np.array_equal(moved, frame_facing.pixels)
    # Put target back before testing camera rotation + rate decimation.
    body_q_moved[1] = (3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state.body_q.assign(body_q_moved)

    # Rotate the camera body 180 degrees around Z so upper rows show sky and lower rows show the ground plane.
    body_q = state.body_q.numpy()
    body_q[0] = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
    state.body_q.assign(body_q)
    # Non-due tick writes nothing; next due tick (+40 ms at 25 Hz) writes the turned view.
    writes_before = cam.out.buffer.writes
    cam.sample(state, SimTime(time_ns=8_000_000, step_index=2))
    assert cam.out.buffer.writes == writes_before
    cam.sample(state, SimTime(time_ns=44_000_000, step_index=11))
    frame_away = cam.out.read()
    assert tuple(int(c) for c in frame_away.pixels[23, 32]) == (10, 20, 240)
    assert int(frame_away.pixels[24, 32, 0]) < 50 and not np.array_equal(frame_away.pixels, frame_facing.pixels)

    # Resetting clears rate decimation so rewinding simulation time to 0 emits again immediately.
    cam.on_reset()
    writes_after_reset = cam.out.buffer.writes
    cam.sample(state, SimTime(time_ns=0, step_index=0))
    assert cam.out.buffer.writes == writes_after_reset + 1


@pytest.mark.usefixtures("warp_cpu")
def test_warp_camera_handles_clones_zero_shapes_square_pixels_and_optix_bvh_build(monkeypatch):
    """Covers prefixed body labels, zero-shape scenes, unauthored verticalAperture square pixels, and optix BVH build."""
    # Cloned/prefixed body label + stage=None + zero shapes renders sky clear color cleanly.
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/env_0/vehicle/body")
        empty_model = builder.finalize()
        empty_state = empty_model.state()
    cam_empty = WarpCameraSensor(
        empty_model, "/vehicle/body/FpvCam", stage=None, width=16, height=12, clear_color=(5, 15, 25)
    )
    frame = cam_empty.render_frame(empty_state)
    assert frame.shape == (12, 16, 3)
    assert np.all(frame == np.array([5, 15, 25], dtype=np.uint8))

    # Unauthored verticalAperture derives square pixels from horizontalAperture * height / width.
    model, state = _box_scene("cpu")
    # Exact parent match wins for single-view (num_envs=1), while multi-clone keeps model order matching site_indices.
    from nexus_uav._src.vehicle.sensors.sensors import site_indices

    mb_order = newton.ModelBuilder()
    b0 = mb_order.add_body(xform=wp.transform(wp.vec3(5.0, 0.0, 1.0), wp.quat_identity()), label="/quad_1/body")
    mb_order.add_site(b0, label="/quad_1/body/imu")
    b1 = mb_order.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), label="/quad/body")
    mb_order.add_site(b1, label="/quad/body/imu")
    order_model = mb_order.finalize()
    order_cam = WarpCameraSensor(order_model, "/quad/body/FpvCam", num_envs=1, width=16, height=12)
    assert order_cam.body == 1 and order_cam.num_envs == 1 and order_cam.device_output is False
    batch_cam = WarpCameraSensor(order_model, "/quad/body/FpvCam", width=16, height=12)
    _, imu_bodies = site_indices(order_model, "/quad/body/imu")
    assert batch_cam.num_envs == 2 and batch_cam.device_output is True
    assert batch_cam._bodies.numpy().tolist() == imu_bodies.tolist() == [0, 1]
    assert batch_cam.recording_metadata()["image_feed"] is False

    # Unauthored UsdGeom.Camera resolves USD's default focalLength (50 mm) and horizontalAperture (20.955 mm),
    # while keeping square-pixel verticalAperture fallback.
    stage_defaults = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage_defaults, "/vehicle/body")
    UsdGeom.Camera.Define(stage_defaults, "/vehicle/body/FpvCam")
    cam_defaults = WarpCameraSensor(model, "/vehicle/body/FpvCam", stage=stage_defaults, width=64, height=48)
    assert cam_defaults._focal_mm == pytest.approx(50.0)
    assert cam_defaults._h_aperture_mm == pytest.approx(20.955)
    assert cam_defaults._v_aperture_mm is None

    # Square-pixel fallback when authored focal/horizontal aperture leave verticalAperture unauthored.
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/vehicle/body")
    usd_cam = UsdGeom.Camera.Define(stage, "/vehicle/body/FpvCam")
    usd_cam.GetFocalLengthAttr().Set(12.0)
    usd_cam.GetHorizontalApertureAttr().Set(36.0)
    cam_sq = WarpCameraSensor(model, "/vehicle/body/FpvCam", stage=stage, width=64, height=48)
    rays = cam_sq._rays.numpy()  # (48, 64, 1, 2, 3) -> [..., 1, :] are directions
    top_center = rays[0, 32, 0, 1]
    mid_right = rays[24, 63, 0, 1]
    assert abs(top_center[1] / top_center[2]) == pytest.approx(abs(mid_right[0] / mid_right[2]) * (48 / 64), rel=0.05)

    # Reject zero focalLength instead of generating NaN/Inf rays.
    usd_cam.GetFocalLengthAttr().Set(0.0)
    with pytest.raises(ValueError, match="focalLength"):
        WarpCameraSensor(model, "/vehicle/body/FpvCam", stage=stage, width=16, height=12)

    # Verify _sync_bvh builds optix_shapes on first call and refits thereafter.
    calls: list[tuple[str, str]] = []
    cam_sq.backend = "optix"
    monkeypatch.setattr(model, "optix_shapes", None, raising=False)
    monkeypatch.setattr(
        model,
        "bvh_build_shapes",
        lambda st, *, backend="warp", **kw: (
            calls.append(("build", backend)),
            setattr(model, "optix_shapes", object()),
        ),
    )
    monkeypatch.setattr(
        model,
        "bvh_refit_shapes",
        lambda st, *, backend="warp": calls.append(("refit", backend)),
    )
    cam_sq._sync_bvh(state)
    cam_sq._sync_bvh(state)
    assert calls == [("build", "optix"), ("refit", "optix")]


@pytest.mark.usefixtures("warp_cpu")
def test_warp_camera_validation():
    """Constructor rejects missing model, bad dimensions, negative rate, bad backend, bad color, or unknown parent."""
    model, _ = _box_scene("cpu")
    with pytest.raises(ValueError, match="Newton model"):
        WarpCameraSensor(None, "/vehicle/body/Cam")
    with pytest.raises(ValueError, match="width and height"):
        WarpCameraSensor(model, "/vehicle/body/Cam", width=0, height=16)
    with pytest.raises(ValueError, match="/vehicle/body/Cam"):
        WarpCameraSensor(model, "/vehicle/body/Cam", rate=-1.0)
    with pytest.raises(ValueError, match="backend"):
        WarpCameraSensor(model, "/vehicle/body/Cam", backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="clear_color"):
        WarpCameraSensor(model, "/vehicle/body/Cam", clear_color=(0, 300, 0))
    with pytest.raises(ValueError, match="rigid body"):
        WarpCameraSensor(model, "/vehicle/missing/Cam")
    with pytest.raises(ValueError, match=r"output_color.*output_depth"):
        WarpCameraSensor(model, "/vehicle/body/Cam", output_color=False, output_depth=False)


def _depth_wall_scene(device: str, distances: tuple[float, ...] = (4.0,)):
    """Build an ``N``-env multi-world scene with flat walls at exact front-face distances from ``x = 0.2``."""
    with wp.ScopedDevice(device):
        builder, wall_shapes = newton.ModelBuilder(), []
        for dist in distances:
            tb = newton.ModelBuilder()
            b0 = tb.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/vehicle/body")
            tb.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05)
            # Mount offset +0.2 m on +X and wall hx=0.5 m -> front face sits at x = 0.2 + dist.
            b1 = tb.add_body(xform=wp.transform((0.7 + dist, 0.0, 1.0), wp.quat_identity()), label="/wall")
            tb.add_shape_box(b1, hx=0.5, hy=1.5, hz=1.5)
            builder.add_world(tb)
            wall_shapes.append(builder.shape_count - 1)
        model = builder.finalize()
        colors = model.shape_color.numpy()
        colors[wall_shapes] = (1.0, 0.0, 0.0)
        model.shape_color.assign(colors)
        return model, model.state()


def _depth_engine(model: Any, state: Any, sensors: list[Any], *, recorder: Any = None):
    from nexus_uav._src.core import Clock, TickEngine

    n = sensors[0].num_envs
    eng = TickEngine(
        clock=Clock(0.004), physics=_StaticBatchedPhysics(model, state, n, sensors[0]._bodies.numpy().tolist()),
        sensors=sensors, recorder=recorder, num_envs=n,
    )  # fmt: skip
    eng.build()
    return eng


@pytest.mark.usefixtures("warp_cpu")
def test_warp_camera_depth_single_env_color_and_depth_only(monkeypatch):
    """Single-env host/device camera supports color+depth and depth-only with analytical depths and safe Rerun metadata."""
    from nexus_uav._src.logging import rerun_logging as rl
    from nexus_uav._src.recording.recorder import Recorder

    p, stage, dp = "/vehicle/body/FpvCam", _forward_camera_stage(), "vehicle/sensors/fpvcam/camera_depth"
    model, state = _depth_wall_scene("cpu", distances=(4.0,))
    rgb_only = WarpCameraSensor(model, p, stage=stage, width=33, height=25, device_output=False)
    assert rgb_only.out is not None and rgb_only.out_depth is None and rgb_only._depth is None

    cam = WarpCameraSensor(model, p, stage=stage, width=33, height=25, rate=25.0, device_output=False, output_depth=True)  # fmt: skip
    sig = cam.out_depth
    assert cam.out is not None and sig is not None and cam.recording_metadata()["image_feed"] is True
    assert (sig.name, sig.type, sig.shape, sig.record) == ("camera_depth", wp.float32, (1, 25, 33), False)
    rec = Recorder()
    eng = _depth_engine(model, state, [cam], recorder=rec)
    assert dp in eng.signals and dp not in rec.histories
    eng.run_start()
    assert eng.step_once().answered
    frame, depth = cam.out.read(), sig.read()
    assert isinstance(frame, Image) and int(frame.pixels[12, 16, 0]) > 50 and depth.dtype == np.float32
    assert depth.shape == (25, 33) and float(depth[12, 16]) == pytest.approx(4.0, abs=1e-3) and float(depth[0, 0]) == 0.0  # fmt: skip
    off_expected = 4.0 / float(-cam._rays.numpy()[12, 21, 0, 1, 2])
    assert off_expected > 4.15 and float(depth[12, 21]) == pytest.approx(off_expected, abs=1e-3)

    # Direct render_depth and non-due ticks leave camera_depth untouched after moving the wall.
    bq = state.body_q.numpy().copy()
    bq[1] = (6.7, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state.body_q.assign(bq)
    assert float(cam.render_depth(state)[12, 16]) == pytest.approx(6.0, abs=1e-3)
    assert eng.step_once().answered and float(sig.read()[12, 16]) == pytest.approx(4.0, abs=1e-3)

    # Depth-only (device_output=False and True, num_envs=1) skips color allocation and Rerun 2D feed.
    model2, state2 = _depth_wall_scene("cpu", distances=(4.0,))
    monkeypatch.setattr(rl.rr, "log", lambda *_a, **_kw: None)
    for dev_out in (False, True):
        cd = WarpCameraSensor(model2, p, stage=stage, width=33, height=25, rate=0.0, device_output=dev_out, output_color=False, output_depth=True)  # fmt: skip
        meta = cd.recording_metadata()
        assert cd.out is None and cd._color is None and cd.out_depth is not None and meta["image_feed"] is False
        sink = object.__new__(rl.RerunRecordingSink)
        sink._auto_blueprint, sink._frustum_logged, sink._cameras = False, set(), {}
        sink._ensure_camera_frustum("sim/vehicle/sensors/fpvcam", meta)
        assert sink._cameras == {}
        eng2 = _depth_engine(model2, state2, [cd], recorder=Recorder())
        eng2.run_start()
        assert eng2.step_once().answered and eng2.collect_frames() == []
        assert not ({"vehicle/sensors/fpvcam/camera", "vehicle/sensors/fpvcam/camera_rgba"} & eng2.signals.keys())
        assert cd._color is None and float(cd.out_depth.read()[12, 16]) == pytest.approx(4.0, abs=0.05)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("output_color", [True, False])
def test_warp_camera_batched_depth_cuda_graph_reset_and_faults(device: str, output_color: bool, monkeypatch):
    """Batched 2-env depth output matches analytical walls, captures on CUDA, deduplicates BVH, and faults cleanly."""
    from nexus_uav._src.recording.recorder import Recorder

    p, stage, dp = "/vehicle/body/FpvCam", _forward_camera_stage(), "vehicle/sensors/fpvcam/camera_depth"
    model, state = _depth_wall_scene(device, distances=(4.0, 7.0))
    with wp.ScopedDevice(device):
        with pytest.raises(ValueError, match="device_output=False"):
            WarpCameraSensor(model, p, stage=stage, num_envs=2, width=16, height=12, device_output=False, output_color=False, output_depth=True)  # fmt: skip
        cam = WarpCameraSensor(model, p, stage=stage, num_envs=2, width=33, height=25, rate=25.0, device_output=True, output_color=output_color, output_depth=True)  # fmt: skip
        aux = WarpCameraSensor(model, "/vehicle/body/AuxCam", stage=stage, num_envs=2, width=16, height=12, rate=25.0, device_output=True, output_color=False, output_depth=True)  # fmt: skip
        sig = cam.out_depth
        assert cam.device_output and cam.stages()[0].kind == "device" and not cam.recording_metadata()["image_feed"]
        assert sig is not None and cam.out_time is not None
        assert (sig.name, sig.type, sig.shape, sig.record) == ("camera_depth", wp.float32, (2, 25, 33), False)
        assert (
            (cam.out is not None and cam.out.time_signal is cam.out_time and sig.time_signal is None)
            if output_color
            else (cam.out is None and cam._color is None and sig.time_signal is cam.out_time)
        )

        refits, orig_refit = [0], model.bvh_refit_shapes
        monkeypatch.setattr(model, "bvh_refit_shapes", lambda st, *, backend="warp": (refits.__setitem__(0, refits[0] + 1), orig_refit(st, backend=backend))[1])  # fmt: skip
        rec = Recorder()
        eng = _depth_engine(model, state, [cam, aux], recorder=rec)
        assert dp not in rec.histories and "vehicle/sensors/fpvcam/camera_time" in rec.histories
        eng.run_start()
        assert refits[0] == 1  # single BVH refit shared across both depth cameras
        eng.capture()
        if device.startswith("cuda"):
            assert eng.captured and eng.graphs and eng.graphs[0] is not None and refits[0] == 2

        d0 = sig.read()
        assert d0.shape == (2, 25, 33) and d0.dtype == np.float32 and float(d0[0, 0, 0]) == 0.0 and float(d0[1, 0, 0]) == 0.0  # fmt: skip
        assert [float(d0[0, 12, 16]), float(d0[1, 12, 16])] == pytest.approx([4.0, 7.0], abs=1e-3)
        assert (
            (cam.out is not None and int(cam.out.read().view(np.uint8).reshape(2, 25, 33, 4)[0, 12, 16, 0]) > 50)
            if output_color
            else (cam._color is None and "vehicle/sensors/fpvcam/camera_rgba" not in eng.signals)
        )

        # Move env 0's wall to 5.5 m: non-due ticks preserve 4.0 m via DISABLE_PRESERVE across env 1's reset, then update at 40 ms.
        bq = state.body_q.numpy().copy()
        bq[int(cam._bodies.numpy()[0]) + 1] = (6.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        state.body_q.assign(bq)
        assert eng.step_once().answered
        assert [float(sig.read()[0, 12, 16]), float(sig.read()[1, 12, 16])] == pytest.approx([4.0, 7.0], abs=1e-3)
        eng.reset_envs([1])
        assert eng.step_once().answered
        d1 = sig.read()
        assert float(d1[0, 12, 16]) == pytest.approx(4.0, abs=1e-3) and float(d1[1, 12, 16]) == 0.0
        assert cam.out_time.read() == pytest.approx([0.0, 0.008])
        assert all(eng.step_once().answered for _ in range(8))
        assert float(sig.read()[0, 12, 16]) == pytest.approx(5.5, abs=1e-3) and cam.out_time.read() == pytest.approx([0.04, 0.008])  # fmt: skip

        # Depth-only camera couples camera_depth "off" to camera_time while "stuck" lets camera_time advance.
        if not output_color:
            eng.inject(dp, "off")
            bq = state.body_q.numpy().copy()
            bq[int(cam._bodies.numpy()[0])] = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
            state.body_q.assign(bq)
            assert all(eng.step_once().answered for _ in range(10))
            assert float(sig.read()[0, 12, 16]) == pytest.approx(5.5, abs=1e-3) and cam.out_time.read() == pytest.approx([0.04, 0.008])  # fmt: skip
            eng.inject(dp, "stuck")
            bq[int(cam._bodies.numpy()[0])] = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            state.body_q.assign(bq)
            assert all(eng.step_once().answered for _ in range(10))
            assert float(sig.read()[0, 12, 16]) == 0.0 and float(cam.out_time.read()[0]) == pytest.approx(0.12) and cam._color is None  # fmt: skip


@pytest.mark.gpu
def test_optix_camera_depth_analytical_and_depth_only():
    """Live ``OptixCameraSensor`` renders analytical batched depth with and without color output."""
    try:
        import warp_optix  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"warp_optix unavailable: {exc}")

    from nexus_uav import OptixCameraSensor

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    model, state = _depth_wall_scene("cuda:0", distances=(4.0, 7.0))
    with wp.ScopedDevice("cuda:0"):
        for output_color in (True, False):
            cam = OptixCameraSensor(model, p, stage=stage, num_envs=2, width=33, height=25, rate=0.0, output_color=output_color, output_depth=True)  # fmt: skip
            assert cam.out_depth is not None and cam.stages()[0].kind == "host"
            eng = _depth_engine(model, state, [cam])
            eng.run_start()
            assert eng.step_once().answered
            d = cam.out_depth.read()
            assert [float(d[0, 12, 16]), float(d[1, 12, 16])] == pytest.approx([4.0, 7.0], abs=0.05)
            assert float(d[0, 0, 0]) == 0.0 and float(d[1, 0, 0]) == 0.0
            assert output_color or (cam.out is None and cam._color is None)


_SIM_CPU_WARP_CAMERA = """
import json, sys, numpy as np
from nexus_uav import Image, Registry, Sim, WarpCameraSensor
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
class _Sink:
    def __init__(self): self.frames = []
    def on_start(self, *, settings=None, sensors=()): pass
    def write_block(self, histories, start, stop=None): pass
    def log_frame(self, path, frame, *, metadata=None): self.frames.append((path, frame))
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {}
sink = _Sink()
reg = Registry({"NexusCameraAPI": WarpCameraSensor})
with Sim("astro_max_fpv", scene="empty", device="cpu", log=False, sink=sink, preset="sitl", peers=[Px4Fake()], registry=reg, run_dir=sys.argv[1], max_steps=15) as sim:
    sim.run()
    latest = sim.read("vehicle/sensors/fpvcam/camera")
forbidden = ("ovnewton", "ovrtx", "ovstage", "rerun", "nexus_uav._src.vehicle.sensors.rtx")
loaded = sorted(m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden))
ok = (
    len(sink.frames) >= 1
    and isinstance(latest, Image)
    and latest.pixels.dtype == np.uint8
    and latest.pixels.ndim == 3
    and latest.pixels.shape[2] == 3
    and np.array_equal(latest.pixels, sink.frames[-1][1].pixels)
)
print("RESULT:" + json.dumps({"loaded": loaded, "frames": len(sink.frames), "shape": list(latest.pixels.shape), "ok": bool(ok)}))
"""


@pytest.mark.xdist_group("px4_ports")
def test_sim_flies_camera_vehicle_on_cpu_with_warp_camera_and_zero_rtx_or_rerun(tmp_path):
    """End-to-end ``Sim`` renders ``astro_max_fpv`` with ``WarpCameraSensor`` on CPU and loads zero RTX or Rerun."""
    proc = subprocess.run(
        [sys.executable, "-c", _SIM_CPU_WARP_CAMERA, str(tmp_path / "run")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT:"))[7:])
    assert payload["loaded"] == []
    assert payload["frames"] >= 1
    assert payload["ok"] is True


@pytest.mark.gpu
@pytest.mark.xdist_group("px4_ports")
def test_warp_camera_renders_matching_scene_and_refits_bvh_on_cuda(tmp_path):
    """``WarpCameraSensor`` renders, refits moved bodies, and runs inside ``Sim`` on CUDA with the ``warp`` backend."""
    from nexus_uav import Registry, Sim
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    model, state = _box_scene("cuda:0")
    stage = _forward_camera_stage()
    cam = WarpCameraSensor(
        model,
        "/vehicle/body/FpvCam",
        stage=stage,
        width=64,
        height=48,
        rate=25.0,
        backend="warp",
        clear_color=(10, 20, 240),
    )
    cam.out.buffer = HostBuffer()
    cam.sample(state, SimTime(time_ns=0, step_index=0))
    frame = cam.out.read()
    assert isinstance(frame, Image)
    assert frame.pixels.shape == (48, 64, 3) and frame.pixels.dtype == np.uint8
    center_rgb = frame.pixels[24, 32]
    assert int(center_rgb[0]) > 50 and int(center_rgb[1]) == 0 and int(center_rgb[2]) == 0
    assert tuple(int(c) for c in frame.pixels[0, 0]) == (10, 20, 240)

    # Moving target body on CUDA updates the rendered frame via bvh_refit_shapes.
    body_q = state.body_q.numpy()
    body_q[1] = (-10.0, 10.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state.body_q.assign(body_q)
    moved = cam.render_frame(state)
    assert tuple(int(c) for c in moved[23, 32]) == (10, 20, 240)
    assert int(moved[24, 32, 0]) < 50 and not np.array_equal(moved, frame.pixels)

    # Verify on_reset normalizes Warp arrays and (when installed) PyTorch CUDA tensors via as_env_ids.
    assert cam._taken == 1
    cam.on_reset(wp.array([1], dtype=wp.int32, device="cuda:0"))
    assert cam._taken == 1
    cam.on_reset(wp.array([0], dtype=wp.int32, device="cuda:0"))
    assert cam._taken == 0 and cam._start is None
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        cam.sample(state, SimTime(time_ns=0, step_index=0))
        cam.on_reset(torch.tensor([0], dtype=torch.int32, device="cuda"))
        assert cam._taken == 0 and cam._start is None

    # End-to-end CUDA Sim with WarpCameraSensor renders frames without CUDA-graph capture conflicts.
    reg = Registry({"NexusCameraAPI": WarpCameraSensor})
    with Sim(
        "astro_max_fpv",
        scene="empty",
        device="cuda",
        log=False,
        preset="sitl",
        peers=[Px4Fake()],
        registry=reg,
        run_dir=tmp_path / "cuda_run",
        max_steps=15,
    ) as sim:
        sim.run()
        live = sim.read("vehicle/sensors/fpvcam/camera")
    assert (
        isinstance(live, Image)
        and live.pixels.dtype == np.uint8
        and live.pixels.ndim == 3
        and live.pixels.shape[2] == 3
    )


@pytest.mark.gpu
def test_optix_camera_live_extent_warning_and_batched_host_stage(caplog):
    """Live ``OptixCameraSensor`` renders at 100 m, warns on small ``optix_extent``, and batches with ``Recorder``."""
    import logging

    try:
        import warp_optix  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"warp_optix unavailable: {exc}")

    from nexus_uav import OptixCameraSensor
    from nexus_uav._src.core import Clock, TickEngine
    from nexus_uav._src.recording.recorder import Recorder

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    om, ost = _box_scene("cuda:0")
    ocam = OptixCameraSensor(om, p, stage=stage, width=32, height=24, clear_color=(10, 20, 240))
    bq = ost.body_q.numpy().copy()
    bq[0], bq[1] = (100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), (103.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    ost.body_q.assign(bq)
    assert int(ocam.render_frame(ost)[11, 16, 0]) > 50 and int(om.optix_shapes.out_of_cell.numpy()[0]) == 0

    sm, sst = _box_scene("cuda:0")
    scam = OptixCameraSensor(sm, p, stage=stage, width=32, height=24, optix_extent=1.0)
    with caplog.at_level(logging.WARNING, logger="nexus"):
        scam.render_frame(sst)
    assert int(sm.optix_shapes.out_of_cell.numpy()[0]) == 1 and any("optix_extent" in r.message for r in caplog.records)

    bm, bs = _batched_box_scene("cuda:0", num_envs=4, single_world=False)
    bc = OptixCameraSensor(bm, p, stage=stage, num_envs=4, width=32, height=24, rate=25.0, clear_color=(10, 20, 40))
    assert bc.device_output is True and bc.stages()[0].kind == "host" and bc.out_time is not None
    rec = Recorder()
    phys = _StaticBatchedPhysics(bm, bs, 4, bc._bodies.numpy().tolist())
    eng = TickEngine(clock=Clock(0.004), physics=phys, sensors=[bc], recorder=rec, num_envs=4)
    eng.build()
    assert "vehicle/sensors/fpvcam/camera_rgba" not in rec.histories
    assert "vehicle/sensors/fpvcam/camera_time" in rec.histories
    eng.run_start()
    eng.capture()
    assert eng.step_once().answered
    rgba0 = bc.out.read().view(np.uint8).reshape(4, 24, 32, 4)
    assert int(rgba0[0, 11, 16, 0]) > 50 and int(rgba0[1, 11, 16, 1]) > 50 and int(rgba0[2, 11, 16, 2]) > 50
    assert bc.out_time.read() == pytest.approx([0.004, 0.004, 0.004, 0.004])
    assert eng.step_once().answered and bc.out_time.read() == pytest.approx([0.004, 0.004, 0.004, 0.004])
    eng.reset_envs([1])
    assert eng.step_once().answered and bc.out_time.read() == pytest.approx([0.004, 0.012, 0.004, 0.004])
    rgba1 = bc.out.read().view(np.uint8).reshape(4, 24, 32, 4)
    assert tuple(int(v) for v in rgba1[1, 11, 16, :3]) == (10, 20, 40) and int(rgba1[0, 11, 16, 0]) > 50


def _batched_box_scene(device: str, *, num_envs: int = 4, single_world: bool = False):
    """Build an ``N``-env box scene with distinct target colors per env (multi-world or single-world clones)."""
    palette = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0))
    with wp.ScopedDevice(device):
        builder, target_shapes = newton.ModelBuilder(), []
        builder.add_ground_plane()
        for env in range(num_envs):
            tb = builder if single_world else newton.ModelBuilder()
            y0, pfx = (float(env) * 8.0, f"/env_{env}") if single_world else (0.0, "")
            b0 = tb.add_body(xform=wp.transform((0.0, y0, 1.0), wp.quat_identity()), label=f"{pfx}/vehicle/body")
            tb.add_shape_box(b0, hx=0.05, hy=0.05, hz=0.05)
            b1 = tb.add_body(xform=wp.transform((3.0, y0, 1.0), wp.quat_identity()), label=f"{pfx}/target")
            si = tb.add_shape_box(b1, hx=0.5, hy=0.5, hz=0.5)
            if not single_world:
                builder.add_world(tb)
                si = builder.shape_count - 1
            target_shapes.append(si)
        model = builder.finalize()
        colors = model.shape_color.numpy()
        for env, si in enumerate(target_shapes):
            colors[si] = palette[env % len(palette)]
        model.shape_color.assign(colors)
        return model, model.state()


class _StaticBatchedPhysics:
    """Minimal multi-env physics stand-in for ``TickEngine`` camera batching tests."""

    name, base_body, base_body_index = "physics", "body", 0

    def __init__(self, model: Any, state: Any, num_envs: int, cam_bodies: list[int]) -> None:
        self.model, self.state, self.num_envs, self.control = model, state, num_envs, None
        self._cam_bodies = list(cam_bodies)

    def reset(self):
        return self.state

    def on_reset(self, env_ids=None) -> None:
        bq = self.state.body_q.numpy().copy()
        for env in range(self.num_envs) if env_ids is None else env_ids.numpy().tolist():
            b = self._cam_bodies[env]
            bq[b] = (bq[b][0], bq[b][1], 1.0, 0.0, 0.0, 1.0, 0.0)
        self.state.body_q.assign(bq)

    def stages(self):
        from nexus_uav._src.core.interfaces import Stage

        return [Stage(n, "device", lambda tick: None) for n in ("clear", "step", "state")]


@pytest.mark.usefixtures("warp_cpu")
def test_warp_camera_offsets_projection_textures_optix_subclass_and_bvh_dedup(monkeypatch, caplog):
    """Covers aperture offsets, projection check, enable_textures, OptixCameraSensor, optix_extent, and BVH dedup."""
    import logging
    from types import SimpleNamespace

    import nexus_uav as nx
    from nexus_uav import BuildContext, OptixCameraSensor, Registry

    p = "/vehicle/body/FpvCam"
    assert nx.OptixCameraSensor is OptixCameraSensor and issubclass(OptixCameraSensor, WarpCameraSensor)
    assert Registry({"NexusCameraAPI": OptixCameraSensor}).resolve("NexusCameraAPI") is OptixCameraSensor

    model, state = _box_scene("cpu")
    stage_off = _forward_camera_stage()
    usd_cam = UsdGeom.Camera(stage_off.GetPrimAtPath(p))
    usd_cam.GetHorizontalApertureOffsetAttr().Set(4.5)
    usd_cam.GetVerticalApertureOffsetAttr().Set(-2.25)
    cam_off = WarpCameraSensor(model, p, stage=stage_off, width=3, height=3)
    exp = np.array([4.5 / 18.0, -2.25 / 18.0, -1.0], dtype=np.float32)
    assert not cam_off.enable_textures and cam_off._rays.numpy()[1, 1, 0, 1] == pytest.approx(
        exp / np.linalg.norm(exp), abs=1e-5
    )
    meta_off = cam_off.recording_metadata()
    assert (meta_off["h_aperture_offset_mm"], meta_off["v_aperture_offset_mm"]) == pytest.approx((4.5, -2.25))
    import rerun as rr

    from nexus_uav._src.logging import rerun_logging as rl

    logged: list[Any] = []
    monkeypatch.setattr(rl.rr, "log", lambda _e, *objs, **kw: logged.extend(objs))
    sink = object.__new__(rl.RerunRecordingSink)
    sink._auto_blueprint, sink._frustum_logged = False, set()
    sink._ensure_camera_frustum("sim/vehicle/sensors/fpvcam", meta_off, size=(64, 48))
    pinhole = next(o for o in logged if isinstance(o, rr.Pinhole))
    mat = pinhole.image_from_camera.as_arrow_array().to_pylist()[0]
    assert (mat[6], mat[7]) == pytest.approx((64.0 * (0.5 - 4.5 / 36.0), 48.0 * (0.5 - 2.25 / 27.0)))

    usd_cam.GetProjectionAttr().Set("orthographic")
    with pytest.raises(ValueError, match="projection"):
        WarpCameraSensor(model, p, stage=stage_off, width=16, height=12)
    for bad in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="optix_extent"):
            WarpCameraSensor(model, p, width=16, height=12, optix_extent=bad)  # type: ignore[arg-type]

    # Unavailable OptiX backend fails explicitly rather than falling back to Warp.
    monkeypatch.setitem(sys.modules, "warp_optix", None)
    with pytest.raises(RuntimeError, match=r"(?i)optix"):
        OptixCameraSensor(model, p, width=16, height=12)

    init_calls: list[dict[str, Any]] = []
    real_sc = __import__("newton.sensors", fromlist=["SensorCamera"]).SensorCamera

    class _MockSC(real_sc):
        def __init__(self, m, **kw):
            init_calls.append(dict(kw))
            super().__init__(m, **{**kw, "backend": "warp"})

    monkeypatch.setattr("newton.sensors.SensorCamera", _MockSC)
    stage_ok = _forward_camera_stage()
    assert WarpCameraSensor(model, p, stage=stage_ok, width=16, height=12, enable_textures=True).enable_textures
    assert init_calls[-1]["load_textures"] is True

    ctx = BuildContext(stage=stage_ok, model=model, num_envs=1, prim_path=p, seed=0)
    optix_cam = OptixCameraSensor.from_usd(ctx, {"width": 16, "height": 12, "rate": 25.0})
    assert optix_cam.backend == "optix" and optix_cam.optix_extent == 500.0 and init_calls[-1]["backend"] == "optix"
    assert optix_cam.recording_metadata()["source"] == "OptixCameraSensor"

    bvh_calls: list[tuple[str, str, float | None]] = []
    fake_optix = SimpleNamespace(extent=500.0, out_of_cell=wp.array([0], dtype=wp.int32, device="cpu"))
    monkeypatch.setattr(model, "optix_shapes", None, raising=False)
    monkeypatch.setattr(
        model,
        "bvh_build_shapes",
        lambda st, *, backend="warp", optix_extent=None, **kw: (
            bvh_calls.append(("build", backend, optix_extent)),
            setattr(model, "optix_shapes", fake_optix),
        ),
    )
    monkeypatch.setattr(
        model, "bvh_refit_shapes", lambda st, *, backend="warp": bvh_calls.append(("refit", backend, None))
    )
    optix_cam._sync_bvh(state)
    assert bvh_calls == [("build", "optix", 500.0)]
    fake_optix.out_of_cell.assign(np.array([1], dtype=np.int32))
    with caplog.at_level(logging.WARNING, logger="nexus"):
        optix_cam._sync_bvh(state)
        optix_cam._sync_bvh(state)
    assert len([r for r in caplog.records if "optix_extent" in r.message]) == 1

    refits, orig_refit = 0, model.bvh_refit_shapes

    def _count(st, *, backend="warp"):
        nonlocal refits
        refits += 1
        orig_refit(st, backend=backend)

    monkeypatch.setattr(model, "bvh_refit_shapes", _count)
    c1 = WarpCameraSensor(model, p, stage=stage_ok, width=16, height=12, rate=0.0)
    c2 = WarpCameraSensor(model, p, stage=stage_ok, width=16, height=12, rate=0.0)
    c1.out.buffer, c2.out.buffer = HostBuffer(), HostBuffer()
    for t_ns, expected_refits in ((4_000_000, 1), (8_000_000, 2)):
        c1.sample(state, SimTime(time_ns=t_ns, step_index=1))
        c2.sample(state, SimTime(time_ns=t_ns, step_index=1))
        assert refits == expected_refits
    c1.on_reset()
    c1.sample(state, SimTime(time_ns=8_000_000, step_index=2))
    assert refits == 3
    c1.render_frame(state)
    c2.render_frame(state)
    assert refits == 5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_warp_camera_batched_tick_engine_cuda_graph_and_partial_reset(device: str, monkeypatch):
    """N=4 batched WarpCameraSensor runs on CPU and captured CUDA graphs with Recorder, timestamps, and partial reset."""
    from nexus_uav import Component, Registry, Signal, Stage
    from nexus_uav._src.core import Clock, TickEngine
    from nexus_uav._src.recording.recorder import Recorder
    from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    model, state = _batched_box_scene(device, num_envs=4, single_world=False)
    with wp.ScopedDevice(device):
        with pytest.raises(ValueError, match="device_output=False"):
            WarpCameraSensor(model, p, stage=stage, num_envs=4, width=16, height=12, device_output=False)

        cam = WarpCameraSensor(
            model, p, stage=stage, num_envs=4, width=32, height=24, rate=25.0, clear_color=(10, 20, 40)
        )
        cam2 = WarpCameraSensor(model, "/vehicle/body/AuxCam", stage=stage, num_envs=4, width=16, height=12, rate=25.0)
        assert cam.num_envs == 4 and cam.device_output and cam.stages()[0].kind == "device"
        with pytest.raises(RuntimeError, match="device_output=False"):
            cam.due(0)
        assert cam.out.record is False and (cam.out.name, cam.out.type, cam.out.shape) == (
            "camera_rgba",
            wp.uint32,
            (4, 24, 32),
        )
        assert cam.out_time is not None and (cam.out_time.name, cam.out_time.shape) == ("camera_time", (4,))
        refits, orig_refit = [0], model.bvh_refit_shapes
        monkeypatch.setattr(
            model,
            "bvh_refit_shapes",
            lambda st, *, backend="warp": (refits.__setitem__(0, refits[0] + 1), orig_refit(st, backend=backend))[1],
        )
        bodies, rec = cam._bodies.numpy().tolist(), Recorder()
        phys = _StaticBatchedPhysics(model, state, 4, bodies)
        engine = TickEngine(clock=Clock(0.004), physics=phys, sensors=[cam, cam2], recorder=rec, num_envs=4)
        engine.build()
        assert "vehicle/sensors/fpvcam/camera_rgba" not in rec.histories
        assert "vehicle/sensors/fpvcam/camera_time" in rec.histories
        engine.run_start()
        assert refits[0] == 1
        engine.capture()
        if device.startswith("cuda"):
            assert engine.captured and engine.graphs and engine.graphs[0] is not None
            assert refits[0] == 2  # one captured refit shared by both cameras
            engine.capture()
            assert refits[0] == 3  # fresh capture still records its own single refit

        def _row11() -> list[tuple[int, int, int]]:
            rgba = cam.out.read().view(np.uint8).reshape(4, 24, 32, 4)
            return [tuple(int(v) for v in rgba[e, 11, 16, :3]) for e in range(4)]

        c0 = _row11()
        assert c0[0][0] > 50 and c0[0][1] == 0 and c0[1][1] > 50 and c0[1][0] == 0
        assert c0[2][2] > 50 and c0[2][0] == 0 and c0[3][0] > 50 and c0[3][1] > 50 and c0[3][2] == 0
        assert cam.out_time.read() == pytest.approx([0.0, 0.0, 0.0, 0.0])

        # Direct render_frame uses a scratch buffer and leaves camera_rgba / camera_time untouched.
        bq = state.body_q.numpy().copy()
        bq[bodies[0]] = (0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
        state.body_q.assign(bq)
        assert tuple(int(v) for v in cam.render_frame(state, env=0)[11, 16]) == (10, 20, 40)
        assert _row11() == c0 and cam.out_time.read() == pytest.approx([0.0, 0.0, 0.0, 0.0])
        before_nondue = refits[0]
        assert engine.step_once().answered and _row11() == c0
        assert cam.out_time.read() == pytest.approx([0.0, 0.0, 0.0, 0.0])
        if device == "cpu":
            assert refits[0] == before_nondue  # eager CPU skips refit on non-due ticks

        # Partial reset of env 1 re-renders env 1 and stamps camera_time[1] = 8 ms; env 0 updates at t=40 ms.
        engine.reset_envs([1])
        assert engine.step_once().answered and _row11() == [c0[0], (10, 20, 40), c0[2], c0[3]]
        assert cam.out_time.read() == pytest.approx([0.0, 0.008, 0.0, 0.0])
        for _ in range(8):
            assert engine.step_once().answered
        assert _row11()[0] == (10, 20, 40) and cam.out_time.read() == pytest.approx([0.04, 0.008, 0.04, 0.04])
        hist = rec.histories["vehicle/sensors/fpvcam/camera_time"].history_arrays()["camera_time"]
        assert hist[-1] == pytest.approx([0.04, 0.008, 0.04, 0.04])

        # Full-HD N=4 camera builds under Recorder, and inject() respects record=False on defaulted device inputs.
        if device == "cpu":

            class _DefaultImgCtl(Component):
                name = "ctl"

                def __init__(self) -> None:
                    self.img = Signal(
                        "img", wp.uint32, shape=(4, 4, 4), default=np.zeros((4, 4, 4), np.uint32), record=False
                    )
                    self.controls = Signal("controls", wp.float32, shape=(4, 1))

                def stages(self) -> list[Stage]:
                    return [Stage("ctl", "device", lambda _t: None, reads=(self.img,), writes=(self.controls,))]

            hd, hd_rec = WarpCameraSensor(model, p, stage=stage, num_envs=4, width=1280, height=720), Recorder()
            hd_eng = TickEngine(
                clock=Clock(0.004),
                physics=phys,
                sensors=[hd],
                controllers=[_DefaultImgCtl()],
                recorder=hd_rec,
                num_envs=4,
            )
            hd_eng.build()
            hd_eng.run_start()
            hd_eng.inject("vehicle/controllers/ctl/img", "off")
            assert "vehicle/sensors/fpvcam/camera_rgba" not in hd_rec.histories
            assert "vehicle/controllers/ctl/img" not in hd_rec.histories and "faults/active" in hd_rec.histories

        # Single-world N=4 clones build through build_sensors (no explicit num_envs) and map all views to world 0.
        sw_model, sw_state = _batched_box_scene(device, num_envs=4, single_world=True)
        sw_stage = _forward_camera_stage()
        sw_prim = sw_stage.GetPrimAtPath(p)
        sw_prim.ApplyAPI("NexusCameraAPI")
        for attr, val in (("nexus:width", 16), ("nexus:height", 12), ("nexus:rate", 0.0)):
            sw_prim.GetAttribute(attr).Set(val)
        (sw_cam,) = build_sensors(
            sensor_specs(sw_stage, Registry({"NexusCameraAPI": WarpCameraSensor})), stage=sw_stage, model=sw_model
        )
        assert sw_model.world_count == 1 and sw_cam.num_envs == 4 and sw_cam.device_output
        assert sw_cam._base_world_indices.numpy().tolist() == [0, 0, 0, 0]
        sw_cam.out.buffer = sw_cam.out._allocate()
        sw_cam.sample(sw_state, SimTime(time_ns=0, step_index=0))
        sw_rgba = sw_cam.out.read().view(np.uint8).reshape(4, 12, 16, 4)
        assert int(sw_rgba[0, 5, 8, 0]) > 50 and int(sw_rgba[1, 5, 8, 1]) > 50 and int(sw_rgba[2, 5, 8, 2]) > 50

        # Mixed exact + prefixed + renamed-root single-world layout discovers all 3 clones via build_sensors.
        if device == "cpu":
            mb = newton.ModelBuilder()
            for root in ("/quad", "/env_1/quad", "/quad_1", "/scene", "/quad/payload"):
                mb.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label=f"{root}/body")
            mix_model = mb.finalize()
            mix_stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(mix_stage, "/quad/body")
            mix_cam_prim = UsdGeom.Camera.Define(mix_stage, "/quad/body/FpvCam").GetPrim()
            mix_cam_prim.ApplyAPI("NexusCameraAPI")
            (mix_cam,) = build_sensors(
                sensor_specs(mix_stage, Registry({"NexusCameraAPI": WarpCameraSensor})),
                stage=mix_stage,
                model=mix_model,
            )
            matched = [str(mix_model.body_label[int(b)]) for b in mix_cam._bodies.numpy()]
            assert mix_cam.num_envs == 3 and mix_cam.device_output and matched[0] == "/quad/body"
            assert set(matched) == {"/quad/body", "/env_1/quad/body", "/quad_1/body"}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_warp_camera_device_output_fault_off_stuck_ok_and_time_offset(device: str) -> None:
    """Device camera ``off`` freezes both pixels and ``camera_time``, while ``stuck`` keeps ``camera_time`` advancing."""
    from nexus_uav._src.core import Clock, TickEngine
    from nexus_uav._src.core.faults import FAULT_OFF, FAULT_OK, FAULT_STUCK
    from nexus_uav._src.recording.recorder import Recorder

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    model, state = _batched_box_scene(device, num_envs=2, single_world=False)
    with wp.ScopedDevice(device):
        cam = WarpCameraSensor(
            model, p, stage=stage, num_envs=2, width=16, height=12, rate=25.0, clear_color=(10, 20, 40)
        )
        bodies, rec = cam._bodies.numpy().tolist(), Recorder()
        eng = TickEngine(
            clock=Clock(0.004),
            physics=_StaticBatchedPhysics(model, state, 2, bodies),
            sensors=[cam],
            recorder=rec,
            num_envs=2,
        )
        eng.build()
        eng.run_start()
        eng.capture()

        rgba_path, time_path = "vehicle/sensors/fpvcam/camera_rgba", "vehicle/sensors/fpvcam/camera_time"

        def _rgb0() -> tuple[int, int, int]:
            return tuple(int(v) for v in cam.out.read().view(np.uint8).reshape(2, 12, 16, 4)[0, 5, 8, :3])

        def _turn(away: bool) -> None:
            bq = state.body_q.numpy().copy()
            bq[bodies[0]] = (*bq[bodies[0], :3], *((0.0, 0.0, 1.0, 0.0) if away else (0.0, 0.0, 0.0, 1.0)))
            state.body_q.assign(bq)

        init_rgb0 = _rgb0()
        assert init_rgb0[0] > 50 and cam.out_time.read() == pytest.approx([0.0, 0.0])

        # Off freezes both pixels and camera_time across later due renders (t=0.04 s).
        eng.inject(rgba_path, "off")
        graphs = list(eng.graphs) if eng.graphs is not None else None
        _turn(True)
        assert all(eng.step_once().answered for _ in range(10))
        assert _rgb0() == init_rgb0 and cam.out_time.read() == pytest.approx([0.0, 0.0])
        assert rgba_path not in rec.histories
        assert rec.histories[time_path].history_arrays()["camera_time"][-1] == pytest.approx([0.0, 0.0])
        assert int(rec.histories["faults/active"].history()[rgba_path][-1]) == FAULT_OFF
        assert int(rec.histories["faults/active"].history()[time_path][-1]) == FAULT_OK

        # Switching off -> stuck latches the clean t=0.04 sky frame and lets camera_time advance at t=0.08 s.
        eng.inject(rgba_path, "stuck")
        assert graphs is None or eng.graphs == graphs
        _turn(False)
        assert all(eng.step_once().answered for _ in range(10))
        assert _rgb0() == (10, 20, 40) and cam.out_time.read() == pytest.approx([0.08, 0.08])
        assert int(rec.histories["faults/active"].history()[rgba_path][-1]) == FAULT_STUCK

        # Restoring ok immediately exposes the live clean t=0.08 red box even on a non-due tick.
        eng.inject(rgba_path, "ok")
        assert eng.step_once().answered and _rgb0() == init_rgb0 and cam.out_time.read() == pytest.approx([0.08, 0.08])

        # Direct camera_time offset composes cleanly with camera_rgba off -> ok without drift.
        eng.inject(time_path, "offset", bias=1.0)
        assert eng.step_once().answered and cam.out_time.read() == pytest.approx([1.08, 1.08])
        eng.inject(rgba_path, "off")
        assert all(eng.step_once().answered for _ in range(8)) and cam.out_time.read() == pytest.approx([0.08, 0.08])
        eng.inject(rgba_path, "ok")
        assert eng.step_once().answered and cam.out_time.read() == pytest.approx([1.12, 1.12])
        eng.inject(time_path, "ok")
        assert eng.step_once().answered and cam.out_time.read() == pytest.approx([0.12, 0.12])

        # Overlapping off faults on camera_rgba and camera_time keep the first freeze across all clear orders.
        for first, second, clear_first, clear_second in (
            (rgba_path, time_path, time_path, rgba_path),
            (rgba_path, time_path, rgba_path, time_path),
            (time_path, rgba_path, rgba_path, time_path),
            (time_path, rgba_path, time_path, rgba_path),
        ):
            frozen_t = cam.out_time.read().copy()
            eng.inject(first, "off")
            assert all(eng.step_once().answered for _ in range(10))
            assert cam.out_time.read() == pytest.approx(frozen_t)
            eng.inject(second, "off")
            assert eng.step_once().answered and cam.out_time.read() == pytest.approx(frozen_t)
            eng.inject(clear_first, "ok")
            assert eng.step_once().answered and cam.out_time.read() == pytest.approx(frozen_t)
            eng.inject(clear_second, "ok")
            assert eng.step_once().answered and float(cam.out_time.read()[0]) > float(frozen_t[0])


@wp.kernel
def _bump_bvh_counter(counter: wp.array(dtype=wp.int32)):  # ty: ignore[invalid-type-form]
    counter[0] = counter[0] + 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("order", ["cam_first", "lidar_first"])
def test_mixed_captured_camera_and_host_lidar_refit_bvh_once_per_tick(device: str, order: str, monkeypatch) -> None:
    """A captured device ``WarpCameraSensor`` and host ``WarpLidarSensor`` refit BVH once per tick in either order."""
    from nexus_uav import WarpLidarSensor
    from nexus_uav._src.core import Clock, TickEngine

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    UsdGeom.Xform.Define(stage, "/vehicle/body/Lidar").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.15))
    model, state = _box_scene(device)
    with wp.ScopedDevice(device):
        cam = WarpCameraSensor(
            model,
            p,
            stage=stage,
            num_envs=1,
            width=16,
            height=12,
            rate=0.0,
            device_output=True,
            backend="warp",
            clear_color=(10, 20, 40),
        )
        lidar = WarpLidarSensor(
            model, "/vehicle/body/Lidar", stage=stage, channels=4, azimuth_steps=32,
            fov_v=(-5.0, 5.0), rate=125.0 if order == "lidar_first" else 0.0, acquisition_time=False, backend="warp",
        )  # fmt: skip
        assert cam.stages()[0].kind == "device" and lidar.stages()[0].kind == "host"
        refit_dev = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(_bump_bvh_counter, dim=1, inputs=[refit_dev], device=device)
        refit_dev.zero_()
        orig_refit = model.bvh_refit_shapes

        def _counted_refit(st: Any, *, backend: str = "warp") -> None:
            wp.launch(_bump_bvh_counter, dim=1, inputs=[refit_dev], device=device)
            orig_refit(st, backend=backend)

        monkeypatch.setattr(model, "bvh_refit_shapes", _counted_refit)
        sensors = [cam, lidar] if order == "cam_first" else [lidar, cam]
        eng = TickEngine(
            clock=Clock(0.004), physics=_StaticBatchedPhysics(model, state, 1, [cam.body]), sensors=sensors, num_envs=1
        )
        eng.build()
        eng.run_start()
        assert int(refit_dev.numpy()[0]) == 1
        eng.capture()
        if device.startswith("cuda"):
            assert eng.captured and eng.graphs and any(g is not None for g in eng.graphs)
        refit_dev.zero_()

        # Tick 1 (4 ms, both due): exactly 1 executed BVH refit regardless of sensor order.
        assert eng.step_once().answered and int(refit_dev.numpy()[0]) == 1
        pts1 = lidar.out.read().points
        box1 = pts1[(pts1[:, 0] > 2.0) & (pts1[:, 0] < 3.0) & (pts1[:, 2] > 0.6)]
        assert len(box1) >= 2 and np.allclose(box1[:, 0], 2.5, atol=5e-2)

        # Move target box out of view; Tick 2 (8 ms, lidar not due in lidar_first) refits once and updates camera.
        bq = state.body_q.numpy().copy()
        bq[1] = (6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) if order == "cam_first" else (-10.0, 10.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        state.body_q.assign(bq)
        assert eng.step_once().answered and int(refit_dev.numpy()[0]) == 2
        if order == "cam_first":
            pts2 = lidar.out.read().points
            box2 = pts2[(pts2[:, 0] > 5.0) & (pts2[:, 0] < 6.0) & (pts2[:, 2] > 0.6)]
            assert len(box2) >= 2 and np.allclose(box2[:, 0], 5.5, atol=5e-2)
        else:
            px2 = cam.out.read().view(np.uint8).reshape(12, 16, 4)[5, 8, :3]
            assert tuple(int(v) for v in px2) == (10, 20, 40)
            # Tick 3 (12 ms, both due): lidar refits for returned red box and captured cam skips a second refit.
            bq[1] = (4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            state.body_q.assign(bq)
            assert eng.step_once().answered and int(refit_dev.numpy()[0]) == 3
            pts3 = lidar.out.read().points
            box3 = pts3[(pts3[:, 0] > 3.0) & (pts3[:, 0] < 4.0) & (pts3[:, 2] > 0.6)]
            px3 = cam.out.read().view(np.uint8).reshape(12, 16, 4)[5, 8, :3]
            assert len(box3) >= 2 and np.allclose(box3[:, 0], 3.5, atol=5e-2) and int(px3[0]) > 50

        # Direct snapshot refits immediately, and reset invalidation keeps dedup intact on the next tick.
        before_snap = int(refit_dev.numpy()[0])
        lidar.scan_snapshot(state)
        assert int(refit_dev.numpy()[0]) == before_snap + 1
        eng.reset_envs()
        assert eng.step_once().answered and int(refit_dev.numpy()[0]) == before_snap + 2


@pytest.mark.gpu
def test_mixed_bvh_device_stamp_tracks_distinct_states_across_graph_replay() -> None:
    """Replaying a captured graph for ``state_a`` stamps ``state_a`` so ``lidar.sample(state_b)`` refits ``state_b``."""
    from nexus_uav import WarpLidarSensor
    from nexus_uav._src.core import Clock, TickEngine

    p, stage = "/vehicle/body/FpvCam", _forward_camera_stage()
    UsdGeom.Xform.Define(stage, "/vehicle/body/Lidar").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.15))
    model, state_a = _box_scene("cuda:0")
    state_b = model.state()
    bq_b = state_b.body_q.numpy().copy()
    bq_b[1] = (6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    state_b.body_q.assign(bq_b)
    with wp.ScopedDevice("cuda:0"):
        cam_a = WarpCameraSensor(model, p, stage=stage, num_envs=1, width=16, height=12, rate=0.0, device_output=True)
        cam_b = WarpCameraSensor(model, p, stage=stage, num_envs=1, width=16, height=12, rate=0.0, device_output=True)
        lidar = WarpLidarSensor(
            model, "/vehicle/body/Lidar", stage=stage, channels=4, azimuth_steps=32,
            fov_v=(-5.0, 5.0), rate=0.0, acquisition_time=False,
        )  # fmt: skip
        lidar.out.buffer = lidar.out._allocate()
        eng = TickEngine(
            clock=Clock(0.004),
            physics=_StaticBatchedPhysics(model, state_a, 1, [cam_a.body]),
            sensors=[cam_a],
            num_envs=1,
        )
        eng.build()
        eng.run_start()
        eng.capture()

        # Sample cam_b on state_b at t=4 ms, then replay cam_a's captured graph on state_a at t=4 ms.
        t1 = SimTime(time_ns=4_000_000, step_index=1)
        cam_b.sample(state_b, t1)
        assert eng.step_once().answered
        # Now sample lidar on state_b at the same t=4 ms: must refit state_b and hit x=5.5, not state_a's x=2.5.
        lidar.sample(state_b, t1)
        pts_b = lidar.out.read().points
        box_b = pts_b[(pts_b[:, 0] > 5.0) & (pts_b[:, 0] < 6.0) & (pts_b[:, 2] > 0.6)]
        assert len(box_b) >= 2 and np.allclose(box_b[:, 0], 5.5, atol=5e-2)
