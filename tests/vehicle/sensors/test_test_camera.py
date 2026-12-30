"""Unit and end-to-end CPU tests for :class:`nexus_uav.TestCameraSensor`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nexus_uav import Image, RecordingSink, Registry, Sim, SimTime, TestCameraSensor
from nexus_uav._src.core.signals import HostBuffer
from nexus_uav._src.vehicle.sensors import rate as due_rule

ROOT = Path(__file__).resolve().parents[3]


def _wired_camera(**kwargs) -> TestCameraSensor:
    cam = TestCameraSensor(None, "/vehicle/body/FpvCam", **kwargs)
    cam.out.buffer = HostBuffer()
    return cam


class _FrameSink:
    """Minimal recording sink capturing sensor metadata and forwarded camera frames."""

    def __init__(self) -> None:
        self.sensors: list[dict] = []
        self.frames: list[tuple[str, Image, dict | None]] = []

    def on_start(self, *, settings=None, sensors=()) -> None:
        self.sensors = [dict(s) for s in sensors]

    def write_block(self, histories, start: int, stop: int | None = None) -> None:
        pass

    def log_frame(self, path: str, frame, *, metadata=None) -> None:
        self.frames.append((path, frame, dict(metadata) if metadata is not None else None))

    def on_stop(self, *, stats=None, sim_time: float | None = None) -> None:
        pass

    def artifacts(self) -> dict:
        return {}


def test_test_camera_shape_dtype_determinism_and_variation():
    """Frames have exact ``uint8 (H, W, 3)`` shape, repeat per seed and time, and vary over time."""
    cam_a, cam_b = (
        _wired_camera(seed=7, width=32, height=18, rate=25.0),
        _wired_camera(seed=7, width=32, height=18, rate=25.0),
    )
    cam_c = _wired_camera(seed=11, width=32, height=18, rate=25.0)
    assert cam_a.requires == ()
    assert [(st.name, st.kind, st.writes) for st in cam_a.stages()] == [("fpvcam", "host", (cam_a.out,))]

    t1, t2 = SimTime(time_ns=4_000_000, step_index=1), SimTime(time_ns=44_000_000, step_index=11)
    for cam in (cam_a, cam_b, cam_c):
        cam.sample(None, t1)
    f_a1, f_b1, f_c1 = cam_a.out.read(), cam_b.out.read(), cam_c.out.read()
    assert isinstance(f_a1, Image) and f_a1.time == pytest.approx(0.004)
    assert f_a1.pixels.shape == (18, 32, 3) and f_a1.pixels.dtype == np.uint8
    assert np.array_equal(f_a1.pixels, f_b1.pixels) and not np.array_equal(f_a1.pixels, f_c1.pixels)

    cam_a.sample(None, t2)
    f_a2 = cam_a.out.read()
    assert f_a2.time == pytest.approx(0.044) and not np.array_equal(f_a1.pixels, f_a2.pixels)

    # 1x1 dimensions still vary across timestamps.
    one_px = _wired_camera(seed=0, width=1, height=1, rate=0.0)
    one_px.sample(None, t1)
    p1 = one_px.out.read().pixels.copy()
    one_px.sample(None, t2)
    p2 = one_px.out.read().pixels.copy()
    assert p1.shape == (1, 1, 3) and p1.dtype == np.uint8 and not np.array_equal(p1, p2)


def test_test_camera_cadence_matches_due_rule():
    """Cadence follows ``rate.is_due`` on sim time, skipping writes on non-due ticks."""
    cam = _wired_camera(width=8, height=6, rate=10.0)
    emitted = []
    for k in range(1, 252):
        prev = cam.out.buffer.writes
        cam.sample(None, SimTime(time_ns=k * 4_000_000, step_index=k))
        if cam.out.buffer.writes != prev:
            emitted.append(k)
    assert emitted == list(range(1, 252, 25))
    assert (due_rule.is_due(500_000_000, 12, 24.0), due_rule.is_due(499_999_999, 12, 24.0)) == (True, False)


def test_test_camera_validation_and_recording_metadata():
    """Constructor validates size, rate, and body mount; metadata matches camera sink schema."""
    model = SimpleNamespace(body_label=["/vehicle/body"])
    cam = TestCameraSensor(model, "/vehicle/body/FrontCam", seed=3, width=64, height=48, rate=30.0)
    assert cam.body == 0 and cam.name == "frontcam"
    assert cam.recording_metadata() == {
        "kind": "cameras", "name": "frontcam", "source": "TestCameraSensor",
        "width": 64, "height": 48, "focal_length_mm": 12.0,
        "h_aperture_mm": 36.0, "v_aperture_mm": None, "defer_frustum": False,
    }  # fmt: skip
    with pytest.raises(ValueError, match="width and height"):
        TestCameraSensor(None, "/vehicle/body/Cam", width=0, height=10)
    with pytest.raises(ValueError, match="/vehicle/body/Cam"):
        TestCameraSensor(None, "/vehicle/body/Cam", rate=-5.0)
    with pytest.raises(ValueError, match="rigid body"):
        TestCameraSensor(model, "/vehicle/missing/Cam")


_STANDALONE_ZERO_DEPS = """
import json, sys
import warp as wp
from nexus_uav import Image, SimTime, TestCameraSensor
from nexus_uav._src.core.signals import HostBuffer
cam = TestCameraSensor(None, "/vehicle/body/Cam", seed=1, width=16, height=12, rate=25.0)
cam.out.buffer = HostBuffer()
cam.sample(None, SimTime(time_ns=4_000_000, step_index=1))
f1 = cam.out.read()
cam.sample(None, SimTime(time_ns=44_000_000, step_index=11))
f2 = cam.out.read()
forbidden = ("ovnewton", "ovrtx", "ovstage", "rerun", "cv2", "PIL", "nexus_uav._src.vehicle.sensors.rtx")
loaded = sorted(m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden))
ok = isinstance(f1, Image) and isinstance(f2, Image) and f1.pixels.shape == (12, 16, 3) and (f1.pixels != f2.pixels).any()
print("RESULT:" + json.dumps({"loaded": loaded, "wp_init": wp._src.context.runtime is not None, "ok": bool(ok)}))
"""


def test_test_camera_standalone_imports_no_gpu_rtx_or_rerun():
    """Standalone construction and rendering never load RTX, Rerun, or Warp runtime."""
    proc = subprocess.run(
        [sys.executable, "-c", _STANDALONE_ZERO_DEPS], cwd=ROOT, capture_output=True, text=True, check=True
    )
    payload = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT:"))[7:])
    assert payload == {"loaded": [], "wp_init": False, "ok": True}


_SIM_CPU_CAMERA = """
import json, sys, numpy as np
from nexus_uav import Image, Registry, Sim, TestCameraSensor
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
class _Sink:
    def __init__(self): self.frames = []
    def on_start(self, *, settings=None, sensors=()): pass
    def write_block(self, histories, start, stop=None): pass
    def log_frame(self, path, frame, *, metadata=None): self.frames.append((path, frame))
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {}
sink = _Sink()
reg = Registry({"NexusCameraAPI": TestCameraSensor})
with Sim("astro_max_fpv", scene="empty", device="cpu", log=False, sink=sink, preset="sitl", peers=[Px4Fake()], registry=reg, run_dir=sys.argv[1], max_steps=25) as sim:
    sim.run()
    latest = sim.read("vehicle/sensors/fpvcam/camera")
forbidden = ("ovnewton", "ovrtx", "ovstage", "rerun", "nexus_uav._src.vehicle.sensors.rtx")
loaded = sorted(m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden))
distinct = len(sink.frames) >= 2 and not np.array_equal(sink.frames[0][1].pixels, sink.frames[1][1].pixels)
matches_read = isinstance(latest, Image) and np.array_equal(latest.pixels, sink.frames[-1][1].pixels)
print("RESULT:" + json.dumps({"loaded": loaded, "frames": len(sink.frames), "distinct": bool(distinct), "matches_read": bool(matches_read)}))
"""


@pytest.mark.usefixtures("warp_cpu", "no_docker")
@pytest.mark.xdist_group("px4_ports")
def test_sim_flies_camera_vehicle_on_cpu_with_test_camera_and_zero_rtx_or_rerun(tmp_path):
    """``Sim`` flies ``astro_max_fpv`` on CPU via ``TestCameraSensor`` with no RTX or Rerun."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    sink = _FrameSink()
    assert isinstance(sink, RecordingSink)
    reg = Registry({"NexusCameraAPI": TestCameraSensor})
    with Sim(
        "astro_max_fpv",
        scene="empty",
        device="cpu",
        sink=sink,
        preset="sitl",
        peers=[Px4Fake()],
        registry=reg,
        run_dir=tmp_path / "run",
        max_steps=25,
    ) as sim:
        sim.run()
        latest = sim.read("vehicle/sensors/fpvcam/camera")

    cam_meta = next(s for s in sink.sensors if s.get("name") == "fpvcam")
    assert (
        cam_meta["kind"] == "cameras"
        and cam_meta["source"] == "TestCameraSensor"
        and cam_meta["defer_frustum"] is False
    )
    assert len(sink.frames) >= 2
    first_path, first_frame, first_meta = sink.frames[0]
    assert first_path == "vehicle/sensors/fpvcam/camera" and isinstance(first_frame, Image)
    assert (
        first_frame.pixels.shape == (cam_meta["height"], cam_meta["width"], 3) and first_frame.pixels.dtype == np.uint8
    )
    assert first_meta and first_meta["source"] == "TestCameraSensor"
    assert sink.frames[1][1].time > first_frame.time and not np.array_equal(
        first_frame.pixels, sink.frames[1][1].pixels
    )
    assert isinstance(latest, Image) and np.array_equal(latest.pixels, sink.frames[-1][1].pixels)

    proc = subprocess.run(
        [sys.executable, "-c", _SIM_CPU_CAMERA, str(tmp_path / "sub")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(next(line for line in proc.stdout.splitlines() if line.startswith("RESULT:"))[7:])
    assert payload["loaded"] == [] and payload["frames"] >= 2 and payload["distinct"] and payload["matches_read"]
