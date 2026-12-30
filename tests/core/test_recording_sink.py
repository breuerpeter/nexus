"""Custom recording sinks, loop frame forwarding, and headless runs without importing Rerun."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import warp as wp

pytest.importorskip("newton")
pytest.importorskip("pxr")

import nexus_uav as nx
from nexus_uav import Component, RecordingSink, Registry, Signal, Sim, Stage
from nexus_uav._src.core.loop import Loop
from nexus_uav._src.core.schema import SimTime
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.recording import Recorder
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
from tests.conftest import sim_from_loop

pytestmark = [pytest.mark.usefixtures("warp_cpu", "no_docker"), pytest.mark.xdist_group("px4_ports")]
ROOT = Path(__file__).resolve().parents[2]


class _MemorySink:
    """Minimal recording sink implementing only the five protocol methods, without Rerun."""

    def __init__(self) -> None:
        self.started, self.stopped, self.settings, self.stop_stats = False, False, None, None
        self.sensors, self.blocks, self.frames = [], [], []

    def on_start(self, *, settings=None, sensors=()) -> None:
        self.started, self.settings, self.sensors = True, settings, [dict(s) for s in sensors]

    def write_block(self, histories, start: int, stop: int | None = None) -> None:
        self.blocks.append((start, stop, sorted(histories)))

    def log_frame(self, path: str, frame, *, metadata=None) -> None:
        self.frames.append((path, frame, dict(metadata) if metadata is not None else None))

    def on_stop(self, *, stats=None, sim_time: float | None = None) -> None:
        self.stopped, self.stop_stats = True, dict(stats) if stats is not None else None

    def artifacts(self) -> dict:
        return {"custom_log": "memory://recording"}


def test_custom_recording_sink_receives_lifecycle_blocks_frames_and_artifacts(tmp_path):
    """A custom sink receives run settings, sensor setup, camera frames, history blocks, and stop stats."""
    sink = _MemorySink()
    assert isinstance(sink, RecordingSink)
    reg = Registry({"ovrtx": RenderStageFake})
    with Sim(
        "astro_max_fpv",
        scene="empty",
        preset="sitl",
        device="cpu",
        sink=sink,
        registry=reg,
        peers=[Px4Fake()],
        run_dir=tmp_path / "r",
        max_steps=15,
    ) as sim:
        sim.run()
        arts = sim.artifacts()

    assert sink.started and sink.stopped and sink.settings and sink.settings["scene"] == "empty"
    assert any(s.get("name") == "fpvcam" and s.get("kind") == "cameras" for s in sink.sensors)
    assert sink.blocks and any("vehicle/body/body_frd" in keys for _, _, keys in sink.blocks)
    first_path, first_frame, first_meta = sink.frames[0]
    assert first_path == "vehicle/sensors/fpvcam/camera" and isinstance(first_frame, nx.Image)
    assert first_meta and first_meta.get("source") == "RtxCameraSensor"
    assert sink.stop_stats and sink.stop_stats["control_steps"] == 15
    assert arts["custom_log"] == "memory://recording" and arts["rrd"] is None


def test_sim_rejects_custom_sink_combined_with_log_or_view():
    """Passing a custom sink together with ``log=True`` or ``view=True`` raises ``ValueError``."""
    sink = _MemorySink()
    with pytest.raises(ValueError, match="sink"):
        Sim("astro_max_base", scene="empty", log=True, sink=sink)
    with pytest.raises(ValueError, match="sink"):
        Sim("astro_max_base", scene="empty", view=True, sink=sink)


def test_rerun_recording_sink_satisfies_protocol(tmp_path):
    """The Rerun recording sink satisfies the public ``RecordingSink`` protocol."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "proto.rrd"))
    try:
        assert isinstance(sink, RecordingSink)
    finally:
        sink.on_stop()


_ZERO_RERUN = """
import json, sys
from nexus_uav import Registry, Sim
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
from tests.conftest import sim_from_loop
mode, run_dir = sys.argv[1], sys.argv[2]
class _Noop:
    started = False; frames = 0; blocks = 0
    def on_start(self, *, settings=None, sensors=()): self.started = True
    def write_block(self, histories, start, stop=None): self.blocks += 1
    def log_frame(self, path, frame, *, metadata=None): self.frames += 1
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {}
sink = _Noop() if mode == "custom" else None
reg = Registry({"ovrtx": RenderStageFake})
with Sim("astro_max_fpv", scene="empty", preset="sitl", device="cpu", log=False, sink=sink, registry=reg, peers=[Px4Fake()], run_dir=run_dir, max_steps=12) as sim:
    sim.run()
mods = sorted(m for m in sys.modules if m == "rerun" or m.startswith("rerun."))
print("RESULT:" + json.dumps({"mods": mods, "ok": (not sink) or (sink.started and sink.blocks > 0 and sink.frames > 0)}))
"""


@pytest.mark.parametrize("mode", ["none", "custom"])
def test_sim_without_rerun_logging_never_imports_rerun(tmp_path, mode):
    """Headless runs with ``sink=None`` or a custom sink never import Rerun."""
    proc = subprocess.run(
        [sys.executable, "-c", _ZERO_RERUN, mode, str(tmp_path / f"run_{mode}")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(next(r for r in proc.stdout.splitlines() if r.startswith("RESULT:"))[7:])
    assert payload == {"mods": [], "ok": True}


class _Clock:
    """Minimal fixed-step clock for unit-testing loop and sink lifecycles."""

    dt = 0.004

    def __init__(self) -> None:
        self._t = SimTime()

    def now(self) -> SimTime:
        return self._t

    def advance(self) -> SimTime:
        self._t = SimTime(self._t.time_ns + round(self.dt * 1e9), self._t.step_index + 1)
        return self._t

    def throttle(self) -> None:
        pass


class _Physics:
    """Minimal device physics publishing one scalar signal so the Recorder taps rows."""

    def __init__(self) -> None:
        self._val = Signal("val", wp.float32, shape=(1,))

    def reset(self) -> dict:
        return {"q": 0}

    def stages(self) -> list[Stage]:
        return [
            Stage("clear", "device", lambda tick: None),
            Stage("step", "device", lambda tick: None),
            Stage("state", "device", lambda tick: None, writes=[self._val]),
        ]


class _NoopController(Component):
    """Controller with one device stage and no peer."""

    def stages(self) -> list[Stage]:
        return [Stage("act", "device", lambda tick: None)]


class _FrameSensor(Component):
    """Host sensor writing a synthetic Image on selected step indices."""

    name = "cam"

    def __init__(self, emit_steps: set[int]) -> None:
        self._emit_steps = emit_steps
        self._sig = Signal("camera", nx.Image)
        self.emitted: list[nx.Image] = []

    def recording_metadata(self) -> dict:
        return {"name": self.name, "kind": "cameras", "source": "_FrameSensor", "width": 2, "height": 2}

    def _sample(self, tick) -> None:
        if tick.t.step_index in self._emit_steps:
            frame = nx.Image(pixels=np.full((2, 2, 3), tick.t.step_index, dtype=np.uint8), time=float(tick.t.sim_time))
            self.emitted.append(frame)
            self._sig.write(frame)

    def stages(self) -> list[Stage]:
        return [Stage("sample", "host", self._sample, writes=[self._sig])]


class _FailingController(Component):
    """Controller whose host stage raises on a chosen tick."""

    def __init__(self, fail_step: int = 1) -> None:
        self._fail_step = fail_step

    def _exchange(self, tick) -> bool:
        if tick.t.step_index == self._fail_step:
            raise RuntimeError("downstream stage failed")
        return True

    def stages(self) -> list[Stage]:
        return [Stage("exchange", "host", self._exchange)]


class _DefaultImageReader(Component):
    """Controller reading a camera Image with a default placeholder value."""

    def __init__(self, placeholder: nx.Image) -> None:
        self._cam = Signal("camera", nx.Image, default=placeholder)

    def stages(self) -> list[Stage]:
        return [Stage("consume", "host", lambda tick: True, reads=[self._cam])]


def test_pending_frame_forwarded_when_downstream_stage_raises():
    """A sensor frame emitted before a downstream stage raises still reaches the sink."""
    sink = _MemorySink()
    sensor = _FrameSensor(emit_steps={1})
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[sensor],
        controllers=[_FailingController(fail_step=1)],
        sink=sink,
        recorder=Recorder(),
        max_steps=3,
    )

    with pytest.raises(RuntimeError, match="downstream stage failed"):
        loop.run()

    assert sink.started and sink.stopped and len(sink.frames) == 1
    path, frame, meta = sink.frames[0]
    assert path == "vehicle/sensors/cam/camera" and frame is sensor.emitted[0] and meta["source"] == "_FrameSensor"


def test_frame_forwarding_error_does_not_mask_downstream_stage_exception():
    """A sink error during exception-path frame forwarding never masks the stage error."""

    class _BrokenFrameSink(_MemorySink):
        def log_frame(self, path, frame, *, metadata=None) -> None:
            raise OSError("sink broken")

    sink = _BrokenFrameSink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[_FrameSensor(emit_steps={1})],
        controllers=[_FailingController(fail_step=1)],
        sink=sink,
        recorder=Recorder(),
        max_steps=3,
    )

    with pytest.raises(RuntimeError, match="downstream stage failed"):
        loop.run()

    assert sink.started and sink.stopped


def test_exiting_sim_without_stepping_skips_custom_sink_lifecycle_and_closes_rerun(tmp_path):
    """Exiting Sim without stepping skips unstarted custom sink callbacks while closing Rerun."""
    sink = _MemorySink()
    with Sim(
        "astro_max_base",
        scene="empty",
        preset="sitl",
        device="cpu",
        sink=sink,
        peers=[Px4Fake()],
        run_dir=tmp_path / "nostep_custom",
    ):
        pass
    assert (sink.started, sink.blocks, sink.frames, sink.stopped) == (False, [], [], False)

    pytest.importorskip("rerun")
    closed, stopped = [], []
    with Sim(
        "astro_max_base",
        scene="empty",
        preset="sitl",
        device="cpu",
        log=True,
        peers=[Px4Fake()],
        run_dir=tmp_path / "nostep_rerun",
    ) as sim:
        rr_sink = sim._orch.sink
        orig_close, orig_stop = rr_sink.close, rr_sink.on_stop

        def spy_close():
            closed.append(True)
            orig_close()

        def spy_stop(**kw):
            stopped.append(True)
            orig_stop(**kw)

        rr_sink.close = spy_close
        rr_sink.on_stop = spy_stop
        rrd_path = sim.artifacts()["rrd"]

    assert (closed, stopped, rrd_path is not None and Path(rrd_path).exists()) == ([True], [], True)


def test_setup_error_before_on_start_never_calls_write_block_or_on_stop():
    """A setup error before on_start completes skips write_block and on_stop but runs close."""

    class _ClosableSink(_MemorySink):
        def __init__(self, *, fail_start: bool = False) -> None:
            super().__init__()
            self.closed = 0
            self._fail_start = fail_start

        def on_start(self, *, settings=None, sensors=()) -> None:
            if self._fail_start:
                raise RuntimeError("start failed")
            super().on_start(settings=settings, sensors=sensors)

        def close(self) -> None:
            self.closed += 1

    # Failure in physics.reset before on_start runs.
    sink = _ClosableSink()
    physics = _Physics()
    physics.reset = lambda: (_ for _ in ()).throw(RuntimeError("reset failed"))
    loop = Loop(
        clock=_Clock(), physics=physics, sensors=[], controllers=[_NoopController()], sink=sink, recorder=Recorder()
    )
    with pytest.raises(RuntimeError, match="reset failed"):
        loop.run()
    assert (sink.started, sink.blocks, sink.stopped, sink.closed) == (False, [], False, 1)

    # Failure inside on_start itself.
    failing_start = _ClosableSink(fail_start=True)
    loop2 = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=failing_start,
        recorder=Recorder(),
    )
    with pytest.raises(RuntimeError, match="start failed"):
        loop2.run()
    assert (failing_start.started, failing_start.blocks, failing_start.stopped, failing_start.closed) == (
        False,
        [],
        False,
        1,
    )


def test_on_stop_runs_on_final_write_block_error_and_mid_run_error_not_replayed():
    """Teardown runs on_stop even if final write_block raises, and never replays a failed block."""

    class _FailingWriteSink(_MemorySink):
        def __init__(self, msg: str) -> None:
            super().__init__()
            self._msg = msg

        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            self.blocks.append((start, stop))
            raise RuntimeError(self._msg)

    # Final write_block failure on teardown still runs on_stop and preserves the error.
    final_sink = _FailingWriteSink("final write failed")
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=final_sink,
        recorder=Recorder(staging=100),
        max_steps=2,
    )
    with pytest.raises(RuntimeError, match="final write failed"):
        loop.run()
    assert final_sink.blocks == [(0, None)] and final_sink.stopped and final_sink.stop_stats["control_steps"] == 2

    # Mid-run write_block failure on drain advances the cursor so teardown skips replaying it.
    mid_sink = _FailingWriteSink("mid-run write failed")
    loop2 = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=mid_sink,
        recorder=Recorder(staging=2),
        max_steps=5,
    )
    with pytest.raises(RuntimeError, match="mid-run write failed"):
        loop2.run()
    assert mid_sink.blocks == [(0, 2)] and mid_sink.stopped


def test_reader_default_image_is_not_emitted_as_fabricated_frame():
    """A reader default Image written during wiring never reaches sink.log_frame."""
    placeholder = nx.Image(pixels=np.full((2, 2, 3), 7, dtype=np.uint8), time=-1.0)
    sensor = _FrameSensor(emit_steps={2})
    sink = _MemorySink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[sensor],
        controllers=[_DefaultImageReader(placeholder)],
        sink=sink,
        recorder=Recorder(),
        max_steps=3,
    )

    assert loop.step() is True
    assert sink.frames == []
    assert loop.step() is True
    assert len(sink.frames) == 1 and sink.frames[0][1] is sensor.emitted[0] and sink.frames[0][1] is not placeholder
    loop.close()
    assert len(sink.frames) == 1 and sink.stopped


def test_rerun_recording_sink_accepts_bare_rrd_filename(tmp_path, monkeypatch):
    """A bare filename for record_to_rrd writes into the working directory without failing."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    monkeypatch.chdir(tmp_path)
    sink = RerunRecordingSink(None, serve=False, record_to_rrd="bare.rrd")
    try:
        assert sink.rrd_path == "bare.rrd"
    finally:
        sink.close()
    assert (tmp_path / "bare.rrd").exists()


def test_teardown_preserves_originating_exception_over_sink_errors():
    """Sink write_block and on_stop failures during error teardown never mask the run's exception."""

    class _BoomSink(_MemorySink):
        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            self.blocks.append((start, stop))
            raise OSError("disk full")

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            self.stopped = True
            raise OSError("close failed")

    # Upstream controller error wins over both write_block and on_stop errors.
    sink = _BoomSink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_FailingController(fail_step=1)],
        sink=sink,
        recorder=Recorder(staging=100),
        max_steps=3,
    )
    with pytest.raises(RuntimeError, match="downstream stage failed"):
        loop.run()
    assert sink.blocks == [(0, None)] and sink.stopped

    # On a normal run where both write_block and on_stop fail, write_block's error wins.
    sink2 = _BoomSink()
    loop2 = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=sink2,
        recorder=Recorder(staging=100),
        max_steps=2,
    )
    with pytest.raises(OSError, match="disk full"):
        loop2.run()
    assert sink2.blocks == [(0, None)] and sink2.stopped


def test_completed_record_row_flushes_even_when_log_frame_raises():
    """The loop commits and flushes a tick's completed record row even when log_frame raises."""

    class _FailSecondFrameSink(_MemorySink):
        def log_frame(self, path, frame, *, metadata=None) -> None:
            if len(self.frames) >= 1:
                raise RuntimeError("frame sink boom")
            super().log_frame(path, frame, metadata=metadata)

    sensor = _FrameSensor(emit_steps={1, 2})
    sink = _FailSecondFrameSink()
    rec = Recorder(staging=2)
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[sensor],
        controllers=[_NoopController()],
        sink=sink,
        recorder=rec,
        max_steps=5,
    )
    with pytest.raises(RuntimeError, match="frame sink boom"):
        loop.run()
    # Start + tick 1 drained [0, 2); tick 2 committed before log_frame raised and flushed [2, None).
    assert rec.rows == 3 and [(s, e) for s, e, *_ in sink.blocks] == [(0, 2), (2, None)] and sink.stopped


def test_waiting_sensor_publishes_connect_metadata_and_attachment_frame():
    """Waiting sensors connect before on_start reads recording_metadata and keep attachment frames."""

    class _WaitingCamera(Component):
        name = "peer_cam"

        def __init__(self) -> None:
            self.attached = False
            self.out = Signal("camera", nx.Image)
            self._connected = False
            self._polls = 0
            self.emitted: list[nx.Image] = []

        def connect(self, links) -> None:
            del links
            self._connected = True

        def recording_metadata(self):
            assert self._connected, "recording_metadata called before connect()"
            return {"kind": "cameras", "name": self.name, "width": 4, "height": 4}

        def stages(self) -> list[Stage]:
            def _step(tick):
                self._polls += 1
                img = nx.Image(pixels=np.full((4, 4, 3), self._polls, dtype=np.uint8), time=float(tick.t.sim_time))
                self.emitted.append(img)
                self.out.write(img)
                if self._polls == 1:
                    self.attached = True

            return [Stage("capture", "host", _step, writes=(self.out,))]

    cam = _WaitingCamera()

    class _OrderedOverlaySink(_MemorySink):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[str] = []

        def on_start(self, *, settings=None, sensors=()) -> None:
            self.events.append("on_start")
            super().on_start(settings=settings, sensors=sensors)

        def set_time(self, sim_time: float) -> None:
            assert self.started, "set_time called before on_start"
            self.events.append(f"set_time:{sim_time:.3f}")

        def log_frame(self, path, frame, *, metadata=None) -> None:
            self.events.append(f"frame:{len(self.frames)}")
            super().log_frame(path, frame, metadata=metadata)

    sink = _OrderedOverlaySink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[cam],
        controllers=[_NoopController()],
        sink=sink,
        recorder=Recorder(staging=1),
        max_steps=1,
    )
    loop.run()
    assert sink.sensors == [
        {"kind": "cameras", "name": "peer_cam", "width": 4, "height": 4, "path": "vehicle/sensors/peer_cam"}
    ]
    # Both the attachment-poll frame and the steady tick frame reach the sink, after on_start and set_time.
    assert sink.events[:3] == ["on_start", "set_time:0.000", "frame:0"]
    assert [f[1] for f in sink.frames] == cam.emitted and len(cam.emitted) == 2
    assert sink.blocks[0][0] == 0 and sink.stopped


def test_sim_exit_preserves_caller_exception_when_teardown_sink_fails():
    """Exiting Sim on a caller exception keeps that exception even if teardown write_block or on_stop raises."""

    class _TeardownBoomSink(_MemorySink):
        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            self.blocks.append((start, stop))
            raise OSError("disk full")

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            self.stopped = True
            raise OSError("close failed")

    sink = _TeardownBoomSink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=sink,
        recorder=Recorder(staging=100),
        max_steps=5,
    )
    with pytest.raises(TimeoutError, match="wait timed out"), sim_from_loop(loop) as sim:
        assert sim.step() is True
        raise TimeoutError("wait timed out")
    assert sink.blocks == [(0, None)] and sink.stopped


def test_rerun_sink_registers_frustum_on_first_frame_when_connect_dimensions_missing(tmp_path):
    """A camera omitting dimensions at on_start still logs its frustum when its first valid frame arrives."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    rrd = tmp_path / "late_dims.rrd"
    sink = RerunRecordingSink(None, serve=False, record_to_rrd=str(rrd))
    meta = {"kind": "cameras", "name": "cam", "path": "vehicle/sensors/cam", "width": None, "height": None}
    try:
        sink.on_start(sensors=[meta])
        assert "sim/vehicle/sensors/cam" not in sink._cameras
        frame = nx.Image(pixels=np.zeros((8, 12, 3), dtype=np.uint8), time=0.1)
        sink.log_frame("vehicle/sensors/cam/camera", frame, metadata=meta)
        assert "sim/vehicle/sensors/cam" in sink._cameras
    finally:
        sink.close()


def test_teardown_flushes_uncommitted_device_row_on_interrupt():
    """Teardown flushes a row already written on device even if SIGTERM interrupts before commit()."""
    flushed_counts: list[int] = []

    class _CountingSink(_MemorySink):
        def write_block(self, histories, start: int, stop: int | None = None) -> None:
            flushed_counts.append(int(histories["vehicle/val"].arrays(start, stop)["t"].size))
            super().write_block(histories, start, stop)

    sink = _CountingSink()
    rec = Recorder(staging=2)
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_NoopController()],
        sink=sink,
        recorder=rec,
        max_steps=5,
    )
    orig_commit = loop.engine.commit
    calls = 0

    def _interrupt_on_third_commit():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return orig_commit()

    loop.engine.commit = _interrupt_on_third_commit  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        loop.run()

    # Start + tick 1 drained [0, 2); tick 2 ran record() (counter == 3) before KeyboardInterrupt hit _commit().
    assert rec.rows == 2 and rec.recorded_rows() == 3
    assert [(s, e) for s, e, *_ in sink.blocks] == [(0, 2), (2, None)]
    assert flushed_counts == [2, 1] and sink.stopped


def test_waiting_sensor_defers_start_stage_overlay_writes_until_after_on_start_and_set_time():
    """Start-stage overlay calls never hit the sink before on_start + set_time when a sensor waits to connect."""

    class _WaitingCam(Component):
        name = "peer_cam"

        def __init__(self) -> None:
            self.attached = False
            self.out = Signal("camera", nx.Image)

        def recording_metadata(self):
            return {"kind": "cameras", "name": self.name, "width": 4, "height": 4}

        def stages(self) -> list[Stage]:
            def _step(tick):
                self.out.write(nx.Image(pixels=np.zeros((4, 4, 3), dtype=np.uint8), time=float(tick.t.sim_time)))
                self.attached = True

            return [Stage("capture", "host", _step, writes=(self.out,))]

    class _OverlayGuidance(Component):
        name = "mission"

        def __init__(self) -> None:
            self._logger = None
            self._sp = Signal("setpoint", object)

        def set_logger(self, scoped) -> None:
            self._logger = scoped

        def stages(self) -> list[Stage]:
            def _run(tick):
                self._sp.write(float(tick.t.step_index))
                if self._logger is not None:
                    self._logger.log_points(f"wp_{tick.t.step_index}", [[0.0, 0.0, float(tick.t.step_index)]])

            return [Stage("guide", "host", _run, writes=(self._sp,))]

    class _SetpointController(Component):
        def __init__(self) -> None:
            self._sp = Signal("setpoint", object)

        def stages(self) -> list[Stage]:
            return [Stage("act", "host", lambda tick: True, reads=(self._sp,))]

    class _OverlaySink(_MemorySink):
        def __init__(self) -> None:
            super().__init__()
            self.events: list[str] = []

        def on_start(self, *, settings=None, sensors=()) -> None:
            self.events.append("on_start")
            super().on_start(settings=settings, sensors=sensors)

        def set_time(self, sim_time: float) -> None:
            assert self.started, "set_time called before on_start"
            self.events.append(f"set_time:{sim_time:.3f}")

        def scoped(self, path: str):
            sink = self

            class _Scope:
                debug = False

                def log_points(self, name: str, positions, **kwargs) -> None:
                    del positions, kwargs
                    assert sink.started, "overlay write arrived before on_start"
                    sink.events.append(f"points:{path}/{name}")

            return _Scope()

    sink = _OverlaySink()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[_WaitingCam()],
        guidances=[_OverlayGuidance()],
        controllers=[_SetpointController()],
        sink=sink,
        recorder=Recorder(staging=10),
        max_steps=1,
    )
    loop.run()

    assert sink.events[:3] == ["on_start", "set_time:0.000", "points:guidance/mission/wp_0"]
    assert "points:guidance/mission/wp_1" in sink.events and sink.stopped


def test_rerun_sink_image_queue_preserves_three_synchronized_cameras(tmp_path, monkeypatch):
    """Three synchronized cameras queued while the encode worker is busy never evict each other."""
    pytest.importorskip("rerun")
    import rerun as rr

    from nexus_uav import RerunRecordingSink

    sink = RerunRecordingSink(None, serve=False, record_to_rrd=str(tmp_path / "three_cams.rrd"))
    cams = [f"sim/vehicle/sensors/cam{i}/camera" for i in range(3)]
    first_started = threading.Event()
    release = threading.Event()
    logged: list[tuple[str, float | None]] = []
    cur_time = {"t": None}

    def _track_time(_name, *, duration=None, **_kw):
        cur_time["t"] = duration

    def _track_log(entity, *args, **kwargs):
        del args, kwargs
        if entity in cams:
            if not first_started.is_set():
                first_started.set()
                release.wait(timeout=5.0)
            logged.append((entity, cur_time["t"]))

    monkeypatch.setattr(rr, "set_time", _track_time)
    monkeypatch.setattr(rr, "log", _track_log)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    try:
        # Block the worker on an initial frame, then enqueue all three synchronized cameras at t=0.1.
        sink.log_image(cams[0], rgb, sim_time=0.0)
        assert first_started.wait(timeout=5.0)
        for cam in cams:
            sink.log_image(cam, rgb, sim_time=0.1)
        release.set()
    finally:
        sink.close()

    at_point_one = {entity for entity, t in logged if t == pytest.approx(0.1)}
    assert at_point_one == set(cams)


def test_teardown_preserves_stage_exception_when_recorded_rows_readback_fails():
    """A device counter readback failure during error teardown never masks the stage exception."""
    sink = _MemorySink()
    rec = Recorder(staging=10)
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_FailingController(fail_step=1)],
        sink=sink,
        recorder=rec,
        max_steps=3,
    )
    rec.recorded_rows = lambda: (_ for _ in ()).throw(RuntimeError("cuda readback failed"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="downstream stage failed"):
        loop.run()
    assert sink.started and sink.stopped


def test_rerun_sink_record_peers_appends_peer_logs_and_isolates_failures(tmp_path):
    """RerunRecordingSink.record_peers appends peer logs in file mode, isolates errors, and skips serve mode."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    calls: list[tuple] = []

    class _NoRecordPeer:
        pass

    class _BrokenPeer:
        def record(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("corrupt ulog")

    class _GoodPeer:
        def record(self, rrd, *, application_id, recording_id, timeline, origin):
            calls.append((rrd, application_id, recording_id, timeline, origin))

    rrd = str(tmp_path / "peers.rrd")
    sink = RerunRecordingSink(None, serve=False, record_to_rrd=rrd)
    try:
        sink._origin = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    finally:
        sink.close()

    sink.record_peers([_NoRecordPeer(), _BrokenPeer(), _GoodPeer()])
    assert calls == [(rrd, "nexus", "nexus", "time", (1.0, 2.0, 3.0))]

    calls.clear()
    sink._rrd_path = None
    sink.record_peers([_GoodPeer()])
    assert calls == []


def test_rerun_sink_log_image_copies_reused_contiguous_buffer(tmp_path, monkeypatch):
    """Mutating a contiguous pixel buffer after log_image never corrupts a queued frame."""
    pytest.importorskip("rerun")
    import rerun as rr

    from nexus_uav import RerunRecordingSink

    sink = RerunRecordingSink(None, serve=False, record_to_rrd=str(tmp_path / "reused_buf.rrd"))
    cam = "sim/vehicle/sensors/cam/camera"
    first_started = threading.Event()
    release = threading.Event()
    seen: list[tuple[float | None, int]] = []
    cur_time = {"t": None}
    orig_image = rr.Image

    def _track_time(_name, *, duration=None, **_kw):
        cur_time["t"] = duration

    def _track_image(arr, *args, **kwargs):
        seen.append((cur_time["t"], int(np.asarray(arr)[0, 0, 0])))
        return orig_image(arr, *args, **kwargs)

    def _gate_log(entity, *args, **kwargs):
        del args, kwargs
        if entity == cam and not first_started.is_set():
            first_started.set()
            release.wait(timeout=5.0)

    monkeypatch.setattr(rr, "set_time", _track_time)
    monkeypatch.setattr(rr, "Image", _track_image)
    monkeypatch.setattr(rr, "log", _gate_log)

    buf = np.full((4, 4, 3), 1, dtype=np.uint8)
    try:
        sink.log_image(cam, buf, sim_time=0.0)
        assert first_started.wait(timeout=5.0)
        buf.fill(10)
        sink.log_image(cam, buf, sim_time=0.1)
        buf.fill(200)
        sink.log_image(cam, buf, sim_time=0.2)
        buf.fill(255)
        release.set()
    finally:
        sink.close()

    by_time = {round(t, 2): val for t, val in seen if t is not None}
    assert by_time == {0.0: 1, 0.1: 10, 0.2: 200}


def test_rerun_sink_log_frame_point_cloud_subsamples_and_restores_time(tmp_path, monkeypatch):
    """PointCloud frames with over 20k points subsample cleanly and restore the sink timeline afterward."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    sink = RerunRecordingSink(None, serve=False, record_to_rrd=str(tmp_path / "lidar.rrd"))
    recorded: list[tuple[str, int, float | None]] = []
    times: list[float] = []
    orig_set_time = sink.set_time

    def _spy_set_time(t: float) -> None:
        times.append(float(t))
        orig_set_time(t)

    def _spy_log_points(entity, positions, *, radii=None, sim_time=None, **_kw):
        del radii
        recorded.append((entity, len(positions), sim_time))

    monkeypatch.setattr(sink, "set_time", _spy_set_time)
    monkeypatch.setattr(sink, "log_points", _spy_log_points)
    try:
        sink.set_time(2.0)
        cloud = nx.PointCloud(points=np.zeros((45000, 3), dtype=np.float32), time=1.25)
        sink.log_frame("vehicle/sensors/lidar/lidar", cloud)
    finally:
        sink.close()

    assert recorded == [("sim/vehicle/sensors/lidar/lidar", 15000, 1.25)]
    assert times == [2.0, 2.0]
