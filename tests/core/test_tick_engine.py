"""Unit tests for standalone TickEngine, SessionRunner alias, ExitStack teardown, and ended-run guard."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from nexus_uav._src.core import Loop, SessionRunner, TickEngine
from nexus_uav._src.core.engine import TickOutcome
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import Image, PoseTwist, Setpoint, SimTime
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.recording import Recorder

pytestmark = pytest.mark.usefixtures("warp_cpu")


class _Clock:
    dt = 0.01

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
    base_body = "body"

    def __init__(self) -> None:
        self.resets = self.steps = 0
        self._body = Signal("body/body", PoseTwist, shape=(1,))

    def reset(self):
        self.resets += 1
        return {"step": 0}

    def stages(self) -> list[Stage]:
        def step(tick):
            self.steps += 1
            tick.state["step"] = self.steps

        return [
            Stage("clear", "device", lambda tick: None),
            Stage("step", "device", step),
            Stage("state", "device", lambda tick: None, writes=(self._body,)),
        ]


class _FrameSensor(Component):
    name = "cam"

    def __init__(self, emit_steps: set[int]) -> None:
        self._emit = set(emit_steps)
        self._frame = Signal("frame", Image)

    def recording_metadata(self) -> dict:
        return {"name": self.name, "kind": "cameras", "width": 2, "height": 2}

    def stages(self) -> list[Stage]:
        def sample(tick):
            if tick.t.step_index in self._emit:
                self._frame.write(np.full((2, 2, 3), tick.t.step_index, dtype=np.uint8))

        return [Stage("sample", "host", sample, writes=(self._frame,))]


class _HostController(Component):
    def __init__(self, *, name: str = "ctrl", fail_at: int | None = None, reads_estimate: bool = False) -> None:
        self.name = name
        self._fail_at = fail_at
        self._reads = (Signal("estimate", PoseTwist, shape=(1,)),) if reads_estimate else ()
        self._controls = Signal("controls", wp.float32, shape=(1, 1))

    def stages(self) -> list[Stage]:
        def exchange(tick):
            return not (self._fail_at is not None and tick.t.step_index == self._fail_at)

        return [Stage("exchange", "host", exchange, reads=self._reads, writes=(self._controls,))]


class _UnusedGuidance(Component):
    def __init__(self) -> None:
        self._sp = Signal("setpoint", Setpoint, shape=(1,))

    def stages(self) -> list[Stage]:
        return [Stage("plan", "host", lambda tick: None, writes=(self._sp,))]


def test_engine_module_imports_no_wall_clock_or_session_runtime() -> None:
    """TickEngine stays deterministic with no time module or session-layer imports."""
    engine_path = Path(__file__).resolve().parents[2] / "nexus_uav" / "_src" / "core" / "engine.py"
    tree = ast.parse(engine_path.read_text(encoding="utf-8"))
    parts = {
        *(seg for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names for seg in a.name.split(".")),
        *(seg for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module for seg in n.module.split(".")),
    }
    forbidden = {"time", "peers", "logging", "loop", "interrupts", "ports", "profiling", "sink", "errors"}
    assert parts.isdisjoint(forbidden), parts & forbidden


def test_tick_engine_runs_standalone_with_recorder_and_frames() -> None:
    """TickEngine executes build, start, capture, and deterministic ticks with no SessionRunner."""
    recorder, physics = Recorder(staging=2), _Physics()
    engine = TickEngine(
        clock=_Clock(),
        physics=physics,
        sensors=[_FrameSensor({0, 2, 3, 4})],
        controllers=[_HostController()],
        recorder=recorder,
    )
    tick = engine.build()
    assert (
        tick.t.step_index,
        "vehicle/body/body" in engine.signals,
        "vehicle/sensors/cam/frame" in engine.signals,
    ) == (
        0,
        True,
        True,
    )
    assert engine.plan_summary()
    assert engine.run_start() is None and engine.collect_frames() == []
    engine.capture()

    assert engine.step_once() == TickOutcome(answered=True, drained_block=(0, 2))
    assert engine.collect_frames() == []
    assert engine.step_once() == TickOutcome(answered=True, drained_block=None)
    assert [(p, int(v[0, 0, 0])) for _, p, v in engine.collect_frames()] == [("vehicle/sensors/cam/frame", 2)]
    # HostBuffer retains only the newest frame when two ticks run before collection.
    assert engine.step_once() == TickOutcome(answered=True, drained_block=(2, 4))
    assert engine.step_once() == TickOutcome(answered=True, drained_block=None)
    assert [(p, int(v[0, 0, 0])) for _, p, v in engine.collect_frames()] == [("vehicle/sensors/cam/frame", 4)]
    assert (physics.steps, recorder.recorded_rows()) == (4, 5)
    engine.release()
    assert (engine.ring, engine.segments, engine.graphs, engine.tick, engine.owners) == ([], [], None, None, {})


def test_tick_engine_validation_and_unanswered_host_stage() -> None:
    """TickEngine validates component names, estimators, guidances, and unanswered host stages."""
    with pytest.raises(ValueError, match="share the name"):
        TickEngine(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[_FrameSensor(set()), _FrameSensor(set())],
            controllers=[_HostController()],
        ).resolve_paths()
    with pytest.raises(ValueError, match="read the estimate"):
        TickEngine(clock=_Clock(), physics=_Physics(), controllers=[_HostController(reads_estimate=True)]).build()
    with pytest.raises(TypeError, match="reads no setpoint"):
        TickEngine(
            clock=_Clock(), physics=_Physics(), guidances=[_UnusedGuidance()], controllers=[_HostController()]
        ).build()

    ctrl, rec = _HostController(name="px4", fail_at=1), Recorder(staging=8)
    engine = TickEngine(clock=_Clock(), physics=_Physics(), controllers=[ctrl], recorder=rec)
    engine.build()
    engine.run_start()
    lost = engine.step_once(allow_unanswered=False)
    assert (lost.answered, lost.unanswered_owner is ctrl, lost.unanswered_stage.name, rec.recorded_rows()) == (
        False,
        True,
        "exchange",
        1,
    )

    rec2 = Recorder(staging=8)
    engine2 = TickEngine(clock=_Clock(), physics=_Physics(), controllers=[_HostController(fail_at=1)], recorder=rec2)
    engine2.build()
    engine2.run_start()
    preroll = engine2.step_once(allow_unanswered=True)
    assert (preroll.answered, preroll.unanswered_stage, rec2.recorded_rows()) == (False, None, 2)


def test_session_runner_alias_and_post_init_property_sync() -> None:
    """Loop aliases SessionRunner and post-init assignments sync directly into its TickEngine."""
    assert Loop is SessionRunner
    runner = SessionRunner(clock=_Clock(), physics=_Physics(), sensors=[], controllers=[_HostController()])
    rec = Recorder()
    sensor = _FrameSensor(set())
    est = _HostController(name="est")
    guid = _UnusedGuidance()
    runner.recorder, runner.exchange_timeout, runner.physics_substeps = rec, 5.0, 3
    runner.sensors, runner.estimators, runner.guidances = [sensor], [est], [guid]
    assert isinstance(runner.engine, TickEngine)
    assert (
        runner.engine.recorder is rec,
        runner.engine.exchange_timeout,
        runner.engine.physics_substeps,
        runner.engine.sensors == [sensor] and runner.engine.sensors[0] is sensor,
        runner.engine.estimators == [est] and runner.engine.estimators[0] is est,
        runner.engine.guidances == [guid] and runner.engine.guidances[0] is guid,
    ) == (True, 5.0, 3, True, True, True)


def test_single_exit_stack_teardown_closes_every_component_and_peer_on_errors() -> None:
    """ExitStack teardown closes logs first, every component in reverse connect order, then peers."""
    events: list[str] = []

    class _Tracked(Component):
        def __init__(self, name: str) -> None:
            self.name = name

        def connect(self, links) -> None:
            events.append(f"connect:{self.name}")

        def close(self) -> None:
            events.append(f"close:{self.name}")
            raise RuntimeError(f"close failed: {self.name}")

        def stages(self) -> list[Stage]:
            return [Stage("noop", "host", lambda tick: True)]

    class _Peer:
        def stop(self) -> None:
            events.append("peer:stop")

        def alive(self) -> bool:
            return True

    class _Sink:
        def on_start(self, *, settings=None, sensors=()) -> None:
            events.append("sink:start")

        def write_block(self, histories, start, stop=None) -> None:
            pass

        def log_frame(self, path, frame, *, metadata=None) -> None:
            pass

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            events.append("sink:stop")

        def record_peers(self, peers) -> None:
            events.append("sink:record_peers")

    runner = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[_Tracked("s1")],
        controllers=[_Tracked("c1")],
        peers=[_Peer()],
        sink=_Sink(),
        max_steps=1,
    )
    with pytest.raises(RuntimeError, match="close failed: s1"):
        runner.run()
    assert events == [
        "connect:s1",
        "connect:c1",
        "sink:start",
        "sink:stop",
        "close:c1",
        "close:s1",
        "peer:stop",
        "sink:record_peers",
    ]


def test_interrupted_first_peer_stop_still_stops_remaining_peers_and_skips_unstopped_record() -> None:
    """A KeyboardInterrupt in the first peer's stop still stops remaining peers and records only stopped ones."""
    events: list[str] = []
    recorded: list[str] = []

    class _InterruptingPeer:
        name = "first"

        def stop(self) -> None:
            events.append("stop:first")
            raise KeyboardInterrupt

        def alive(self) -> bool:
            return True

    class _SecondPeer:
        name = "second"

        def stop(self) -> None:
            events.append("stop:second")

        def alive(self) -> bool:
            return True

    class _Sink:
        def on_start(self, *, settings=None, sensors=()) -> None:
            pass

        def write_block(self, histories, start, stop=None) -> None:
            pass

        def log_frame(self, path, frame, *, metadata=None) -> None:
            pass

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            events.append("sink:stop")

        def record_peers(self, peers) -> None:
            recorded.extend(p.name for p in peers)

    runner = SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_HostController()],
        peers=[_InterruptingPeer(), _SecondPeer()],
        sink=_Sink(),
        max_steps=1,
    )
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    assert (events, recorded) == (["sink:stop", "stop:first", "stop:second"], ["second"])


def test_ended_session_runner_never_restarts_on_further_step_calls() -> None:
    """Once a run ends, closes, or fails, further step() calls return False immediately (#110)."""
    p1, rec1 = _Physics(), Recorder()
    r1 = SessionRunner(
        clock=_Clock(), physics=p1, sensors=[], controllers=[_HostController()], recorder=rec1, max_steps=1
    )
    assert (r1.step(), r1.step(), r1.step(), p1.resets, p1.steps) == (True, False, False, 1, 1)
    assert (r1.engine.ring, r1.engine.graphs, r1.engine.tick, rec1.recorded_rows()) == ([], None, None, 2)

    p2 = _Physics()
    r2 = SessionRunner(clock=_Clock(), physics=p2, sensors=[], controllers=[_HostController()])
    r2.close()
    r2.close()
    assert (r2.step(), p2.resets) == (False, 0)

    p3 = _Physics()
    r3 = SessionRunner(
        clock=_Clock(), physics=p3, sensors=[], controllers=[_HostController(fail_at=1)], recorder=Recorder()
    )
    with pytest.raises(Exception, match="lost its peer"):
        r3.step()
    assert (r3.step(), p3.resets) == (False, 1)


def test_waiting_sensor_preserves_start_frame_until_sink_starts() -> None:
    """A frame emitted during run_start stays queued until sink.on_start runs after waiting sensors connect."""

    class _StartFrameController(Component):
        name = "ctrl"

        def __init__(self) -> None:
            self._frame = Signal("frame", Image)

        def stages(self) -> list[Stage]:
            def exchange(tick):
                if tick.t.step_index == 0:
                    self._frame.write(np.full((2, 2, 3), 7, dtype=np.uint8))
                return True

            return [Stage("exchange", "host", exchange, writes=(self._frame,))]

    class _WaitingSensor(Component):
        name = "wait_cam"

        def __init__(self) -> None:
            self._connected = False

        @property
        def attached(self) -> bool:
            return self._connected

        def connect(self, links) -> None:
            self._connected = True

        def stages(self) -> list[Stage]:
            return [Stage("wait_sample", "host", lambda tick: True)]

    class _CaptureSink:
        def __init__(self) -> None:
            self.events: list[str] = []

        def on_start(self, *, settings=None, sensors=()) -> None:
            self.events.append("start")

        def write_block(self, histories, start, stop=None) -> None:
            pass

        def log_frame(self, path, frame, *, metadata=None) -> None:
            self.events.append(f"frame:{path}:{int(frame[0, 0, 0])}")

        def on_stop(self, *, stats=None, sim_time=None) -> None:
            self.events.append("stop")

    sink = _CaptureSink()
    SessionRunner(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[_WaitingSensor()],
        controllers=[_StartFrameController()],
        sink=sink,
        max_steps=1,
    ).run()
    assert sink.events == ["start", "frame:vehicle/controllers/ctrl/frame:7", "stop"]


@pytest.mark.usefixtures("warp_cpu")
def test_tick_engine_capture_compiles_cpu_device_modules(tmp_path, monkeypatch) -> None:
    """On CPU, ``TickEngine.capture`` compiles device-stage Warp kernel modules, including qualified sibling imports."""
    import importlib
    import sys

    import warp as wp

    # Build a deeply nested package (5 components), a partial-bound kernel force, a custom physics kernel,
    # and a host-only controller in a module carrying a Warp kernel.
    deep_pkg = tmp_path / "acme_lift_pkg" / "_src" / "vehicle" / "forces"
    deep_pkg.mkdir(parents=True)
    for parent_dir in (
        tmp_path / "acme_lift_pkg",
        tmp_path / "acme_lift_pkg" / "_src",
        tmp_path / "acme_lift_pkg" / "_src" / "vehicle",
        deep_pkg,
    ):
        (parent_dir / "__init__.py").write_text("")
    (deep_pkg / "kernels.py").write_text(
        "import warp as wp\n@wp.kernel\ndef lift_kernel(out: wp.array(dtype=float)):\n    out[wp.tid()] = 1.0\n"
    )
    (deep_pkg / "partial_kernels.py").write_text(
        "import warp as wp\n@wp.kernel\ndef partial_kernel(out: wp.array(dtype=float)):\n    out[wp.tid()] = 2.0\n"
    )
    (deep_pkg / "default_kernels.py").write_text(
        "import warp as wp\n@wp.kernel\ndef default_kernel(out: wp.array(dtype=float)):\n    out[wp.tid()] = 4.0\n"
    )
    (deep_pkg / "custom_phys.py").write_text(
        "import warp as wp\n"
        "from nexus_uav._src.core.interfaces import Component, Stage\n"
        "@wp.kernel\n"
        "def custom_step_kernel(out: wp.array(dtype=float)):\n"
        "    out[wp.tid()] = 3.0\n"
        "class CustomPhysics(Component):\n"
        "    name = 'physics'\n"
        "    def reset(self): return None\n"
        "    def stages(self):\n"
        "        def step(tick):\n"
        "            _ = custom_step_kernel\n"
        "            return True\n"
        "        return [\n"
        "            Stage('clear', 'device', lambda tick: True),\n"
        "            Stage('step', 'device', step),\n"
        "            Stage('state', 'device', lambda tick: True),\n"
        "        ]\n"
    )
    (deep_pkg / "force.py").write_text(
        "import functools\n"
        "import acme_lift_pkg._src.vehicle.forces.kernels\n"
        "from acme_lift_pkg.host_only import step\n"
        "from nexus_uav._src.core.interfaces import Component, Stage\n"
        "def _run_with_kernel(kernel, tick):\n"
        "    return kernel is not None\n"
        "class _DeviceHelper:\n"
        "    def step(self, tick):\n"
        "        return True\n"
        "class ExternalKernelForce(Component):\n"
        "    name = 'ext_lift'\n"
        "    def __init__(self, extra_kernel, default_kernel):\n"
        "        self._extra = extra_kernel\n"
        "        self._default = default_kernel\n"
        "        self._dev = _DeviceHelper()\n"
        "    def stages(self):\n"
        "        def apply(tick):\n"
        "            _ = acme_lift_pkg._src.vehicle.forces.kernels.lift_kernel\n"
        "            return self._dev.step(tick)\n"
        "        return [\n"
        "            Stage('lift', 'device', apply),\n"
        "            Stage('partial_lift', 'device', functools.partial(_run_with_kernel, self._extra)),\n"
        "            Stage('default_lift', 'device', lambda tick, k=self._default: k is not None),\n"
        "        ]\n"
    )
    (tmp_path / "acme_lift_pkg" / "host_only.py").write_text(
        "import warp as wp\n"
        "from nexus_uav._src.core.interfaces import Component, Stage\n"
        "@wp.kernel\n"
        "def unused_host_kernel(out: wp.array(dtype=float)):\n"
        "    out[wp.tid()] = 0.0\n"
        "def step(tick):\n"
        "    _ = unused_host_kernel\n"
        "    return True\n"
        "class HostOnlyController(Component):\n"
        "    name = 'host_ctrl'\n"
        "    def stages(self):\n"
        "        return [Stage('exchange', 'host', lambda tick: True)]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    force_mod = importlib.import_module("acme_lift_pkg._src.vehicle.forces.force")
    partial_mod = importlib.import_module("acme_lift_pkg._src.vehicle.forces.partial_kernels")
    default_mod = importlib.import_module("acme_lift_pkg._src.vehicle.forces.default_kernels")
    phys_mod = importlib.import_module("acme_lift_pkg._src.vehicle.forces.custom_phys")
    host_mod = importlib.import_module("acme_lift_pkg.host_only")
    try:
        loaded: list[tuple[str, list[str]]] = []

        def fake_force_load(*, device=None, modules=None, **_kw):
            loaded.append((str(device), [m.name for m in (modules or ())]))

        monkeypatch.setattr(wp, "force_load", fake_force_load)
        engine = TickEngine(
            clock=_Clock(),
            physics=phys_mod.CustomPhysics(),
            forces=[force_mod.ExternalKernelForce(partial_mod.partial_kernel, default_mod.default_kernel)],
            controllers=[host_mod.HostOnlyController()],
        )
        engine.build()
        engine.capture()

        assert len(loaded) == 1
        assert loaded[0][0] == "cpu"
        assert "nexus_uav._src.core.clock" in loaded[0][1]
        assert "acme_lift_pkg._src.vehicle.forces.kernels" in loaded[0][1]
        assert "acme_lift_pkg._src.vehicle.forces.partial_kernels" in loaded[0][1]
        assert "acme_lift_pkg._src.vehicle.forces.default_kernels" in loaded[0][1]
        assert "acme_lift_pkg._src.vehicle.forces.custom_phys" in loaded[0][1]
        assert "acme_lift_pkg.host_only" not in loaded[0][1]
    finally:
        for name in list(sys.modules):
            if name == "acme_lift_pkg" or name.startswith("acme_lift_pkg."):
                sys.modules.pop(name, None)


def test_default_links_disambiguates_same_prim_writers_and_respects_explicit_override() -> None:
    """``_default_links`` auto-links scalar readers to the unique writer on their prim, skips lists, and honors overrides."""

    class _PrimWriter(Component):
        def __init__(self, path: str, name: str, value: float) -> None:
            self.path = path
            self.name = name
            self.out = Signal("current", wp.float32, shape=(1,), default=[value])

        def stages(self) -> list[Stage]:
            return [Stage("write", "device", lambda tick: None, writes=(self.out,))]

    class _PrimReader(Component):
        def __init__(self, path: str, name: str, *, as_list: bool = False) -> None:
            self.path = path
            self.name = name
            self.inp = Signal("current", list[wp.float32] if as_list else wp.float32, shape=(1,))

        def stages(self) -> list[Stage]:
            return [Stage("read", "device", lambda tick: None, reads=(self.inp,))]

    w0 = _PrimWriter("/Vehicle/rotor_0", "motor_0", 11.0)
    w1 = _PrimWriter("/Vehicle/rotor_1", "motor_1", 22.0)
    r0 = _PrimReader("/Vehicle/rotor_0", "esc_0")
    r1 = _PrimReader("/Vehicle/rotor_1", "esc_1")
    r_all = _PrimReader("/Vehicle/rotor_0", "bat", as_list=True)

    # 1. Unconnected scalar readers auto-link to their same-prim writer; list readers still see all writers.
    eng = TickEngine(
        clock=_Clock(),
        physics=_Physics(),
        commands=[r0, r1, r_all],
        actuators=[w0, w1],
        controllers=[_HostController()],
    )
    eng.build()
    assert float(r0.inp.read()) == pytest.approx(11.0)
    assert float(r1.inp.read()) == pytest.approx(22.0)
    assert [float(v) for v in r_all.inp.read()] == [pytest.approx(11.0), pytest.approx(22.0)]
    eng.release()

    # 2. Explicit connection overrides same-prim disambiguation for the targeted reader.
    r0_override = _PrimReader("/Vehicle/rotor_0", "esc_0")
    r1_default = _PrimReader("/Vehicle/rotor_1", "esc_1")
    eng_override = TickEngine(
        clock=_Clock(),
        physics=_Physics(),
        commands=[r0_override, r1_default],
        actuators=[w0, w1],
        controllers=[_HostController()],
        connections=[(r0_override, "current", w1, "current")],
    )
    eng_override.build()
    assert float(r0_override.inp.read()) == pytest.approx(22.0)
    assert float(r1_default.inp.read()) == pytest.approx(22.0)
    eng_override.release()

    # 3. An unconnected reader on a different prim with no same-prim writer still fails ambiguity validation.
    r_other = _PrimReader("/Vehicle/other", "esc_other")
    eng_ambig = TickEngine(
        clock=_Clock(),
        physics=_Physics(),
        commands=[r_other],
        actuators=[w0, w1],
        controllers=[_HostController()],
    )
    with pytest.raises(ValueError, match=r"motor_0.*motor_1"):
        eng_ambig.build()
