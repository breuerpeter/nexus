"""Sim lifecycle: drives the loop on the CALLER's thread, proxies observation, tears down.

Uses a fake loop, a monkeypatched build_from_launch, so the test needs no real
assets / Newton physics / PX4: it exercises the Sim wiring, not the sim.
"""

import threading

import numpy as np
import pytest
import warp as wp

import nexus_uav._src.api.sim as sim_mod
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics.outputs import write_body


class _FakePhysics:
    base_body = "body_frd"  # the discovered airframe label Sim reads for the default vehicle entity


class _FakeClock:
    dt = 0.004


class _FakeOrch:
    """A step-driven loop stand-in, the shape ``Loop.step()`` presents: setup runs
    inside the first ``step()``, each call advances one tick and records the airframe row, and
    ``run()`` is ``while self.step(): pass``. Every ``step()`` records the thread it ran on.
    """

    STEPS = 3  # ticks before the run reports it has ended

    def __init__(self):
        self.sensors = []
        self._stop = False
        self.physics = _FakePhysics()
        self.clock = _FakeClock()
        self.preroll_timeout = 2.0  # Sim.start(timeout=) overrides this before the first step
        self.recorder = None  # Sim hands a loop with none its Recorder before the first step
        self.steps = 0
        self.threads = []  # the thread each step() ran on, the affinity this issue is about
        self.closed = False
        self.logs_closed = False

    def step(self):
        self.threads.append(threading.current_thread())
        if self._stop or self.steps >= self.STEPS:
            return False
        self.steps += 1
        if self.recorder is not None:  # the plant's tap snapshots the airframe, as the real loop does per tick
            if not self.recorder.histories:
                self.body = Signal("body/body_frd", PoseTwist, shape=(1,))
                self.body.buffer = self.body._allocate()
                self.recorder.tap("vehicle", self.body, source="_FakePhysics")
            device = self.body.buffer.device  # record where the history lives, whatever the default device is now
            v = _FakeView(device)
            wp.launch(
                write_body,
                dim=1,
                inputs=(v.body_q, v.body_qd, wp.array([0], dtype=wp.int32, device=device)),
                outputs=(self.body.buffer,),
                device=device,
            )
            self.recorder.record(wp.array([(self.steps - 1) * 0.004], dtype=wp.float64, device=device))
            wp.synchronize()
            self.recorder.commit()
        return True

    def run(self):
        while self.step():
            pass

    def close(self, *, suppress_sink_errors: bool = False):  # the step-driven teardown, which closes the tick generator
        del suppress_sink_errors
        self.closed = True

    def _close_logs(self):  # the logging teardown for a Sim entered but never driven
        self.logs_closed = True

    def stop(self):
        self._stop = True


class _T:
    sim_time = 0.123


class _FakeView:
    def __init__(self, device=None):
        # Device arrays the physics tap reads: body_q = [p, q-xyzw], body_qd = [lin(0:3), ang(3:6)].
        q = np.array([[0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        self.body_q = wp.array(q, dtype=wp.transform, device=device)
        self.body_qd = wp.array(np.zeros((1, 6), dtype=np.float32), dtype=wp.spatial_vector, device=device)

    def positions(self):
        return np.array([[0.0, 0.0, 4.0]])

    def orientations(self):
        return np.array([[0.0, 0.0, 0.0, 1.0]])

    def linear_velocities(self):
        return np.zeros((1, 3))

    def angular_velocities(self):
        return np.zeros((1, 3))


def test_sim_start_drives_setup_observes_and_stops(monkeypatch):
    fake = _FakeOrch()
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: fake)

    with sim_mod.Sim("astro_max_base", scene="empty", device="cpu") as sim:
        sim.start(timeout=30.0)
        assert fake.preroll_timeout == 30.0  # start(timeout=) caps the wait for the peer
        assert fake.steps == 1  # start() returns after one full control tick
        assert fake.threads == [threading.main_thread()]  # driven here, not on a sim thread
        assert fake.recorder is not None  # Sim handed the loop its Recorder
        st = sim[f"vehicle/body/{sim.base_body}"].history()[-1]  # name-keyed: the discovered airframe entity
        assert st["position"][2] == 4.0
    # __exit__ -> stop() ended the run and closed the tick generator
    assert fake._stop
    assert fake.closed


def test_sim_start_raises_if_the_run_ends_before_its_first_tick(monkeypatch):
    class _EndsAtSetup(_FakeOrch):
        def step(self):
            # The first step() reports the run has already ended, with no error: a stop during setup.
            self.threads.append(threading.current_thread())
            return False

    fake = _EndsAtSetup()
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: fake)
    with pytest.raises(RuntimeError):
        with sim_mod.Sim("astro_max_base", scene="empty") as sim:
            sim.start(timeout=30.0)


def test_sim_px4_spawns_no_sim_thread(monkeypatch):
    """No more daemon: driving PX4 must not start a `newton-sim` thread at any point.

    Everything in `Sim` runs on the caller's thread, so nothing can reach the loop from a worker thread.
    """
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: _FakeOrch())
    assert not any(t.name == "newton-sim" for t in threading.enumerate())
    with sim_mod.Sim("astro_max_base", scene="empty", device="cpu") as sim:
        sim.start(timeout=30.0)
        assert not any(t.name == "newton-sim" for t in threading.enumerate())
    assert not any(t.name == "newton-sim" for t in threading.enumerate())


def test_sim_passes_device_into_launch(monkeypatch):
    captured = {}

    def _cap(launch, **kw):
        captured["device"] = launch.runtime.device
        return _FakeOrch()

    monkeypatch.setattr(sim_mod, "build_from_launch", _cap)
    with sim_mod.Sim("astro_max_base", scene="empty", device="cuda") as sim:
        sim.start(timeout=30.0)
    assert captured["device"] == "cuda"


class _FakeController:
    pass


class _SetpointOrch:
    """A loop whose controller reads a setpoint: run() is synchronous, fires on_tick."""

    def __init__(self):
        self.sensors = []
        self.controllers = [_FakeController()]
        self.guidances = []
        self.physics = _FakePhysics()
        self.clock = _FakeClock()
        self.sink = None
        self.recorder = None
        self.on_tick = None
        self.run_stats = {}
        self.ran = False
        self._stop = False

    def _close_logs(self):  # the loop's logging teardown, a no-op: this mock has no Logger
        pass

    def add_loggable(self, component, path):  # the loop's loggable registration, a no-op in the mock
        pass

    def close(self, *, suppress_sink_errors: bool = False):  # the step and run teardown, a no-op in this mock
        del suppress_sink_errors
        pass

    def run(self):
        self.ran = True
        # one host-stage tick at the goal, so the guidance advances or ends, then stamp run_stats
        if self.on_tick is not None:
            self.on_tick(_FakeView(), _T(), 1)
        self.run_stats = {"control_steps": 1, "rtf": 1.0}

    def step(self):  # advance 3 ticks then report the run ended, mirroring the generator's StopIteration
        self._steps = getattr(self, "_steps", 0) + 1
        return self._steps < 3

    def stop(self):
        self._stop = True


def test_sim_passes_guidance_and_components_to_build_from_launch_and_runs(monkeypatch):
    from nexus_uav._src.guidance import MissionGuidance

    fake = _SetpointOrch()
    guidance = MissionGuidance()
    captured = {}

    def _build(launch, **kw):
        captured["extra_components"] = kw.get("extra_components")
        fake.guidances.extend(c for c in kw.get("extra_components", ()) if getattr(c, "role", None) == "guidance")
        return fake

    monkeypatch.setattr(sim_mod, "build_from_launch", _build)
    assert not hasattr(sim_mod.Sim, "_from_loop")

    with sim_mod.Sim("astro_max_base", scene="empty", components=[guidance]) as sim:
        assert captured["extra_components"] == (guidance,)
        assert fake.guidances == [guidance]
        assert fake.on_tick is None
        guidance.set_mission([(0.0, 0.0, 4.0)])
        assert tuple(guidance.active_setpoint.pos) == (0.0, 0.0, 4.0)
        sim.run()
        assert fake.ran
        assert sim.results() == {"control_steps": 1, "rtf": 1.0}
    assert fake._stop


def test_sim_step_drives_run_tick_by_tick(monkeypatch):
    fake = _SetpointOrch()
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: fake)
    with sim_mod.Sim("astro_max_base", scene="empty") as sim:
        assert sim.step() is True
        assert sim.step() is True
        assert sim.step() is False
    assert fake._stop


def test_sim_step_drives_px4_on_the_calling_thread(monkeypatch):
    fake = _FakeOrch()
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: fake)
    with sim_mod.Sim("astro_max_base", scene="empty", device="cpu") as sim:
        assert sim.step() is True  # a sim whose controller has a peer steps the same as any other
        assert sim.step() is True
        assert fake.threads == [threading.main_thread(), threading.main_thread()]


def test_sim_has_no_operator(tmp_path):
    """`Sim` has no `operator`.

    Given a `Sim` on the fixture vehicle, when a script reads `sim.operator`, then it raises
    `AttributeError`.
    """
    from tests.usd import sensor_vehicle as sv

    sim = sim_mod.Sim(sv.vehicle(tmp_path), scene="empty")
    with pytest.raises(AttributeError):
        _ = sim.operator


def test_sim_takes_no_control_argument():
    """`Sim` takes no control argument: the vehicle's Universal Scene Description (USD) file declares its controller.

    Given `Sim("astro_max_base", scene="empty", control="px4-sitl")`, when constructed, then it raises `TypeError`.
    """
    with pytest.raises(TypeError, match="control"):
        sim_mod.Sim("astro_max_base", scene="empty", control="px4-sitl")


def test_sim_takes_no_stream_argument():
    """`Sim` takes no `stream` argument: a camera's feed has nowhere to publish until a vehicle declares a
    companion.

    Given `Sim("astro_max_fpv", scene="empty", stream=True)`, when constructed, then it raises `TypeError`
    naming `stream`, and no run builds.
    """
    with pytest.raises(TypeError, match="stream"):
        sim_mod.Sim("astro_max_fpv", scene="empty", stream=True)


def test_a_sim_that_names_no_vehicle_fails_at_construction():
    """A `Sim` that names no vehicle fails at construction, and the error names the missing argument.

    Given the bundled catalog, when a caller builds `Sim(scene="empty")`, then it raises an error that names
    the missing `vehicle`.
    """
    with pytest.raises((TypeError, ValueError), match="vehicle"):
        sim_mod.Sim(scene="empty")


def test_a_sim_that_names_no_scene_fails_at_construction():
    """A `Sim` that names no scene fails at construction, and the error names the missing argument.

    Given the bundled catalog, when a caller builds `Sim(vehicle="astro_max_base")`, then it raises an error
    that names the missing `scene`.
    """
    with pytest.raises((TypeError, ValueError), match="scene"):
        sim_mod.Sim(vehicle="astro_max_base")


def test_sim_read_forwards_env(monkeypatch):
    """``Sim.read(path, env=...)`` forwards the optional environment selector to the underlying signal."""

    class _RecordingSignal:
        def __init__(self) -> None:
            self.calls: list[int | None] = []

        def read(self, env: int | None = None):
            self.calls.append(env)
            return f"env={env}"

    sig = _RecordingSignal()
    fake = _FakeOrch()
    fake.signals = {"vehicle/body/body": sig}
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: fake)
    with sim_mod.Sim("astro_max_base", scene="empty") as sim:
        assert sim.read("vehicle/body/body") == "env=None"
        assert sim.read("vehicle/body/body", env=2) == "env=2"
        assert sim.read("vehicle/body/body", 1) == "env=1"
    assert sig.calls == [None, 2, 1]


@wp.kernel
def _add_upward_boost(
    bodies: wp.array(dtype=wp.int32),
    force_z: float,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    bi = bodies[wp.tid()]
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=wp.vec3(0.0, 0.0, force_z), v=wp.vec3(0.0, 0.0, 0.0)))


@pytest.mark.usefixtures("warp_cpu")
def test_sim_tier1_python_components_bind_and_modify_physics(tmp_path):
    """Tier 1 Python-first ``Sim(components=[...])`` binds custom components with zero USD schemas."""
    from nexus_uav import Component, Signal, Stage

    class _ZeroController(Component):
        role = "controller"
        name = "zero_ctrl"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))
            self.bound_rotors = 0

        def bind(self, ctx) -> None:
            self.bound_rotors = len(ctx.rotors)

        def stages(self) -> list[Stage]:
            return [Stage("act", "host", self._act, writes=(self.controls,))]

        def _act(self, _tick) -> None:
            self.controls.write(np.zeros((1, 4), dtype=np.float32))

    class _UpwardBoost(Component):
        role = "force"
        name = "upward_boost"

        def __init__(self, force_z: float) -> None:
            self.force_z = float(force_z)
            self._bodies: wp.array | None = None
            self.bound_stage = None

        def bind(self, ctx) -> None:
            self.bound_stage = ctx.stage
            body_idx = next(
                i for i, lbl in enumerate(ctx.model.body_label) if lbl.endswith(f"/{ctx.physics.base_body}")
            )
            self._bodies = wp.array([body_idx], dtype=wp.int32, device=ctx.model.device)

        def stages(self) -> list[Stage]:
            return [Stage("boost", "device", self._apply)]

        def _apply(self, tick) -> None:
            assert self._bodies is not None
            wp.launch(
                _add_upward_boost,
                dim=1,
                inputs=(self._bodies, self.force_z, tick.state.body_f),
                device=self._bodies.device,
            )

    base_ctrl = _ZeroController()
    with sim_mod.Sim(
        "quad",
        scene="empty",
        device="cpu",
        spawn=(0.0, 0.0, 2.0),
        max_steps=15,
        components=[base_ctrl],
        run_dir=tmp_path / "base",
    ) as sim:
        sim.run()
        z_base = float(sim[f"vehicle/body/{sim.base_body}"].history()[-1]["position"][2])
    assert base_ctrl.bound_rotors == 4

    boost = _UpwardBoost(force_z=80.0)
    with sim_mod.Sim(
        "quad",
        scene="empty",
        device="cpu",
        spawn=(0.0, 0.0, 2.0),
        max_steps=15,
        components=[_ZeroController(), boost],
        run_dir=tmp_path / "boost",
    ) as sim:
        sim.run()
        z_boost = float(sim[f"vehicle/body/{sim.base_body}"].history()[-1]["position"][2])
    assert boost.bound_stage is not None
    assert z_boost > z_base + 0.05


def test_sim_components_and_peers_validation_and_from_loop_retired(tmp_path):
    """Retiring ``Sim._from_loop`` removes it, and invalid ``components=`` or ``peers=`` fail loudly."""
    from nexus_uav import Component, Stage
    from nexus_uav.px4 import Px4Fake

    assert not hasattr(sim_mod.Sim, "_from_loop")

    class _NoRole(Component):
        def stages(self) -> list[Stage]:
            return []

    class _DupForce(Component):
        role = "force"
        name = "dup"

        def stages(self) -> list[Stage]:
            return [Stage("noop", "host", lambda _t: None)]

    with pytest.raises(TypeError):
        sim_mod.Sim("quad", scene="empty", components=[_DupForce])
    with pytest.raises(TypeError):
        sim_mod.Sim("quad", scene="empty", components=[Px4Fake()])
    with pytest.raises(TypeError):
        sim_mod.Sim("quad", scene="empty", peers=[_DupForce()])
    with pytest.raises(ValueError, match="role"):
        with sim_mod.Sim("quad", scene="empty", device="cpu", components=[_NoRole()], run_dir=tmp_path / "r1"):
            pass
    with pytest.raises(ValueError, match="duplicate"):
        with sim_mod.Sim(
            "quad",
            scene="empty",
            device="cpu",
            components=[_DupForce(), _DupForce()],
            run_dir=tmp_path / "r2",
        ):
            pass


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_sim_explicit_px4_peers_without_registry_and_external_hint(tmp_path, caplog):
    """``Px4Fake`` works directly via ``peers=[Px4Fake()]`` with no registry, and omitted peer logs ``--preset sitl``."""
    import logging

    from nexus_uav._src.core.errors import RunError
    from nexus_uav.px4 import Px4Fake, Px4MavlinkController

    # 1. Explicit controller + Px4Fake without preset or Registry override.
    with sim_mod.Sim(
        "quad",
        scene="empty",
        device="cpu",
        components=[Px4MavlinkController()],
        peers=[Px4Fake()],
        run_dir=tmp_path / "explicit",
    ) as sim:
        sim.start(timeout=5.0)
        assert sim.step()

    # 2. Bundled sitl preset with Px4Fake replacing managed Px4Sitl without Registry override.
    with sim_mod.Sim(
        "quad",
        scene="empty",
        device="cpu",
        preset="sitl",
        peers=[Px4Fake()],
        run_dir=tmp_path / "preset_fake",
    ) as sim:
        sim.start(timeout=5.0)
        assert sim.step()

    # 3. Px4MavlinkController with no px4_sitl peer starts zero peers implicitly and logs --preset sitl hint.
    caplog.set_level(logging.INFO, logger="nexus")
    with sim_mod.Sim(
        "quad",
        scene="empty",
        device="cpu",
        components=[Px4MavlinkController()],
        run_dir=tmp_path / "external_hint",
    ) as sim:
        assert sim._orch.peers == []
        with pytest.raises(RunError):
            sim.start(timeout=0.15)
    assert "--preset sitl" in caplog.text
