"""The loop runs each component's work as device and host stages: every component states its stages,
each maximal run of device stages replays as one CUDA graph, and the host stages run between replays.
Stand-in components in the loop's roles; the CUDA tests skip without a device and scope the one they
use, so the default device is the same after them.
"""

import logging
import time

import pytest

pytest.importorskip("warp")

import warp as wp

from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.loop import Loop
from nexus_uav._src.core.schema import SimTime


@wp.kernel
def _bump(a: wp.array(dtype=wp.int32)):
    a[0] = a[0] + 1


class _Clock:
    dt = 0.004

    def __init__(self):
        self._t = SimTime()

    def now(self):
        return self._t

    def advance(self):
        self._t = SimTime(self._t.time_ns + round(self.dt * 1e9), self._t.step_index + 1)
        return self._t

    def throttle(self):
        pass


class _Physics:
    """Device physics: ``step`` bumps a device counter, so a test reads how many physics steps ran."""

    capturable = True

    def __init__(self):
        self.steps = None

    def reset(self):
        self.steps = wp.zeros(1, dtype=wp.int32)
        return {"q": 0}

    def clear_forces(self, state):
        pass

    def step(self, state, dt):
        wp.launch(_bump, dim=1, inputs=[self.steps])
        return state

    def publish(self, state):
        pass

    def stages(self):
        return [
            Stage("clear", "device", lambda tick: self.clear_forces(tick.state)),
            Stage("step", "device", lambda tick: self.step(tick.state, tick.dt)),
            Stage("state", "device", lambda tick: self.publish(tick.state)),
        ]


class _Actuator(Component):
    capturable = True

    def forces(self, controls, state):
        pass

    def forces_wp(self, state):
        pass

    def write_controls(self, controls):
        pass

    def stages(self):
        return [Stage("forces", "device", lambda tick: self.forces(None, tick.state))]


class _GraphSensor(Component):
    """An in-graph sensor: one device stage that writes nothing a stand-in needs."""

    capturable = True

    def sample(self, state, t):
        pass

    def sample_wp(self, state, t):
        pass

    def stages(self):
        return [Stage("sample", "device", lambda tick: None)]


class _HostSensor(Component):
    """A sensor whose work is a host stage, as an RTX sensor's render is. It
    keeps, per sample, whether the device was under capture at the time.
    """

    host_rate = True

    def __init__(self):
        self.captured = []

    def sample(self, state, t):
        self.captured.append(wp.get_device().is_capturing)

    def stages(self):
        return [Stage("sample", "host", lambda tick: self.sample(tick.state, tick.t))]


class _PeerController(Component):
    """A controller with a peer, the PX4 shape: two host stages, ``truth`` and ``exchange``, plus one
    device stage that bumps its own buffer, which exists from construction because the loop captures
    before a peer connects. ``answers`` says which exchanges the peer answers; ``attached`` says when
    the peer dialed in. It keeps every exchange and device-stage call.
    """

    def __init__(self, *, attached=True, answers=lambda n: True):
        self.attached = attached
        self._answers = answers
        self.calls = 0
        self.device_calls = 0
        self.act = wp.zeros(1, dtype=wp.int32)
        self.closed = False

    def connect(self, links):
        pass

    def exchange(self, t, timeout):
        self.calls += 1
        if not self._answers(self.calls):
            return None
        return [0.0, 0.0, 0.0, 0.0]

    def close(self):
        self.closed = True

    def _act(self, tick):
        self.device_calls += 1
        wp.launch(_bump, dim=1, inputs=[self.act])

    def stages(self):
        def exchange(tick):
            return self.exchange(tick.t, None) is not None

        return [
            Stage("truth", "host", lambda tick: None),
            Stage("exchange", "host", exchange),
            Stage("act", "device", self._act),
        ]


class _DeviceController(Component):
    """A controller whose stages are all device stages, the Proportional Integral Derivative (PID) shape. It keeps every ``exchange`` call."""

    capturable = True

    def __init__(self):
        self.exchange_calls = 0
        self.act = None

    def connect(self, links):
        self.act = wp.zeros(1, dtype=wp.int32)

    def exchange(self, t, timeout):
        self.exchange_calls += 1
        return [0.0, 0.0, 0.0, 0.0]

    def close(self):
        pass

    def stages(self):
        return [Stage("act", "device", lambda tick: wp.launch(_bump, dim=1, inputs=[self.act]))]


class _Stageless(Component):
    """A controller that states no stages."""

    def connect(self, links):
        pass

    def close(self):
        pass


class _EmptyStages(Component):
    """A controller whose stage list is empty."""

    def connect(self, links):
        pass

    def close(self):
        pass

    def stages(self):
        return []


class _UnknownKind(Component):
    """A controller whose one stage misspells its kind."""

    def connect(self, links):
        pass

    def close(self):
        pass

    def stages(self):
        return [Stage("exchange", "hots", lambda tick: None)]


class _Logger:
    """The recording sink, the shape the loop calls: it keeps whether the run closed it."""

    def __init__(self):
        self.closed = False

    def scoped(self, path):
        return None

    def set_time(self, t):
        pass

    def on_start(self, *, settings=None, sensors=()):
        pass

    def on_stop(self, *, stats=None, sim_time=None):
        self.closed = True

    def write_block(self, histories, start, stop=None):
        pass

    def log_rtf(self, rtf):
        pass

    def log_profile(self, stats):
        pass


def _orch(controller, *, sensors=(), physics=None, **kw):
    return Loop(
        clock=_Clock(),
        physics=physics or _Physics(),
        actuators=[_Actuator()],
        sensors=[_GraphSensor(), *sensors],
        controllers=[controller],
        **kw,
    )


def _messages(caplog):
    return [r.getMessage() for r in caplog.records]


class _SlowSensor(Component):
    """A sensor whose host stage holds each tick past its budget: 10 ms against the clock's 4 ms."""

    host_rate = True

    def stages(self):
        return [Stage("sample", "host", lambda tick: time.sleep(0.01))]


class _FreePeer:
    """A peer that keeps its own wall clock, the companion's shape, and starts no process."""

    name = "radio"
    clock = "free"

    def start(self):
        pass

    def stop(self):
        pass

    def alive(self):
        return True


def test_a_run_with_a_free_running_peer_warns_once_when_its_live_real_time_factor_falls_below_0_95(caplog):
    """A run with a free-running peer warns once when its live real-time factor falls below 0.95, naming the
    peer and the factor: it ran 2.5 s of wall time at 0.4x, with no recording, and logged one warning that
    names ``radio`` and a factor below 0.95.
    """
    with wp.ScopedDevice("cpu"), caplog.at_level(logging.WARNING, logger="nexus"):
        orch = _orch(_DeviceController(), sensors=[_SlowSensor()], peers=[_FreePeer()])
        orch.step()  # the first tick sets the run up and compiles its kernels
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and orch.step():
            pass
        orch.close()
    warnings = [m for m in _messages(caplog) if "real-time factor" in m]
    factors = [float(w.split("fell to ")[1].split(",")[0]) for w in warnings if "fell to " in w]
    assert (len(warnings), all("radio" in w for w in warnings), factors and all(f < 0.95 for f in factors)) == (
        1,
        True,
        True,
    )


def _cuda():
    return wp.ScopedDevice("cuda:0")


@pytest.mark.gpu
def test_a_controllers_device_stages_replay_in_the_graph_and_its_host_stages_run_between():
    """A controller written against the stage contract flies: its device stages replay inside the graph
    and its host stages run once per tick between replays. Over two steady ticks the host stage ran
    twice on the host, the device stage's buffer advanced twice, and its Python ran zero times: the
    graph replayed it.
    """
    with _cuda():
        controller = _PeerController()
        orch = _orch(controller)
        orch.step()
        calls, device_calls, act = controller.calls, controller.device_calls, int(controller.act.numpy()[0])
        orch.step()
        orch.step()
        wp.synchronize()
        delta = (
            controller.calls - calls,
            int(controller.act.numpy()[0]) - act,
            controller.device_calls - device_calls,
        )
        orch.close()
    assert delta == (2, 2, 0)


@pytest.mark.parametrize(
    "controller", [_Stageless(), _EmptyStages(), _UnknownKind()], ids=["no stages", "empty stages", "unknown kind"]
)
def test_a_component_with_no_stages_fails_the_build_naming_it(controller):
    """A component with no stages, or a stage of a kind the loop doesn't know, fails the build with an
    error naming the component; nothing falls back to eager in silence. On CPU the same.
    """
    with wp.ScopedDevice("cpu"), pytest.raises(ValueError, match=type(controller).__name__):
        _orch(controller).step()


@pytest.mark.gpu
def test_a_run_logs_its_stage_plan_with_its_host_stages(caplog):
    """A run logs its stage plan once at start: each captured segment and the host stages between them.
    The PX4 shape: one line naming the ``truth`` and ``exchange`` host stages between two segments, the one
    that steps the plant and the one that records the tick.
    """
    with _cuda(), caplog.at_level(logging.INFO, logger="nexus"):
        orch = _orch(_PeerController())
        orch.step()
        orch.close()
    plans = [m for m in _messages(caplog) if m.startswith("stage plan:")]
    assert len(plans) == 1 and plans[0].count("graph(") == 2 and "truth" in plans[0] and "exchange" in plans[0]


@pytest.mark.gpu
def test_a_run_logs_its_stage_plan_as_one_segment_for_device_stages_only(caplog):
    """A run logs its stage plan once at start. The Proportional Integral Derivative (PID) shape: one
    segment and no host stage.
    """
    with _cuda(), caplog.at_level(logging.INFO, logger="nexus"):
        orch = _orch(_DeviceController())
        orch.step()
        orch.close()
    plans = [m for m in _messages(caplog) if m.startswith("stage plan:")]
    assert len(plans) == 1 and plans[0].count("graph(") == 1 and "host(" not in plans[0]


def test_a_controller_with_only_device_stages_gets_no_preroll_and_no_exchange_call():
    """A controller whose stages are all device stages gets no preroll and no exchange call: after three
    ticks ``exchange`` was never called and the clock advanced once per tick from the first tick.
    """
    with wp.ScopedDevice("cpu"):
        controller = _DeviceController()
        orch = _orch(controller)
        orch.step()
        orch.step()
        orch.step()
        seen = (controller.exchange_calls, orch.clock.now().step_index)
        orch.close()
    assert seen == (0, 3)


def test_a_peer_that_never_attaches_ends_the_setup_with_a_timeout_error():
    """A peer that never attaches ends the setup with a timeout error that names the wait: with a preroll
    timeout of 0.2 s the first step raises `RunError` naming the 0.2 s, and the run finalizes the
    recording.
    """
    with wp.ScopedDevice("cpu"):
        sink = _Logger()
        orch = _orch(_PeerController(attached=False, answers=lambda n: False), sink=sink, preroll_timeout=0.2)
        with pytest.raises(RunError) as raised:
            orch.step()
    assert ("0.2" in str(raised.value), sink.closed) == (True, True)


def test_a_peer_that_stops_answering_mid_flight_fails_the_run_and_finalizes_the_recording():
    """A peer that stops answering mid-flight fails the run with `RunError`, and the run finalizes the
    recording, #321: the peer answers the settled exchange and nine ticks, so the tenth ``step()`` raises
    `RunError` naming the controller, and the run closes the sink.
    """
    with wp.ScopedDevice("cpu"):
        sink = _Logger()
        orch = _orch(_PeerController(answers=lambda n: n <= 10), sink=sink)
        steps = [orch.step() for _ in range(9)]
        with pytest.raises(RunError) as raised:
            orch.step()
    assert (steps, "lost its peer" in str(raised.value), sink.closed) == ([True] * 9, True, True)


@pytest.mark.gpu
def test_physics_substeps_run_that_many_physics_steps_per_tick_when_captured():
    """``physics_substeps`` greater than 1 runs that many physics steps per tick on the captured path, as eager
    does: with two substeps, five ticks add ten physics steps.
    """
    with _cuda():
        physics = _Physics()
        orch = _orch(_DeviceController(), physics=physics, physics_substeps=2)
        for _ in range(5):
            orch.step()
        wp.synchronize()
        at_five = int(physics.steps.numpy()[0])
        for _ in range(5):
            orch.step()
        wp.synchronize()
        delta = int(physics.steps.numpy()[0]) - at_five
        orch.close()
    assert delta == 10


class _TickKeeper(Component):
    """A controller whose host stage keeps each tick's substep, `dt`, and its control timestep, `period`."""

    def __init__(self):
        self.kept = []

    def stages(self):
        return [Stage("keep", "host", self._keep)]

    def _keep(self, tick):
        self.kept.append((tick.dt, tick.period))
        return True


def test_a_tick_carries_the_control_timestep_beside_the_substep():
    """A tick carries the control timestep, `period`, beside one physics substep, `dt`: with two substeps on a
    4 ms clock, a stage that runs once per tick reads a substep of 2 ms and a period of 4 ms.
    """
    with wp.ScopedDevice("cpu"):
        keeper = _TickKeeper()
        orch = _orch(keeper, physics_substeps=2)
        orch.step()
        orch.close()
    assert keeper.kept[-1] == (0.002, 0.004)


class _Noting(_Physics):
    """Device physics whose ``clear``, ``step`` and ``state`` note when they run."""

    def __init__(self, notes):
        super().__init__()
        self.notes = notes

    def clear_forces(self, state):
        self.notes.append("clear")

    def step(self, state, dt):
        self.notes.append("step")
        return state

    def publish(self, state):
        self.notes.append("state")


class _CommandElement(Component):
    """A command element: one device stage that notes when it runs."""

    def __init__(self, notes):
        self.notes = notes

    def stages(self):
        return [Stage("command", "device", lambda tick: self.notes.append("command"))]


class _ForceElement(Component):
    """A force element: one device stage that notes when it runs."""

    def __init__(self, notes):
        self.notes = notes

    def stages(self):
        return [Stage("force", "device", lambda tick: self.notes.append("force"))]


def test_a_tick_runs_clear_the_command_elements_the_force_elements_and_step_once_per_substep():
    """A tick runs `clear`, the command elements, the force elements and `step`, in that order, once per
    physics substep, then `state` once.

    Given a loop with stand-in physics, a stand-in command element and a stand-in force element that each
    note when they run, when one tick runs with two physics substeps, then the notes read clear, command,
    force, step, twice over, then state, after the one `state` the settled state got before the first tick.
    """
    notes = []
    with wp.ScopedDevice("cpu"):
        orch = Loop(
            clock=_Clock(),
            physics=_Noting(notes),
            commands=[_CommandElement(notes)],
            forces=[_ForceElement(notes)],
            sensors=[_GraphSensor()],
            controllers=[_DeviceController()],
            physics_substeps=2,
        )
        orch.step()
        orch.close()
    assert notes == ["state", *["clear", "command", "force", "step"] * 2, "state"]


@pytest.mark.parametrize("role", ["commands", "forces"])
def test_a_command_element_or_a_force_element_that_states_no_stages_fails_the_build_naming_it(role):
    """A command element or a force element that states no stages fails the build and names it.

    Given a run with a stand-in command element that states no stages, and one with such a force element,
    when each loop builds, then each fails and the error names the stand-in's class.
    """
    with wp.ScopedDevice("cpu"), pytest.raises(ValueError, match="_Stageless"):
        Loop(
            clock=_Clock(),
            physics=_Physics(),
            sensors=[_GraphSensor()],
            controllers=[_DeviceController()],
            **{role: [_Stageless()]},
        ).step()


@pytest.mark.gpu
def test_a_host_stage_sensor_samples_once_per_tick_outside_the_graph():
    """A sensor whose work is a host stage samples once per tick in a host stage, outside the graph:
    over three ticks it sampled three times, never under capture.
    """
    with _cuda():
        rtx = _HostSensor()
        orch = _orch(_PeerController(), sensors=[rtx])
        orch.step()
        orch.step()
        orch.step()
        orch.close()
    assert rtx.captured == [False, False, False]
