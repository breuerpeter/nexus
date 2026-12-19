"""Loop hosting hooks: step() drives the run; stop() ends the loop and closes the controller."""

import pytest

from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.loop import Loop
from nexus_uav._src.core.schema import SimTime

pytestmark = pytest.mark.usefixtures("warp_cpu")  # Python stand-ins run stage by stage, never as a graph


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
    def reset(self):
        return {"q": 0}

    def clear_forces(self, state):
        pass

    def step(self, state, dt):
        return state

    def stages(self):
        return [
            Stage("clear", "device", lambda tick: self.clear_forces(tick.state)),
            Stage("step", "device", lambda tick: self.step(tick.state, tick.dt)),
            Stage("state", "device", lambda tick: None),
        ]


class _Actuator(Component):
    def forces(self, controls, state):
        pass

    def stages(self):
        return [Stage("forces", "device", lambda tick: self.forces(None, tick.state))]


class _Controller(Component):
    """Lockstep stand-in: returns controls immediately, so preroll succeeds at once. Its work is the
    PX4 shape, a ``truth`` and an ``exchange`` host stage.
    """

    def __init__(self):
        self.closed = False

    def connect(self, links):
        pass

    def exchange(self, t, timeout):
        return [0.0, 0.0, 0.0, 0.0]

    def close(self):
        self.closed = True

    def stages(self):
        def exchange(tick):
            return self.exchange(tick.t, None) is not None

        return [Stage("truth", "host", lambda tick: None), Stage("exchange", "host", exchange)]


def _orch(sensors=(), **kw):
    return Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=list(sensors),
        controllers=[_Controller()],
        **kw,
    )


def test_step_drives_the_loop_and_stop_ends_it():
    """The whole hosting contract, with no thread in it: step() advances a tick on the calling
    thread, stop() ends the loop, and the generator's finally closes the controller on the way out.
    """
    orch = _orch()

    assert orch.step() is True, "the first step runs setup (preroll establishes lockstep) and one tick"
    assert orch.step() is True
    orch.stop()
    assert orch.step() is False, "stop() must end the steady loop"
    assert orch.controllers[0].closed, "controller.close() runs in finally"


def test_a_controller_that_raises_on_close_still_finalizes_the_recording():
    """The recording is what a failed run is *for*. A controller whose teardown raises, as the PX4 one
    that stops a docker container in there can, must not cost the run `_close_logs`, which flushes each
    loggable's accumulated emission and closes the sink.
    """
    closed_logs = []

    def boom():
        raise RuntimeError("docker daemon went away")

    orch = _orch(max_steps=1)
    orch.controllers[0].close = boom
    orch._close_logs = lambda: closed_logs.append(True)

    with pytest.raises(RuntimeError, match="docker daemon went away"):
        orch.run()  # the failure still surfaces: re-raised, not swallowed

    assert closed_logs == [True], "the recording teardown was skipped by the controller failure"


def test_a_physics_reset_that_fails_still_stops_the_peers():
    """The peers start at build, before the run: a reset that raises, a Warp kernel that fails to compile, must
    not leave one running, the render stage or a container.
    """

    def boom():
        raise RuntimeError("CUDA kernel build failed")

    peer = _Peer()
    orch = _orch(peers=[peer])
    orch.physics.reset = boom

    with pytest.raises(RuntimeError, match="CUDA kernel build failed"):
        orch.run()

    assert peer.stopped == 1


class _DyingSensor(Component):
    """A sensor whose work is a host stage and whose renderer fails mid-flight, as an RTX sensor's can."""

    host_rate = True

    def sample(self, state, t):
        raise RunError("the render stage failed while this run rendered a frame")

    def stages(self):
        return [Stage("sample", "host", lambda tick: self.sample(tick.state, tick.t))]


def test_a_sensor_whose_renderer_fails_mid_flight_ends_the_run_with_its_error_after_the_teardown():
    """Not the autopilot's disconnect, which ends a run normally: the error surfaces after the teardown."""
    peer = _Peer()
    orch = _orch(sensors=[_DyingSensor()], peers=[peer])

    with pytest.raises(RunError, match="render stage"):
        orch.run()

    assert (peer.stopped, orch.controllers[0].closed) == (1, True)


class _Peer:
    """A peer the build started, on the peer contract: the loop only ever stops it."""

    def __init__(self):
        self.stopped = 0

    def start(self):
        raise AssertionError("the loop starts no peer; the build does")

    def stop(self):
        self.stopped += 1

    def alive(self):
        return self.stopped == 0


def test_a_run_that_ends_stops_the_peers_the_build_started():
    peer = _Peer()
    orch = _orch(max_steps=2, peers=[peer])

    orch.run()

    assert peer.stopped == 1


def test_closing_a_run_that_never_stepped_stops_its_peers():
    """A `Sim` entered and exited without a step still stops the PX4 container that started at build."""
    peer = _Peer()
    orch = _orch(peers=[peer])

    orch.close()

    assert peer.stopped == 1


def test_a_peer_records_into_the_recording_once_it_has_stopped():
    """A peer that keeps rows of its own, PX4's flight log, appends them to the recording after the
    recording closed and the peer stopped, so its files are whole, under the recording's ids, timeline
    and where the vehicle started. The loop skips a peer without ``record``, and a served recording,
    no file, records none.
    """
    events = []

    class _Recording(_Peer):
        def stop(self):
            events.append("stop")

        def record(self, rrd, *, application_id, recording_id, timeline, origin):
            events.append(("record", rrd, application_id, recording_id, timeline, origin))

    class _Logger:
        rrd_path = "run.rrd"
        application_id = "nexus"
        recording_id = "nexus"
        timeline = "time"
        origin = (0.0, 0.0, 0.25)

        def scoped(self, path):
            return None

        def on_start(self, *, settings=None, sensors=()):
            pass

        def write_block(self, histories, start, stop=None):
            pass

        def set_time(self, t):
            pass

        def log_rtf(self, rtf):
            pass

        def log_profile(self, stats):
            pass

        def on_stop(self, *, stats=None, sim_time=None):
            events.append("close")

        def record_peers(self, peers):
            if self.rrd_path is None:
                return
            for peer in peers:
                if (record := getattr(peer, "record", None)) is not None:
                    record(
                        self.rrd_path,
                        application_id=self.application_id,
                        recording_id=self.recording_id,
                        timeline=self.timeline,
                        origin=self.origin,
                    )

    _orch(max_steps=1, peers=[_Peer(), _Recording()], sink=_Logger()).run()
    assert events == ["close", "stop", ("record", "run.rrd", "nexus", "nexus", "time", (0.0, 0.0, 0.25))]

    events.clear()
    served = _Logger()
    served.rrd_path = None
    _orch(max_steps=1, peers=[_Recording()], sink=served).run()
    assert events == ["close", "stop"]


def test_a_peer_whose_stop_fails_does_not_cost_the_recording():
    """A docker daemon that went away must not skip `_close_logs`, which flushes the recording."""
    closed_logs = []

    class Boom(_Peer):
        def stop(self):
            raise RuntimeError("docker daemon went away")

    orch = _orch(max_steps=1, peers=[Boom()])
    orch._close_logs = lambda: closed_logs.append(True)

    orch.run()

    assert closed_logs == [True]


class _Peered(Component):
    """A controller with one host stage, ``exchange``, that answers until the tick numbered ``gone_at``, from
    which it gives no answer, as when it loses its peer.
    """

    def __init__(self, name: str, gone_at: int | None = None):
        self.name = name
        self.gone_at = gone_at

    def stages(self):
        def exchange(tick):
            return self.gone_at is None or tick.t.step_index < self.gone_at

        return [Stage("exchange", "host", exchange)]


@pytest.mark.parametrize("lost", ["first", "second"])
def test_a_run_ends_when_any_of_its_controllers_ends_it_and_the_error_names_that_controller(lost):
    """A run ends when any of its controllers ends it, and the error names that controller.

    Given a loop of two stand-in controllers with one host stage each, when the second's stage gives no answer on
    its third tick, then the run raises `RunError` that names the second controller and not the first, after two
    ticks; and once with the first giving no answer.
    """
    controllers = [_Peered(name, gone_at=3 if name == lost else None) for name in ("first", "second")]
    kept = "second" if lost == "first" else "first"
    ticks, error = 0, None
    try:
        loop = Loop(
            clock=_Clock(),
            physics=_Physics(),
            actuators=[_Actuator()],
            sensors=[],
            controllers=controllers,
            max_steps=5,
        )
        while loop.step():
            ticks += 1
    except Exception as exc:
        error = exc

    assert (type(error), ticks, lost in str(error), kept in str(error)) == (RunError, 2, True, False), error


def test_a_peer_that_exits_mid_run_fails_step_with_run_error_and_reaps_cleanly():
    """A peer whose `alive()` flips from `True` to `False` mid-flight fails the next `step()` with `RunError`,
    names the dead peer and its report, and runs teardown, #357.
    """

    class _Companion(_Peer):
        name = "companion"

        def __init__(self):
            super().__init__()
            self.up = True

        def alive(self):
            return self.up and self.stopped == 0

        def artifacts(self):
            return {"log": "/runs/companion.log"}

        def errors(self):
            return ["ERROR companion crashed"]

    peer = _Companion()
    orch = _orch(peers=[peer])

    assert (orch.step(), orch.step()) == (True, True)
    peer.up = False
    with pytest.raises(RunError) as exc:
        orch.step()

    message = str(exc.value)
    assert (
        "companion" in message,
        "/runs/companion.log" in message,
        "ERROR companion crashed" in message,
        peer.stopped,
        orch.controllers[0].closed,
    ) == (True, True, True, 1, True), message


def test_a_peer_that_exits_during_the_final_tick_fails_with_run_error():
    """A peer whose `alive()` flips to `False` during a terminal tick (`max_steps=1`) still raises `RunError`
    before the tick completes, #357.
    """

    class _Companion(_Peer):
        name = "companion"

        def __init__(self):
            super().__init__()
            self.up = True

        def alive(self):
            return self.up and self.stopped == 0

    stage_ran = False

    class _KillingSensor(Component):
        def __init__(self, target: _Companion):
            self._target = target

        def stages(self):
            def kill(tick):
                nonlocal stage_ran
                if tick.t.step_index == 1:
                    stage_ran = True
                    self._target.up = False

            return [Stage("sample", "host", kill)]

    peer = _Companion()
    orch = _orch(sensors=[_KillingSensor(peer)], peers=[peer], max_steps=1)

    with pytest.raises(RunError, match="companion exited mid-run"):
        orch.run()

    assert (stage_ran, peer.stopped, orch.controllers[0].closed) == (True, 1, True)


def test_steady_loop_calls_peer_alive_once_per_non_terminal_tick():
    """Steady non-terminal ticks check `peer.alive()` once per tick (not twice), and confirm on the terminal tick."""

    class _CountedPeer(_Peer):
        name = "companion"

        def __init__(self):
            super().__init__()
            self.alive_calls = 0
            self.confirm_calls = 0

        def alive(self):
            self.alive_calls += 1
            return super().alive()

        def confirm_alive(self):
            self.confirm_calls += 1
            return super().alive()

    peer = _CountedPeer()
    _orch(peers=[peer], max_steps=5).run()

    assert (peer.alive_calls, peer.confirm_calls) == (5, 1)


def test_host_stage_timeout_names_crashed_peer_before_generic_exchange_error():
    """When a host stage returns `False` after a peer exited, the loop checks started peers first so the error
    names the dead peer rather than reporting a generic host-stage timeout.
    """

    class _Companion(_Peer):
        name = "radio"

        def __init__(self):
            super().__init__()
            self.up = True

        def alive(self):
            return self.up and self.stopped == 0

    peer = _Companion()

    class _DroppingController(_Controller):
        def exchange(self, t, timeout):
            if t.step_index == 2:
                peer.up = False
                return None
            return [0.0, 0.0, 0.0, 0.0]

    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=[],
        controllers=[_DroppingController()],
        peers=[peer],
        max_steps=5,
    )

    with pytest.raises(RunError, match="radio exited mid-run"):
        loop.run()


def test_unanswered_preroll_terminal_tick_confirms_peers():
    """When preroll hits `max_steps=1` without an answer, the loop still confirms peers before exiting."""

    class _WaitingController(_Controller):
        def __init__(self):
            super().__init__()
            self._attached = False

        @property
        def attached(self):
            return self._attached

        def stages(self):
            def exchange(tick):
                if not self._attached:
                    self._attached = True
                    return False
                return False

            return [Stage("exchange", "host", exchange)]

    class _ConfirmingPeer(_Peer):
        name = "radio"

        def __init__(self):
            super().__init__()
            self.confirm_calls = 0

        def confirm_alive(self):
            self.confirm_calls += 1
            return False

    peer = _ConfirmingPeer()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=[],
        controllers=[_WaitingController()],
        peers=[peer],
        max_steps=1,
    )

    with pytest.raises(RunError, match="radio exited"):
        loop.run()
    assert peer.confirm_calls == 1


def test_steady_host_stage_loss_confirms_peers_before_reporting_generic_timeout():
    """When a steady host stage returns `False` while cached `alive()` still reads `True`, the loop calls
    `confirm_alive()` before reporting the generic controller timeout.
    """

    class _ConfirmingPeer(_Peer):
        name = "radio"

        def __init__(self):
            super().__init__()
            self.confirm_calls = 0

        def alive(self):
            return True

        def confirm_alive(self):
            self.confirm_calls += 1
            return False

    class _DroppingController(_Controller):
        def exchange(self, t, timeout):
            return None if t.step_index == 2 else [0.0, 0.0, 0.0, 0.0]

    peer = _ConfirmingPeer()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=[],
        controllers=[_DroppingController()],
        peers=[peer],
        max_steps=5,
    )

    with pytest.raises(RunError, match="radio exited mid-run"):
        loop.run()
    assert peer.confirm_calls == 1


def test_attach_timeout_confirms_peers_before_reporting_generic_attach_error():
    """When attachment hits `preroll_timeout` while cached `alive()` still reads `True`, `_attach` calls
    `confirm_alive()` before raising the generic attachment timeout.
    """

    class _NeverAttachingController(_Controller):
        attached = False

        def stages(self):
            return [Stage("attach", "host", lambda tick: True)]

    class _ConfirmingPeer(_Peer):
        name = "radio"

        def __init__(self):
            super().__init__()
            self.confirm_calls = 0

        def alive(self):
            return True

        def confirm_alive(self):
            self.confirm_calls += 1
            return False

    peer = _ConfirmingPeer()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=[],
        controllers=[_NeverAttachingController()],
        peers=[peer],
        preroll_timeout=0.02,
        max_steps=5,
    )

    with pytest.raises(RunError, match="radio exited while"):
        loop.run()
    assert peer.confirm_calls == 1
