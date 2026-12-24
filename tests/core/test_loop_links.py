"""The loop hands a component the links of the peers its class requires at ``connect``, keyed by the peer's name,
and fails a component that requires a peer the run holds no link to. Python stand-ins, no physics.
"""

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

    def stages(self):
        return [
            Stage("clear", "device", lambda tick: None),
            Stage("step", "device", lambda tick: None),
            Stage("state", "device", lambda tick: None),
        ]


class _Controller(Component):
    """A stand-in controller with no peer: its exchange answers at once."""

    def stages(self):
        return [Stage("exchange", "host", lambda tick: True)]


class _Sensor(Component):
    """A stand-in sensor whose class requires `ovrtx`: it keeps the links its connect took."""

    requires = ("ovrtx",)

    def __init__(self):
        self.links = None

    def connect(self, links):
        self.links = dict(links)

    def stages(self):
        return [Stage("sample", "host", lambda tick: None)]


def _loop(sensor, **kw):
    return Loop(clock=_Clock(), physics=_Physics(), sensors=[sensor], controllers=[_Controller()], **kw)


def test_a_component_takes_the_link_of_each_peer_it_requires_at_connect():
    """A component takes the link of each peer its class requires at connect, keyed by the peer's name.

    Given a run that holds a link under `ovrtx` and another under `px4_sitl`, and a sensor whose class requires
    `ovrtx`, when the run starts, then the sensor's connect took the `ovrtx` link alone.
    """
    sensor, render = _Sensor(), object()
    loop = _loop(sensor, links={"ovrtx": render, "px4_sitl": object()})
    loop.step()
    loop.close()

    assert sensor.links == {"ovrtx": render}


def test_a_component_that_requires_a_peer_the_run_holds_no_link_to_fails_naming_both():
    """A component that requires a peer the run holds no link to fails the run, and the message names the
    component and the peer.

    Given a run that holds no link and a sensor whose class requires `ovrtx`, when the run starts, then it fails
    and the message names the sensor and `ovrtx`.
    """
    loop = _loop(_Sensor())

    with pytest.raises(ValueError, match=r"_Sensor.*ovrtx"):
        loop.step()


def test_loop_warms_up_links_and_peers_before_waiting_components_connect():
    """The loop warms up links and peers once after non-waiting components connect and before waiting
    components open their peer links, passing the settled initial physics state (#420).
    """
    events: list[tuple] = []
    initial_state = {"q": 0}

    class _TrackedPhysics(_Physics):
        def reset(self):
            return initial_state

    class _Stage:
        def __init__(self):
            self.stopped = 0

        def add(self, sensor):
            events.append(("stage:add", sensor.name))

        def warm_up(self, state):
            events.append(("stage:warm_up", state is initial_state))

        def alive(self):
            return self.stopped == 0

        def stop(self):
            self.stopped += 1

    class _MountedSensor(Component):
        name = "cam"
        requires = ("ovrtx",)

        def connect(self, links):
            events.append(("sensor:connect",))
            links["ovrtx"].add(self)

        def stages(self):
            return [Stage("cam", "host", lambda tick: events.append(("sensor:sample", tick.t.step_index)))]

    class _WaitingController(Component):
        name = "ctrl"

        def __init__(self):
            self._connected = False
            self._polls = 0

        @property
        def attached(self):
            return self._connected and self._polls >= 1

        def connect(self, links):
            self._connected = True
            events.append(("waiting:connect",))

        def stages(self):
            def exchange(tick):
                self._polls += 1
                events.append(("waiting:exchange", tick.t.step_index))
                return True

            return [Stage("exchange", "host", exchange)]

    stage = _Stage()
    loop = Loop(
        clock=_Clock(),
        physics=_TrackedPhysics(),
        sensors=[_MountedSensor()],
        controllers=[_WaitingController()],
        links={"ovrtx": stage},
        peers=[stage],
        max_steps=1,
    )
    loop.run()

    assert events == [
        ("sensor:connect",),
        ("stage:add", "cam"),
        ("stage:warm_up", True),
        ("waiting:connect",),
        ("waiting:exchange", 0),
        ("sensor:sample", 1),
        ("waiting:exchange", 1),
    ]
    assert stage.stopped == 1


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (RuntimeError("shader compile failed"), "ovrtx failed during warm-up: shader compile failed"),
        (RunError("shader cache corrupt"), "shader cache corrupt"),
    ],
    ids=["generic", "run_error"],
)
def test_warm_up_failure_attaches_peer_report_preserves_cause_and_tears_down(error, match):
    """Both ordinary exceptions and ``RunError`` during warm-up include the peer report, keep ``__cause__``, and tear down."""
    closed: list[str] = []

    class _FailingStage:
        name = "ovrtx"

        def __init__(self):
            self.stopped = 0

        def warm_up(self, state):
            raise error

        def alive(self):
            return self.stopped == 0

        def artifacts(self):
            return {"ovrtx_log": "/tmp/ovrtx.log"}

        def errors(self):
            return ["OptiX compile aborted"]

        def stop(self):
            self.stopped += 1

    class _ConnectedSensor(Component):
        name = "cam"
        requires = ("ovrtx",)

        def close(self):
            closed.append(self.name)

        def stages(self):
            return [Stage("cam", "host", lambda tick: None)]

    stage = _FailingStage()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[_ConnectedSensor()],
        controllers=[_Controller()],
        links={"ovrtx": stage},
        peers=[stage],
    )
    with pytest.raises(RunError, match=match) as exc_info:
        loop.step()

    assert exc_info.value.__cause__ is error
    assert "/tmp/ovrtx.log" in str(exc_info.value)
    assert "OptiX compile aborted" in str(exc_info.value)
    assert closed == ["cam"]
    assert stage.stopped == 1


def test_exited_peer_fails_before_expensive_warm_up_runs():
    """A peer that already exited fails setup before any link or peer warm-up hook runs."""
    warmed = 0

    class _DeadPeer:
        name = "px4_sitl"

        def __init__(self):
            self.stopped = 0

        def alive(self):
            return False

        def errors(self):
            return ["unknown airframe"]

        def stop(self):
            self.stopped += 1

    class _Stage:
        name = "ovrtx"

        def __init__(self):
            self.stopped = 0

        def warm_up(self, state):
            nonlocal warmed
            warmed += 1

        def alive(self):
            return self.stopped == 0

        def stop(self):
            self.stopped += 1

    dead, stage = _DeadPeer(), _Stage()
    loop = Loop(
        clock=_Clock(),
        physics=_Physics(),
        sensors=[],
        controllers=[_Controller()],
        links={"ovrtx": stage},
        peers=[dead, stage],
    )
    with pytest.raises(RunError, match=r"(?s)px4_sitl exited before warm-up.*unknown airframe"):
        loop.step()

    assert warmed == 0
    assert dead.stopped == 1
    assert stage.stopped == 1
