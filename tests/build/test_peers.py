"""The builder starts each peer the vehicle declares, and each one a class requires, through the registry: a
project's own peer starts as a shipped one does, a test sends a peer to its fake with a row of its own
registry, and the receipt records the class each declaration resolved to. A vehicle declares the shipped
PX4 Software In The Loop (SITL) peer, and a project's peer here states a link over the User Datagram
Protocol (UDP).

The docker daemon and the network are the system boundaries: the stand-in daemon of the pin tests records any
container a run starts, and every fetch fails at once on a cut network. Real builds on the Warp CPU backend of
the fixture vehicle in ``tests/usd/sensor_vehicle.py``. Skipped without newton or pxr.
"""

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import logging
import re
import time
from pathlib import Path
from typing import ClassVar

import nexus_uav._src.build.launch as L
import nexus_uav._src.core.clock as clock_mod
import nexus_uav._src.core.loop as loop_mod
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
from tests.peers import test_pins as pins
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = [pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]

# The stand-in docker daemon of the pin tests, with a home folder in the test's folder and the network cut.
daemon = pins.daemon


def _counting() -> type:
    """A fake PX4 peer class that keeps the instance of each fake that started in the class's `starts`.

    Each call makes a class of its own, for one run.
    """

    class Counting(Px4Fake):
        starts: ClassVar[list] = []

        def start(self) -> None:
            type(self).starts.append(self.instance)
            super().start()

    return Counting


class _RadarSensor(sv.StandInSensor):
    """A stand-in sensor whose class requires a peer named `radar`."""

    requires = ("radar",)


def _built(
    path: str, registry: Registry, during=lambda loop: None, rtf: float | None = None, dt: float | None = None
) -> dict:
    """Build the vehicle at `path` in the fixture scene with `registry`, call `during` on the built run, and close
    it. Returns what `during` returned, the run's receipt and its port map, or the error the build raised. `rtf`
    is the run's real-time factor and `dt` its tick, the default ones when `None`.
    """
    runtime = {"device": "cpu", **({} if rtf is None else {"rtf": rtf}), **({} if dt is None else {"dt": dt})}
    launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": runtime})
    try:
        loop = L.build_from_launch(launch, preroll_timeout=10.0, components=registry)
    except Exception as exc:
        return {"during": None, "receipt": {}, "ports": {}, "error": exc}
    try:
        during_value = during(loop)
        ports = dict(loop.ports)
    finally:
        loop.close()
    return {"during": during_value, "receipt": loop.settings, "ports": ports, "error": None}


def _resolved(receipt: dict, schema: str) -> tuple[str, str] | None:
    """The prim that applies `schema` and the name of the class it resolved to, as the receipt records them."""
    for entry in receipt.get("declarations", []):
        if entry["schema"] == schema:
            return entry["prim"], entry["class"].rsplit(":", 1)[-1].rsplit(".", 1)[-1]
    return None


def _steps(ticks: int):
    """A `during` that steps the run `ticks` ticks and returns how many it ran."""

    def step(loop) -> int:
        n = 0
        while n < ticks and loop.step():
            n += 1
        return n

    return step


def test_a_peer_a_project_declares_starts_with_its_schemas_and_the_runs_values_and_stops_at_the_runs_end(
    daemon, tmp_path
):
    """A peer a project declares on the vehicle starts with its schema's values and the run's values, and stops
    at the run's end.

    Given the fixture vehicle that declares the PX4 SITL peer and, on its scope `Companion`, the stand-in peer
    schema with the greeting `hello`, and a `Registry` that maps both to stand-ins, when the run builds and
    closes, then the build gave the stand-in peer `hello`, its instance and the run's folder, the peer started
    before the first tick, and it stopped at close.
    """
    peer = sv.radio()
    path = sv.vehicle(tmp_path, root=sv.companion("hello"), px4=True)
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=peer)

    outcome = _built(path, registry, during=lambda loop: list(peer.events))

    run = peer.built[0] if peer.built else {}
    seen = (
        run.get("greeting"),
        isinstance(run.get("instance"), int),
        Path(run.get("log_dir") or tmp_path / "none").is_dir(),
        outcome["during"],
        peer.events,
    )
    assert seen == ("hello", True, True, ["start"], ["start", "stop"]), outcome["error"]


def test_a_test_sends_each_shipped_peer_to_its_fake_through_the_registry_alone(daemon, tmp_path):
    """A test sends each shipped peer to its fake through the registry alone.

    Given the fixture vehicle with a camera that declares the PX4 SITL peer, and a `Registry` that maps the PX4
    SITL peer's schema to `Px4Fake` and `ovrtx` to `RenderStageFake`, when the run steps 5 ticks, then it flies all 5
    against both fakes and the stand-in docker daemon ran no container.
    """
    path = sv.vehicle(tmp_path, pins.CAMERA, px4=True)
    registry = Registry({"NexusPx4SitlAPI": Px4Fake, "ovrtx": RenderStageFake})

    outcome = _built(path, registry, during=_steps(5))

    assert (outcome["during"], daemon.runs) == (5, []), outcome["error"]


def test_the_receipt_records_the_class_each_declaration_resolved_to(daemon, tmp_path):
    """The receipt records the class each declaration resolved to.

    Given a run whose `Registry` maps the PX4 SITL peer's schema to `Px4Fake` and the PX4 schema to the stand-in
    controller, when the run builds, then the receipt names `Px4Fake` for the PX4 SITL peer's prim and the
    stand-in controller for the controller's; and given a run with no row for the PX4 SITL peer, on the stand-in
    daemon with the shipped pin's tree on this machine, it names `Px4Sitl`.
    """
    ref = pins._shipped("px4_sitl").read_text().splitlines()[0].strip()
    tree = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / ref.split("@", 1)[1]
    tree.mkdir(parents=True)
    (tree / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    path = sv.vehicle(tmp_path, px4=True)

    faked = _built(path, sv.components(NexusPx4SitlAPI=Px4Fake))
    real = _built(path, sv.components())

    seen = (
        _resolved(faked["receipt"], "NexusPx4SitlAPI"),
        _resolved(faked["receipt"], "NexusPx4API_1"),
        _resolved(real["receipt"], "NexusPx4SitlAPI"),
    )
    expected = (
        ("/vehicle/Px4Sitl", "Px4Fake"),
        ("/vehicle/Controller", "Controller"),
        ("/vehicle/Px4Sitl", "Px4Sitl"),
    )
    assert seen == expected, (faked["error"], real["error"])


def test_a_link_a_projects_peer_states_as_leaving_the_run_is_in_the_runs_port_map(daemon, tmp_path):
    """A link a project's peer states as leaving the run is in the run's port map.

    Given the fixture vehicle that declares the stand-in peer, which states one link that leaves the run,
    `radio`, on UDP port 50000 plus its instance, when the run builds, then the run's port map names `radio`
    with that port.
    """
    peer = sv.radio()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=peer))

    instance = peer.built[0]["instance"] if peer.built else None
    expected = {"protocol": "udp", "port": 50000 + instance} if instance is not None else "a radio peer that ran"
    assert outcome["ports"].get("radio") == expected, outcome["error"]


def test_a_class_that_requires_a_peer_the_registry_maps_nothing_to_fails_before_any_peer_starts(daemon, tmp_path):
    """A class that requires a peer the registry maps nothing to fails the build before any peer starts.

    Given the fixture vehicle that declares the PX4 SITL peer and a stand-in sensor whose class requires a peer
    named `radar`, and a `Registry` that maps nothing to `radar`, when the run builds, then it raises naming the class
    and `radar`, and no peer started.
    """
    fake = _counting()
    path = sv.vehicle(tmp_path, sv.prim("Radar", "StandInSensorAPI"), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=fake, StandInSensorAPI=_RadarSensor))

    message = str(outcome["error"] or "")
    seen = ("_RadarSensor" in message, "radar" in message, fake.starts, daemon.started())
    assert seen == (True, True, [], []), outcome["error"]


def test_a_peer_schema_no_class_claims_fails_before_any_peer_starts(daemon, tmp_path):
    """A peer schema no class claims fails the build before any peer starts.

    Given the fixture vehicle that declares the PX4 SITL peer and, on its scope `Companion`, the stand-in peer
    schema, and a `Registry` that maps nothing to that schema, when the run builds, then it raises naming the
    prim and the schema and saying no class claims it, and no peer started.
    """
    fake = _counting()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=fake))

    message = str(outcome["error"] or "")
    named = [s in message for s in ("/vehicle/Companion", "StandInPeerAPI", "no class claims")]
    assert (named, fake.starts, daemon.started()) == ([True] * 3, [], []), outcome["error"]


# --- how a peer keeps time ------------------------------------------------------------------------------------


def _free() -> type:
    """A stand-in class of a project's own peer that runs free on its own wall clock, as a companion under an
    emulator does. Each call makes a class of its own, for one run.
    """

    class Free(sv.radio()):
        clock = "free"

    return Free


# The tick of the paced runs: 20 ms, which the quick stand-in sensor's 5 ms hold fits and the slow one's 50 ms overruns.
PACED_DT = 0.02


class _WallClock:
    """A wall clock the test drives, in place of the box's: the loop's pacing and the clock's throttle read it, and
    its `sleep` advances it at once. So a tick costs what its stages hold it for, whatever the box takes, and the
    live real-time factor the loop measures follows from the test's own numbers, on a loaded box too.
    """

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def wall_clock(monkeypatch) -> _WallClock:
    """The wall clock the run's pacing reads, which the test drives."""
    clock = _WallClock()
    monkeypatch.setattr(clock_mod, "time", clock)
    monkeypatch.setattr(loop_mod, "time", clock)
    return clock


def _holding(clock, seconds: float) -> type:
    """A stand-in sensor class whose host stage holds each tick for `seconds` of `clock`."""

    class Holding(sv.StandInSensor):
        def stages(self):
            return [Stage("stand_in", "host", lambda tick: clock.sleep(seconds))]

    return Holding


def _steps_for(clock, seconds: float):
    """A `during` that steps the run for `seconds` of `clock`, the `time` module or a `_WallClock`, after its first
    tick, which sets the run up and compiles its kernels, past two live real-time factor readings when `seconds` is
    more than 2. Returns how many ticks it ran.
    """

    def step(loop) -> int:
        n = 1 if loop.step() else 0
        deadline = clock.monotonic() + seconds
        while n and clock.monotonic() < deadline and loop.step():
            n += 1
        return n

    return step


def _pace_warnings(caplog) -> list[str]:
    """The warnings the run logged about its real-time factor."""
    return [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "real-time factor" in r.getMessage()
    ]


def test_a_peer_class_whose_clock_is_none_of_the_three_fails_the_build_before_any_peer_starts(daemon, tmp_path):
    """A peer class whose clock is none of the three fails the build before any peer starts.

    Given the fixture vehicle that declares the PX4 SITL peer and a stand-in peer, `radio`, whose class states the
    clock `wall`, when the run builds, then it raises `RunError` naming `radio` and `wall`, and no peer's `start` ran.
    """
    fake, typo = _counting(), _free()
    typo.clock = "wall"
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=fake, StandInPeerAPI=typo), rtf=1.0)

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, "wall" in message, fake.starts, typo.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


def test_a_run_that_declares_a_free_running_peer_fails_at_the_default_real_time_factor_before_any_peer_starts(
    daemon, tmp_path
):
    """A run that declares a free-running peer fails at the default real-time factor, before any peer starts,
    naming the peer and the factor.

    Given the fixture vehicle that declares the PX4 SITL peer and a free-running stand-in peer, `radio`, when the
    run builds with no real-time factor set, then it raises `RunError` naming `radio` and `0`, and no peer's
    `start` ran.
    """
    fake, free = _counting(), _free()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=fake, StandInPeerAPI=free))

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, "0" in message, fake.starts, free.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


@pytest.mark.parametrize("rtf", [0.5, 2.0])
def test_a_run_that_declares_a_free_running_peer_fails_at_any_factor_but_1(daemon, tmp_path, rtf):
    """A run that declares a free-running peer fails at any factor but 1, slower or faster.

    Given the fixture vehicle that declares the PX4 SITL peer and a free-running stand-in peer, `radio`, when the
    run builds at a real-time factor of 0.5 and at 2, then each raises `RunError` naming `radio` and its factor,
    and no peer's `start` ran.
    """
    fake, free = _counting(), _free()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=fake, StandInPeerAPI=free), rtf=rtf)

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, f"{rtf:g}" in message, fake.starts, free.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


def test_a_run_that_declares_a_free_running_peer_starts_it_and_flies_at_a_real_time_factor_of_1(daemon, tmp_path):
    """A run that declares a free-running peer starts it and flies at a real-time factor of 1.

    Given the fixture vehicle that declares the PX4 SITL peer and a free-running stand-in peer, `radio`, when the
    run builds at a real-time factor of 1 and steps 5 ticks, then `radio` started and the run flew all 5.
    """
    free = _free()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=free), during=_steps(5), rtf=1.0)

    assert (free.events[:1], outcome["during"]) == (["start"], 5), outcome["error"]


def test_a_run_at_a_factor_of_1_with_a_free_running_peer_warns_once_when_its_live_factor_falls_below_0_95(
    daemon, tmp_path, caplog, wall_clock
):
    """A run at a factor of 1 with a free-running peer warns once when its live real-time factor falls below 0.95.

    Given the fixture vehicle that declares the PX4 SITL peer, a free-running stand-in peer, `radio`, and a stand-in
    sensor whose host stage holds each tick for 50 ms of a wall clock the test drives, past its 20 ms budget, when
    the run steps at a real-time factor of 1 past two live readings, then the log holds one warning naming `radio`
    and a measured factor below 0.95.
    """
    free = _free()
    path = sv.vehicle(tmp_path, sv.prim("Slow", "StandInSensorAPI"), root=sv.companion(), px4=True)
    slow = _holding(wall_clock, 0.05)
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=free, StandInSensorAPI=slow)

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(path, registry, during=_steps_for(wall_clock, 2.5), rtf=1.0, dt=PACED_DT)

    warnings = _pace_warnings(caplog)
    factors = [float(m.group()) for w in warnings for m in [re.search(r"\d+\.\d+", w)] if m]
    seen = (len(warnings), all("radio" in w for w in warnings), all(f < 0.95 for f in factors), len(factors))
    assert seen == (1, True, True, 1), (warnings, outcome["error"])


def test_a_run_at_a_factor_of_1_with_a_free_running_peer_that_keeps_pace_logs_no_warning(
    daemon, tmp_path, caplog, wall_clock
):
    """A run at a factor of 1 with a free-running peer that keeps pace logs no falling-behind warning.

    Given the fixture vehicle that declares the PX4 SITL peer, a free-running stand-in peer, `radio`, and a stand-in
    sensor whose host stage holds each tick for 5 ms of a wall clock the test drives, inside its 20 ms budget, when
    the run steps at a real-time factor of 1 past two live readings, then the log holds no warning about its
    real-time factor, on a loaded box too.
    """
    free = _free()
    path = sv.vehicle(tmp_path, sv.prim("Quick", "StandInSensorAPI"), root=sv.companion(), px4=True)
    quick = _holding(wall_clock, 0.005)
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=free, StandInSensorAPI=quick)

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(path, registry, during=_steps_for(wall_clock, 2.5), rtf=1.0, dt=PACED_DT)

    assert (_pace_warnings(caplog), outcome["error"]) == ([], None)


@pytest.mark.parametrize("rtf", [None, 1.0])
def test_a_run_with_no_free_running_peer_keeps_any_factor_and_warns_of_nothing(daemon, tmp_path, caplog, rtf):
    """A run with no free-running peer keeps any factor and warns of nothing.

    Given the fixture vehicle with a camera that declares the PX4 SITL peer, so the run starts the stepped PX4 peer
    and the on-request render stage, each on its fake, when the run builds at the default real-time factor and at 1 and
    steps past two live readings, then neither raises and neither logs a warning about its real-time factor.
    """
    path = sv.vehicle(tmp_path, pins.CAMERA, px4=True)
    registry = Registry({"NexusPx4SitlAPI": Px4Fake, "ovrtx": RenderStageFake})

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(path, registry, during=_steps_for(time, 2.5), rtf=rtf, dt=PACED_DT)

    assert (_pace_warnings(caplog), outcome["error"]) == ([], None)


def test_a_peer_of_a_projects_own_reads_whether_the_run_starts_clean(daemon, tmp_path, monkeypatch):
    """A peer of a project's own reads whether the run starts clean.

    Given the fixture vehicle that declares the stand-in peer, outside the test suite's own default, when one run
    builds asked to start clean and another builds with no choice, then the build gave the peer clean in the first
    and kept in the second.
    """
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    path = sv.vehicle(tmp_path, root=sv.companion("hello"), px4=True)
    peer = sv.radio()
    registry = sv.components(NexusPx4SitlAPI=Px4Fake, StandInPeerAPI=peer)

    for runtime in ({"device": "cpu", "clean": True}, {"device": "cpu"}):
        launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": runtime})
        L.build_from_launch(launch, preroll_timeout=10.0, components=registry).close()

    assert [run.get("clean") for run in peer.built] == [True, False]


def test_failed_build_cleanup_stops_every_peer_and_preserves_original_error_on_stop_timeout(daemon, tmp_path):
    """If stopping one started peer raises `TimeoutError` during failed-build cleanup, remaining peers and links
    still stop and the original build `RunError` propagates.
    """
    from nexus_uav._src.core.errors import RunError

    events: list[str] = []

    class _SlowStopFirst(Px4Fake):
        def stop(self):
            events.append("px4_stop")
            super().stop()
            raise TimeoutError("timed out removing container")

    class _FailingCompanion(sv.radio()):
        def start(self):
            events.append("companion_start_fail")
            raise RuntimeError("companion failed to boot")

    class _TrackedRender(RenderStageFake):
        def stop(self):
            events.append("ovrtx_stop")
            super().stop()

    path = sv.vehicle(tmp_path, pins.CAMERA, root=sv.companion("hello"), px4=True)
    registry = sv.components(
        NexusPx4SitlAPI=_SlowStopFirst,
        StandInPeerAPI=_FailingCompanion,
        ovrtx=_TrackedRender,
    )
    launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": {"device": "cpu"}})

    with pytest.raises(RunError, match="companion failed to boot"):
        L.build_from_launch(launch, preroll_timeout=10.0, components=registry)

    assert "ovrtx_stop" in events and "px4_stop" in events


@pytest.mark.parametrize("bad_name", ["px4_other", None], ids=["wrong-name", "missing-name"])
def test_a_peer_whose_class_name_differs_from_its_schemas_nexus_peer_fails_before_any_peer_starts(
    daemon, tmp_path, bad_name
):
    """A declared peer whose class ``name`` disagrees with its schema's ``nexusPeer`` fails before any peer starts."""
    starts: list[int] = []
    attrs = {
        "clock": "stepped",
        "from_usd": classmethod(lambda cls, ctx, a: cls()),
        "start": lambda self: starts.append(0),
        "stop": lambda self: None,
        "alive": lambda self: True,
        **({} if bad_name is None else {"name": bad_name}),
    }
    sibling = sv.radio()
    path = sv.vehicle(tmp_path, root=sv.companion(), px4=True)

    outcome = _built(path, sv.components(NexusPx4SitlAPI=type("_BadPx4", (), attrs), StandInPeerAPI=sibling))

    error = outcome["error"]
    message = str(error or "")
    expected_tokens = ("NexusPx4SitlAPI", "px4_sitl", repr(bad_name), "plugin 'nexus'")
    assert (
        isinstance(error, ValueError),
        [token in message for token in expected_tokens],
        starts,
        sibling.events,
        daemon.started(),
    ) == (True, [True] * len(expected_tokens), [], [], []), message


def test_every_shipped_peer_schema_agrees_with_its_registered_class_name():
    """Every shipped peer schema in the nexus plugin agrees with its default registry class's ``name``."""
    from nexus_uav._src.usd import peer_schemas

    shipped = {schema: peer for schema, (peer, plugin) in peer_schemas().items() if plugin == "nexus"}
    assert shipped == {
        "NexusAppContainerAPI": "app_container",
        "NexusCompanionAPI": "companion",
        "NexusOusterUdpAPI": "ouster_udp",
        "NexusPx4SitlAPI": "px4_sitl",
        "NexusSerialBridgeAPI": "serial_bridge",
        "NexusXrceAgentAPI": "xrce_agent",
    }
    registry = Registry()
    for schema, expected in shipped.items():
        cls = registry.resolve(schema)
        assert cls is not None and getattr(cls, "name", None) == expected, f"{schema} -> {cls}"
