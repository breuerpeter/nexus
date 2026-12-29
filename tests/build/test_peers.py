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
    path: str,
    registry: Registry,
    during=lambda loop: None,
    rtf: float | None = None,
    dt: float | None = None,
    *,
    preset: str | None = None,
    peers: dict | None = None,
    peer_instances=(),
    extra_components=None,
) -> dict:
    """Build the Pure Plant vehicle at `path` in the fixture scene with `registry`, call `during` on the built run,
    and close it. Returns what `during` returned, the run's receipt and its port map, or the error the build raised.
    """
    runtime = {"device": "cpu", **({} if rtf is None else {"rtf": rtf}), **({} if dt is None else {"dt": dt})}
    spec: dict = {"vehicle": path, "scene": sv.SCENE, "runtime": runtime}
    if preset is not None:
        spec["preset"] = preset
    if peers:
        spec["peers"] = dict(peers)
    launch = LaunchConfig.from_dict(spec)
    comps = [sv.Controller()] if (extra_components is None and preset is None) else list(extra_components or ())
    try:
        loop = L.build_from_launch(
            launch,
            preroll_timeout=10.0,
            components=registry,
            extra_components=comps,
            peer_instances=peer_instances,
        )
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


def test_a_peer_a_project_passes_starts_with_the_runs_values_and_stops_at_the_runs_end(daemon, tmp_path):
    """An explicit peer starts with its config and the run's values, and stops at the run's end."""
    peer_cls = sv.radio()
    path = sv.vehicle(tmp_path)
    registry = sv.components()

    outcome = _built(
        path,
        registry,
        peer_instances=[Px4Fake(), peer_cls(greeting="hello")],
        during=lambda loop: list(peer_cls.events),
    )

    run = peer_cls.built[0] if peer_cls.built else {}
    seen = (
        run.get("greeting"),
        isinstance(run.get("instance"), int),
        Path(run.get("log_dir") or tmp_path / "none").is_dir(),
        outcome["during"],
        peer_cls.events,
    )
    assert seen == ("hello", True, True, ["start"], ["start", "stop"]), outcome["error"]


def test_a_test_sends_each_shipped_peer_to_its_fake_through_the_registry_alone(daemon, tmp_path):
    """A test sends each shipped peer to its fake through the registry alone under ``preset="sitl"``."""
    path = sv.vehicle(tmp_path, pins.CAMERA)
    registry = Registry({"px4_sitl": Px4Fake, "ovrtx": RenderStageFake})

    outcome = _built(path, registry, preset="sitl", during=_steps(5))

    assert (outcome["during"], daemon.runs) == (5, []), outcome["error"]


def test_the_receipt_records_the_class_each_declaration_resolved_to(daemon, tmp_path):
    """The receipt records the class each preset/launch declaration resolved to."""
    ref = pins._shipped("px4_sitl").read_text().splitlines()[0].strip()
    tree = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / ref.split("@", 1)[1]
    tree.mkdir(parents=True)
    (tree / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    path = sv.vehicle(tmp_path)

    faked = _built(path, sv.components(px4=sv.Controller, px4_sitl=Px4Fake), preset="sitl")
    # Pass an airframe via catalog metadata so real Px4Sitl constructs cleanly on the stand-in daemon.
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {str(path)!r} }}\n    px4_airframe: astro_max\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )
    from nexus_uav._src.config import load_catalog

    loop_real = L.build_from_launch(
        LaunchConfig.from_dict({"vehicle": "v", "scene": "s", "preset": "sitl", "runtime": {"device": "cpu"}}),
        catalog=load_catalog(proj / "nexus.catalog.yaml"),
        preroll_timeout=10.0,
        components=sv.components(px4=sv.Controller),
    )
    real_receipt = loop_real.settings
    loop_real.close()

    seen = (
        _resolved(faked["receipt"], "px4_sitl"),
        _resolved(faked["receipt"], "px4"),
        _resolved(real_receipt, "px4_sitl"),
    )
    expected = (
        ("/vehicle/PresetPeer_px4_sitl", "Px4Fake"),
        ("/vehicle/Controller", "Controller"),
        ("/vehicle/PresetPeer_px4_sitl", "Px4Sitl"),
    )
    assert seen == expected, faked["error"]


def test_a_link_a_projects_peer_states_as_leaving_the_run_is_in_the_runs_port_map(daemon, tmp_path):
    """A link a project's peer states as leaving the run is in the run's port map."""
    peer_cls = sv.radio()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(), peer_instances=[Px4Fake(), peer_cls()])

    instance = peer_cls.built[0]["instance"] if peer_cls.built else None
    expected = {"protocol": "udp", "port": 50000 + instance} if instance is not None else "a radio peer that ran"
    assert outcome["ports"].get("radio") == expected, outcome["error"]


def test_a_class_that_requires_a_peer_the_registry_maps_nothing_to_fails_before_any_peer_starts(daemon, tmp_path):
    """A class that requires a peer the registry maps nothing to fails the build before any peer starts."""
    fake = _counting()
    path = sv.vehicle(tmp_path, sv.prim("Radar", "StandInSensorAPI"))

    outcome = _built(path, sv.components(StandInSensorAPI=_RadarSensor), peer_instances=[fake()])

    message = str(outcome["error"] or "")
    seen = ("_RadarSensor" in message, "radar" in message, fake.starts, daemon.started())
    assert seen == (True, True, [], []), outcome["error"]


def test_an_unknown_launch_peer_name_fails_before_any_peer_starts(daemon, tmp_path):
    """A ``--peer`` name no class claims fails the build before any peer starts."""
    fake = _counting()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(px4_sitl=fake), peers={"px4_sitl": True, "no_such_peer": True})

    message = str(outcome["error"] or "")
    named = [s in message for s in ("no_such_peer", "unknown peer")]
    assert (named, fake.starts, daemon.started()) == ([True, True], [], []), outcome["error"]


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
    """A peer class whose clock is none of the three fails the build before any peer starts."""
    fake, typo = _counting(), _free()
    typo.clock = "wall"
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(), peer_instances=[fake(), typo()], rtf=1.0)

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, "wall" in message, fake.starts, typo.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


def test_a_run_that_declares_a_free_running_peer_fails_at_the_default_real_time_factor_before_any_peer_starts(
    daemon, tmp_path
):
    """A run with a free-running peer fails at the default real-time factor, before any peer starts."""
    fake, free = _counting(), _free()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(), peer_instances=[fake(), free()])

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, "0" in message, fake.starts, free.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


@pytest.mark.parametrize("rtf", [0.5, 2.0])
def test_a_run_that_declares_a_free_running_peer_fails_at_any_factor_but_1(daemon, tmp_path, rtf):
    """A run with a free-running peer fails at any factor but 1, slower or faster."""
    fake, free = _counting(), _free()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(), peer_instances=[fake(), free()], rtf=rtf)

    message = str(outcome["error"] or "")
    seen = (type(outcome["error"]).__name__, "radio" in message, f"{rtf:g}" in message, fake.starts, free.events)
    assert seen == ("RunError", True, True, [], []), outcome["error"]


def test_a_run_that_declares_a_free_running_peer_starts_it_and_flies_at_a_real_time_factor_of_1(daemon, tmp_path):
    """A run with a free-running peer starts it and flies at a real-time factor of 1."""
    free = _free()
    path = sv.vehicle(tmp_path)

    outcome = _built(path, sv.components(), peer_instances=[Px4Fake(), free()], during=_steps(5), rtf=1.0)

    assert (free.events[:1], outcome["during"]) == (["start"], 5), outcome["error"]


def test_a_run_at_a_factor_of_1_with_a_free_running_peer_warns_once_when_its_live_factor_falls_below_0_95(
    daemon, tmp_path, caplog, wall_clock
):
    """A run at a factor of 1 with a free-running peer warns once when its live real-time factor falls below 0.95."""
    free = _free()
    path = sv.vehicle(tmp_path, sv.prim("Slow", "StandInSensorAPI"))
    slow = _holding(wall_clock, 0.05)
    registry = sv.components(StandInSensorAPI=slow)

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(
            path, registry, peer_instances=[Px4Fake(), free()], during=_steps_for(wall_clock, 2.5), rtf=1.0, dt=PACED_DT
        )

    warnings = _pace_warnings(caplog)
    factors = [float(m.group()) for w in warnings for m in [re.search(r"\d+\.\d+", w)] if m]
    seen = (len(warnings), all("radio" in w for w in warnings), all(f < 0.95 for f in factors), len(factors))
    assert seen == (1, True, True, 1), (warnings, outcome["error"])


def test_a_run_at_a_factor_of_1_with_a_free_running_peer_that_keeps_pace_logs_no_warning(
    daemon, tmp_path, caplog, wall_clock
):
    """A run at a factor of 1 with a free-running peer that keeps pace logs no falling-behind warning."""
    free = _free()
    path = sv.vehicle(tmp_path, sv.prim("Quick", "StandInSensorAPI"))
    quick = _holding(wall_clock, 0.005)
    registry = sv.components(StandInSensorAPI=quick)

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(
            path, registry, peer_instances=[Px4Fake(), free()], during=_steps_for(wall_clock, 2.5), rtf=1.0, dt=PACED_DT
        )

    assert (_pace_warnings(caplog), outcome["error"]) == ([], None)


@pytest.mark.parametrize("rtf", [None, 1.0])
def test_a_run_with_no_free_running_peer_keeps_any_factor_and_warns_of_nothing(daemon, tmp_path, caplog, rtf):
    """A run with no free-running peer keeps any factor and warns of nothing."""
    path = sv.vehicle(tmp_path, pins.CAMERA)
    registry = Registry({"px4_sitl": Px4Fake, "ovrtx": RenderStageFake})

    with caplog.at_level(logging.WARNING, logger="nexus"):
        outcome = _built(path, registry, preset="sitl", during=_steps_for(time, 2.5), rtf=rtf, dt=PACED_DT)

    assert (_pace_warnings(caplog), outcome["error"]) == ([], None)


def test_a_peer_of_a_projects_own_reads_whether_the_run_starts_clean(daemon, tmp_path, monkeypatch):
    """A peer of a project's own reads whether the run starts clean."""
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    path = sv.vehicle(tmp_path)
    peer = sv.radio()

    for runtime in ({"device": "cpu", "clean": True}, {"device": "cpu"}):
        launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": runtime})
        L.build_from_launch(
            launch,
            preroll_timeout=10.0,
            extra_components=[sv.Controller()],
            peer_instances=[Px4Fake(), peer(greeting="hello")],
        ).close()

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

    path = sv.vehicle(tmp_path, pins.CAMERA)
    registry = sv.components(ovrtx=_TrackedRender)
    launch = LaunchConfig.from_dict({"vehicle": path, "scene": sv.SCENE, "runtime": {"device": "cpu"}})

    with pytest.raises(RunError, match="companion failed to boot"):
        L.build_from_launch(
            launch,
            preroll_timeout=10.0,
            components=registry,
            extra_components=[sv.Controller()],
            peer_instances=[_SlowStopFirst(), _FailingCompanion(greeting="hello")],
        )

    assert "ovrtx_stop" in events and "px4_stop" in events


def test_pure_plant_usd_starts_zero_peers_quietly(daemon, tmp_path):
    """Building a Pure Plant vehicle without explicit peers or a preset starts zero peers."""
    path = sv.vehicle(tmp_path)
    outcome = _built(path, sv.components(), during=lambda loop: list(loop.peers))
    assert outcome["error"] is None
    assert outcome["during"] == []
    assert daemon.started() == []


def test_every_shipped_peer_in_bundled_plugin_agrees_with_its_registered_class_name():
    """Every shipped peer in the bundled plugin resolves cleanly in ``Registry()`` and agrees with its class ``name``."""
    from nexus_uav._src.core.plugins import BUNDLED_PLUGIN

    assert sorted(BUNDLED_PLUGIN.peers) == [
        "app_container",
        "companion",
        "ouster_udp",
        "ovrtx",
        "px4_sitl",
        "qemu_arm64",
        "serial_bridge",
        "xrce_agent",
    ]
    registry = Registry()
    for name in BUNDLED_PLUGIN.peers:
        cls = registry.resolve(name)
        assert cls is not None and getattr(cls, "name", None) == name, f"{name} -> {cls}"


def test_instance_free_for_only_peer_skips_occupied_instance_for_both_preset_and_python_peer(tmp_path, monkeypatch):
    """A peer defining only ``instance_free_for`` skips occupied instance 0 for both presets and Python ``Sim(peers=...)``."""
    import socket

    import nexus_uav as nx
    from nexus_uav._src.peers.instance import port_free

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    # Reserve a pair of free ephemeral loopback ports (base_port + 0 occupied, base_port + 1 free).
    sock0: socket.socket | None = None
    base_port = 0
    for _ in range(32):
        s0 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s0.bind(("127.0.0.1", 0))
        s0.listen(1)
        cand = s0.getsockname()[1]
        if cand + 1 < 65535 and port_free("127.0.0.1", cand + 1):
            sock0 = s0
            base_port = cand
            break
        s0.close()
    assert sock0 is not None and base_port > 0

    claimed_instances: list[int] = []

    class _SocketProbeOnlyPeer:
        name = "sock_probe_peer"
        clock = "stepped"
        allowed_attrs = frozenset({"base_port"})

        def __init__(self, *, base_port: int = 0, instance: int = 0) -> None:
            self.base_port = base_port
            self.instance = instance

        @classmethod
        def instance_free_for(cls, attrs):
            port0 = int(attrs.get("base_port", base_port))
            return lambda inst: port_free("127.0.0.1", port0 + inst)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(base_port=int(attrs.get("base_port", base_port)), instance=int(ctx.run_instance))

        def bind_run(self, ctx):
            self.instance = int(ctx.run_instance)
            return self

        def start(self) -> None:
            claimed_instances.append(self.instance)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    veh = sv.vehicle(tmp_path)
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {veh} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "presets:\n"
        "  sock_preset:\n"
        "    peers:\n"
        f"      sock_probe_peer:\n        kwargs:\n          base_port: {base_port}\n",
        encoding="utf-8",
    )
    reg = Registry({"sock_probe_peer": _SocketProbeOnlyPeer})

    try:
        # 1) Preset construction skips occupied instance 0 and claims instance 1.
        with nx.Sim(
            "v",
            scene="s",
            preset="sock_preset",
            catalog=str(cat_file),
            registry=reg,
            device="cpu",
            components=[sv.Controller()],
            run_dir=tmp_path / "run_preset",
        ):
            pass

        # 2) Direct Python Sim(peers=[...]) also calls instance_free_for and skips occupied instance 0.
        py_peer = _SocketProbeOnlyPeer(base_port=base_port)
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[py_peer],
            run_dir=tmp_path / "run_python",
        ):
            pass
    finally:
        sock0.close()

    assert claimed_instances == [1, 1]
    assert py_peer.instance == 1
