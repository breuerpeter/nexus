"""The PX4 peer as the run realizes it: managed, a container the build starts and the run's close
stops; external, an autopilot the run waits for on its own Hardware In The Loop (HIL) port; the
ports the run hands the peer; the peer's console log in the run's artifacts; and the px4-sitl image
built once from the Dockerfile the package ships.

The docker daemon and the autopilot on the far end of the HIL link are the system boundaries: a
stand-in daemon records what the run asks of it, and a stand-in autopilot dials the HIL port and
speaks MAVLink lockstep. The core assembly needs a full vehicle Universal Scene Description (USD)
file with motors and sensors, so the build's assembly step returns the loop over stand-in core
components, as ``tests/build/test_launch.py`` does.
"""

import hashlib
import importlib
import json
import logging
import os
import re
import socket
import threading
import time
from pathlib import Path

import pytest
import warp as wp
import yaml
from docker.errors import ImageNotFound, NotFound

# Pin the MAVLink dialect before importing mavutil, as the PX4 controller does: whichever import runs
# first sets it, and the stand-in autopilot must parse the controller's MAVLink 2 frames.
os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")

from pymavlink import mavutil

import nexus_uav
import nexus_uav._src.api.sim as sim_mod
import nexus_uav._src.build.launch as launch_mod
import nexus_uav._src.peers.containers as containers
from nexus_uav._src.api.sim import Sim
from nexus_uav._src.config import Catalog, LaunchConfig
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.loop import Loop
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.schema import PoseTwist, SimTime
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers.px4_sitl import HIL_PORT
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.controllers.px4 import controller as ctrl
from tests.usd import sensor_vehicle as sv

cli = importlib.import_module("nexus_uav._src.cli.main")

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = pytest.mark.xdist_group("px4_ports")

# --- the stand-in docker daemon -------------------------------------------------------------------


class _Container:
    def __init__(self, daemon, name, labels=None):
        self._daemon = daemon
        self.name = name
        self.labels = dict(labels or {})
        self._exited = threading.Event()
        self._status = "running"

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        self._status = value
        if value not in ("created", "running"):
            self._exited.set()

    def reload(self):
        pass

    def wait(self, condition: str = "not-running", timeout: float | None = None):
        if self._exited.wait(timeout=timeout):
            return {"StatusCode": 0}
        raise TimeoutError("still running")

    def logs(self, stream=False, **kwargs):
        return iter(()) if stream else b""  # printed nothing, as a stream or whole, as the daemon gives it

    def stop(self, timeout=None):
        self.status = "exited"
        self._daemon.stopped.append(self.name)

    def remove(self, force=False):
        self.status = "removed"
        self._daemon.live.pop(self.name, None)
        self._daemon.removed.append(self.name)


class _Daemon:
    """Records every container run, every removal and every image build.

    No image exists until the run builds it. A foreground run, ``detach=False``, returns an empty
    build log, as a completed container's output.
    """

    def __init__(self):
        self.runs: list[dict] = []
        self.stopped: list[str] = []
        self.removed: list[str] = []
        self.builds: list[dict] = []
        self.live: dict[str, _Container] = {}
        daemon = self

        class Images:
            def get(self, tag):
                if tag in {b["tag"] for b in daemon.builds}:
                    return object()
                raise ImageNotFound(f"no image {tag}")

        class Api:
            def build(self, **kwargs):
                daemon.builds.append(kwargs)
                yield {"stream": f"built {kwargs.get('tag')}\n"}

        class _Foreground:
            def start(self):
                pass

            def wait(self, **kwargs):
                return {"StatusCode": 0}

            def logs(self, **kwargs):
                return b""

            def remove(self, force=False):
                pass

        class Containers:
            def create(self, image, **kwargs):
                daemon.runs.append({"image": image, **kwargs})
                return _Foreground()

            def run(self, image, **kwargs):
                daemon.runs.append({"image": image, **kwargs})
                if not kwargs.get("detach", True):
                    return b""
                container = _Container(daemon, kwargs.get("name"), kwargs.get("labels"))
                if container.name is not None:
                    daemon.live[container.name] = container
                return container

            def get(self, name):
                if name in daemon.live:
                    return daemon.live[name]
                raise NotFound(f"no container {name}")

            def list(self, **kwargs):
                wanted = dict(f.split("=", 1) for f in (kwargs.get("filters") or {}).get("label", []))
                return [c for c in daemon.live.values() if wanted.items() <= c.labels.items()]

        self.images = Images()
        self.api = Api()
        self.containers = Containers()


@pytest.fixture
def daemon(monkeypatch, tmp_path):
    """The stand-in daemon, a PX4 checkout stand-in at ``$NEXUS_PX4_SITL_REF`` so nothing fetches, and a home
    folder in the test's folder.
    """
    d = _Daemon()
    monkeypatch.setattr(containers, "client", lambda: d)
    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")  # what marks a folder as a PX4 tree
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(px4))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "assets"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    return d


# --- the stand-in core components, as tests/core builds the loop -----------------------------------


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


class _State:
    """One body at rest, level and nose north: the rows a stage that reads the vehicle's true state reads."""

    def __init__(self):
        self.body_q = wp.array(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=wp.transform
        )  # forward-right-down body, up world
        self.body_qd = wp.zeros(1, dtype=wp.spatial_vector)


class _Physics:
    base_body = "body_frd"

    def __init__(self):
        self.body = Signal("body/body_frd", PoseTwist, shape=(1,))  # the one output a reader of the pose takes

    def reset(self):
        return _State()

    def clear_forces(self, state):
        pass

    def step(self, state, dt):
        return state

    def stages(self):
        return [
            Stage("clear", "device", lambda tick: self.clear_forces(tick.state)),
            Stage("step", "device", lambda tick: self.step(tick.state, tick.dt)),
            Stage("state", "device", lambda tick: None, writes=(self.body,)),
        ]


class _Actuator(Component):
    def forces(self, controls, state):
        pass

    def stages(self):
        return [Stage("forces", "device", lambda tick: self.forces(None, tick.state))]


def _loop(controller, **kw):
    return Loop(
        clock=_Clock(),
        physics=_Physics(),
        actuators=[_Actuator()],
        sensors=[],
        controllers=[controller],
        exchange_timeout=0.5,
        **kw,
    )


@pytest.fixture
def assembly(monkeypatch):
    """The build's assembly step returns the loop over the stand-in components, around the controller
    and the peers the build made.
    """

    def assemble(label, cfg, **kw):
        peers = {"peers": kw["peers"]} if "peers" in kw else {}
        return _loop(kw["controllers"][0], preroll_timeout=kw.get("preroll_timeout", 2.0), **peers)

    monkeypatch.setattr(launch_mod, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(launch_mod, "build_loop", assemble)


# --- a catalog with one vehicle, a local USD file --------------------------------------------------


def _vehicle(tmp_path) -> dict:
    blob = tmp_path / "vehicle.usda"
    blob.write_text(
        '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\n'
        'def Xform "vehicle"\n{\n'
        '    def Scope "Controller" (\n        prepend apiSchemas = ["NexusPx4API_1"]\n    )\n    {\n    }\n'
        '    def Scope "Px4Sitl" (\n        prepend apiSchemas = ["NexusPx4SitlAPI"]\n    )\n'
        '    {\n        string nexus:airframe = "astro_max"\n    }\n}\n'
    )
    sha = hashlib.sha256(blob.read_bytes()).hexdigest()
    return {"astro": {"usd": {"url": blob.as_uri(), "sha256": sha, "filename": "vehicle.usda"}}}


@pytest.fixture
def catalog(tmp_path) -> Catalog:
    return Catalog.from_dict({"vehicles": _vehicle(tmp_path), "scenes": {"empty": {"usd": sv.SCENE_REF}}})


@pytest.fixture
def run(daemon, assembly, catalog, tmp_path):
    """Build a PX4 run of the catalog's vehicle, over the override layer given, if one is, and return its loop."""

    def _run(layer: str | None = None) -> Loop:
        spec = {"vehicle": "astro", "scene": "empty"}
        if layer is not None:
            path = tmp_path / "override.usda"
            path.write_text(layer)
            spec["layer"] = str(path)
        launch = LaunchConfig.from_dict(spec)
        return launch_mod.build_from_launch(launch, catalog=catalog, cache_dir=tmp_path / "cache", preroll_timeout=1.0)

    return _run


# --- the network helpers ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _dial(port: int, within: float = 5.0) -> socket.socket | None:
    """A socket connected to the port, dialing again until something listens, or ``None``."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=1.0)
        except OSError:
            time.sleep(0.02)
    return None


class _Autopilot(threading.Thread):
    """An autopilot on the far end of the HIL link: it dials the port, answers each ``HIL_SENSOR``
    with ``HIL_ACTUATOR_CONTROLS`` for ``ticks`` ticks, then hangs up.
    """

    def __init__(self, port: int, ticks: int):
        super().__init__(name="px4-stand-in", daemon=True)
        self.port = port
        self.ticks = ticks
        self.answered = 0

    def run(self):
        sock = _dial(self.port, within=10.0)
        if sock is None:
            return
        sock.settimeout(5.0)
        mav = mavutil.mavlink.MAVLink(sock.makefile("wb", buffering=0), srcSystem=1, srcComponent=1)
        try:
            while self.answered < self.ticks:
                for msg in mav.parse_buffer(sock.recv(4096)) or []:
                    if msg.get_type() == "HIL_SENSOR" and self.answered < self.ticks:
                        mav.hil_actuator_controls_send(msg.time_usec, [0.0] * 16, 0, 0)
                        self.answered += 1
        except OSError:
            pass
        finally:
            sock.close()


# --- the rows ------------------------------------------------------------------------------------


def test_a_managed_peer_starts_when_the_run_starts_and_stops_when_the_run_closes(daemon, run):
    """A managed peer starts when the run starts and stops when the run closes.

    Given a PX4 run with a managed peer and a stand-in docker daemon, when the run enters and exits,
    then the daemon records one container start before the controller connects and one stop at close.
    """
    loop = run()
    started = [r["name"] for r in daemon.runs if r.get("detach", True)]  # the build's own foreground make aside

    loop.close()  # entered and left without a step: the controller never connected

    assert (len(started), daemon.removed) == (1, started), f"started {started}, removed {daemon.removed}"


def test_the_peer_asks_px4_to_stop_before_it_removes_the_container(daemon, run):
    """PX4 closes its flight log on the way out, so the stop sends it the signal and waits before the
    removal, which alone would cut the file where the last write landed.
    """
    loop = run()
    (name,) = [r["name"] for r in daemon.runs if r.get("detach", True)]

    loop.close()

    assert (daemon.stopped, daemon.removed) == ([name], [name])


def test_the_peer_appends_its_flight_log_to_the_recording_after_its_stop(daemon, run, monkeypatch):
    """Given a stopped peer whose PX4 wrote a flight log into the peer's folder, when the run records it,
    then the log goes to the converter with the recording's file and ids, under the peer's own root, in
    the world's frame from where the vehicle started, every topic included; and with no log, nothing does.
    """
    import ulog_rrd

    from nexus_uav._src.peers.px4_sitl import runner

    calls = []
    monkeypatch.setattr(ulog_rrd, "append", lambda ulog, rrd, **kw: calls.append((ulog, rrd, kw)))
    loop = run()
    (peer,) = [p for p in loop.peers if getattr(p, "name", None) == "px4_sitl"]
    loop.close()
    peer.record("run.rrd", application_id="nexus", recording_id="nexus", timeline="time", origin=(0.0, 0.0, 0.25))
    assert calls == []

    ulog = peer.dir / "2026-10-13" / "05_19_52.ulg"
    ulog.parent.mkdir(parents=True)
    ulog.write_bytes(b"ULog")
    peer.record("run.rrd", application_id="nexus", recording_id="nexus", timeline="time", origin=(0.0, 0.0, 0.25))

    assert calls == [
        (
            str(ulog),
            "run.rrd",
            {
                "application_id": "nexus",
                "recording_id": "nexus",
                "entity_path_prefix": "px4_sitl/logs",
                "timeline": "time",
                "translation": (0.0, 0.0, 0.25),
                "rotation": runner.ULOG_TO_WORLD,
                "scalars": True,
            },
        )
    ]


def test_two_managed_runs_in_one_process_on_two_instances_keep_both_containers(daemon, run):
    """Two runs in one process take two instances: the second run's start removes nothing of the
    first, and each run's close removes only its own container.
    """
    first = run()
    second = run()
    started = [r["name"] for r in daemon.runs if r.get("detach", True)]

    first.close()
    removed_by_first = list(daemon.removed)
    second.close()

    assert (len(set(started)), removed_by_first, daemon.removed) == (2, [started[0]], started)


def test_a_peer_that_dies_fails_the_run_with_an_error_naming_the_controller(daemon):
    """A peer that dies fails the run with an error that names the controller, #321.

    Given a PX4 run whose peer is external, when the autopilot's link closes mid-run, then a ``step()``
    raises `RunError` naming the PX4 controller, and ``step()`` returns ``False`` after it.
    """
    port = _free_port()
    loop = _loop(ctrl.Px4MavlinkController(instance=port - HIL_PORT), preroll_timeout=10.0)
    autopilot = _Autopilot(port, ticks=5)
    autopilot.start()

    message = None
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline and loop.step():
            pass
    except RunError as exc:
        message = str(exc)
    after = loop.step()
    autopilot.join(timeout=5.0)

    named = message is not None and "Px4MavlinkController lost its peer" in message
    assert (named, autopilot.answered, after) == (True, 5, False), message


def test_the_peers_ports_come_from_the_run(daemon, run):
    """The peer's ports come from the run, not from the peer.

    PX4 Software In The Loop (SITL) numbers every port from its instance, so the run hands the peer
    the instance it picked. Given a run and a stand-in docker daemon, when the peer starts, then the
    container's command carries an instance number and no port literal.
    """
    loop = run()

    launches = [r for r in daemon.runs if r.get("detach", True)]
    request = json.dumps([[r.get("command"), r.get("environment")] for r in launches], default=str)
    loop.close()

    commands = [r["command"] for r in launches if "-i" in r["command"]]
    numbered = [c[c.index("-i") + 1].isdigit() for c in commands]
    literals = [p for p in ("4560", "14540", "14550") if p in request]
    assert (len(launches), numbered, literals) == (1, [True], []), request


def test_px4s_console_and_ulog_land_under_px4_sitl_in_the_runs_folder(daemon, assembly, catalog, tmp_path, monkeypatch):
    """PX4's console and ULog land under `px4_sitl/` in the run's folder.

    Given a PX4 run on the stand-in daemon with a `run_dir`, when it closes, then `sim.artifacts()["px4_log"]`
    is `px4_sitl/console.log` under it and the ULog mount binds `px4_sitl/` under it, where PX4 writes
    `<date>/<time>.ulg`.
    """
    project = tmp_path / "nexus.catalog.yaml"
    project.write_text(yaml.safe_dump({"vehicles": _vehicle(tmp_path)}))
    run_dir = tmp_path / "run"

    with Sim("astro", scene="empty", catalog=str(project), device="cpu", run_dir=run_dir) as sim:
        pass

    launches = [r for r in daemon.runs if r.get("detach", True)]  # PX4's own run, not the build's
    ulog_sources = [
        Path(m["Source"]).relative_to(run_dir) if Path(m["Source"]).is_relative_to(run_dir) else m["Source"]
        for r in launches
        for m in r.get("mounts", [])
        if m["Target"].endswith("/log")
    ]
    console = Path(sim.artifacts()["px4_log"])
    seen = (console.relative_to(run_dir) if console.is_relative_to(run_dir) else console, ulog_sources)
    assert seen == (Path("px4_sitl/console.log"), [Path("px4_sitl")]), daemon.runs


def test_a_run_whose_px4_wrote_no_ulog_reports_none_though_the_tree_holds_an_earlier_one(
    daemon, assembly, tmp_path, monkeypatch
):
    """A run whose PX4 wrote no ULog reports `ulog` as `None`, though the PX4 tree holds an earlier run's ULog.

    Given a stand-in docker daemon and a PX4 tree whose log folder holds an earlier `.ulg` for every
    instance the run could take, when a run enters and closes, then `sim.artifacts()["ulog"]` is `None`.
    """
    rootfs = Path(os.environ["NEXUS_PX4_SITL_REF"]) / "build" / "px4_sitl_default" / "rootfs"
    an_hour_ago = time.time() - 3600
    for instance in range(256):
        earlier = rootfs / str(instance) / "log" / "2026-01-01" / "00_00_00.ulg"
        earlier.parent.mkdir(parents=True)
        earlier.write_bytes(b"ULog\x01\x12\x35")
        os.utime(earlier, (an_hour_ago, an_hour_ago))
    project = tmp_path / "nexus.catalog.yaml"
    project.write_text(yaml.safe_dump({"vehicles": _vehicle(tmp_path)}))

    with Sim("astro", scene="empty", catalog=str(project), device="cpu") as sim:
        pass

    assert sim.artifacts()["ulog"] is None


def test_a_run_whose_px4_the_sim_did_not_start_has_no_ulog_entry(daemon, assembly, tmp_path):
    """A run whose PX4 the sim didn't start has no `ulog` entry, as it has no `px4_log`.

    Given a vehicle layer that drops the PX4 peer, when the run enters and closes, then `sim.artifacts()`
    holds neither `ulog` nor `px4_log`.
    """
    project = tmp_path / "nexus.catalog.yaml"
    project.write_text(yaml.safe_dump({"vehicles": _vehicle(tmp_path)}))
    layer = tmp_path / "override.usda"
    layer.write_text(_DROP_PX4_SITL)

    with Sim("astro", scene="empty", catalog=str(project), layer=str(layer), device="cpu") as sim:
        pass

    assert {"ulog", "px4_log"} & sim.artifacts().keys() == set(), sim.artifacts()


def test_the_px4_sitl_image_builds_once_from_the_packages_dockerfile(daemon, run):
    """The px4-sitl image builds locally from the Dockerfile the wheel ships, tagged by its hash, once.

    Given a stand-in docker daemon with no image under the tag, when the run enters, then the daemon
    receives one build of the package's Dockerfile at that tag; given the image exists, no build.
    """
    run().close()
    first = daemon.runs[0]["image"]
    run().close()

    built = [(b["tag"], Path(b["path"])) for b in daemon.builds]
    package = Path(nexus_uav.__file__).resolve().parent
    assert [
        (tag, (path / "Dockerfile").is_file() and path.resolve().is_relative_to(package)) for tag, path in built
    ] == [(first, True)], (built, first)


# --- the airframe the vehicle declares -------------------------------------------------------------


def _started_models(daemon) -> list[str]:
    """The `PX4_SIM_MODEL` of each PX4 container the run started, its foreground build aside."""
    return [r["environment"].get("PX4_SIM_MODEL") for r in daemon.runs if r.get("detach", True)]


def test_a_shipped_vehicle_flies_px4_sitl_on_its_own_airframe_with_no_control_flag(
    daemon, assembly, monkeypatch, tmp_path
):
    """A shipped vehicle flies PX4 SITL on its own airframe with no control flag.

    Given `astro_max_base` and a stand-in docker daemon, when the run builds, then PX4 SITL starts with
    `PX4_SIM_MODEL=none_astro_max`.
    """
    monkeypatch.delenv("NEXUS_ASSET_CACHE")  # the shipped vehicle comes from the checkout's own cache
    monkeypatch.chdir(tmp_path)  # no project catalog: only the bundled one

    with Sim("astro_max_base", scene="empty", device="cpu"):
        pass

    assert _started_models(daemon) == ["none_astro_max"]


def test_a_local_vehicle_usd_flies_the_airframe_its_px4_schema_declares(daemon, assembly, catalog, tmp_path):
    """A local vehicle USD flies the airframe its PX4 schema declares.

    Given a local vehicle USD whose PX4 schema declares airframe `foo` and a catalog whose default
    vehicle is another, when a managed run builds, then PX4 SITL starts with `PX4_SIM_MODEL=none_foo`.
    """
    usd = tmp_path / "local_vehicle.usda"
    usd.write_text(
        '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\n'
        'def Xform "vehicle"\n{\n'
        '    def Scope "Controller" (\n        prepend apiSchemas = ["NexusPx4API_1"]\n    )\n    {\n    }\n'
        '    def Scope "Px4Sitl" (\n        prepend apiSchemas = ["NexusPx4SitlAPI"]\n    )\n'
        '    {\n        string nexus:airframe = "foo"\n    }\n}\n'
    )
    launch = LaunchConfig.from_dict({"vehicle": str(usd), "scene": "empty"})

    launch_mod.build_from_launch(launch, catalog=catalog, cache_dir=tmp_path / "cache", preroll_timeout=1.0).close()

    assert _started_models(daemon) == ["none_foo"]


# --- the fake PX4: the class a row of the registry sends the PX4 SITL peer to -----------------------

_FAKE_PX4 = Registry({"NexusPx4SitlAPI": Px4Fake})


class _Commands(Component):
    """An actuator that keeps the controls it reads each tick, the commands the controller received."""

    def __init__(self):
        self.seen: list[tuple[float, ...]] = []
        self.controls = Signal("controls", wp.float32, shape=(1, 16))

    def forces(self, controls, state):
        pass

    def stages(self):
        def keep(tick):
            self.seen.append(tuple(self.controls.read().tolist()))

        return [Stage("forces", "host", keep, reads=(self.controls,))]


def _step(loop, ticks: int) -> list[bool]:
    """Step ``ticks`` ticks, stopping at the first that fails: stepping an ended run starts a new one."""
    stepped = []
    while len(stepped) < ticks and (not stepped or stepped[-1]):
        stepped.append(loop.step())
    return stepped


def _faked(catalog, tmp_path) -> Loop:
    """Build the catalog's vehicle with the PX4 SITL peer sent to its fake."""
    launch = LaunchConfig.from_dict({"vehicle": "astro", "scene": "empty"})
    return launch_mod.build_from_launch(
        launch, catalog=catalog, cache_dir=tmp_path / "cache", preroll_timeout=1.0, components=_FAKE_PX4
    )


def test_a_run_whose_peer_mapping_sends_the_px4_sitl_peer_to_its_fake_starts_no_process_and_needs_no_px4_tree(
    daemon, assembly, catalog, monkeypatch, tmp_path, cut_network
):
    """A run whose peer mapping sends the PX4 SITL peer to its fake starts no process and needs no PX4 tree.

    Given a stand-in docker daemon, no PX4 checkout and no PX4 pin variable, when a run of the default
    vehicle, built with a peer mapping that sends the PX4 SITL peer to its fake, steps 500 ticks, then the
    daemon records no container, no fetch or build runs, and every tick completes.
    """
    monkeypatch.delenv("NEXUS_PX4_SITL_REF")
    # The network is a boundary: a fetch this run must not make fails at once.
    cut_network()
    loop = _faked(catalog, tmp_path)

    stepped = _step(loop, 500)
    loop.close()

    fetched = (tmp_path / "home" / ".cache" / "nexus" / "px4_sitl").exists()
    assert (daemon.runs, daemon.builds, fetched, stepped.count(True)) == ([], [], False, 500)


def test_the_fake_px4_receives_a_hil_sensor_each_tick_and_the_state_with_each_gps(daemon, warp_cpu, tmp_path):
    """The fake PX4 answers each `HIL_SENSOR` over the same lockstep.

    Given a run of the local fixture vehicle with an analytic sensor of each kind and the fake PX4, when
    it steps 500 ticks, then the fake receives a `HIL_SENSOR` each tick, and one `HIL_STATE_QUATERNION` with
    each `HIL_GPS` of the Global Positioning System (GPS) receiver.
    """
    sensors = "".join(
        sv.prim(name, schema)
        for name, schema in (
            ("Imu", "NexusImuAPI"),
            ("Mag", "NexusMagAPI"),
            ("Baro", "NexusBaroAPI"),
            ("Gps", "NexusGpsAPI"),
        )
    )
    vehicle = sv.vehicle(tmp_path, sensors, px4=True)
    launch = LaunchConfig.from_dict({"vehicle": vehicle, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    loop = launch_mod.build_from_launch(
        launch, preroll_timeout=10.0, components=Registry({"NexusPx4SitlAPI": sv.KeepingFake})
    )

    _step(loop, 500)
    kinds = [msg.get_type() for msg in list(loop.peers[0].last.every)]
    loop.close()

    # The messages before the last `HIL_SENSOR` are those of whole exchanges, which the fake has read to the end.
    whole = kinds[: len(kinds) - kinds[::-1].index("HIL_SENSOR") - 1]
    gps, state = whole.count("HIL_GPS"), whole.count("HIL_STATE_QUATERNION")
    assert (kinds.count("HIL_SENSOR"), gps > 0, state == gps) == (500, True, True), (gps, state)


def _shipped(monkeypatch) -> Loop:
    """Build a run of `astro_max_base` on the CPU with the PX4 SITL peer sent to the fake that keeps every message."""
    monkeypatch.delenv("NEXUS_ASSET_CACHE")  # the shipped vehicle comes from the checkout's own cache
    launch = LaunchConfig.from_dict({"vehicle": "astro_max_base", "scene": "empty", "runtime": {"device": "cpu"}})
    return launch_mod.build_from_launch(
        launch, preroll_timeout=10.0, components=Registry({"NexusPx4SitlAPI": sv.KeepingFake})
    )


def test_px4_receives_each_sensor_of_a_shipped_vehicle_at_its_declared_rate(daemon, monkeypatch, warp_cpu):
    """PX4 receives each sensor of a shipped vehicle at its declared rate.

    Given the fake PX4 peer and `astro_max_base` on a 250 Hz tick, when the run steps 1 s, then 250
    `HIL_SENSOR` arrive, 100 with the magnetometer's bits and 50 with the barometer's, and 30 `HIL_GPS`,
    each count give or take one. The window starts 10 ticks in and the run steps 10 more after it, so the
    fake has read every message of the window.
    """
    mag, baro = 0b0000111000000, 0b1101000000000  # the bits PX4's `simulator_mavlink` tests for each sensor
    loop = _shipped(monkeypatch)

    _step(loop, 270)
    every = list(loop.peers[0].last.every)
    loop.close()

    sensor = [msg for msg in every if msg.get_type() == "HIL_SENSOR"]
    window = sensor[10:260]
    start, end = window[0].time_usec, sensor[260].time_usec
    mags = sum(msg.fields_updated & mag == mag for msg in window)
    baros = sum(msg.fields_updated & baro == baro for msg in window)
    fixes = sum(msg.get_type() == "HIL_GPS" and start <= msg.time_usec < end for msg in every)
    within_one = all(abs(got - want) <= 1 for got, want in ((mags, 100), (baros, 50), (fixes, 30)))
    assert (len(window), within_one) == (250, True), (mags, baros, fixes)


def test_the_controller_gets_the_fake_px4s_hover_command_every_tick(daemon, catalog, monkeypatch, tmp_path):
    """The fake PX4 answers each `HIL_SENSOR` with the fixed hover command.

    Given a run with the fake PX4, when it steps 500 ticks, then the first tick's physics step applies the
    controls at rest, since PX4 has sent none before it, and every later tick the same command with thrust on
    it, the one PX4 sent on the tick before.
    """
    commands = _Commands()

    def assemble(label, cfg, **kw):
        return Loop(
            clock=_Clock(),
            physics=_Physics(),
            actuators=[commands],
            sensors=[],
            controllers=[kw["controllers"][0]],
            exchange_timeout=0.5,
            preroll_timeout=kw.get("preroll_timeout", 2.0),
            peers=kw["peers"],
        )

    monkeypatch.setattr(launch_mod, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(launch_mod, "build_loop", assemble)
    loop = _faked(catalog, tmp_path)

    _step(loop, 500)
    loop.close()

    first, ticks = commands.seen[0], commands.seen[1:]
    assert (any(first), len(ticks), len(set(ticks)), any(v > 0 for v in (ticks[0] if ticks else ()))) == (
        False,
        499,
        1,
        True,
    ), set(ticks)


def test_the_px4_controller_is_built_the_same_way_whichever_process_answers(
    daemon, assembly, catalog, run, caplog, tmp_path
):
    """The build makes the PX4 controller the same way whichever process answers.

    Given the default vehicle, when a run builds it with the PX4 SITL peer sent to its fake and again
    with the peer external, then both loops hold the same stages in the same order, as each run's stage
    plan line says, and the fake answered the first tick.
    """
    caplog.set_level(logging.INFO, logger="nexus")

    def plan(loop) -> tuple[bool, list[str]]:
        try:
            flew = loop.step()  # the plan logs before the preroll: the external run then times out waiting for PX4
        except RunError:
            flew = False
        loop.close()
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("stage plan:")]
        caplog.clear()
        return flew, lines

    flew, fake = plan(_faked(catalog, tmp_path))
    _, external = plan(run(_DROP_PX4_SITL))

    assert (flew, len(fake), fake) == (True, 1, external)


def test_a_fake_px4_whose_link_dies_fails_the_run_as_a_real_peers_death_does(daemon, assembly, catalog, tmp_path):
    """A fake PX4 whose link dies fails the run as a real peer's death does, #321.

    Given a run whose fake PX4 stops after 100 ticks, when the run steps on, then a `step()` raises
    `RunError` naming PX4 and `step()` returns `False` after it.
    """
    loop = _faked(catalog, tmp_path)
    answered = _step(loop, 100).count(True)

    loop.peers[0].stop()
    message = None
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline and loop.step():
            pass
    except RunError as exc:
        message = str(exc)
    after = loop.step()

    named = message is not None and "px4_sitl exited mid-run" in message
    assert (answered, named, after) == (100, True, False), message


# --- the PX4 SITL peer the vehicle declares, and a layer that drops it -----------------------------


# A vehicle that declares the PX4 controller and the PX4 SITL peer on its controller's scope.
_SCOPED = (
    '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\n'
    'def Xform "vehicle"\n{\n'
    '    def Scope "Controller" (\n        prepend apiSchemas = ["NexusPx4API_1"]\n    )\n    {\n    }\n'
    '    def Scope "Px4Sitl" (\n        prepend apiSchemas = ["NexusPx4SitlAPI"]\n    )\n'
    '    {\n        string nexus:airframe = "astro_max"\n    }\n}\n'
)

# A layer that deactivates the PX4 SITL peer's scope, so the run attaches to an autopilot started elsewhere.
_DROP_PX4_SITL = (
    '#usda 1.0\n\nover "vehicle"\n{\n    over "Px4Sitl" (\n        active = false\n    )\n    {\n    }\n}\n'
)


def _declared_run(tmp_path, layer: str | None = None, vehicle: str = _SCOPED) -> Loop:
    """Build a run of a catalog vehicle that declares the PX4 SITL peer, `vehicle`, over `layer` when the
    caller passes one.
    """
    blob = tmp_path / "declared.usda"
    blob.write_text(vehicle)
    sha = hashlib.sha256(blob.read_bytes()).hexdigest()
    catalog = Catalog.from_dict(
        {
            "vehicles": {"astro": {"usd": {"url": blob.as_uri(), "sha256": sha, "filename": blob.name}}},
            "scenes": {"empty": {"usd": sv.SCENE_REF}},
        }
    )
    spec = {"vehicle": "astro", "scene": "empty"}
    if layer is not None:
        path = tmp_path / "override.usda"
        path.write_text(layer)
        spec["layer"] = str(path)
    launch = LaunchConfig.from_dict(spec)
    return launch_mod.build_from_launch(launch, catalog=catalog, cache_dir=tmp_path / "cache", preroll_timeout=5.0)


def test_a_vehicle_that_declares_the_px4_sitl_peer_starts_it(daemon, monkeypatch, tmp_path, warp_cpu, cut_network):
    """A vehicle that declares the PX4 SITL peer starts it.

    Given each vehicle of the bundled catalog and no layer, when the run builds with the PX4 SITL peer
    sent to its fake, and the render stage to its own, then one fake PX4 starts and receives `HIL_SENSOR`
    over the HIL link as the run steps.
    """
    from nexus_uav._src.config.catalog import load_catalog
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    monkeypatch.delenv("NEXUS_ASSET_CACHE")  # the shipped vehicles come from the checkout's own cache
    monkeypatch.chdir(tmp_path)  # no project catalog: only the bundled one
    names = list(load_catalog().vehicles)
    launches = {
        n: LaunchConfig.from_dict({"vehicle": n, "scene": "empty", "runtime": {"device": "cpu"}}) for n in names
    }
    for launch in launches.values():
        launch_mod.resolve_vehicle_usd(launch)  # each hosted vehicle and the scene, fetched before the cut
    # The network is a boundary: a PX4 fetch this run must not make fails at once.
    cut_network()

    flown = {}
    for name, launch in launches.items():
        loop = launch_mod.build_from_launch(
            launch, preroll_timeout=10.0, components=Registry({"NexusPx4SitlAPI": Px4Fake, "ovrtx": RenderStageFake})
        )
        _step(loop, 10)
        fakes = [p for p in loop.peers if isinstance(p, Px4Fake)]
        flown[name] = (len(fakes), bool(fakes) and fakes[0].received["HIL_SENSOR"] > 0)
        loop.close()

    assert flown == dict.fromkeys(names, (1, True))


def test_a_layer_that_deactivates_the_px4_sitl_peers_scope_flies_an_autopilot_started_elsewhere(
    daemon, assembly, tmp_path
):
    """A layer that deactivates the PX4 SITL peer's scope flies an autopilot started elsewhere.

    Given a vehicle whose `Scope` `/vehicle/Controller` declares PX4 and whose `Scope` `/vehicle/Px4Sitl`
    declares the PX4 SITL peer, and a layer that deactivates `/vehicle/Px4Sitl`, when the run builds, then no
    peer starts and PX4 dials instance 0's HIL port, 4560: the daemon records no container, and the run
    steps against a fake PX4 the test starts there.
    """
    loop = _declared_run(tmp_path, _DROP_PX4_SITL, vehicle=_SCOPED)
    autopilot = Px4Fake(instance=0)
    autopilot.start()

    stepped = loop.step()
    loop.close()
    autopilot.stop()

    assert (daemon.runs, stepped) == ([], True)


def test_a_second_external_run_on_one_machine_fails_and_names_the_holder(daemon, assembly, tmp_path, caplog):
    """A second external run on one machine fails and names the holder.

    Given a process that holds instance 0's HIL port, 4560, as a first run does, when a run whose
    layer drops the PX4 SITL peer enters, then it fails and names the process that holds the port.
    """
    caplog.set_level(logging.INFO, logger="nexus")
    holder = socket.socket()
    holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    holder.bind(("127.0.0.1", 4560))
    holder.listen()

    failed, said = False, ""
    try:
        loop = _declared_run(tmp_path, _DROP_PX4_SITL)
        failed = not loop.step()
        loop.close()
    except Exception as exc:
        failed, said = True, str(exc)
    finally:
        holder.close()

    assert (failed, str(os.getpid()) in said + caplog.text) == (True, True), said + caplog.text


def test_a_managed_run_takes_a_free_px4_instance_itself(daemon, assembly, tmp_path):
    """A managed run takes a free PX4 instance itself.

    Given a stand-in docker daemon where a live PX4, owned by this process, holds instance 0, when a
    run of a vehicle that declares the PX4 SITL peer enters, then its PX4 container runs instance 1,
    `-i 1`, and the run listens on instance 1's HIL port, 4561.
    """
    from nexus_uav._src.peers import LABEL

    held = _Container(
        daemon, "nexus-px4_sitl-held-0", {LABEL: "px4_sitl", "nexus.px4.instance": "0", "nexus.owner": str(os.getpid())}
    )
    daemon.live[held.name] = held

    loop = _declared_run(tmp_path)
    commands = [r.get("command") for r in daemon.runs if r.get("detach", True)]
    stepping = threading.Thread(target=loop.step, daemon=True)  # the preroll waits for PX4 to dial in
    stepping.start()
    dialed = _dial(4561)
    stepping.join(timeout=15.0)
    loop.close()
    if dialed is not None:
        dialed.close()

    instances = [c[c.index("-i") + 1] for c in commands if c and "-i" in c]
    assert (instances, dialed is not None) == (["1"], True)


def test_a_run_skips_an_instance_another_runs_claim_holds(daemon, assembly, tmp_path):
    """A managed run takes a free PX4 instance itself, and two runs that start at once take two.

    Given another run's claim on instance 0, a lock held on its file under the instance lock directory
    and no container yet, when a run of a vehicle that declares the PX4 SITL peer enters, then its PX4
    container runs instance 1, `-i 1`.
    """
    import fcntl

    locks = tmp_path / "instances"
    locks.mkdir(parents=True, exist_ok=True)
    with open(locks / "0.lock", "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        loop = _declared_run(tmp_path)
        commands = [r.get("command") for r in daemon.runs if r.get("detach", True)]
        loop.close()

    instances = [c[c.index("-i") + 1] for c in commands if c and "-i" in c]
    assert instances == ["1"]


# --- a run whose PX4 never starts lockstep, #129 ---------------------------------------------------

# The PX4 console log a run names, `~/.cache/nexus/logs/<run>/px4_sitl/console.log`, whichever home folder it
# expands.
_PX4_LOG = re.compile(r"\.cache/nexus/logs/[^/\s]+/px4_sitl/console\.log")
# The PX4 peer a run names, its container `nexus-px4_sitl-<process id>-<instance>`, then its console log.
_PX4_PEER_LOG = re.compile(r"px4_sitl's px4_log \S*\.cache/nexus/logs/[^/\s]+/px4_sitl/console\.log")


@pytest.fixture
def brief_preroll(monkeypatch):
    """A run that a `Sim` builds, the command line's among them, waits 1 s for its peer, not 30 s."""
    build = sim_mod.build_from_launch
    monkeypatch.setattr(sim_mod, "build_from_launch", lambda launch, **kw: build(launch, **kw, preroll_timeout=1.0))


def _nexus_run(monkeypatch, *argv) -> tuple[int, str]:
    """Run `nexus run *argv` and return its exit code and the message it exits with, empty for none."""
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--device", "cpu", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0, ""
        return 1, str(exc.code)
    except Exception as exc:  # an uncaught exception exits 1 with its message
        return 1, str(exc)
    return 0, ""


def _instance(daemon, within: float = 30.0) -> int | None:
    """The PX4 instance of the first PX4 container the run starts, from its `-i` argument, or `None`."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        for r in list(daemon.runs):
            command = r.get("command") or []
            if r.get("detach", True) and "-i" in command:
                return int(command[command.index("-i") + 1])
        time.sleep(0.02)
    return None


class _StartedAutopilot(_Autopilot):
    """The autopilot of the PX4 container the run starts: it dials that instance's HIL port and answers
    ``ticks`` ticks, then hangs up; with ``silent``, it dials and never answers, and holds the link
    open until the test ends.
    """

    def __init__(self, daemon, ticks: int = 0, silent: bool = False):
        super().__init__(port=0, ticks=ticks)
        self.daemon = daemon
        self.silent = silent
        self.done = threading.Event()

    def run(self):
        instance = _instance(self.daemon)
        if instance is None:
            return
        self.port = HIL_PORT + instance
        if not self.silent:
            super().run()
            return
        sock = _dial(self.port, within=10.0)
        if sock is not None:
            self.done.wait(30.0)
            sock.close()


def test_a_run_whose_px4_never_dials_in_exits_non_zero(daemon, brief_preroll, monkeypatch, tmp_path, warp_cpu):
    """A run whose peer never dials in exits non-zero.

    Given `nexus run` on a PX4 vehicle whose PX4 peer is a stand-in that never dials the HIL port,
    preroll timeout 1 s, when it runs, then it exits non-zero.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)

    code, _ = _nexus_run(monkeypatch, "--vehicle", vehicle, "--scene", sv.SCENE)

    assert code != 0


def test_a_run_whose_px4_dials_in_but_never_answers_exits_non_zero(
    daemon, brief_preroll, monkeypatch, tmp_path, warp_cpu
):
    """A run whose peer dials in but never answers exits non-zero.

    Given `nexus run` on a PX4 vehicle whose PX4 stand-in dials in and never answers, preroll timeout
    1 s, when it runs, then it exits non-zero.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)
    autopilot = _StartedAutopilot(daemon, silent=True)
    autopilot.start()

    code, _ = _nexus_run(monkeypatch, "--vehicle", vehicle, "--scene", sv.SCENE)
    autopilot.done.set()
    autopilot.join(timeout=5.0)

    assert code != 0


def test_a_run_whose_hil_port_another_process_holds_exits_non_zero_and_names_the_holder(
    daemon, monkeypatch, tmp_path, warp_cpu
):
    """A run whose HIL port another process holds exits non-zero.

    Given a socket bound on the run's HIL port, when `nexus run` flies an autopilot started elsewhere,
    then it exits non-zero and its message names the holder.
    """
    vehicle = sv.vehicle(tmp_path)  # declares PX4 and no PX4 SITL peer: an autopilot started elsewhere
    with socket.socket() as holder:
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("0.0.0.0", HIL_PORT))
        holder.listen()
        code, said = _nexus_run(monkeypatch, "--vehicle", vehicle, "--scene", sv.SCENE)

    assert (code != 0, f"process {os.getpid()}" in said) == (True, True), said


def test_a_run_whose_px4_never_answers_names_the_px4_log(daemon, brief_preroll, monkeypatch, tmp_path, warp_cpu):
    """The failure's message names the peer that never answered and the peer's console log.

    Given a PX4 run whose PX4 stand-in never dials in, when it fails, then its last line names the
    PX4 peer and its `px4_log` path, `~/.cache/nexus/logs/<run>/px4_sitl/console.log`.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)

    code, said = _nexus_run(monkeypatch, "--vehicle", vehicle, "--scene", sv.SCENE)

    assert (code != 0, bool(_PX4_PEER_LOG.search(said))) == (True, True), said


def test_a_scripts_run_raises_when_its_px4_never_dials_in(daemon, brief_preroll, tmp_path, warp_cpu):
    """A script's `Sim.run()` and `Sim.step()` raise on a failed start, not end as a normal run.

    Given a `Sim` on the never-dialling PX4 stand-in, when the script calls `run()`, then it raises
    the error that names the peer's log.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)

    with pytest.raises(Exception, match=_PX4_LOG), Sim(vehicle, scene=sv.SCENE, device="cpu") as sim:
        sim.run()


def test_a_scripts_step_raises_when_its_px4_never_dials_in(daemon, brief_preroll, tmp_path, warp_cpu):
    """A script's `Sim.run()` and `Sim.step()` raise on a failed start, not end as a normal run.

    Given a `Sim` on the never-dialling PX4 stand-in, when the script calls `step()`, then it raises
    the error that names the peer's log.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)

    with pytest.raises(Exception, match=_PX4_LOG), Sim(vehicle, scene=sv.SCENE, device="cpu") as sim:
        sim.step()


def test_a_run_whose_px4_stops_answering_after_lockstep_exits_non_zero_naming_the_lost_peer(
    daemon, brief_preroll, monkeypatch, tmp_path, warp_cpu
):
    """A run whose peer stops answering after lockstep exits non-zero and says so, #321.

    Given `nexus run` on a PX4 stand-in that answers ten ticks and then stops, when it runs, then it
    exits non-zero and its message says the PX4 controller lost its peer.
    """
    vehicle = sv.vehicle(tmp_path, px4=True)
    autopilot = _StartedAutopilot(daemon, ticks=10)
    autopilot.start()

    code, said = _nexus_run(monkeypatch, "--vehicle", vehicle, "--scene", sv.SCENE)
    autopilot.join(timeout=5.0)

    assert (code != 0, "controller (Px4MavlinkController) lost its peer" in said) == (True, True), said


def test_a_failed_start_closes_the_recording_and_stops_px4(daemon, brief_preroll, monkeypatch, tmp_path, warp_cpu):
    """A failed start still closes the recording and stops the peer.

    Given `nexus run --log` on the never-dialling PX4 stand-in, when it fails, then the `.rrd` is
    complete, holding the base body's row at the start, and the stand-in's container stopped.
    """
    from tests.recording._flight import POSITION, rows

    vehicle = sv.vehicle(tmp_path, px4=True)

    _nexus_run(monkeypatch, "--log", "--vehicle", vehicle, "--scene", sv.SCENE)

    rrds = list((tmp_path / "home" / ".cache" / "nexus" / "logs").glob("*/nexus.rrd"))
    started = [r["name"] for r in daemon.runs if r.get("detach", True)]
    assert ([rows(str(rrd), POSITION) for rrd in rrds], daemon.removed) == ([1], started)


def test_px4_peer_errors_surfaces_watch_failure_when_daemon_logs_fail(daemon, run, monkeypatch):
    """When the watcher loses daemon contact, `Px4Sitl.errors()` returns `lost_reason` and reads `console.log`
    directly without calling `container.logs()` on a potentially hung daemon.
    """
    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    loop = run()
    (peer,) = [p for p in loop.peers if getattr(p, "name", None) == "px4_sitl"]
    logs_calls = 0
    try:
        peer.log_path.write_text("ERROR [init] Unknown model none_astro_max\n")

        def broken_logs(*args, **kwargs):
            nonlocal logs_calls
            logs_calls += 1
            raise AssertionError("container.logs() must not be called once lost_reason is set")

        peer._container.logs = broken_logs
        peer._lost_reason = f"monitoring lost: Docker daemon unreachable while watching {peer.container}: daemon gone"

        lines = peer.errors()
    finally:
        loop.close()

    assert (
        logs_calls,
        any("daemon gone" in line for line in lines),
        any("Unknown model" in line for line in lines),
    ) == (0, True, True), lines


def test_px4_peer_errors_reads_container_first_and_falls_back_to_console_log(daemon, run, monkeypatch):
    """While the daemon is reachable, `Px4Sitl.errors()` reads complete container logs even if `console.log`
    only holds earlier startup lines, and falls back to `console.log` if `container.logs()` fails.
    """
    from docker.errors import DockerException

    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    loop = run()
    (peer,) = [p for p in loop.peers if getattr(p, "name", None) == "px4_sitl"]
    try:
        # Log pump flushed only startup lines so far; container logs hold the complete error line.
        peer.log_path.write_text("INFO  [px4] instance: 0\n")
        peer._container.logs = lambda *a, **kw: b"INFO  [px4] instance: 0\nERROR [init] Unknown model none_astro_max\n"
        live_lines = peer.errors()

        # If container.logs() fails while daemon contact drops, fall back to console.log.
        peer.log_path.write_text("INFO  [px4] booted\nERROR [init] bad param\n")

        def failing_logs(*args, **kwargs):
            raise DockerException("daemon unavailable")

        peer._container.logs = failing_logs
        fallback_lines = peer.errors()
    finally:
        loop.close()

    assert (live_lines, fallback_lines) == (
        ["ERROR [init] Unknown model none_astro_max"],
        ["ERROR [init] bad param"],
    )
