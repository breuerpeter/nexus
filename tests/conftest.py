"""Shared test helpers."""

import hashlib
import http.server
import importlib
import os
import platform
import re
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import newton_usd_schemas  # noqa: F401
import pytest
import warp as wp

# Warp builds a CPU kernel for the host's own CPU, `-march=native`, and names the object file after
# the host's instruction set, so a kernel cache from one CPU model misses on another. CI's hosted
# runners are a mix of models. Setting `""` compiles for Warp's generic x86-64 CPU target, so
# cpu-pytest's cache hits whatever runner it lands on, and no machine the suite meets lacks an
# instruction the kernels use. The tests are compute-light, so the generic target costs no measurable time.
if platform.machine() == "x86_64":
    wp.config.cpu_compiler_flags = ""

# The schema plugins the tests apply, registered here, before any test module opens a stage: OpenUSD
# builds its schema registry once, on first use, and a plugin registered after that never shows in it.
# Newton's plugin backs the test that applies a Newton schema, and the stand-in project's backs the tests
# that apply `StandInAPI`.
import tests.usd.stand_in.nexus_stand_in  # noqa: F401
from nexus_uav._src.core.interfaces import Component

# Every run the suite makes starts clean unless it asks to keep the store: a peer boots on nothing an earlier
# run, of this suite or of a pilot on this machine, stored. A test's subprocess inherits it.
os.environ.setdefault("NEXUS_CLEAN", "1")

# A worker's resident memory settles near 2.8 GiB over the suite, 5.2 GiB when one worker runs it all:
# the flights keep the memory they take. One worker per logical CPU would want 56 GiB on a 20-CPU laptop.
_WORKER_MIB = 3 * 1024


def pytest_xdist_auto_num_workers(config):
    """One worker per logical CPU, and no more than the free memory holds at 3 GiB each."""
    cpus = os.cpu_count() or 1
    try:
        with open("/proc/meminfo") as f:
            available = next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return cpus
    return max(1, min(cpus, available // _WORKER_MIB))


# Warp's default device when the session starts. A test that leaves it changed makes a later test's
# kernels run on another device than its arrays, so test order would matter; the guards below fail it.
_DEVICE = str(wp.get_device())


def _left_changed() -> str | None:
    """The default device if it differs from the session's, which this puts back; else ``None``."""
    device = str(wp.get_device())
    if device == _DEVICE:
        return None
    wp.set_device(_DEVICE)
    return device


@pytest.fixture(autouse=True)
def _warp_device_guard():
    """Fail a test that leaves the Warp default device changed."""
    yield
    if left := _left_changed():
        pytest.fail(f"the test left the Warp default device on {left}, not {_DEVICE}: scope it with wp.ScopedDevice")


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """Fail a test file whose import changes the Warp default device."""
    report = yield
    if isinstance(collector, pytest.Module):
        left = _left_changed()  # put the device back even when the import failed
        if left and report.passed:  # a failed import keeps its own traceback
            report.outcome = "failed"
            report.longrepr = (
                f"{collector.path.name} sets the Warp default device to {left} at import: scope it in its tests"
            )
    return report


@pytest.fixture(autouse=True)
def _fresh_url_opener():
    """Give each test an opener that reads the proxy settings it sets.

    `urllib.request.urlopen` builds its opener on its first call and keeps that call's proxy settings for
    the whole process. A test that points the proxy at the discard port to prove it fetches nothing would
    then fail every later fetch, and an earlier fetch would let that test reach the network.
    """
    urllib.request.install_opener(None)
    yield
    urllib.request.install_opener(None)


@pytest.fixture(autouse=True)
def _cache_root_follows_home(monkeypatch):
    """Clear the variables that move nexus's cache root, so a test that moves the home folder into its own folder finds
    the root at `~/.cache/nexus` there, whatever the machine running the suite sets.
    """
    monkeypatch.delenv("NEXUS_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)


@pytest.fixture
def cut_network(monkeypatch):
    """Cut the network when called: from then on, a fetch fails at once on an unreachable proxy.

    A test fetches the hosted assets it flies before the cut, since no earlier test in its worker
    need have fetched them.
    """

    def cut():
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(var, "http://127.0.0.1:9")  # the discard port: no proxy answers
        urllib.request.install_opener(None)  # the next fetch reads the proxy

    return cut


# A `gpu` test needs a CUDA device. Without one it skips here, the one place a test skips for that. A leg
# that exists to run the tests of one marker passes `--require <marker>`, gpu-pytest `--require gpu` and a
# peer's leg `--require <peer>`, and a test carrying that marker that skips for any reason fails instead: a
# lost device, or a peer's tree the box lacks, reds the leg rather than passing it with nothing run.
_NO_CUDA = "no CUDA device"


@pytest.fixture
def no_docker(monkeypatch):
    """A docker daemon a run must not ask for: the docker client fails the test with an assertion error that says
    so. Every module that holds the client's name gets the stand-in.
    """
    import nexus_uav._src.peers.containers as containers

    def client():
        raise AssertionError("the run asked the docker daemon for a container")

    monkeypatch.setattr(containers, "client", client)


def pytest_addoption(parser):
    """Add `--require MARKER`, repeatable: fail a test carrying MARKER that skips, so a lost device reds the GPU
    leg and a missing peer tree the peer's leg.
    """
    parser.addoption(
        "--require", action="append", default=[], metavar="MARKER", help="fail a test carrying MARKER that skips"
    )


def pytest_runtest_setup(item):
    """Skip a `gpu` test on a machine with no CUDA device."""
    if item.get_closest_marker("gpu") and not wp.is_cuda_available():
        pytest.skip(_NO_CUDA)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Fail a test carrying a `--require` marker that skips, and a test with no `gpu` marker that skips for CUDA."""
    report = yield
    if not report.skipped or hasattr(report, "wasxfail"):
        return report
    reason = report.longrepr[2].removeprefix("Skipped: ") if isinstance(report.longrepr, tuple) else ""
    required = [marker for marker in item.config.getoption("require") if item.get_closest_marker(marker)]
    if required:
        report.outcome = "failed"
        report.longrepr = f"a {required[0]} test skipped under --require {required[0]}: {reason}"
    elif not item.get_closest_marker("gpu") and "CUDA" in reason:
        report.outcome = "failed"
        report.longrepr = f"skipped for CUDA ({reason}): mark the test gpu, and the suite skips it without a device"
    return report


@pytest.fixture
def install_package(tmp_path, monkeypatch):
    """Install a plugin package beside the framework when called, the way an installer lays one out:
    its folder, a ``plugin.py`` exporting a :class:`~nexus_uav.NexusPlugin`, and a ``.dist-info``
    with a ``nexus.plugins`` entry point, on a site folder the test puts on ``sys.path``.
    """
    from nexus_uav._src.core.plugins import clear_plugin_cache

    site = tmp_path / "site-packages"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))

    def install(
        name: str,
        files: dict[str, str] | None = None,
        *,
        entry: str | None = None,
        distribution: str | None = None,
        plugin_name: str | None = None,
        catalog: str | None = "nexus.catalog.yaml",
        pins: dict | None = None,
        components: dict | None = None,
        peers: dict | None = None,
        sinks: dict | None = None,
        presets: dict | None = None,
        auth: str | dict[str, str] | None = None,
        plugin_code: str | None = None,
    ) -> Path:
        folder = site / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "__init__.py").write_text("")
        for filename, text in (files or {}).items():
            target = folder / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        distribution = distribution or name
        resolved_plugin_name = plugin_name or distribution
        if plugin_code is not None:
            (folder / "plugin.py").write_text(plugin_code)
        elif "plugin.py" not in (files or {}):
            fields = [f"name={resolved_plugin_name!r}"]
            if catalog is not None:
                fields.append(f"catalog={catalog!r}")
            if pins is not None:
                fields.append(f"pins={pins!r}")
            if components is not None:
                fields.append(f"components={components!r}")
            if peers is not None:
                fields.append(f"peers={peers!r}")
            if sinks is not None:
                fields.append(f"sinks={sinks!r}")
            if presets is not None:
                fields.append(f"presets={presets!r}")
            if auth is not None:
                fields.append(f"auth={auth!r}")
            (folder / "plugin.py").write_text(
                f"from nexus_uav import NexusPlugin\n\nPLUGIN = NexusPlugin({', '.join(fields)})\n"
            )
        info = site / f"{distribution.replace('-', '_')}-0.1.dist-info"
        info.mkdir(exist_ok=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 0.1\n")
        (info / "entry_points.txt").write_text(f"[nexus.plugins]\n{entry or name} = {name}.plugin:PLUGIN\n")
        for mod in [m for m in list(sys.modules) if m == name or m.startswith(f"{name}.")]:
            monkeypatch.delitem(sys.modules, mod, raising=False)
        importlib.invalidate_caches()
        clear_plugin_cache()
        return folder

    yield install
    clear_plugin_cache()


@pytest.fixture
def no_aws(tmp_path, monkeypatch):
    """Drop every Amazon Web Services (AWS) setting and the user's AWS files, the instance metadata lookup and every
    executable on PATH, so no credential and no `aws` tool reaches a fetch.
    """
    for key in [k for k in os.environ if k.startswith("AWS_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))


@pytest.fixture
def bucket(monkeypatch, no_aws):
    """A stand-in S3 endpoint on localhost that serves the objects put in the returned dict, keyed
    ``<bucket>/<key>``, with test credentials in the environment and no `aws` tool on PATH.
    """
    objects: dict[str, bytes] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self._reply(body=False)

        def do_GET(self):
            self._reply(body=True)

        def _reply(self, body):
            data = objects.get(self.path.split("?", 1)[0].lstrip("/"))
            if data is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", f'"{hashlib.md5(data).hexdigest()}"')
            self.send_header("Last-Modified", "Wed, 01 Jan 2025 00:00:00 GMT")
            self.end_headers()
            if body:
                self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    yield objects
    server.shutdown()
    server.server_close()


@pytest.fixture
def warp_cpu():
    """Run the test with ``cpu`` as the Warp default device, and put the default back after it."""
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture
def torchscript_policy(tmp_path):
    """Write a small TorchScript policy, ``obs[obs_dim] -> action[4]`` in [-1, 1], under ``tmp_path``.

    A stand-in for an exported ``policy.pt``: the same interface the goto_policy example deploys,
    with fixed random weights, so a test can fly it without training one.
    """
    torch = pytest.importorskip("torch")

    def _write(obs_dim: int = 16, name: str = "policy.pt") -> str:
        torch.manual_seed(0)
        net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 64), torch.nn.Tanh(), torch.nn.Linear(64, 4), torch.nn.Tanh()
        )
        path = tmp_path / name
        torch.jit.script(net).save(str(path))
        return str(path)

    return _write


@pytest.fixture(scope="session")
def rrd_entities():
    """Read the entity paths a written ``.rrd`` carries, through the bundled command-line tool.

    rerun 0.34 dropped the local dataframe API, ``rerun.recording.load_recording``; reading an rrd
    now needs the catalog server + the optional datafusion dep. The version-matched command-line
    tool still prints per-chunk entity paths, so tests parse those.
    """

    def _entities(path: str) -> list[str]:
        out = subprocess.run(
            [sys.executable, "-m", "rerun", "rrd", "print", path], capture_output=True, text=True, check=True
        ).stdout
        return sorted(set(re.findall(r" - (/\S*) - data columns:", out)))

    return _entities


@pytest.fixture(scope="session")
def rrd_rows():
    """Read the rows a written ``.rrd`` holds, through Rerun's reader.

    One entry per chunk: its entity path, its static flag, and its component columns by name,
    each an Arrow array with one value per row.
    """

    def _rows(path: str) -> list[tuple[str, bool, dict]]:
        from rerun.experimental import RrdReader

        rows = []
        for chunk in RrdReader(path).stream():
            batch = chunk.to_record_batch()
            columns = {name: batch.column(name) for name in batch.schema.names if ":" in name}
            rows.append((chunk.entity_path, chunk.is_static, columns))
        return rows

    return _rows


class Layout:
    """The layout a recording stores: its views and containers, each by its display name."""

    def __init__(self, nodes: dict[str, dict]):
        self._nodes = nodes

    def _path(self, name: str) -> str:
        (path,) = [p for p, node in self._nodes.items() if node.get("display_name") == [name]]
        return path

    def view(self, name: str) -> dict:
        """The view named ``name``: its origin, its content rules, the entity its eye tracks and, by
        column kind, whether its log columns show.
        """
        path = self._path(name)
        columns = self._nodes.get(f"{path}/TextLogColumns", {}).get("text_log_columns", [])
        return {
            "origin": _rooted(self._nodes[path]["space_origin"][0]),
            "contents": self._nodes.get(f"{path}/ViewContents", {}).get("query", []),
            "eye": self._nodes.get(f"{path}/EyeControls3D", {}).get("tracking_entity", [None])[0],
            "columns": {column["kind"]: column["visible"] for column in columns},
        }

    def hidden(self, name: str) -> set[str]:
        """The paths the view named ``name`` leaves out by a rule of its own, each as the rule states it."""
        return {rule[1:].strip() for rule in self.view(name)["contents"] if rule.startswith("-")}

    def shows(self, name: str, entity: str) -> bool:
        """Whether the view named ``name`` takes in ``entity``, by Rerun's rule for a view's contents:
        the longest rule that matches the entity decides, and a rule ending in ``/**`` matches a subtree.
        """
        view = self.view(name)
        verdict, length = False, -1
        for rule in view["contents"]:
            path = rule.lstrip("+- ").replace("$origin", view["origin"].rstrip("/"))
            base = _rooted(path.removesuffix("/**"))
            subtree = path.endswith("/**") and (base == "/" or entity.startswith(f"{base}/"))
            if (entity == base or subtree) and len(base) > length:
                verdict, length = not rule.startswith("-"), len(base)
        return verdict

    def origins(self, name: str) -> list[str]:
        """The origin of every view at or under the tab named ``name``."""

        def walk(path: str) -> list[str]:
            node = self._nodes[path]
            if "space_origin" in node:
                return [_rooted(node["space_origin"][0])]
            return [origin for child in node.get("contents", []) for origin in walk(f"/{child}")]

        return walk(self._path(name))


def _rooted(path: str) -> str:
    """``path`` with one leading slash and no trailing one: the one form the tests compare."""
    return "/" + path.strip("/")


@pytest.fixture(scope="session")
def rrd_layout():
    """Read the layout a written ``.rrd`` stores, the last one its run sent, through Rerun's reader."""

    def _layout(path: str) -> Layout:
        import pyarrow as pa
        from rerun.experimental import RrdReader

        reader = RrdReader(path)
        sent = []  # one entry per stored layout: when the run sent it, and its nodes
        for store in reader.blueprints():
            nodes: dict[str, dict] = {}
            at = 0
            for chunk in reader.stream(store=store):
                batch = chunk.to_record_batch()
                if "log_time" in batch.schema.names:
                    at = max(at, *batch.column("log_time").cast(pa.int64()).to_pylist())
                node = nodes.setdefault(chunk.entity_path, {})
                for name in batch.schema.names:
                    if ":" in name:
                        node[name.split(":", 1)[1]] = batch.column(name).to_pylist()[-1]
            sent.append((at, nodes))
        return Layout(max(sent, key=lambda entry: entry[0])[1])

    return _layout


# The ticks the recorded flight steps: 0.4 s of sim time at 0.004 s a tick.
FLIGHT_TICKS = 100

# The sensors the recorded flight adds to the shipped camera vehicle, all on its base body: two
# cameras of one class, `A` and `B`, and a thermal camera, `Ir`. The run names each after its prim,
# in lower case.
FLIGHT_SENSORS = """\
over "astro_max"
{
    over "Geometry"
    {
        over "body_frd"
        {
            def Camera "A" (
                prepend apiSchemas = ["NexusCameraAPI"]
            )
            {
                int nexus:width = 64
                int nexus:height = 48
                float nexus:rate = 25
            }

            def Camera "B" (
                prepend apiSchemas = ["NexusCameraAPI"]
            )
            {
                int nexus:width = 64
                int nexus:height = 48
                float nexus:rate = 25
            }

            def Camera "Ir" (
                prepend apiSchemas = ["NexusThermalCameraAPI"]
            )
            {
                int nexus:width = 64
                int nexus:height = 48
                float nexus:rate = 25
            }
        }
    }
}
"""


class StandInReference:
    """A planned path through a mission's waypoints: what a tracking controller's planner returns."""

    duration = 1.0

    def __init__(self, waypoints):
        self._waypoints = [tuple(float(v) for v in w) for w in waypoints]
        self._start = (0.0, 0.0, 0.0)

    def set_start(self, position) -> None:
        self._start = tuple(float(v) for v in position)

    def reference_path(self) -> list[tuple[float, float, float]]:
        return [self._start, *self._waypoints]


class StandInController(Component):
    """A controller named `standin` that commands nothing, its controls all zero, reads a planned
    reference as its setpoint and logs one row of its own, `horizon`, each tick through the logger the
    loop hands it.
    """

    role = "controller"
    name = "standin"

    def __init__(self):
        from nexus_uav._src.core.schema import ReferenceTrajectory
        from nexus_uav._src.core.signals import Signal

        self._logger = None
        self.setpoint = Signal("setpoint", ReferenceTrajectory)
        self.controls = Signal("controls", wp.float32, shape=(1, 16))  # every channel off: the vehicle rests

    def connect(self, links) -> None:
        pass

    def close(self) -> None:
        pass

    def set_logger(self, logger) -> None:
        self._logger = logger

    def _act(self, tick) -> None:
        if self._logger is not None:
            self._logger.log_strip("horizon", [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]], color=(255, 140, 0))

    def stages(self):
        from nexus_uav._src.core.interfaces import Stage

        return [Stage("act", "host", self._act, reads=(self.setpoint,), writes=(self.controls,))]


def sim_from_loop(loop, *, guidance=None, wait_timeout: float = 30.0):
    """Test-only helper: wrap a hand-constructed or stub ``Loop`` in a ``Sim`` without ``Sim._from_loop``."""
    import nexus_uav as nx
    from nexus_uav._src.core.outcome import register_active_sim
    from nexus_uav._src.recording import Recorder

    class _LoopSim(nx.Sim):
        def __init__(self) -> None:
            super().__init__("quad", scene="empty", wait_timeout=wait_timeout)
            self._preset_loop = loop
            if guidance is not None:
                self._preset_loop.guidances.append(guidance)

        def __enter__(self) -> nx.Sim:
            self._orch = self._preset_loop
            if self._orch.recorder is None:
                self._orch.recorder = Recorder()
            if getattr(self._orch, "sink", None) is not None:
                register_active_sim(self, self._orch)
            return self

    return _LoopSim()


def fly_recorded(
    tmp,
    vehicle: str,
    *,
    scene: str = "empty",
    layer: str | None = None,
    ticks: int = FLIGHT_TICKS,
    render=None,
    debug=False,
):
    """Fly ``vehicle`` on the Warp CPU backend with recording on, and return the path of its ``.rrd``.

    The run flies a :class:`StandInController` under a guidance that plans a two-waypoint mission, over
    the passthrough estimator's estimate, with a ``Recorder`` attached and the render stage sent to its fake, or to ``render``, in ``scene``, a catalog
    name or a path. ``layer`` is an override layer's text. The home folder is ``tmp`` for the run, so the recording lands there.
    """
    import nexus_uav as nx
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.guidance import TrackingGuidance
    from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    layer_path = None
    if layer is not None:
        layer_path = tmp / "layer.usda"
        layer_path.write_text(f"#usda 1.0\n\n{layer}")
    with pytest.MonkeyPatch.context() as patch, wp.ScopedDevice("cpu"):
        patch.setenv("HOME", str(tmp))
        controller = StandInController()
        guidance = TrackingGuidance(planner=StandInReference)
        with nx.Sim(
            vehicle,
            scene=scene,
            layer=layer_path,
            device="cpu",
            log=True,
            debug=debug,
            max_steps=ticks,
            components=[GroundTruthEstimator(), guidance, controller],
            registry=Registry({"ovrtx": render or RenderStageFake}),
        ) as sim:
            guidance.set_mission([(1.0, 0.0, 2.0), (2.0, 0.0, 2.0)])
            sim.run()
            return sim.artifacts()["rrd"]


@pytest.fixture(scope="session")
def recorded_flight(tmp_path_factory) -> str:
    """The ``.rrd`` of one recorded flight of the shipped camera vehicle, `astro_max_fpv`, flown once
    for the session.

    The vehicle has mesh shapes, four rotor joints, an Inertial Measurement Unit (IMU) and the camera
    `FpvCam`, and the scene a ground plane. The flight adds ``FLIGHT_SENSORS`` and runs
    ``FLIGHT_TICKS`` ticks, as :func:`fly_recorded` flies it.
    """
    pytest.importorskip("rerun")
    pytest.importorskip("newton")
    return fly_recorded(tmp_path_factory.mktemp("flight"), "astro_max_fpv", layer=FLIGHT_SENSORS)
