"""A plugin's pin for a peer it registers is a known peer pin, on a run that starts the peer or not.

Each test installs a package exporting a ``NexusPlugin`` through a ``nexus.plugins`` entry point that
registers its own peer ``radio`` by canonical name and declares pins, then builds a run with or without
requesting the peer via ``peers``. An installed entry point changes the install's table, so the build
runs in a child process and no test mutates module state.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# The package's peer class, in a module that records its import: it writes the file `imported` beside itself.
_PEER = '''
from pathlib import Path

Path(__file__).with_name("imported").touch()


class Radio:
    """A project's own peer, `radio`."""

    name, clock = "radio", "stepped"
    check_pin = staticmethod(lambda pin: pin)
    from_usd = classmethod(lambda cls, ctx, attrs: cls(ctx.pin))
    stop, alive = (lambda self: None), (lambda self: True)

    def __init__(self, pin=None):
        self.pin = pin

    def start(self) -> None:
        Path(__file__).with_name("started").write_text(self.pin.ref if self.pin else "none")
'''

# Builds the Pure Plant fixture vehicle with the stand-in controller, and prints the build's error.
_BUILD = """
import nexus_uav._src.build.launch as L
from nexus_uav._src.config import LaunchConfig
from tests.usd import sensor_vehicle as sv

launch = LaunchConfig.from_dict(
    {"vehicle": sv.vehicle(TMP), "scene": sv.SCENE, "runtime": {"device": "cpu"}, "peers": PEERS}
)
try:
    L.build_from_launch(launch, extra_components=[sv.Controller()], run_dir=TMP / "run").close()
    error = ""
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"
print(">", error)
"""


def _install(
    site: Path,
    files: dict[str, str],
    *,
    pins: dict[str, str] | None = None,
    peer_key: str = "radio",
) -> Path:
    """Install ``acme_radio`` under ``site`` with a ``NexusPlugin`` registered in ``nexus.plugins``."""
    folder = site / "acme_radio"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("")
    (folder / "peer.py").write_text(_PEER)
    (folder / "plugin.py").write_text(
        "from nexus_uav import NexusPlugin\n\n"
        "PLUGIN = NexusPlugin(\n"
        '    name="acme_radio",\n'
        '    catalog="nexus.catalog.yaml",\n'
        f'    peers={{{peer_key!r}: "acme_radio.peer:Radio"}},\n'
        f"    pins={dict(pins or {})!r},\n"
        ")\n"
    )
    for filename, text in {"nexus.catalog.yaml": "vehicles: {}\nscenes: {}\n", **files}.items():
        (folder / filename).write_text(text)
    info = site / "acme_radio-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme_radio\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text("[nexus.plugins]\nacme_radio = acme_radio.plugin:PLUGIN\n")
    return folder


def _build(
    tmp_path: Path,
    files: dict[str, str] | None = None,
    *,
    pins: dict[str, str] | None = None,
    peers: dict[str, str | bool | None] | None = None,
    peer_key: str = "radio",
) -> str:
    """Install the package under ``tmp_path``, build the run in a child process, and return the build's error."""
    site = tmp_path / "site-packages"
    _install(site, files or {}, pins=pins, peer_key=peer_key)
    env = {k: v for k, v in os.environ.items() if not (k.startswith("NEXUS_") and k.endswith("_REF"))}
    env |= {
        "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)]),
        "HOME": str(tmp_path / "home"),
        "NEXUS_INSTANCE_LOCK_DIR": str(tmp_path / "instances"),
    }
    code = f"from pathlib import Path\nTMP = Path({str(tmp_path)!r})\nPEERS = {dict(peers or {})!r}\n" + _BUILD
    r = subprocess.run([sys.executable, "-c", code], check=False, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return next(line[2:] for line in r.stdout.splitlines() if line.startswith("> "))


def test_a_plugins_pin_for_a_peer_it_registers_breaks_no_run_that_doesnt_start_it(tmp_path):
    """A plugin's pin for a peer it registers breaks no run that doesn't start that peer."""
    assert _build(tmp_path, pins={"radio": "radio@1.2"}) == ""


def test_a_run_imports_nothing_of_a_registered_peer_it_doesnt_start(tmp_path):
    """A run imports nothing of a registered peer it doesn't start."""
    _build(tmp_path, pins={"radio": "radio@1.2"})

    assert not (tmp_path / "site-packages" / "acme_radio" / "imported").exists()


def test_a_run_imports_nothing_of_a_registered_peer_it_disables(tmp_path):
    """Disabling a registered peer with ``peers={"radio": None}`` skips importing its implementation module."""
    error = _build(tmp_path, pins={"radio": "radio@1.2"}, peers={"radio": None})

    assert error == ""
    assert not (tmp_path / "site-packages" / "acme_radio" / "imported").exists()


def test_explicitly_enabling_a_registered_peer_builds_and_receives_its_pin(tmp_path):
    """Enabling a plugin-registered peer via ``peers={"radio": True}`` starts it with its pinned ref."""
    error = _build(tmp_path, pins={"radio": "radio@2.0"}, peers={"radio": True})

    assert error == ""
    assert (tmp_path / "site-packages" / "acme_radio" / "started").read_text() == "radio@2.0"


def test_a_pin_that_names_no_shipped_or_registered_peer_fails_listing_the_registered_peers(tmp_path):
    """A pin that names no shipped or registered peer fails listing the registered peers."""
    error = _build(tmp_path, pins={"radio": "radio@1.2", "nosuch": "x"})

    named = [s in error for s in ("'nosuch'", "radio", "companion", "px4_sitl", "xrce_agent")]
    assert named == [True, True, True, True, True], error


def test_a_pin_for_an_unregistered_peer_fails(tmp_path):
    """A pin naming a peer not registered by any plugin fails before any peer starts."""
    error = _build(tmp_path, pins={"radio": "radio@1.2", "old_radio": "radio@0.9"})

    assert "unknown peer 'old_radio'" in error, error


def test_turning_off_registered_peer_skips_unimportable_module(tmp_path):
    """Turning off a registered peer by canonical name never imports its peer module."""
    broken_peer = 'raise ImportError("missing optional radio extra")\n'
    error = _build(
        tmp_path,
        {"peer.py": broken_peer},
        pins={"radio": "radio@2.0"},
        peers={"radio": None},
    )
    assert error == ""
