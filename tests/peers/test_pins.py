"""Every peer resolves its pin uniformly: ``bundled (peers/<name>/pin.ref) < installed plugin
(NexusPlugin.pins / plugin catalog pins:) < project catalog (nexus.catalog.yaml pins:) <
NEXUS_<peer>_REF < command-line flags or Sim``. The run's receipt records each peer's pin and where
it came from.

The docker daemon and the network are the system boundaries. A stand-in daemon records what a run asks
of it, a git repository in the test's folder stands in for a PX4-Autopilot fork on GitHub, and every
other fetch fails at once on a cut network.
"""

import importlib.resources
import subprocess
from pathlib import Path

import pytest
import yaml
from docker.errors import NotFound

import nexus_uav._src.build.launch as L
import nexus_uav._src.peers.containers as containers
from nexus_uav._src.config import LaunchConfig
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = [pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]

# A camera on the base body, small so a frame costs little, for the tests that fly one.
CAMERA = sv.prim(
    "Cam", "NexusCameraAPI", "int nexus:width = 8\nint nexus:height = 6\nfloat nexus:rate = 25", kind="Camera"
)

FORK = "https://github.com/example/px4.git"  # the PX4 fork a pin names, which the stand-in repository answers for


class Daemon:
    """A stand-in docker daemon: every image exists, and a started container records its spec in ``runs``."""

    def __init__(self):
        self.runs: list[dict] = []
        daemon = self

        class Container:
            status = "running"

            def __init__(self, name):
                self.name = name

            def reload(self):
                pass

            def remove(self, force=False):
                self.status = "removed"

        class Images:
            def get(self, tag):
                return object()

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
                return b"" if not kwargs.get("detach", True) else Container(kwargs.get("name"))

            def get(self, name):
                raise NotFound(f"no container {name}")

            def list(self, **kwargs):
                return []

        self.images = Images()
        self.containers = Containers()

    def started(self) -> list[dict]:
        """The containers a run started and left running: a peer's, not a build's."""
        return [run for run in self.runs if run.get("detach", True)]


@pytest.fixture
def daemon(monkeypatch, tmp_path, cut_network):
    """The stand-in daemon, a home folder in the test's folder for the peers' caches, no pin variable or
    ``PX4_DIR`` from the machine, and the network cut.
    """
    d = Daemon()
    monkeypatch.setattr(containers, "client", lambda: d)
    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")
    for var in ("PX4_DIR", "NEXUS_PX4_SITL_REF", "NEXUS_XRCE_AGENT_REF", "NEXUS_COMPANION_REF"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no project catalog unless a test writes one
    cut_network()
    return d


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _checkout(folder: Path) -> str:
    """A stand-in PX4 tree with one commit at ``folder``. Returns that commit's sha."""
    folder.mkdir(parents=True)
    (folder / "Makefile").write_text("px4_sitl:\n\ttrue\n")
    _git(folder, "init", "-q")
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", "a PX4 tree")
    _git(folder, "config", "uploadpack.allowAnySHA1InWant", "true")  # a fetch by sha, as from GitHub
    return _git(folder, "rev-parse", "HEAD")


def _fork(tmp_path, monkeypatch) -> str:
    """A stand-in for the fork ``example/px4`` on GitHub: git fetches from a repository in the test's
    folder in its place. Returns the sha of its one commit.
    """
    repo = tmp_path / "fork"
    sha = _checkout(repo)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{repo}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", FORK)
    return sha


def _shipped(peer: str) -> Path:
    """The pin file the peer ships in its own folder."""
    return Path(str(importlib.resources.files(f"nexus_uav._src.peers.{peer}").joinpath("pin.ref")))


def _project(tmp_path, monkeypatch, **pins: object) -> Path:
    """A project folder with a ``nexus.catalog.yaml`` holding ``pins`` as the working folder."""
    project = tmp_path / "project"
    project.mkdir()
    doc: dict[str, object] = {"vehicles": {}, "scenes": {}}
    if pins:
        doc["pins"] = pins
    (project / "nexus.catalog.yaml").write_text(yaml.safe_dump(doc))
    monkeypatch.chdir(project)
    return project


def _run(
    tmp_path,
    body: str = "",
    *,
    px4: bool = True,
    peers: dict | None = None,
    peer_instances: list | tuple = (),
    root: str = "",
    registry=None,
) -> dict:
    """Build the Pure Plant fixture vehicle with ``preset='sitl'`` when ``px4`` (or explicit ``peer_instances``).
    Returns what the run left: its receipt as JSON, or the error the build raised.
    """
    from nexus_uav.px4 import Px4MavlinkController, Px4Sitl

    veh_path = sv.vehicle(tmp_path, body, root=root)
    launch = LaunchConfig.from_dict({"vehicle": veh_path, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    registry = registry if registry is not None else Registry()
    instances = list(peer_instances)
    if px4:
        px4_cls = (peers or {}).get("px4_sitl", Px4Sitl)
        if px4_cls is Px4Sitl:
            instances.insert(0, Px4Sitl(airframe="astro_max"))
        else:
            instances.insert(0, px4_cls())
    for name, cls in (peers or {}).items():
        if name != "px4_sitl":
            registry.add(sv.PEER_ROWS.get(name, name), cls)
    try:
        loop = L.build_from_launch(
            launch,
            preroll_timeout=10.0,
            components=registry,
            extra_components=[Px4MavlinkController()],
            peer_instances=instances,
        )
    except Exception as exc:
        return {"receipt": {}, "error": exc}
    loop.close()
    return {"receipt": loop.settings, "error": None}


def _pin(outcome: dict, peer: str) -> dict | None:
    return outcome["receipt"].get("peers", {}).get(peer)


def _px4_tree(daemon: Daemon) -> str | None:
    """The PX4 tree the run's PX4 container flies: the folder it works in."""
    started = daemon.started()
    return started[0]["working_dir"] if started else None


def test_a_px4_run_with_no_project_pin_flies_the_shipped_pin_and_records_it(daemon, tmp_path):
    """A PX4 run with no project pin file and no variable flies the PX4 peer's shipped pin, and the
    receipt records that pin and the shipped file.

    Given the stand-in daemon and the shipped pin's tree already on this machine, when a PX4 run builds
    on the bundled catalog, then PX4 flies that tree, and the receipt's PX4 pin is the shipped file's
    `repo@sha` with that file as its source.
    """
    shipped = _shipped("px4_sitl")
    ref = shipped.read_text().splitlines()[0].strip() if shipped.is_file() else "PX4/PX4-Autopilot@" + "0" * 40
    tree = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / ref.split("@", 1)[1]
    tree.mkdir(parents=True)
    (tree / "Makefile").write_text("px4_sitl:\n\ttrue\n")

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tree),
        {"ref": ref, "source": str(shipped), "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_a_projects_px4_pin_overrides_the_shipped_pin_and_the_receipt_names_it(daemon, tmp_path, monkeypatch):
    """A ``pins.px4_sitl`` entry in a project catalog overrides the shipped PX4 pin, and the receipt
    names that catalog file.

    Given a project catalog with ``pins.px4_sitl`` naming a commit of another fork, when a PX4 run
    builds, then the run fetches that commit and flies it, and the receipt records it with the project
    catalog as its source.
    """
    sha = _fork(tmp_path, monkeypatch)
    project = _project(tmp_path, monkeypatch, px4_sitl=f"example/px4@{sha}")

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / sha),
        {"ref": f"example/px4@{sha}", "source": str(project / "nexus.catalog.yaml"), "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_the_px4_variable_beats_a_projects_pin_and_the_receipt_names_it(daemon, tmp_path, monkeypatch):
    """`NEXUS_PX4_SITL_REF` set to a `repo@sha` beats a project catalog pin, and the receipt names the variable.

    Given a project catalog pinning one commit and the variable naming another, when a PX4 run builds,
    then the run fetches the variable's commit and flies it, and the receipt's source is the variable.
    """
    sha = _fork(tmp_path, monkeypatch)
    _project(tmp_path, monkeypatch, px4_sitl="example/px4@" + "c" * 40)
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", f"example/px4@{sha}")

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / sha),
        {"ref": f"example/px4@{sha}", "source": "NEXUS_PX4_SITL_REF", "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_the_px4_variable_naming_a_checkout_flies_it_and_records_its_head(daemon, tmp_path, monkeypatch):
    """`NEXUS_PX4_SITL_REF` set to a checkout's path flies that checkout with no fetch, and the receipt
    records the path, its HEAD commit and the variable.

    Given a stand-in checkout with one commit, when a PX4 run builds, then the peer flies that folder,
    and the receipt holds the path, the commit and the variable.
    """
    checkout = tmp_path / "my-px4"
    sha = _checkout(checkout)
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(checkout))

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(checkout),
        {"ref": str(checkout), "source": "NEXUS_PX4_SITL_REF", "commit": sha, "artifacts": {}},
    ), outcome["error"]


def test_a_pin_that_names_no_peer_fails_the_run_before_any_peer_starts(daemon, tmp_path, monkeypatch):
    """A catalog ``pins:`` entry that names no peer fails the run before any peer starts, naming the
    source, the unknown peer, and the peer names it accepts.

    Given a project catalog pinning `px4`, when a PX4 run builds, then it raises naming `px4`,
    `companion`, `px4_sitl` and `xrce_agent`, and no container starts.
    """
    project = _project(tmp_path, monkeypatch, px4="example/px4@" + "a" * 40)

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake})

    message = str(outcome["error"] or "")
    assert (
        [s in message for s in (str(project / "nexus.catalog.yaml"), "'px4'", "companion", "px4_sitl", "xrce_agent")],
        daemon.runs,
    ) == ([True, True, True, True, True], [])


@pytest.mark.parametrize(
    ("source", "text"),
    [("catalog", "example/px4"), ("catalog", ""), ("variable", "")],
    ids=["no-at", "empty", "empty-variable"],
)
def test_a_pin_not_in_its_peers_form_fails_the_run_naming_the_source_and_the_form(
    daemon, tmp_path, monkeypatch, source, text
):
    """A pin entry or variable not in its peer's form fails the run, naming the source and the form it
    expects.

    Given a project catalog `pins.px4_sitl` with no `@`, separately an empty one, and separately an empty
    `NEXUS_PX4_SITL_REF`, when a PX4 run builds, then it raises a `ValueError` naming the catalog or the
    variable, and `repo@sha`.
    """
    if source == "catalog":
        named = str(_project(tmp_path, monkeypatch, px4_sitl=text) / "nexus.catalog.yaml")
    else:
        monkeypatch.setenv("NEXUS_PX4_SITL_REF", text)
        named = "NEXUS_PX4_SITL_REF"

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake})

    error = outcome["error"]
    assert (isinstance(error, ValueError), named in str(error), "repo@sha" in str(error)) == (True, True, True), error


def test_a_run_that_starts_no_xrce_agent_peer_records_no_xrce_agent_pin(daemon, tmp_path):
    """A run that starts no peer of a given kind records no pin for it.

    Given a PX4 run on a vehicle that declares no `xrce_agent` peer, when it builds, then the receipt holds
    no `xrce_agent` pin.
    """
    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake})

    assert (outcome["error"], _pin(outcome, "xrce_agent")) == (None, None)


def test_a_px4_pin_naming_a_path_with_no_folder_fails_the_run_before_any_peer_starts(daemon, tmp_path, monkeypatch):
    """A PX4 pin naming a path with no folder behind it fails the run before any peer starts.

    Given `NEXUS_PX4_SITL_REF` set to a path where no folder exists, when a PX4 run builds, then it
    raises a `ValueError` naming the variable and the path, and no container starts.
    """
    missing = tmp_path / "no-such-px4"
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(missing))

    outcome = _run(tmp_path)

    error = outcome["error"]
    named = [s in str(error) for s in ("NEXUS_PX4_SITL_REF", str(missing))]
    assert (isinstance(error, ValueError), named, daemon.runs) == (True, [True, True], []), error


EMPTY_CATALOG = "vehicles: {}\nscenes: {}\n"


def test_an_installed_plugins_pin_is_the_pin_the_peer_runs(daemon, tmp_path, monkeypatch, install_package):
    """A plugin's ``NexusPlugin.pins`` entry is the pin a peer flies when no project pin or variable sets it.

    Given a plugin declaring ``pins={"px4_sitl": "example/px4@<sha>"}``, when a PX4 run with no project
    builds, then the run fetches and flies that commit, and the receipt records the plugin as its source.
    """
    sha = _fork(tmp_path, monkeypatch)
    install_package("acme_drones", catalog=None, pins={"px4_sitl": f"example/px4@{sha}"})

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / sha),
        {"ref": f"example/px4@{sha}", "source": "plugin acme_drones", "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_a_projects_pin_overrides_an_installed_plugins(daemon, tmp_path, monkeypatch, install_package):
    """A project catalog's ``pins:`` entry overrides an installed plugin's pin for the same peer.

    Given a plugin and a project each pinning `px4_sitl`, when a PX4 run in the project builds,
    then it flies the project's commit, and the receipt names the project catalog.
    """
    sha = _fork(tmp_path, monkeypatch)
    install_package(
        "acme_drones",
        {"nexus.catalog.yaml": f"vehicles: {{}}\nscenes: {{}}\npins:\n  px4_sitl: example/px4@{'c' * 40}\n"},
    )
    project = _project(tmp_path, monkeypatch, px4_sitl=f"example/px4@{sha}")

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / sha),
        {"ref": f"example/px4@{sha}", "source": str(project / "nexus.catalog.yaml"), "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_the_peer_variable_overrides_an_installed_plugins_pin(daemon, tmp_path, monkeypatch, install_package):
    """The peer's variable overrides an installed plugin's pin.

    Given a plugin pinning `px4_sitl` and `NEXUS_PX4_SITL_REF` set, when a PX4 run builds, then
    it flies the variable's commit, and the receipt names the variable.
    """
    sha = _fork(tmp_path, monkeypatch)
    install_package("acme_drones", catalog=None, pins={"px4_sitl": "example/px4@" + "c" * 40})
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", f"example/px4@{sha}")

    outcome = _run(tmp_path)

    assert (_px4_tree(daemon), _pin(outcome, "px4_sitl")) == (
        str(tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / sha),
        {"ref": f"example/px4@{sha}", "source": "NEXUS_PX4_SITL_REF", "commit": None, "artifacts": {}},
    ), outcome["error"]


def test_two_installed_plugins_that_pin_one_peer_fail_the_run_naming_it_and_both(daemon, tmp_path, install_package):
    """Two installed plugins that pin the same peer fail the run, and the message names the peer and both plugins.

    Given two plugins each pinning `px4_sitl` and no project entry or variable, when a PX4 run builds,
    then it fails and the message names `px4_sitl` and both plugins.
    """
    for name in ("acme_drones", "bravo_drones"):
        install_package(name, catalog=None, pins={"px4_sitl": "example/px4@" + "a" * 40})

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake})

    message = str(outcome["error"] or "")
    assert [s in message for s in ("px4_sitl", "acme_drones", "bravo_drones")] == [True, True, True], message


def test_an_installed_plugins_pin_that_names_no_peer_fails_the_run(daemon, tmp_path, install_package):
    """A plugin pin that names no peer fails the run, and the message names the unknown peer and accepted peers.

    Given a plugin pinning `nosuch`, when a run builds, then it fails naming `nosuch`, `companion`,
    `px4_sitl`, and `xrce_agent`, and no container starts.
    """
    install_package("acme_drones", catalog=None, pins={"nosuch": "x"})

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake})

    message = str(outcome["error"] or "")
    named = [s in message for s in ("plugin acme_drones", "'nosuch'", "companion", "px4_sitl", "xrce_agent")]
    assert (named, daemon.runs) == ([True, True, True, True, True], []), message


def test_a_peer_a_project_declares_flies_the_pin_its_plugin_ships(daemon, tmp_path, install_package):
    """A peer a project declares flies the pin its plugin ships.

    Given an installed plugin whose catalog pins its own peer `radio`, and the fixture vehicle that
    declares that peer, when a run builds, then the peer receives that pin and the receipt records it
    with the plugin catalog as its source.
    """
    package = install_package(
        "acme_radio",
        {"nexus.catalog.yaml": "vehicles: {}\nscenes: {}\npins:\n  radio: radio@1.2\n"},
    )
    peer = sv.radio()

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake}, peer_instances=[peer()])

    pin = {"ref": "radio@1.2", "source": str(package / "nexus.catalog.yaml"), "commit": None, "artifacts": {}}
    given = peer.built[0].get("pin") if peer.built else None
    given = given.model_dump() if hasattr(given, "model_dump") else given
    assert (given, _pin(outcome, "radio")) == (pin, pin), outcome["error"]


def test_a_plugins_peer_pin_not_in_the_form_its_peer_states_fails_before_any_peer_starts(
    daemon, tmp_path, install_package
):
    """A plugin's peer pin not in the form its peer states fails the run before any peer starts.

    Given an installed plugin whose pin for `radio` reads `radio`, not the `name@version` its peer states,
    when a run starts that peer, then it raises naming the source and the form, and no peer started.
    """
    install_package("acme_radio", catalog=None, pins={"radio": "radio"})
    peer = sv.radio()

    outcome = _run(tmp_path, peers={"px4_sitl": Px4Fake}, peer_instances=[peer()])

    message = str(outcome["error"] or "")
    named = [s in message for s in ("plugin acme_radio", "name@version")]
    assert (named, peer.events, daemon.runs) == ([True, True], [], []), outcome["error"]


def test_multi_artifact_pin_in_catalog_and_bundled_pin_file_populate_artifacts(tmp_path, monkeypatch):
    """Catalog ``pins:`` mappings and bundled ``pin.ref`` files populate ``PeerPin.artifacts`` cleanly."""
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers.pins import PeerPin, _parse_pin_file, resolve

    monkeypatch.delenv("NEXUS_RELAY_REF", raising=False)
    catalog_path = tmp_path / "nexus.catalog.yaml"
    catalog_path.write_text(
        "pins:\n"
        "  relay:\n"
        "    ref: https://example.invalid/main.tar.gz@aaa111\n"
        "    artifacts:\n"
        "      media_server: https://example.invalid/media.tar.gz@bbb222\n"
        "      firmware: https://example.invalid/fw.bin@ccc333\n"
    )
    source = CatalogSource(kind="project", name="project", path=catalog_path)

    pin = resolve("relay", [source])

    assert pin == PeerPin(
        ref="https://example.invalid/main.tar.gz@aaa111",
        source=str(catalog_path),
        commit=None,
        artifacts={
            "media_server": "https://example.invalid/media.tar.gz@bbb222",
            "firmware": "https://example.invalid/fw.bin@ccc333",
        },
    )

    ref, artifacts = _parse_pin_file(
        "https://example.invalid/main.tar.gz@aaa111\n"
        "track=main\n"
        "\n"
        "# secondary helper binary\n"
        "media_server = https://example.invalid/media.tar.gz@bbb222\n"
        "firmware=https://example.invalid/fw.bin@ccc333\n",
        tmp_path / "pin.ref",
    )
    assert (ref, artifacts) == (
        "https://example.invalid/main.tar.gz@aaa111",
        {
            "media_server": "https://example.invalid/media.tar.gz@bbb222",
            "firmware": "https://example.invalid/fw.bin@ccc333",
        },
    )


def test_multi_artifact_pin_env_var_overrides_catalog_pin(tmp_path, monkeypatch):
    """The peer environment variable overrides a multi-artifact catalog pin cleanly."""
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers.pins import PeerPin, resolve

    catalog_path = tmp_path / "nexus.catalog.yaml"
    catalog_path.write_text(
        "pins:\n"
        "  relay:\n"
        "    ref: https://example.invalid/main.tar.gz@aaa111\n"
        "    artifacts:\n"
        "      helper: https://example.invalid/helper.bin@bbb222\n"
    )
    source = CatalogSource(kind="project", name="project", path=catalog_path)
    monkeypatch.setenv("NEXUS_RELAY_REF", "/local/override/bin")

    pin = resolve("relay", [source])

    assert pin == PeerPin(ref="/local/override/bin", source="NEXUS_RELAY_REF", commit=None, artifacts={})


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("https://example.invalid/main.tar.gz@aaa111\nnot-a-key-value-line\n", r"pin\.ref"),
        ("https://example.invalid/main.tar.gz@aaa111\nhelper =\n", r"invalid pin entry"),
        (
            "https://example.invalid/main.tar.gz@aaa111\nhelper = a@1\nhelper = b@2\n",
            r"duplicate pin entry 'helper'",
        ),
    ],
)
def test_invalid_or_duplicate_artifact_line_in_bundled_pin_file_raises_value_error(tmp_path, body, match):
    """Malformed, empty-value, or duplicate entries after line 1 of a bundled ``pin.ref`` raise ``ValueError``."""
    from nexus_uav._src.peers.pins import _parse_pin_file

    with pytest.raises(ValueError, match=match):
        _parse_pin_file(body, tmp_path / "pin.ref")


def test_catalog_pin_loader_rejects_duplicate_yaml_keys_in_nested_artifacts(tmp_path):
    """Reading pins directly from a catalog YAML file rejects duplicate peer keys and nested ``artifacts`` keys."""
    import yaml

    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers.pins import resolve

    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "pins:\n"
        "  companion:\n"
        "    ref: https://example.invalid/main@1\n"
        "    artifacts:\n"
        "      mediamtx: https://example.invalid/a@1\n"
        "      mediamtx: https://example.invalid/b@2\n"
    )
    with pytest.raises(yaml.YAMLError, match="duplicate key 'mediamtx'"):
        resolve("companion", [CatalogSource(kind="project", name="project", path=cat)])


def test_env_var_override_still_rejects_competing_plugin_pin_owners(monkeypatch):
    """``NEXUS_<peer>_REF`` still fails when two installed plugins compete for the same peer pin."""
    from nexus_uav import sdk
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers.pins import PeerPin, resolve

    monkeypatch.setenv("NEXUS_PX4_SITL_REF", "example/px4@" + "9" * 40)
    src_a = CatalogSource(kind="plugin", name="acme_drones").with_runtime(
        pins={"px4_sitl": PeerPin(ref="example/px4@" + "a" * 40, source="plugin acme_drones")}
    )
    src_b = CatalogSource(kind="plugin", name="bravo_drones").with_runtime(
        pins={"px4_sitl": PeerPin(ref="example/px4@" + "b" * 40, source="plugin bravo_drones")}
    )

    with pytest.raises(ValueError, match=r"acme_drones.*bravo_drones"):
        sdk.resolve_pin("px4_sitl", [src_a, src_b])

    with pytest.raises(ValueError, match=r"acme_drones.*bravo_drones"):
        resolve(
            "px4_sitl",
            [src_a],
            preset_pin=("example/px4@" + "a" * 40, "preset p (plugin bravo_drones)", "plugin", "bravo_drones"),
        )

    # Same plugin owning both pin and preset ref remains valid and yields the environment override.
    resolved = resolve(
        "px4_sitl",
        [src_a],
        preset_pin=("example/px4@" + "c" * 40, "preset p (plugin acme_drones)", "plugin", "acme_drones"),
    )
    assert resolved == PeerPin(ref="example/px4@" + "9" * 40, source="NEXUS_PX4_SITL_REF")


def test_pin_and_artifact_loaders_reject_trimmed_duplicate_keys(tmp_path):
    """Trimmed-duplicate peer pin and artifact keys raise validation errors in ``Catalog``, ``PinSpec``, and ``pins.resolve``."""
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import Catalog, CatalogSource, PinSpec
    from nexus_uav._src.peers.pins import resolve

    with pytest.raises(ValidationError, match="duplicate peer pin 'px4_sitl'"):
        Catalog.from_dict({"pins": {"px4_sitl": "first", " px4_sitl": "second"}})

    with pytest.raises(ValidationError, match="duplicate pin artifact key 'mediamtx'"):
        PinSpec.model_validate(
            {
                "ref": "https://example.invalid/main@1",
                "artifacts": {"mediamtx": "https://example.invalid/a@1", "mediamtx ": "https://example.invalid/b@2"},
            }
        )

    cat_pins = tmp_path / "dup_pins.yaml"
    cat_pins.write_text("pins:\n  px4_sitl: first\n  ' px4_sitl': second\n")
    with pytest.raises(ValueError, match="duplicate peer pin 'px4_sitl'"):
        resolve("px4_sitl", [CatalogSource(kind="project", name="project", path=cat_pins)])

    cat_arts = tmp_path / "dup_arts.yaml"
    cat_arts.write_text(
        "pins:\n"
        "  companion:\n"
        "    ref: https://example.invalid/main@1\n"
        "    artifacts:\n"
        "      mediamtx: https://example.invalid/a@1\n"
        "      'mediamtx ': https://example.invalid/b@2\n"
    )
    with pytest.raises(ValueError, match="duplicate pin artifact key 'mediamtx'"):
        resolve("companion", [CatalogSource(kind="project", name="project", path=cat_arts)])

    # In-memory loaded_pins and plugin pins also reject trimmed duplicates.
    src_loaded = CatalogSource(kind="project", name="project").with_loaded_pins(
        {"px4_sitl": ({"ref": "first"}, "mem"), " px4_sitl": ({"ref": "second"}, "mem")}
    )
    with pytest.raises(ValueError, match="duplicate peer pin 'px4_sitl'"):
        resolve("px4_sitl", [src_loaded])

    src_plugin = CatalogSource(kind="plugin", name="acme").with_runtime(
        pins={"px4_sitl": "first", " px4_sitl": "second"}
    )
    with pytest.raises(ValueError, match="duplicate peer pin 'px4_sitl'"):
        resolve("px4_sitl", [src_plugin])
