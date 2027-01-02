"""``nexus`` command-line tool parsing/validation: the command surface only, no run starts."""

import importlib
from pathlib import Path

import pytest

cli = importlib.import_module("nexus_uav._src.cli.main")

# A minimal Pure Plant vehicle with no cameras or peers.
PLAIN_USD = (
    '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n'
    'def Xform "vehicle"\n{\n    def Xform "body"\n    {\n'
    '        def Sphere "Imu" (\n            prepend apiSchemas = ["NexusImuAPI"]\n        )\n'
    "        {\n            double radius = 0.01\n            float nexus:accNoise = 0.02\n        }\n"
    "    }\n}\n"
)


def test_log_and_view_are_exclusive(monkeypatch):
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--log", "--view"])
    with pytest.raises(SystemExit):
        cli.main()


def test_script_is_no_subcommand(monkeypatch, tmp_path):
    """`script` is no subcommand: `nexus script foo.py` exits with a usage error.

    `DOCKER_HOST` points nowhere so that no container can start if the tool still tries.
    """
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    monkeypatch.setattr("sys.argv", ["nexus", "script", "foo.py"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2  # argparse's usage error


def test_help_names_no_script_subcommand(monkeypatch, capsys):
    """`script` is no subcommand: `nexus --help` names no `script`."""
    monkeypatch.setattr("sys.argv", ["nexus", "--help"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "script" not in capsys.readouterr().out


def test_control_is_no_flag_of_the_command_line_tool(monkeypatch, tmp_path, capsys):
    """The command-line tool takes no `--control` flag.

    Given `nexus run --control px4-sitl`, when it parses, then it exits non-zero with argparse's
    unrecognized-argument error. The vehicle names a file that doesn't exist and `DOCKER_HOST` points
    nowhere, so no run can start if the tool still takes the flag.
    """
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    missing = tmp_path / "missing.usda"
    monkeypatch.setattr(
        "sys.argv", ["nexus", "run", "--control", "px4-sitl", "--vehicle", str(missing), "--scene", "empty"]
    )
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert (e.value.code, "unrecognized arguments: --control" in capsys.readouterr().err) == (2, True)


def test_nexus_run_rejects_stream(monkeypatch, tmp_path, capsys):
    """The `nexus run` command rejects `--stream`: a camera's feed has nowhere to publish until a vehicle
    declares a companion.

    Given `nexus run --stream`, when it parses, then it exits with argparse's unrecognized-argument
    error. The vehicle names a file that doesn't exist and `DOCKER_HOST` points nowhere, so no run can
    start if the tool still takes the flag.
    """
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    missing = tmp_path / "missing.usda"
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--stream", "--vehicle", str(missing), "--scene", "empty"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert (e.value.code, "unrecognized arguments: --stream" in capsys.readouterr().err) == (2, True)


def _said_when_run(monkeypatch, capsys, tmp_path, *argv):
    """Whether `nexus run *argv` fails, and what it says when it stops, offline and with no Docker daemon.

    An empty asset cache and a dead proxy keep the run from fetching an asset, and `DOCKER_HOST`
    points nowhere, so no peer can start if the tool still launches the run.
    """
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    for proxy in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(proxy, "http://127.0.0.1:9")  # the discard port: no proxy answers
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    monkeypatch.setattr("sys.argv", ["nexus", "run", *argv])
    with pytest.raises(BaseException) as e:
        cli.main()
    code = e.value.code if isinstance(e.value, SystemExit) else 1  # an uncaught exception exits 1
    return code not in (0, None), str(e.value) + capsys.readouterr().err


def test_a_run_that_names_no_vehicle_fails_before_it_starts(monkeypatch, capsys, tmp_path):
    """A command-line run that names no vehicle fails before it starts, and the error says to name one.

    Given the bundled catalog, when `nexus run --scene empty` names no `--vehicle`, then it exits
    non-zero with an error that names `--vehicle`, and no peer starts.
    """
    failed, said = _said_when_run(monkeypatch, capsys, tmp_path, "--scene", "empty")
    assert (failed, "--vehicle" in said) == (True, True)


def test_a_run_that_names_no_scene_fails_before_it_starts(monkeypatch, capsys, tmp_path):
    """A command-line run that names no scene fails before it starts, and the error says to name one.

    Given the bundled catalog, when `nexus run --vehicle astro_max_base` names no `--scene`, then it
    exits non-zero with an error that names `--scene`, and no peer starts.
    """
    failed, said = _said_when_run(monkeypatch, capsys, tmp_path, "--vehicle", "astro_max_base")
    assert (failed, "--scene" in said) == (True, True)


def test_a_run_on_a_catalog_with_a_defaults_block_fails_and_says_to_name_the_vehicle_and_scene(
    monkeypatch, capsys, tmp_path
):
    """A project catalog with a `defaults` block fails to load, and the error names the removal and
    says to name the vehicle and scene on the run.

    Given a `nexus.catalog.yaml` with `defaults: { vehicle: my_quad }`, when a run that names its
    vehicle and scene loads it, then it fails with an error that names `defaults` as removed and
    points at `--vehicle` and `--scene`.
    """
    catalog = tmp_path / "nexus.catalog.yaml"
    catalog.write_text(
        'vehicles:\n  my_quad:\n    usd: { url: "file:///my_quad.usda", sha256: abc }\ndefaults: { vehicle: my_quad }\n'
    )
    argv = ("--catalog", str(catalog), "--vehicle", "astro_max_base", "--scene", "empty")
    failed, said = _said_when_run(monkeypatch, capsys, tmp_path, *argv)
    assert (failed, [w in said for w in ("defaults", "remov", "--vehicle", "--scene")]) == (True, [True] * 4)


def test_a_run_told_its_catalog_flies_the_vehicles_of_that_file(monkeypatch, capsys, tmp_path):
    """`nexus run --catalog <file>` and `Sim(..., catalog=<file>)` fly the vehicles of that file
    beside the bundled ones.

    Given a catalog file outside the working directory that lists a vehicle at a local Universal Scene
    Description (USD) path, when the command line parses `--catalog <file>`, and when `Sim` takes
    `catalog=<file>`, then the vehicle resolves from that file in both: each run goes on to fetch the
    vehicle's file that the catalog lists, which stops it, since the entry's hash is a stand-in.
    """
    from nexus_uav import Sim

    usd = tmp_path / "assets" / "project_vehicle.usda"
    usd.parent.mkdir()
    usd.write_text(PLAIN_USD)
    catalog = tmp_path / "elsewhere" / "project.yaml"
    catalog.parent.mkdir()
    catalog.write_text(f'vehicles:\n  project_vehicle:\n    usd: {{ url: "file://{usd}", sha256: "0" }}\n')
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    argv = ("--catalog", str(catalog), "--vehicle", "project_vehicle", "--scene", "empty")
    _, by_cli = _said_when_run(monkeypatch, capsys, tmp_path, *argv)
    with pytest.raises(BaseException) as by_sim:
        with Sim("project_vehicle", scene="empty", catalog=str(catalog), device="cpu"):
            pass

    assert (usd.name in by_cli, usd.name in str(by_sim.value)) == (True, True)


# --- the override layer, and the PX4 flags that go -------------------------------------------------


class _Daemon:
    """A stand-in docker daemon that records each container run and holds no image to build."""

    def __init__(self):
        from docker.errors import NotFound

        self.runs: list[dict] = []
        daemon = self

        class _Container:
            def start(self):
                pass

            def wait(self, **kwargs):
                return {"StatusCode": 0}

            def logs(self, **kwargs):
                return b""

            def remove(self, force=False):
                pass

        class Images:
            def get(self, tag):
                return object()

        class Containers:
            def create(self, image, **kwargs):
                daemon.runs.append({"image": image, **kwargs})
                return _Container()

            def run(self, image, **kwargs):
                daemon.runs.append({"image": image, **kwargs})
                return b"" if not kwargs.get("detach", True) else _Container()

            def get(self, name):
                raise NotFound(name)

            def list(self, **kwargs):
                return []

        self.images = Images()
        self.containers = Containers()


@pytest.mark.xdist_group("px4_ports")  # binds or dials PX4's ports, with the other tests that do
def test_the_command_line_takes_the_layer(monkeypatch, tmp_path, warp_cpu):
    """The command line takes ``--layer`` and composes it identically to ``Sim(layer=...)``."""
    from pxr import Usd

    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav._src.api.sim import Sim

    seen_acc_noise: list[float] = []
    real_resolve = launch_mod.resolve_vehicle_usd

    def _capture(launch, catalog=None, *, cache_dir=None):
        _vusd, resolved = real_resolve(launch, catalog, cache_dir=cache_dir)
        stage = Usd.Stage.Open(resolved.vehicle_usd_path)
        seen_acc_noise.append(float(stage.GetPrimAtPath("/vehicle/body/Imu").GetAttribute("nexus:accNoise").Get()))
        raise RuntimeError("stop after layer check")

    monkeypatch.setattr(launch_mod, "resolve_vehicle_usd", _capture)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    vehicle = tmp_path / "vehicle.usda"
    vehicle.write_text(PLAIN_USD)
    layer = tmp_path / "override.usda"
    layer.write_text(
        '#usda 1.0\n\nover "vehicle"\n{\n    over "body"\n    {\n'
        '        over "Imu"\n        {\n            float nexus:accNoise = 0.25\n        }\n    }\n}\n'
    )

    argv = ["nexus", "run", "--vehicle", str(vehicle), "--scene", "empty", "--device", "cpu", "--layer", str(layer)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(RuntimeError, match="stop after layer check"):
        cli.main()
    with pytest.raises(RuntimeError, match="stop after layer check"):
        with Sim(str(vehicle), scene="empty", device="cpu", layer=str(layer)):
            pass

    assert seen_acc_noise == [pytest.approx(0.25), pytest.approx(0.25)]


def test_the_px4_flags_are_gone(monkeypatch, tmp_path, capsys):
    """Neither the command line nor `Sim` takes a PX4 flag.

    Given `nexus run` with `--px4 external` or `--px4-instance 1`, when it parses, then it exits with
    argparse's unrecognized-argument error; and `Sim(px4=…)` or `Sim(px4_instance=…)` raises
    `TypeError`. The vehicle names a file that doesn't exist and `DOCKER_HOST` points nowhere, so no
    run can start if the tool still takes a flag.
    """
    from nexus_uav._src.api.sim import Sim

    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    missing = str(tmp_path / "missing.usda")

    def rejected(*flag) -> bool:
        monkeypatch.setattr("sys.argv", ["nexus", "run", *flag, "--vehicle", missing, "--scene", "empty"])
        try:
            cli.main()
            return False
        except SystemExit as e:
            return e.code == 2 and f"unrecognized arguments: {flag[0]}" in capsys.readouterr().err
        except BaseException:
            return False

    def refused(**kwargs) -> bool:
        try:
            Sim("astro_max_base", scene="empty", **kwargs)
            return False
        except TypeError:
            return True

    flags = (rejected("--px4", "external"), rejected("--px4-instance", "1"))
    kwargs = (refused(px4="external"), refused(px4_instance=1))
    assert (flags, kwargs) == ((True, True), (True, True))


@pytest.mark.xdist_group("px4_ports")
def test_cli_run_handles_preset_validation_errors_without_traceback(monkeypatch, tmp_path):
    """Preset controller and restricted peer keyword errors exit through ``SystemExit`` with a ``nexus:`` message."""
    import nexus_uav._src.peers.containers as containers
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")
    monkeypatch.setattr(containers, "client", lambda: _Daemon())

    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  bad_ctrl:\n"
        "    controllers: [UnknownControllerAPI]\n"
        "  bad_kwarg:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          backend: native\n"
        "  bad_pin:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl: not-a-pin\n"
        "  bad_bridge_port:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      serial_bridge:\n"
        "        kwargs:\n"
        "          port: 70000\n"
        "  bad_app_net:\n"
        "    controllers: [px4]\n"
        "    runtime:\n"
        "      rtf: 1.0\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        "          image: alpine:latest\n"
        "          network: bridge\n"
        "  bad_px4_params:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: astro_max\n"
        "          params:\n"
        "            - { SYS_AUTOSTART: 4001 }\n"
        "  bad_px4_slots:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: astro_max\n"
        "          serial_slots:\n"
        "            - 123\n"
        "  bad_px4_camel:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: astro_max\n"
        "          serialSlots: ['Radio=0:noforward']\n"
        "  bad_px4_unknown:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: astro_max\n"
        "          bogus_opt: 1\n"
        "  bad_app_mount:\n"
        "    controllers: [px4]\n"
        "    runtime:\n"
        "      rtf: 1.0\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        "          image: alpine:latest\n"
        "          mount_run_dir: 'false'\n"
    )

    for preset_name, needle in (
        ("bad_ctrl", "UnknownControllerAPI"),
        ("bad_kwarg", "backend"),
        ("bad_pin", "not-a-pin"),
        ("bad_bridge_port", "70000"),
        ("bad_app_net", "bridge"),
        ("bad_px4_params", "SYS_AUTOSTART"),
        ("bad_px4_slots", "123"),
        ("bad_px4_camel", "serialSlots"),
        ("bad_px4_unknown", "bogus_opt"),
        ("bad_app_mount", "mount_run_dir"),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(cat),
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    preset_name,
                    "--device",
                    "cpu",
                ]
            )
        msg = str(exc_info.value.code)
        assert msg.startswith("nexus: "), msg
        assert needle in msg, msg

    # Top-level catalog pins (outside preset.peers) also exit cleanly through CatalogValueError without a traceback.
    bad_pin_cat = tmp_path / "bad_pins.catalog.yaml"
    bad_pin_cat.write_text("pins:\n  px4_sitl: not-a-pin\n")
    with pytest.raises(SystemExit) as cat_pin_exc:
        cli.main(
            [
                "run",
                "--catalog",
                str(bad_pin_cat),
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--preset",
                "px4_sitl",
                "--device",
                "cpu",
            ]
        )
    cat_pin_msg = str(cat_pin_exc.value.code)
    assert cat_pin_msg.startswith("nexus: ") and "not-a-pin" in cat_pin_msg, cat_pin_msg


def test_cli_run_handles_plugin_pin_vs_plugin_preset_collision_without_traceback(monkeypatch, tmp_path):
    """A plugin pin colliding with another plugin's preset ref exits cleanly with a ``nexus:`` message."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh = tmp_path / "vehicle.usda"
    veh.write_text(PLAIN_USD)
    fake_plugins = (
        LoadedPlugin(
            plugin=NexusPlugin(
                name="plugin_a",
                pins={"px4_sitl": "acme/a@1111111111111111111111111111111111111111"},
            ),
            entry_name="plugin_a",
            distribution="plugin-a",
            module_dir=tmp_path,
        ),
        LoadedPlugin(
            plugin=NexusPlugin(
                name="plugin_b",
                presets={
                    "b_preset": {
                        "controllers": ["px4"],
                        "peers": {"px4_sitl": {"ref": "acme/b_preset@3333333333333333333333333333333333333333"}},
                    }
                },
            ),
            entry_name="plugin_b",
            distribution="plugin-b",
            module_dir=tmp_path,
        ),
    )
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: fake_plugins)
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: fake_plugins)
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: fake_plugins)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "run",
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--preset",
                "b_preset",
                "--device",
                "cpu",
            ]
        )
    msg = str(exc_info.value.code)
    assert msg.startswith("nexus: "), msg
    assert "plugin_a" in msg and "plugin_b" in msg, msg


def test_cli_run_handles_plugin_collisions_and_missing_layer_without_traceback(monkeypatch, tmp_path):
    """Plugin alias/name/registry collisions and missing ``--layer`` files exit cleanly with ``nexus:`` messages."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")

    veh = tmp_path / "vehicle.usda"
    veh.write_text(PLAIN_USD)

    # 1) Missing local --layer file exits via CatalogFileNotFoundError (no traceback).
    with pytest.raises(SystemExit) as missing_exc:
        cli.main(
            [
                "run",
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--layer",
                str(tmp_path / "missing.usda"),
                "--device",
                "cpu",
            ]
        )
    missing_msg = str(missing_exc.value.code)
    assert missing_msg.startswith("nexus: ") and "missing.usda" in missing_msg, missing_msg

    # 2) Peer key collision: plugin_a and plugin_b both register px4_sitl.
    peer_plugins = (
        LoadedPlugin(
            plugin=NexusPlugin(name="plugin_a", peers={"px4_sitl": "nexus_uav._src.peers.px4_sitl.runner:Px4Sitl"}),
            entry_name="plugin_a",
            distribution="plugin-a",
            module_dir=tmp_path,
        ),
        LoadedPlugin(
            plugin=NexusPlugin(name="plugin_b", peers={"px4_sitl": "nexus_uav._src.peers.px4_sitl.runner:Px4Sitl"}),
            entry_name="plugin_b",
            distribution="plugin-b",
            module_dir=tmp_path,
        ),
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: peer_plugins)
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: peer_plugins)
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: peer_plugins)
    with pytest.raises(SystemExit) as peer_exc:
        cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--preset", "px4_sitl", "--device", "cpu"])
    peer_msg = str(peer_exc.value.code)
    assert peer_msg.startswith("nexus: ") and "plugin_a" in peer_msg and "plugin_b" in peer_msg, peer_msg

    # 2b) Cross-namespace collision on peer key 'px4_sitl' across components and peers.
    cross_ns_plugins = (
        LoadedPlugin(
            plugin=NexusPlugin(
                name="plugin_comp", components={"px4_sitl": "nexus_uav._src.peers.px4_sitl.runner:Px4Sitl"}
            ),
            entry_name="plugin_comp",
            distribution="plugin-comp",
            module_dir=tmp_path,
        ),
        LoadedPlugin(
            plugin=NexusPlugin(name="plugin_peer", peers={"px4_sitl": "nexus_uav._src.peers.px4_sitl.runner:Px4Sitl"}),
            entry_name="plugin_peer",
            distribution="plugin-peer",
            module_dir=tmp_path,
        ),
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: cross_ns_plugins)
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: cross_ns_plugins)
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: cross_ns_plugins)
    with pytest.raises(SystemExit) as cross_exc:
        cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--preset", "px4_sitl", "--device", "cpu"])
    cross_msg = str(cross_exc.value.code)
    assert cross_msg.startswith("nexus: ") and "plugin_comp" in cross_msg and "plugin_peer" in cross_msg, cross_msg

    # 3) Merged plugin registry collision on a component key.
    comp_plugins = (
        LoadedPlugin(
            plugin=NexusPlugin(name="comp_a", components={"NexusImuAPI": "nexus_uav._src.vehicle.sensors:ImuSensor"}),
            entry_name="comp_a",
            distribution="comp-a",
            module_dir=tmp_path,
        ),
        LoadedPlugin(
            plugin=NexusPlugin(name="comp_b", components={"NexusImuAPI": "nexus_uav._src.vehicle.sensors:ImuSensor"}),
            entry_name="comp_b",
            distribution="comp-b",
            module_dir=tmp_path,
        ),
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: comp_plugins)
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: comp_plugins)
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: comp_plugins)
    with pytest.raises(SystemExit) as comp_exc:
        cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
    comp_msg = str(comp_exc.value.code)
    assert comp_msg.startswith("nexus: ") and "NexusImuAPI" in comp_msg, comp_msg

    # 4) Duplicate plugin names during entry-point discovery.
    class _FakeEP:
        def __init__(self, name: str, dist: str) -> None:
            self.name = name
            self.value = f"{dist}:PLUGIN"
            self.module = dist
            self.dist = type("_Dist", (), {"name": dist})()

        def load(self):
            return NexusPlugin(name="dup_plugin")

    plugins_mod.clear_plugin_cache()
    monkeypatch.undo()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")
    monkeypatch.setattr(
        plugins_mod, "entry_points", lambda *, group: [_FakeEP("ep1", "pkg_a"), _FakeEP("ep2", "pkg_b")]
    )
    try:
        with pytest.raises(SystemExit) as dup_exc:
            cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
        dup_msg = str(dup_exc.value.code)
        assert dup_msg.startswith("nexus: ") and "dup_plugin" in dup_msg, dup_msg

        # 5) Broken plugin entry-point import exits via PluginImportError (no traceback).
        class _ImportFailEP(_FakeEP):
            def load(self):
                raise ModuleNotFoundError("no module named missing_plugin_mod")

        plugins_mod.clear_plugin_cache()
        monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_ImportFailEP("broken_ep", "broken_pkg")])
        with pytest.raises(SystemExit) as imp_exc:
            cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
        imp_msg = str(imp_exc.value.code)
        assert imp_msg.startswith("nexus: ") and "broken_ep" in imp_msg, imp_msg

        # 6) Plugin entry point returning a non-NexusPlugin object exits via PluginTypeError (no traceback).
        class _WrongTypeEP(_FakeEP):
            def load(self):
                return object()

        plugins_mod.clear_plugin_cache()
        monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_WrongTypeEP("bad_type_ep", "bad_pkg")])
        with pytest.raises(SystemExit) as type_exc:
            cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
        type_msg = str(type_exc.value.code)
        assert type_msg.startswith("nexus: ") and "bad_type_ep" in type_msg, type_msg

        # 6b) Plugin entry point raising ValueError on malformed NexusPlugin manifest exits cleanly via PluginError.
        class _BadManifestEP(_FakeEP):
            def load(self):
                return lambda: NexusPlugin(name="bad_manifest", components={"BadAPI": "not-an-import-path"})

        plugins_mod.clear_plugin_cache()
        monkeypatch.setattr(
            plugins_mod, "entry_points", lambda *, group: [_BadManifestEP("bad_manifest_ep", "bad_manifest_pkg")]
        )
        with pytest.raises(SystemExit) as man_exc:
            cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
        man_msg = str(man_exc.value.code)
        assert man_msg.startswith("nexus: ") and "bad_manifest_ep" in man_msg and "bad_manifest_pkg" in man_msg, man_msg

        # 7) Malformed github:// asset URL exits via AssetValueError (no traceback).
        plugins_mod.clear_plugin_cache()
        monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [])
        bad_cat = tmp_path / "bad_github.catalog.yaml"
        bad_cat.write_text(f"vehicles:\n  bad_gh:\n    usd:\n      url: github://bad\n      sha256: {'a' * 64}\n")
        with pytest.raises(SystemExit) as gh_exc:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(bad_cat),
                    "--vehicle",
                    "bad_gh",
                    "--scene",
                    sv.SCENE,
                    "--device",
                    "cpu",
                ]
            )
        gh_msg = str(gh_exc.value.code)
        assert gh_msg.startswith("nexus: ") and "github://bad" in gh_msg, gh_msg

        # 8) Malformed local .usda overlay exits cleanly through AssetError (no traceback).
        bad_cal = tmp_path / "calibration.usda"
        bad_cal.write_text('#usda 1.0\nover "veh" {\n')
        bad_layer_cat = tmp_path / "bad_layer.catalog.yaml"
        bad_layer_cat.write_text("layers:\n  bad_cal:\n    path: calibration.usda\n")
        with pytest.raises(SystemExit) as parse_exc:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(bad_layer_cat),
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--layer",
                    "bad_cal",
                    "--device",
                    "cpu",
                ]
            )
        parse_msg = str(parse_exc.value.code)
        assert parse_msg.startswith("nexus: ") and "calibration.usda" in parse_msg, parse_msg

        # 9) Preset disabling a peer targeted by an enabled companion's serial link exits cleanly (no traceback).
        wired_dir = tmp_path / "wired"
        wired_dir.mkdir()
        wired_veh = sv.vehicle(wired_dir)
        drop_px4_cat = tmp_path / "drop_px4.catalog.yaml"
        drop_px4_cat.write_text(
            "presets:\n"
            "  drop_px4:\n"
            "    controllers: [px4]\n"
            "    runtime: { rtf: 1.0 }\n"
            "    peers:\n"
            "      companion: {}\n"
            "      px4_sitl: null\n"
            "  bad_rtf:\n"
            "    controllers: [px4]\n"
            "    runtime: { rtf: 0.0 }\n"
            "    peers:\n"
            "      companion: {}\n"
            "      px4_sitl: null\n"
        )
        monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances_serial"))
        with pytest.raises(SystemExit) as serial_exc:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(drop_px4_cat),
                    "--vehicle",
                    str(wired_veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "drop_px4",
                    "--device",
                    "cpu",
                ]
            )
        serial_msg = str(serial_exc.value.code)
        assert serial_msg.startswith("nexus: ") and "px4_sitl" in serial_msg, serial_msg

        # 10) Preset forcing rtf=0.0 with a free-clock peer exits cleanly via CatalogValueError (no traceback).
        with pytest.raises(SystemExit) as rtf_exc:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(drop_px4_cat),
                    "--vehicle",
                    str(wired_veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "bad_rtf",
                    "--device",
                    "cpu",
                ]
            )
        rtf_msg = str(rtf_exc.value.code)
        assert rtf_msg.startswith("nexus: ") and "rtf" in rtf_msg.lower(), rtf_msg
    finally:
        plugins_mod.clear_plugin_cache()


@pytest.mark.xdist_group("px4_ports")
def test_cli_preset_port_conflicts_exit_cleanly_without_tracebacks(tmp_path, monkeypatch):
    """Preset-induced peer-to-peer and component-to-peer port conflicts exit cleanly with ``nexus: ...``."""
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances_ports"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "native")
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")

    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "ports.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  collide_peer:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "      serial_bridge:\n"
        "        kwargs:\n"
        "          port: 4560\n"
        "  collide_comp:\n"
        "    controllers: [px4]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      companion:\n"
        "        kwargs:\n"
        "          autopilot: serial_bridge\n"
        "      serial_bridge:\n"
        "        kwargs:\n"
        "          target: null\n"
        "          port: 4560\n"
    )

    for preset_name in ("collide_peer", "collide_comp"):
        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "run",
                    "--catalog",
                    str(cat),
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    preset_name,
                    "--device",
                    "cpu",
                ]
            )
        msg = str(exc.value.code)
        assert msg.startswith("nexus: ") and "conflicts with" in msg and "tcp 456" in msg, msg


@pytest.mark.xdist_group("px4_ports")
def test_cli_invalid_catalog_vehicle_metadata_exits_cleanly_without_tracebacks(tmp_path, monkeypatch):
    """Invalid catalog ``px4_airframe`` metadata wraps into ``CatalogValueError`` and exits cleanly in the command-line tool."""
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import CatalogValueError, LaunchConfig
    from nexus_uav.px4 import Px4MavlinkController, Px4Sitl
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances_meta"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "native")
    monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path / 'no-daemon.sock'}")

    veh = Path(sv.vehicle(tmp_path))
    cat = tmp_path / "bad_meta.catalog.yaml"
    cat.write_text(f"vehicles:\n  bad_meta_quad:\n    usd: {{ path: {veh.name} }}\n    px4_airframe: airframes/iris\n")

    # 1) Preset launch with invalid catalog px4_airframe metadata raises CatalogValueError and exits cleanly via the command-line tool.
    with pytest.raises(CatalogValueError, match="airframe"):
        L.build_from_launch(
            LaunchConfig(
                vehicle="bad_meta_quad",
                scene=sv.SCENE,
                catalog=str(cat),
                preset="px4_sitl",
                runtime={"device": "cpu"},
            ),
            run_dir=tmp_path / "run_preset",
        )
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--catalog",
                str(cat),
                "--vehicle",
                "bad_meta_quad",
                "--scene",
                sv.SCENE,
                "--preset",
                "px4_sitl",
                "--device",
                "cpu",
            ]
        )
    msg = str(exc.value.code)
    assert msg.startswith("nexus: ") and "airframe" in msg.lower(), msg

    # 2) Direct --peer px4_sitl / Python Px4Sitl() without a preset also wraps invalid catalog metadata into CatalogValueError.
    with pytest.raises(CatalogValueError, match="airframe"):
        L.build_from_launch(
            LaunchConfig(
                vehicle="bad_meta_quad",
                scene=sv.SCENE,
                catalog=str(cat),
                peers={"px4_sitl": True},
                runtime={"device": "cpu"},
            ),
            extra_components=[Px4MavlinkController()],
            run_dir=tmp_path / "run_direct_peer",
        )
    with pytest.raises(CatalogValueError, match="airframe"):
        L.build_from_launch(
            LaunchConfig(
                vehicle="bad_meta_quad",
                scene=sv.SCENE,
                catalog=str(cat),
                runtime={"device": "cpu"},
            ),
            extra_components=[Px4MavlinkController()],
            peer_instances=[Px4Sitl()],
            run_dir=tmp_path / "run_python_peer",
        )

    # 3) Direct Python invalid airframe without catalog metadata or preset still raises plain ValueError.
    with pytest.raises(ValueError, match="airframe") as direct_exc:
        Px4Sitl(airframe="airframes/iris")
    assert not isinstance(direct_exc.value, CatalogValueError)


def test_cli_exits_cleanly_on_lazy_plugin_target_import_or_attr_error(tmp_path, monkeypatch):
    """A missing module or attribute in a lazy plugin target raises ``PluginImportError`` and exits cleanly."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.errors import PluginError, PluginImportError
    from nexus_uav._src.core.plugins import load_import_target
    from tests.usd import sensor_vehicle as sv

    # Direct load_import_target wraps both ModuleNotFoundError and AttributeError into PluginImportError.
    with pytest.raises(PluginImportError, match="acme_missing_optional:Controller") as mod_exc:
        load_import_target("acme_missing_optional:Controller")
    assert isinstance(mod_exc.value, (PluginError, ImportError))

    with pytest.raises(PluginImportError, match="math:NoSuchController") as attr_exc:
        load_import_target("math:NoSuchController")
    assert isinstance(attr_exc.value, (PluginError, ImportError))

    class _LazyTargetEP:
        name = "acme_opt"
        value = "acme_opt.plugin:PLUGIN"
        module = "acme_opt.plugin"

        class dist:
            name = "acme-opt-pkg"

        def load(self):
            return NexusPlugin(
                name="acme_opt",
                components={
                    "OptCtrl": "acme_missing_optional:Controller",
                    "MissingAttrCtrl": "math:NoSuchController",
                },
                presets={
                    "use_opt": {"controllers": ["OptCtrl"]},
                    "use_missing_attr": {"controllers": ["MissingAttrCtrl"]},
                },
            )

    veh = sv.vehicle(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_LazyTargetEP()])
    try:
        for preset, expected_target in (
            ("use_opt", "acme_missing_optional:Controller"),
            ("use_missing_attr", "math:NoSuchController"),
        ):
            with pytest.raises(SystemExit) as exc:
                cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--preset", preset, "--device", "cpu"])
            msg = str(exc.value.code)
            assert msg.startswith("nexus: "), msg
            assert expected_target in msg, msg
            assert exc.value.__cause__ is None
    finally:
        plugins_mod.clear_plugin_cache()


@pytest.mark.xdist_group("px4_ports")
def test_cli_unknown_peer_and_missing_ouster_lidar_exit_cleanly_without_tracebacks(tmp_path, monkeypatch):
    """``--peer misspelled``, mismatched direct peer keys, and an Ouster preset on a lidar-less vehicle exit cleanly."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)

    # 1) --peer misspelled exits cleanly with no traceback.
    with pytest.raises(SystemExit) as exc1:
        cli.main(
            [
                "run",
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--preset",
                "sitl",
                "--peer",
                "misspelled",
                "--device",
                "cpu",
            ]
        )
    msg1 = str(exc1.value.code)
    assert msg1.startswith("nexus: ") and "misspelled" in msg1 and exc1.value.__cause__ is None

    # 2) Ouster preset on a vehicle with no lidar exits cleanly with no traceback.
    proj = tmp_path / "proj_ouster"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n  ouster_only:\n    controllers: [px4]\n    peers:\n      px4_sitl: {}\n      ouster_udp: {}\n"
    )
    monkeypatch.chdir(proj)

    class _MismatchedPeer(Peer):
        name = "actual_name"
        clock = "on_request"

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _BadPeerKeyEP:
        name = "bad_key_plug"
        value = "bad_key_plug.plugin:PLUGIN"
        module = "bad_key_plug.plugin"

        class dist:
            name = "bad-key-plug"

        def load(self):
            return NexusPlugin(name="bad_key_plug", peers={"px4_sitl": Px4Fake, "wrong_key": _MismatchedPeer})

    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_BadPeerKeyEP()])
    try:
        with pytest.raises(SystemExit) as exc2:
            cli.main(
                [
                    "run",
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "ouster_only",
                    "--device",
                    "cpu",
                ]
            )
        msg2 = str(exc2.value.code)
        assert msg2.startswith("nexus: ") and "lidar" in msg2.lower() and exc2.value.__cause__ is None

        # 3) Direct --peer wrong_key enforces _check_direct_peer_key and exits cleanly.
        with pytest.raises(SystemExit) as exc3:
            cli.main(
                [
                    "run",
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "sitl",
                    "--peer",
                    "wrong_key",
                    "--device",
                    "cpu",
                ]
            )
        msg3 = str(exc3.value.code)
        assert msg3.startswith("nexus: ") and "wrong_key" in msg3 and "actual_name" in msg3
        assert exc3.value.__cause__ is None
    finally:
        plugins_mod.clear_plugin_cache()


def test_cli_missing_controller_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Running a Pure Plant vehicle without a controller or preset exits cleanly with the ``--preset sitl`` hint."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--vehicle", "quad", "--scene", "empty", "--device", "cpu"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "no controller is attached" in msg and "--preset sitl" in msg, msg
    assert exc.value.__cause__ is None


def test_cli_unknown_no_peer_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Passing an unknown peer name to ``--no-peer`` exits cleanly with no traceback."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--vehicle",
                "quad",
                "--scene",
                "empty",
                "--preset",
                "sitl",
                "--no-peer",
                "px4_sitl_typo",
                "--device",
                "cpu",
            ]
        )
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "px4_sitl_typo" in msg
    assert exc.value.__cause__ is None


def test_cli_preset_component_missing_input_target_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """A preset controller referencing a missing sensor in ``kwargs.inputs`` exits cleanly with no traceback."""
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import NexusPlugin
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_bad_input"
    proj.mkdir()
    veh = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  bad_inputs:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          inputs:\n"
        "            imu: MissingImu\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
    )
    monkeypatch.chdir(proj)

    class _FakePx4EP:
        name = "fake_px4"
        value = "fake_px4.plugin:PLUGIN"
        module = "fake_px4.plugin"

        class dist:
            name = "fake-px4"

        def load(self):
            return NexusPlugin(name="fake_px4", peers={"px4_sitl": Px4Fake})

    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_FakePx4EP()])
    try:
        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "run",
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "bad_inputs",
                    "--device",
                    "cpu",
                ]
            )
    finally:
        plugins_mod.clear_plugin_cache()
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "MissingImu" in msg
    assert exc.value.__cause__ is None


def test_cli_direct_peer_app_container_without_image_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Passing ``--peer app_container`` with no image pin exits cleanly with no traceback."""
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF", raising=False)
    veh = sv.vehicle(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--preset",
                "sitl",
                "--no-peer",
                "px4_sitl",
                "--rtf",
                "1",
                "--peer",
                "app_container",
                "--device",
                "cpu",
            ]
        )
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "app_container" in msg.lower() or "image" in msg.lower()
    assert exc.value.__cause__ is None


def test_cli_list_redacts_camelcase_secrets(tmp_path, monkeypatch, capsys):
    """``nexus list`` redacts mixed-case secrets such as ``privateKey`` and ``accessKey`` in preset options."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    proj = tmp_path / "proj_camel_list"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  camel_secret:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          telemetry:\n"
        "            privateKey: pk_list_secret\n"
        "            accessKey: ak_list_secret\n"
        "            safeMode: nominal\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        "          image: alpine:3.19\n"
        "          options:\n"
        "            privateKey: peer_pk_secret\n"
        "            accessKey: peer_ak_secret\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    cli.main(["list"])
    out = capsys.readouterr().out
    assert "pk_list_secret" not in out
    assert "ak_list_secret" not in out
    assert "peer_pk_secret" not in out
    assert "peer_ak_secret" not in out
    assert "<redacted>" in out


def test_cli_gen_schema_missing_attribute_exits_cleanly_without_traceback():
    """``nexus gen-schema mod:MISSING_ATTR`` exits cleanly with both names and no traceback."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["gen-schema", "nexus_uav._src.usd.schemas:MISSING_ATTR"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "nexus_uav._src.usd.schemas" in msg and "MISSING_ATTR" in msg
    assert exc.value.__cause__ is None


def test_cli_github_truncated_utf8_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """A truncated UTF-8 GitHub release metadata response exits cleanly in the command-line tool."""
    import urllib.request

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token")
    proj = tmp_path / "proj_gh_utf8"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "assets:\n"
        "  base: github://acme/drones/releases/v1.0.0\n"
        "vehicles:\n"
        "  gh_quad:\n"
        "    usd:\n"
        "      name: quad\n"
        f"      sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    class _BadUtf8Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"assets":[{"name":"\xc3'

    class _Opener:
        def open(self, req, timeout=None):
            del req, timeout
            return _BadUtf8Resp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _Opener())
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--vehicle", "gh_quad", "--scene", "empty", "--preset", "sitl", "--device", "cpu"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "fetching github://acme/drones/releases/v1.0.0/" in msg
    assert exc.value.__cause__ is None


@pytest.mark.xdist_group("px4_ports")
def test_cli_held_and_out_of_range_preset_instance_exit_cleanly_without_tracebacks(tmp_path, monkeypatch):
    """A held requested instance raises ``RunError`` and an out-of-range preset instance exits cleanly."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.peers import instance as peer_instance
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)
    proj = tmp_path / "proj_inst_cli"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  inst1:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          instance: 1\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "  inst_oob:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          instance: 999\n"
        "    peers:\n"
        "      px4_sitl: {}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    class _FakePx4EP:
        name = "fake_px4"
        value = "fake_px4.plugin:PLUGIN"
        module = "fake_px4.plugin"

        class dist:
            name = "fake-px4"

        def load(self):
            return NexusPlugin(name="fake_px4", peers={"px4_sitl": Px4Fake})

    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_FakePx4EP()])
    try:
        with peer_instance.claim_instance(instance=1):
            with pytest.raises(SystemExit) as held_exc:
                cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--preset", "inst1", "--device", "cpu"])
        held_msg = str(held_exc.value.code)
        assert held_msg.startswith("nexus: "), held_msg
        assert "1" in held_msg and "already in use" in held_msg
        assert held_exc.value.__cause__ is None

        with pytest.raises(SystemExit) as oob_exc:
            cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--preset", "inst_oob", "--device", "cpu"])
        oob_msg = str(oob_exc.value.code)
        assert oob_msg.startswith("nexus: "), oob_msg
        assert "999" in oob_msg
        assert oob_exc.value.__cause__ is None
    finally:
        plugins_mod.clear_plugin_cache()


def test_cli_invalid_github_cache_filename_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Invalid cache filename segments raise ``AssetValueError`` and exit cleanly in the command-line tool."""
    from nexus_uav._src.assets.resolver import fetch
    from nexus_uav._src.core.errors import AssetError, AssetValueError

    with pytest.raises(AssetValueError, match="invalid cache filename") as direct_exc:
        fetch(
            "github://acme/drones/releases/v1.0.0/quad.usdz",
            "a" * 64,
            cache_dir=tmp_path / "cache",
            filename="models/quad.usdz",
        )
    assert isinstance(direct_exc.value, (AssetError, ValueError))

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    proj = tmp_path / "proj_bad_gh_filename"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "assets:\n"
        "  base: github://acme/drones/releases/v1.0.0\n"
        "vehicles:\n"
        "  bad_gh:\n"
        "    usd:\n"
        "      name: models/quad\n"
        f"      sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--vehicle", "bad_gh", "--scene", "empty", "--preset", "sitl", "--device", "cpu"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "models/quad" in msg
    assert exc.value.__cause__ is None


def test_cli_missing_catalog_flag_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Passing a missing file to ``--catalog`` raises ``CatalogFileNotFoundError`` and exits cleanly."""
    from nexus_uav._src.config.catalog import Catalog, CatalogError, CatalogFileNotFoundError

    missing = tmp_path / "missing.yaml"
    with pytest.raises(CatalogFileNotFoundError, match="catalog file not found") as direct_exc:
        Catalog.from_yaml(missing)
    assert isinstance(direct_exc.value, (CatalogError, FileNotFoundError))

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--vehicle",
                "quad",
                "--scene",
                "empty",
                "--preset",
                "sitl",
                "--catalog",
                str(missing),
                "--device",
                "cpu",
            ]
        )
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "missing.yaml" in msg
    assert exc.value.__cause__ is None


def test_cli_preset_invalid_companion_cameras_type_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """Non-string ``companion`` ``cameras`` selectors raise ``ValueError`` and exit cleanly without tracebacks."""
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import NexusPlugin
    from nexus_uav._src.peers.companion.runner import Companion
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from tests.usd import sensor_vehicle as sv

    for bad in (True, 123, "", ["cam0", ""], ["cam0", 42]):
        with pytest.raises(ValueError, match="cameras"):
            Companion(cameras=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cameras"):
            Companion.default_sensor_inputs({"cameras": bad})

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_bad_companion_cams"
    proj.mkdir()
    veh = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  bad_cams:\n"
        "    controllers: [px4]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "      companion:\n"
        "        kwargs:\n"
        "          cameras: true\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    class _FakePx4EP:
        name = "fake_px4_cams"
        value = "fake_px4_cams.plugin:PLUGIN"
        module = "fake_px4_cams.plugin"

        class dist:
            name = "fake-px4-cams"

        def load(self):
            return NexusPlugin(name="fake_px4_cams", peers={"px4_sitl": Px4Fake})

    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "entry_points", lambda *, group: [_FakePx4EP()])
    try:
        with pytest.raises(SystemExit) as exc:
            cli.main(
                [
                    "run",
                    "--vehicle",
                    str(veh),
                    "--scene",
                    sv.SCENE,
                    "--preset",
                    "bad_cams",
                    "--device",
                    "cpu",
                ]
            )
    finally:
        plugins_mod.clear_plugin_cache()
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "cameras" in msg
    assert exc.value.__cause__ is None


@pytest.mark.xdist_group("px4_ports")
def test_cli_gen_schema_syntax_error_and_gimbal_only_missing_flight_controller_exit_cleanly(tmp_path, monkeypatch):
    """``nexus gen-schema`` reports ``SyntaxError`` cleanly and gimbal-only runs without a flight controller exit cleanly."""
    import warp as wp
    from pxr import Usd, UsdGeom

    from nexus_uav._src.core import registry as reg_mod
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle import quad

    # 1) SyntaxError in a schema source file prints filename and line number cleanly without a traceback.
    bad_py = tmp_path / "broken_schemas.py"
    bad_py.write_text("# header\nx = 1\ndef broken(:\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc1:
        cli.main(["gen-schema", str(bad_py)])
    msg1 = str(exc1.value.code)
    assert msg1.startswith("nexus: "), msg1
    assert "broken_schemas.py" in msg1 and "line 3" in msg1
    assert exc1.value.__cause__ is None

    # 2) Gimbal-bearing vehicle without a flight controller exits cleanly via CatalogValueError with no traceback.
    class _AuxGimbalController(Component):
        role = "controller"
        auto_wire_controls = False

        def __init__(self, **_attrs) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 3))

        def stages(self) -> list[Stage]:
            return [Stage("gimbal", "host", lambda _t: None, writes=(self.controls,))]

    veh = quad.author(tmp_path / "gimbal_only.usda")
    stage = Usd.Stage.Open(str(veh))
    gimbal_scope = UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Gimbal").GetPrim()
    gimbal_scope.AddAppliedSchema("NexusGimbalControllerAPI")
    stage.GetRootLayer().Save()

    monkeypatch.setitem(reg_mod._CUSTOM_ENTRIES, "NexusGimbalControllerAPI", _AuxGimbalController)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    with pytest.raises(SystemExit) as exc2:
        cli.main(["run", "--vehicle", str(veh), "--scene", sv.SCENE, "--device", "cpu"])
    msg2 = str(exc2.value.code)
    assert msg2.startswith("nexus: "), msg2
    assert "no flight controller" in msg2
    assert exc2.value.__cause__ is None


def test_cli_malformed_github_token_exits_cleanly_without_leaking_secret(tmp_path, monkeypatch):
    """A malformed GitHub token exits cleanly with ``nexus:`` and never echoes the token or injected header text."""
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "gh_proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  gh_quad:\n"
        "    usd:\n"
        "      url: github://acme/drones/releases/v1.0/quad.usdz\n"
        f"      sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    monkeypatch.setenv("NEXUS_GITHUB_TOKEN", "ghp_secret\nInjected: yes")
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--vehicle", "gh_quad", "--scene", sv.SCENE, "--device", "cpu"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "invalid whitespace or control characters" in msg
    assert "ghp_secret" not in msg
    assert "Injected" not in msg
    assert exc.value.__cause__ is None


def test_cli_malformed_bracket_url_exits_cleanly_without_traceback(tmp_path, monkeypatch):
    """A malformed URL that fails ``urlparse`` exits cleanly with ``nexus:`` and no traceback."""
    from tests.usd import sensor_vehicle as sv

    proj = tmp_path / "bad_url_proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  bad_url_quad:\n"
        "    usd:\n"
        '      url: "github://[owner]/repo/releases/v1/quad.usdz"\n'
        f"      sha256: {'a' * 64}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    with pytest.raises(SystemExit) as exc:
        cli.main(["run", "--vehicle", "bad_url_quad", "--scene", sv.SCENE, "--device", "cpu"])
    msg = str(exc.value.code)
    assert msg.startswith("nexus: "), msg
    assert "invalid asset URL" in msg
    assert exc.value.__cause__ is None
