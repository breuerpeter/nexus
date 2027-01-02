"""Tests for ``nexus list`` catalog inspection and subcommand dispatch."""

from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from nexus_uav._src.assets import resolver as resolver_mod
from nexus_uav._src.config.catalog import Catalog

cli = importlib.import_module("nexus_uav._src.cli.main")


def _empty_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def test_list_prints_bundled_vehicles_and_scenes_sorted(tmp_path, monkeypatch, capsys):
    """``nexus list`` requires no ``--vehicle`` or ``--scene`` and prints bundled vehicles and scenes."""
    _empty_dir(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["nexus", "list"])

    cli.main()
    out = capsys.readouterr().out

    assert out == (
        "Vehicles:\n"
        "  astro_max_base  usd: astro_max_base.usdz  [bundled]\n"
        "  astro_max_fpv   base: astro_max_base  layers: fpv_camera.usdz  [bundled]\n"
        "  quad            usd: quad.usdz  [bundled]\n"
        "\n"
        "Layers:\n"
        "  fpv_camera  usd: fpv_camera.usdz  [bundled]\n"
        "\n"
        "Scenes:\n"
        "  empty      usd: empty.usdz  [bundled]\n"
        "  powerline  usd: powerline.usdz  [bundled]\n"
        "  slalom     usd: slalom.usdz  [bundled]\n"
        "\n"
        "Presets:\n"
        "  px4_interactive  controllers: px4  peers: px4_sitl  rtf: 1.0  view  Real-time PX4 Software In The Loop with live Rerun viewer  [bundled]\n"
        "  px4_sitl         controllers: px4  peers: px4_sitl  rtf: 0.0  PX4 Software In The Loop flight stack  [bundled]\n"
        "  sitl             controllers: px4  peers: px4_sitl  rtf: 0.0  PX4 Software In The Loop flight stack  [bundled]\n"
    )


def test_list_merges_installed_package_catalog_with_flat_composed_and_override(
    tmp_path, monkeypatch, capsys, caplog, install_package
):
    """``nexus list`` merges ``nexus.plugins`` catalogs, including layers, presets, overrides, and multi-layer vehicles."""
    install_package(
        "acme_drones",
        {
            "nexus.catalog.yaml": (
                "assets:\n"
                "  base: https://acme.example/catalog\n"
                "vehicles:\n"
                "  acme_flat:\n"
                '    usd: { url: "file:///acme/acme_flat.usda", sha256: "1111" }\n'
                "  acme_multi:\n"
                "    base: astro_max_fpv\n"
                "    layers:\n"
                '      - { name: lidar_top, sha256: "2222" }\n'
                '      - { url: "https://cdn.example/layers/payload_cam.usda", sha256: "3333" }\n'
                "  acme_alias:\n"
                "    base: quad\n"
                "  astro_max_fpv:\n"
                "    base: astro_max_base\n"
                "    layers:\n"
                '      - { name: custom_fpv, sha256: "4444" }\n'
                "layers:\n"
                "  thermal_pod:\n"
                "    name: thermal_pod\n"
                '    sha256: "7777"\n'
                "    mount: PayloadMount\n"
                "scenes:\n"
                "  acme_yard:\n"
                '    usd: { name: acme_yard, sha256: "5555" }\n'
                "  empty:\n"
                '    usd: { url: "file:///acme/custom_empty.usda", sha256: "6666" }\n'
                "presets:\n"
                "  night_inspection:\n"
                "    description: Thermal payload inspection\n"
                "    layers:\n"
                "      - thermal_pod\n"
                "    runtime:\n"
                "      device: cpu\n"
            )
        },
    )
    _empty_dir(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["nexus", "list"])

    with caplog.at_level(logging.WARNING, logger="nexus"):
        cli.main()
    out = capsys.readouterr().out

    assert out == (
        "Vehicles:\n"
        "  acme_alias      base: quad  [acme_drones]\n"
        "  acme_flat       usd: acme_flat.usda  [acme_drones]\n"
        "  acme_multi      base: astro_max_fpv  layers: lidar_top.usdz, payload_cam.usda  [acme_drones]\n"
        "  astro_max_base  usd: astro_max_base.usdz  [bundled]\n"
        "  astro_max_fpv   base: astro_max_base  layers: custom_fpv.usdz  [acme_drones]\n"
        "  quad            usd: quad.usdz  [bundled]\n"
        "\n"
        "Layers:\n"
        "  fpv_camera   usd: fpv_camera.usdz  [bundled]\n"
        "  thermal_pod  usd: thermal_pod.usdz  mount: PayloadMount  [acme_drones]\n"
        "\n"
        "Scenes:\n"
        "  acme_yard  usd: acme_yard.usdz  [acme_drones]\n"
        "  empty      usd: custom_empty.usda  [acme_drones]\n"
        "  powerline  usd: powerline.usdz  [bundled]\n"
        "  slalom     usd: slalom.usdz  [bundled]\n"
        "\n"
        "Presets:\n"
        "  night_inspection  layers: thermal_pod  device: cpu  Thermal payload inspection  [acme_drones]\n"
        "  px4_interactive   controllers: px4  peers: px4_sitl  rtf: 1.0  view  Real-time PX4 Software In The Loop with live Rerun viewer  [bundled]\n"
        "  px4_sitl          controllers: px4  peers: px4_sitl  rtf: 0.0  PX4 Software In The Loop flight stack  [bundled]\n"
        "  sitl              controllers: px4  peers: px4_sitl  rtf: 0.0  PX4 Software In The Loop flight stack  [bundled]\n"
    )
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("astro_max_fpv" in w and "4444" in w for w in warnings)
    assert any("empty" in w and "6666" in w for w in warnings)


def test_list_honors_discovered_and_explicit_project_catalog(tmp_path, monkeypatch, capsys):
    """``nexus list`` merges a discovered ``nexus.catalog.yaml`` and lets ``--catalog`` override discovery."""
    project = tmp_path / "project"
    nested = project / "sub"
    nested.mkdir(parents=True)
    (project / "nexus.catalog.yaml").write_text(
        'vehicles:\n  discovered_quad:\n    usd: { url: "file:///p/discovered.usda", sha256: "a" }\n'
    )
    explicit = tmp_path / "other.yaml"
    explicit.write_text('vehicles:\n  explicit_quad:\n    usd: { url: "file:///o/explicit.usda", sha256: "b" }\n')
    monkeypatch.chdir(nested)

    monkeypatch.setattr("sys.argv", ["nexus", "list"])
    cli.main()
    discovered_out = capsys.readouterr().out
    assert "discovered_quad" in discovered_out
    assert "explicit_quad" not in discovered_out

    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(explicit)])
    cli.main()
    explicit_out = capsys.readouterr().out
    assert "explicit_quad" in explicit_out
    assert "discovered_quad" not in explicit_out


def test_list_performs_zero_network_or_s3_fetches(tmp_path, monkeypatch, capsys, cut_network, no_aws, install_package):
    """``nexus list`` never hits the network, calls ``fetch``, or invokes plugin ``auth`` callbacks."""
    install_package(
        "private_drones",
        {
            "auth.py": ('raise AssertionError("nexus list must not import lazy auth modules")\n'),
            "nexus.catalog.yaml": (
                "assets:\n"
                "  base: s3://example-private-bucket/catalog\n"
                "vehicles:\n"
                "  s3_quad:\n"
                '    usd: { name: s3_quad, sha256: "aaaa" }\n'
                "  s3_cam:\n"
                "    base: s3_quad\n"
                "    layers:\n"
                '      - { name: s3_camera, sha256: "bbbb" }\n'
            ),
        },
        auth={"s3": "private_drones.auth:credentials"},
    )
    _empty_dir(tmp_path, monkeypatch)
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "empty-cache"))
    cut_network()

    def _forbid(*_args, **_kwargs):
        raise AssertionError("nexus list must not fetch assets or open network connections")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    monkeypatch.setattr(resolver_mod, "fetch", _forbid)
    monkeypatch.setattr(resolver_mod, "resolve", _forbid)
    monkeypatch.setattr("sys.argv", ["nexus", "list"])

    cli.main()
    out = capsys.readouterr().out
    assert "private_drones.auth" not in sys.modules
    assert "s3_quad" in out
    assert "s3_cam" in out
    assert "base: s3_quad  layers: s3_camera.usdz" in out


def test_list_imports_no_heavy_packages_or_lazy_plugin_targets(tmp_path):
    """``nexus list`` imports no heavy stacks and skips lazy plugin component, peer, and auth modules."""
    site = tmp_path / "site-packages"
    src = tmp_path / "editable-src"
    pkg = site / "heavy_drones"
    sub = pkg / "nested"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "heavy_impl.py").write_text(
        'raise AssertionError("heavy component module must not load during nexus list")\n'
    )
    (pkg / "plugin.py").write_text(
        "from nexus_uav import NexusPlugin\n"
        "PLUGIN = NexusPlugin(\n"
        '    name="heavy_drones",\n'
        '    catalog="nexus.catalog.yaml",\n'
        '    components={"HeavyAPI": "heavy_drones.heavy_impl:HeavyComp"},\n'
        '    auth={"s3": "heavy_drones.heavy_impl:creds"},\n'
        ")\n"
    )
    (pkg / "nexus.catalog.yaml").write_text(
        'vehicles:\n  heavy_quad:\n    usd: { url: "file:///heavy/quad.usda", sha256: "1111" }\n'
    )
    (sub / "__init__.py").write_text("")
    (sub / "plugin.py").write_text(
        'from nexus_uav import NexusPlugin\nPLUGIN = NexusPlugin(name="heavy_nested", catalog="nexus.catalog.yaml")\n'
    )
    (sub / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  nested_cam:\n"
        "    base: heavy_quad\n"
        "    layers:\n"
        '      - { url: "file:///heavy/cam.usda", sha256: "2222" }\n'
    )
    info = site / "heavy_drones-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: heavy-drones\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text(
        "[nexus.plugins]\nheavy = heavy_drones.plugin:PLUGIN\nheavy_nested = heavy_drones.nested.plugin:PLUGIN\n"
    )

    ns_drones = src / "ns_root" / "plugins" / "drones"
    ns_drones.mkdir(parents=True)
    (src / "ns_root" / "__init__.py").write_text("")
    (ns_drones / "__init__.py").write_text("")
    (ns_drones / "peer_impl.py").write_text(
        'raise AssertionError("lazy peer module must not load during nexus list")\n'
    )
    (ns_drones / "plugin.py").write_text(
        "from nexus_uav import NexusPlugin\n"
        "PLUGIN = NexusPlugin(\n"
        '    name="ns_editable",\n'
        '    catalog="nexus.catalog.yaml",\n'
        '    peers={"NsPeerAPI": "ns_root.plugins.drones.peer_impl:NsPeer"},\n'
        ")\n"
    )
    (ns_drones / "nexus.catalog.yaml").write_text(
        'vehicles:\n  ns_editable_quad:\n    usd: { url: "file:///editable/ns_quad.usda", sha256: "3333" }\n'
    )
    ns_info = site / "ns_editable-0.1.dist-info"
    ns_info.mkdir()
    (ns_info / "METADATA").write_text("Metadata-Version: 2.1\nName: ns-editable\nVersion: 0.1\n")
    (ns_info / "entry_points.txt").write_text("[nexus.plugins]\nns_editable = ns_root.plugins.drones.plugin:PLUGIN\n")

    forbidden = (
        "newton",
        "warp",
        "numpy",
        "scipy",
        "pymavlink",
        "docker",
        "rerun",
        "ulog_rrd",
        "boto3",
        "botocore",
        "ovnewton",
        "ovrtx",
        "ovstage",
        "torch",
    )
    lazy_mods = ("heavy_drones.heavy_impl", "ns_root.plugins.drones.peer_impl")
    work = tmp_path / "fresh"
    work.mkdir()
    env = dict(os.environ)
    extra_path = f"{src}{os.pathsep}{site}"
    env["PYTHONPATH"] = f"{extra_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else extra_path

    for block_forbidden in (False, True):
        block_lines = "for name in forbidden:\n    sys.modules[name] = None\n" if block_forbidden else ""
        script = (
            "import json, sys\n"
            f"forbidden = {forbidden!r}\n"
            f"lazy_mods = {lazy_mods!r}\n"
            f"{block_lines}"
            "from nexus_uav._src.cli.main import main\n"
            "main(['list'])\n"
            "loaded = [name for name in forbidden if sys.modules.get(name) is not None]\n"
            "lazy_loaded = [name for name in lazy_mods if name in sys.modules]\n"
            "print('>', json.dumps({'loaded': loaded, 'lazy_loaded': lazy_loaded}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "heavy_quad" in proc.stdout
        assert "nested_cam" in proc.stdout
        assert "base: heavy_quad  layers: cam.usda" in proc.stdout
        assert "ns_editable_quad" in proc.stdout
        report_line = next(line[2:] for line in proc.stdout.splitlines() if line.startswith("> "))
        report = json.loads(report_line)
        assert report == {"loaded": [], "lazy_loaded": []}


def test_list_does_not_fall_back_to_shadowed_wheel_and_distinguishes_missing_packages(tmp_path, monkeypatch):
    """A shadowing checkout without a catalog fails, and an unlocatable entry point names that distinct failure."""
    from nexus_uav._src.core.plugins import clear_plugin_cache

    _empty_dir(tmp_path, monkeypatch)

    wheel_site = tmp_path / "wheel-site"
    wheel_pkg = wheel_site / "shadow_pkg"
    wheel_pkg.mkdir(parents=True)
    (wheel_pkg / "__init__.py").write_text("")
    (wheel_pkg / "plugin.py").write_text(
        'from nexus_uav import NexusPlugin\nPLUGIN = NexusPlugin(name="shadow", catalog="nexus.catalog.yaml")\n'
    )
    (wheel_pkg / "nexus.catalog.yaml").write_text(
        'vehicles:\n  wheel_quad:\n    usd: { url: "file:///wheel/quad.usda", sha256: "aaaa" }\n'
    )
    info = wheel_site / "shadow_pkg-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: shadow-pkg\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text("[nexus.plugins]\nshadow = shadow_pkg.plugin:PLUGIN\n")

    checkout = tmp_path / "checkout"
    checkout_pkg = checkout / "shadow_pkg"
    checkout_pkg.mkdir(parents=True)
    (checkout_pkg / "__init__.py").write_text("")
    (checkout_pkg / "plugin.py").write_text(
        'from nexus_uav import NexusPlugin\nPLUGIN = NexusPlugin(name="shadow", catalog="nexus.catalog.yaml")\n'
    )

    monkeypatch.syspath_prepend(str(wheel_site))
    monkeypatch.syspath_prepend(str(checkout))
    for mod in ("shadow_pkg", "shadow_pkg.plugin"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    importlib.invalidate_caches()
    clear_plugin_cache()

    monkeypatch.setattr("sys.argv", ["nexus", "list"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "shadow_pkg" in str(exc.value)
    assert "does not exist" in str(exc.value)

    # Stale distribution metadata pointing to a missing module reports the failed plugin load without traceback.
    (info / "entry_points.txt").write_text("[nexus.plugins]\nstale = nonexistent_catalog_pkg.plugin:PLUGIN\n")
    importlib.invalidate_caches()
    clear_plugin_cache()
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "nonexistent_catalog_pkg" in str(exc.value)
    assert "failed to load" in str(exc.value)
    clear_plugin_cache()


def test_list_handles_malformed_asset_url_without_traceback(tmp_path, monkeypatch, capsys):
    """A malformed URL falls back to the raw URL string so listing completes cleanly."""
    _empty_dir(tmp_path, monkeypatch)
    catalog = tmp_path / "malformed_url.yaml"
    catalog.write_text(
        "vehicles:\n"
        "  bad_url_quad:\n"
        '    usd: { url: "https://[::1/quad.usdz", sha256: "aaaa" }\n'
        "  good_quad:\n"
        '    usd: { url: "file:///tmp/good_quad.usda", sha256: "bbbb" }\n'
    )
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(catalog)])

    cli.main()
    out = capsys.readouterr().out
    assert "bad_url_quad" in out
    assert "usd: https://[::1/quad.usdz" in out
    assert "good_quad" in out
    assert "usd: good_quad.usda" in out


def test_list_help_and_invalid_flags(tmp_path, monkeypatch, capsys):
    """``nexus list --help`` shows only its own flags, and invalid flags or bare invocations exit 2."""
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    list_help = capsys.readouterr().out
    assert exc.value.code == 0
    assert list_help.startswith("usage: nexus list")
    assert "--catalog" in list_help
    assert "--vehicle" not in list_help
    assert "--control-port" not in list_help

    monkeypatch.setattr("sys.argv", ["nexus", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    top_help = capsys.readouterr().out
    assert exc.value.code == 0
    assert top_help.startswith("usage: nexus")
    assert "run" in top_help
    assert "list" in top_help

    monkeypatch.setattr("sys.argv", ["nexus", "run", "--help"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    run_help = capsys.readouterr().out
    assert exc.value.code == 0
    assert run_help.startswith("usage: nexus run")
    assert "--vehicle" in run_help
    assert "--scene" in run_help
    assert "--control-port" in run_help

    for bad_argv in (
        ["nexus"],
        ["nexus", "-"],
        ["nexus", "list", "--vehicle", "quad"],
        ["nexus", "list", "--bogus"],
        ["nexus", "list", "--cat", str(tmp_path / "c.yaml")],
        ["nexus", "list", "extra"],
    ):
        monkeypatch.setattr("sys.argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2, f"expected exit 2 for {bad_argv}"


def test_list_reports_catalog_errors_without_traceback(tmp_path, monkeypatch):
    """Malformed or missing catalogs exit non-zero with a concise ``nexus:`` error message."""
    _empty_dir(tmp_path, monkeypatch)

    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(missing)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert str(exc.value).startswith("nexus: ")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("vehicles: [unterminated\n")
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(bad_yaml)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert str(exc.value).startswith("nexus: ")

    dangling = tmp_path / "dangling.yaml"
    dangling.write_text("vehicles:\n  orphan:\n    base: nonexistent_base\n")
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(dangling)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "nonexistent_base" in str(exc.value)

    defaults = tmp_path / "defaults.yaml"
    defaults.write_text("defaults: { vehicle: quad }\n")
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(defaults)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "defaults" in str(exc.value)

    binary = tmp_path / "binary.yaml"
    binary.write_bytes(b"\xff\xfe\x00")
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(binary)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert str(exc.value).startswith("nexus: ")

    non_string_base = tmp_path / "bad_base.yaml"
    non_string_base.write_text(
        'assets:\n  base: ["https://example.com"]\nvehicles:\n  bad_quad:\n    usd: { name: bad_quad, sha256: "a" }\n'
    )
    monkeypatch.setattr("sys.argv", ["nexus", "list", "--catalog", str(non_string_base)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert "assets.base" in str(exc.value)


def test_run_and_implicit_default_run_parsing_are_unaffected(tmp_path, monkeypatch, capsys):
    """Explicit ``nexus run ...`` and implicit ``nexus --vehicle ... --scene ...`` invoke ``Sim.from_args`` alike."""
    import nexus_uav._src.api.sim as sim_mod

    seen: list[tuple[str, str, str, int | None]] = []

    class _StubSim:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def run(self):
            return None

    def _from_args(cls, args):
        seen.append((args.vehicle, args.scene, args.device, args.max_steps))
        return _StubSim()

    monkeypatch.setattr(sim_mod.Sim, "from_args", classmethod(_from_args))

    for argv in (
        ["nexus", "run", "--vehicle", "quad", "--scene", "empty", "--device", "cpu", "--max-steps", "5"],
        ["nexus", "--vehicle", "quad", "--scene", "empty", "--device", "cpu", "--max-steps", "5"],
        ["nexus", "--vehicle=quad", "--scene=empty", "--device=cpu", "--max-steps=5"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        cli.main()

    assert seen == [("quad", "empty", "cpu", 5)] * 3

    # Implicit run still rejects abbreviated --control and mutually exclusive --log/--view.
    monkeypatch.setattr("sys.argv", ["nexus", "--vehicle", "quad", "--scene", "empty", "--control", "px4"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert (exc.value.code, "unrecognized arguments: --control" in capsys.readouterr().err) == (2, True)

    monkeypatch.setattr("sys.argv", ["nexus", "--vehicle", "quad", "--scene", "empty", "--log", "--view"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_format_catalog_handles_empty_catalog():
    """Formatting an empty catalog renders explicit placeholders under every section."""
    assert (
        cli.format_catalog(Catalog())
        == "Vehicles:\n  (none)\n\nLayers:\n  (none)\n\nScenes:\n  (none)\n\nPresets:\n  (none)"
    )


def test_format_preset_surfaces_controllers_seed_dt_clean_exchange_timeout_and_debug():
    """Presets defining controllers or secondary runtime/output flags render a non-empty summary."""
    cat = Catalog.from_dict(
        {
            "presets": {
                "controller_only": {"controllers": ["NexusPx4API_1"]},
                "tuned": {
                    "runtime": {"seed": 7, "dt": 0.002, "clean": True, "exchange_timeout": None},
                    "output": {"debug": True},
                },
            }
        }
    )
    out = cli.format_catalog(cat)
    assert "(empty)" not in out
    assert "controllers: NexusPx4API_1" in out
    assert all(token in out for token in ("seed: 7", "dt: 0.002", "clean: True", "exchange_timeout: None", "debug"))


def test_format_preset_distinguishes_off_peers_refs_kwargs_and_explicit_false_output():
    """``nexus list`` formats off peers, peer refs, peer kwargs, and explicit false output flags distinctly."""
    cat = Catalog.from_dict(
        {
            "presets": {
                "peer_off": {"peers": {"px4_sitl": None}},
                "peer_on": {"peers": {"px4_sitl": {"ref": "acme/px4@1111111", "kwargs": {"airframe": "quad"}}}},
                "log_off": {"output": {"log": False}},
            }
        }
    )
    out = cli.format_catalog(cat)
    assert "(empty)" not in out
    assert "peers: px4_sitl=off" in out
    assert "peers: px4_sitl=acme/px4@1111111(airframe='quad')" in out
    assert "log=false" in out


def test_run_exits_cleanly_without_traceback_on_missing_github_credentials(tmp_path, monkeypatch):
    """``nexus run`` catches missing GitHub credentials as ``RunError`` and exits with a ``nexus:`` diagnostic."""
    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: (_ for _ in ()).throw(FileNotFoundError(cmd[0])))
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n"
        "  priv:\n"
        '    usd: { url: "github://acme/assets/releases/v1/priv.usdz", sha256: "' + "a" * 64 + '" }\n'
    )
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", "priv", "--scene", "empty", "--device", "cpu"])

    with pytest.raises(SystemExit) as exc:
        cli.main()
    msg = str(exc.value)
    assert msg.startswith("nexus: ")
    assert "github://acme/assets/releases/v1/priv.usdz" in msg
    assert "NEXUS_GITHUB_TOKEN" in msg


def test_run_exits_cleanly_without_traceback_on_catalog_error(tmp_path, monkeypatch):
    """``nexus run`` catches ``CatalogError`` on unknown presets and exits with a ``nexus:`` diagnostic."""
    work = _empty_dir(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", "quad", "--scene", "empty", "--preset", "typo"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    msg = str(exc.value)
    assert msg.startswith("nexus: ")
    assert "typo" in msg
    assert "px4_sitl" in msg

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "run",
            "--vehicle",
            "quad",
            "--scene",
            "empty",
            "--preset",
            "typo",
        ],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "nexus: unknown preset 'typo'" in proc.stderr


def test_run_exits_cleanly_without_traceback_on_duplicate_yaml_keys(tmp_path, monkeypatch):
    """``nexus run`` catches ``yaml.YAMLError`` on duplicate keys in a project catalog without a traceback."""
    work = _empty_dir(tmp_path, monkeypatch)
    (work / "nexus.catalog.yaml").write_text(
        "presets:\n  dup:\n    runtime: { seed: 1 }\n  dup:\n    runtime: { seed: 2 }\n"
    )
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", "quad", "--scene", "empty", "--preset", "dup"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    msg = str(exc.value)
    assert msg.startswith("nexus: ")
    assert "duplicate" in msg.lower()
    assert "dup" in msg

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "run",
            "--vehicle",
            "quad",
            "--scene",
            "empty",
            "--preset",
            "dup",
        ],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "nexus:" in proc.stderr
    assert "dup" in proc.stderr


def test_run_exits_cleanly_without_traceback_on_catalog_validation_error(tmp_path, monkeypatch):
    """``nexus run`` catches Pydantic ``ValidationError`` on invalid project catalogs without a traceback."""
    work = _empty_dir(tmp_path, monkeypatch)
    (work / "nexus.catalog.yaml").write_text("presets:\n  bad_dt:\n    runtime: { dt: 0 }\n")
    monkeypatch.setattr("sys.argv", ["nexus", "run", "--vehicle", "quad", "--scene", "empty", "--preset", "bad_dt"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    msg = str(exc.value)
    assert msg.startswith("nexus: ")
    assert "dt" in msg

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "run",
            "--vehicle",
            "quad",
            "--scene",
            "empty",
            "--preset",
            "bad_dt",
        ],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "nexus:" in proc.stderr
    assert "dt" in proc.stderr


def test_run_exits_cleanly_without_traceback_on_missing_mount_prim(tmp_path, monkeypatch):
    """``nexus run`` catches ``AssetValueError`` on missing mount targets and exits cleanly without a traceback."""
    work = _empty_dir(tmp_path, monkeypatch)
    (work / "veh.usda").write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n')
    (work / "pod.usda").write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" {}\n')
    (work / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (work / "nexus.catalog.yaml").write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "layers:\n  bad_mount:\n    usd: { path: pod.usda }\n    mount: MissingMount\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
    )
    argv = ["nexus", "run", "--vehicle", "v", "--scene", "s", "--layer", "bad_mount", "--device", "cpu"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    msg = str(exc.value)
    assert msg.startswith("nexus: ")
    assert "MissingMount" in msg

    proc = subprocess.run(
        [sys.executable, "-m", "nexus_uav._src.cli.main", *argv[1:]],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "nexus:" in proc.stderr
    assert "MissingMount" in proc.stderr


def test_console_script_list_runs(tmp_path):
    """The installed ``nexus list`` console script exits 0 and prints the catalog."""
    exe = shutil.which("nexus")
    assert exe, "no `nexus` command on PATH"
    work = tmp_path / "empty"
    work.mkdir()
    out = subprocess.run([exe, "list"], cwd=work, check=False, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "Vehicles:" in out.stdout
    assert "astro_max_fpv" in out.stdout
    assert "Scenes:" in out.stdout
    assert "powerline" in out.stdout


def test_list_exits_cleanly_without_traceback_on_asset_error(tmp_path, monkeypatch):
    """``nexus list`` catches ``AssetError`` during local Universal Scene Description (USD) hashing without a traceback."""
    pytest.importorskip("pxr")
    from nexus_uav._src.usd import snapshot as snapshot_mod

    work = _empty_dir(tmp_path, monkeypatch)
    (work / "shared.usda").write_text('#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S" {}\n')
    veh_dir = work / "vehicles"
    veh_dir.mkdir()
    (veh_dir / "v.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "Part" (\n        prepend references = @shared.usda@\n    ) {}\n'
        "}\n"
    )
    (work / "nexus.catalog.yaml").write_text("vehicles:\n  v:\n    usd: { path: vehicles/v.usda }\n")

    monkeypatch.delenv("PXR_AR_DEFAULT_SEARCH_PATH", raising=False)
    monkeypatch.setattr(snapshot_mod, "_detach_and_chdir_thread", lambda _target: False)
    with snapshot_mod._SEARCH_PATH_LOCK:
        saved_recorded = snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS
        snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = None
    try:
        monkeypatch.setattr("sys.argv", ["nexus", "list"])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        msg = str(exc.value)
        assert msg.startswith("nexus: ")
        assert "shared.usda" in msg
    finally:
        with snapshot_mod._SEARCH_PATH_LOCK:
            snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = saved_recorded


def test_list_redacts_sensitive_preset_env_and_nested_credentials(tmp_path, monkeypatch, capsys):
    """``nexus list`` redacts sensitive preset peer and controller fields recursively before printing."""
    work = _empty_dir(tmp_path, monkeypatch)
    (work / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  secret_preset:\n"
        "    controllers:\n"
        "      - name: custom_ctrl\n"
        "        kwargs:\n"
        "          gain: 2.0\n"
        "          token: ctrl_tok_secret\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        '          image: "alpine:3.19"\n'
        '          env: ["API_KEY=private_val"]\n'
        "      custom_peer:\n"
        "        kwargs:\n"
        "          options:\n"
        "            token: tok_secret\n"
        "            mode: fast\n"
    )
    monkeypatch.setattr("sys.argv", ["nexus", "list"])
    cli.main()
    out = capsys.readouterr().out
    assert "secret_preset" in out
    assert "alpine:3.19" in out
    assert "mode" in out and "fast" in out
    assert "gain=2.0" in out
    assert "<redacted>" in out
    for secret in ("private_val", "API_KEY", "tok_secret", "ctrl_tok_secret"):
        assert secret not in out
