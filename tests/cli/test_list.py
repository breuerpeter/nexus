"""Tests for ``nexus list`` catalog inspection and subcommand dispatch."""

from __future__ import annotations

import importlib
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
        "  astro_max_base  usd: astro_max_base.usdz\n"
        "  astro_max_fpv   base: astro_max_base  layers: fpv_camera.usdz\n"
        "  quad            usd: quad.usdz\n"
        "\n"
        "Scenes:\n"
        "  empty      usd: empty.usdz\n"
        "  powerline  usd: powerline.usdz\n"
        "  slalom     usd: slalom.usdz\n"
    )


def test_list_merges_installed_package_catalog_with_flat_composed_and_override(
    tmp_path, monkeypatch, capsys, caplog, install_package
):
    """``nexus list`` merges ``nexus.catalog`` entry-point packages, including overrides and multi-layer vehicles."""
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
                "scenes:\n"
                "  acme_yard:\n"
                '    usd: { name: acme_yard, sha256: "5555" }\n'
                "  empty:\n"
                '    usd: { url: "file:///acme/custom_empty.usda", sha256: "6666" }\n'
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
        "  acme_alias      base: quad\n"
        "  acme_flat       usd: acme_flat.usda\n"
        "  acme_multi      base: astro_max_fpv  layers: lidar_top.usdz, payload_cam.usda\n"
        "  astro_max_base  usd: astro_max_base.usdz\n"
        "  astro_max_fpv   base: astro_max_base  layers: custom_fpv.usdz\n"
        "  quad            usd: quad.usdz\n"
        "\n"
        "Scenes:\n"
        "  acme_yard  usd: acme_yard.usdz\n"
        "  empty      usd: custom_empty.usda\n"
        "  powerline  usd: powerline.usdz\n"
        "  slalom     usd: slalom.usdz\n"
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
    """``nexus list`` never hits the network, calls ``fetch``, or invokes package ``s3_credentials``."""
    install_package(
        "private_drones",
        {
            "__init__.py": (
                'def s3_credentials():\n    raise AssertionError("nexus list must not call s3_credentials")\n'
            ),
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
    assert "private_drones" not in sys.modules
    assert "s3_quad" in out
    assert "s3_cam" in out
    assert "base: s3_quad  layers: s3_camera.usdz" in out


def test_list_imports_no_heavy_packages_or_catalog_initializers(tmp_path):
    """``nexus list`` imports no heavy stacks and skips ``__init__.py`` for installed catalog packages."""
    site = tmp_path / "site-packages"
    pkg = site / "heavy_drones"
    sub = pkg / "nested"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text('raise AssertionError("parent __init__.py must not run during nexus list")\n')
    (pkg / "nexus.catalog.yaml").write_text(
        'vehicles:\n  heavy_quad:\n    usd: { url: "file:///heavy/quad.usda", sha256: "1111" }\n'
    )
    (sub / "__init__.py").write_text('raise AssertionError("subpackage __init__.py must not run during nexus list")\n')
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
        "[nexus.catalog]\nheavy = heavy_drones\nheavy_nested = heavy_drones.nested\n"
    )

    script = (
        "import json, sys\n"
        "blocked = ('newton', 'warp', 'numpy', 'scipy', 'pymavlink', 'docker', 'rerun', 'ulog_rrd', "
        "'boto3', 'botocore', 'ovnewton', 'ovrtx', 'ovstage', 'torch')\n"
        "for name in blocked:\n"
        "    sys.modules[name] = None\n"
        "from nexus_uav._src.cli.main import main\n"
        "main(['list'])\n"
        "loaded = [name for name in blocked if sys.modules.get(name) is not None]\n"
        "pkg_loaded = [name for name in ('heavy_drones', 'heavy_drones.nested') if name in sys.modules]\n"
        "print('LOADED:' + json.dumps(loaded))\n"
        "print('PKG_LOADED:' + json.dumps(pkg_loaded))\n"
    )
    work = tmp_path / "fresh"
    work.mkdir()
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{site}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(site)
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
    assert "LOADED:[]" in proc.stdout
    assert "PKG_LOADED:[]" in proc.stdout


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
    """Formatting an empty catalog renders explicit placeholders under both sections."""
    assert cli.format_catalog(Catalog()) == "Vehicles:\n  (none)\n\nScenes:\n  (none)"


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
