"""Tests for Tier 2 OpenUSD no-code schema generation (``nexus gen-schema``) and Pure Plant assets."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nexus_uav.sdk import generate_schema_files, validate_schema_dir

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "nexus_uav" / "_src" / "usd"


def test_core_usd_plugin_matches_nexus_gen_schema_byte_for_byte():
    """Core's 15 physical schemas regenerate ``plugInfo.json`` and ``generatedSchema.usda`` deterministically."""
    from nexus_uav._src.usd.schema_gen import discover_schemas

    specs, _ = discover_schemas("nexus_uav._src.usd.schemas")
    assert [spec.schema_id for spec in specs] == [
        "NexusImuAPI",
        "NexusMagAPI",
        "NexusBaroAPI",
        "NexusGpsAPI",
        "NexusCameraAPI",
        "NexusThermalCameraAPI",
        "NexusLidarAPI",
        "NexusPropellerAPI",
        "NexusDragAPI",
        "NexusEscAPI",
        "NexusBatteryAPI",
        "NexusMotorAPI",
        "NexusTorqueMotorAPI",
        "NexusGimbalControllerAPI",
        "NexusSceneAPI",
    ]
    plug_path, usda_path = generate_schema_files(
        "nexus_uav._src.usd.schemas",
        PLUGIN_DIR,
        check=True,
        validate=True,
    )
    assert plug_path == PLUGIN_DIR / "plugInfo.json"
    assert usda_path == PLUGIN_DIR / "generatedSchema.usda"


def test_cli_gen_schema_check_exits_zero_for_core_plugin():
    """``nexus gen-schema --check`` passes cleanly against the committed core schema files."""
    proc = subprocess.run(
        [sys.executable, "-m", "nexus_uav._src.cli.main", "gen-schema", "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Verified" in proc.stdout and "plugInfo.json" in proc.stdout and "generatedSchema.usda" in proc.stdout


def test_cli_gen_schema_generates_and_validates_external_package_schemas(tmp_path: Path):
    """``nexus gen-schema`` generates a standalone package's ``plugInfo.json`` + ``generatedSchema.usda`` and OpenUSD loads it."""
    pkg = tmp_path / "acme_payload"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "schemas.py").write_text(
        """\"\"\"External hardware schemas for testing ``nexus gen-schema``.\"\"\"

from nexus_uav.sdk import Attr, Rel, Schema


class AcmeWinchAPI(Schema):
    \"\"\"Physical winch mechanism on a vehicle body.\"\"\"

    applies_to = ("Xformable",)
    max_load = Attr(25.0, doc="Maximum line load.", value_range="(0, inf)", units="newtons")
    cable_length = Attr(10.0, doc="Spool cable length.", value_range="(0, inf)", units="meters")
    serial_id = Attr("", doc="Optional factory serial string.")
    controls = Rel("inputs:controls", doc="Optional controller writing winch commands.")
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "acme_usd_plugin"
    env = {**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)}

    gen = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "gen-schema",
            "acme_payload.schemas",
            "--output",
            str(out_dir),
            "--plugin-name",
            "acme_payload",
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert gen.returncode == 0, gen.stdout + gen.stderr
    assert (out_dir / "plugInfo.json").is_file()
    assert (out_dir / "generatedSchema.usda").is_file()

    # Check mode verifies byte-for-byte determinism without modifying files.
    chk = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexus_uav._src.cli.main",
            "gen-schema",
            "acme_payload.schemas",
            "--output",
            str(out_dir),
            "--plugin-name",
            "acme_payload",
            "--check",
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0, chk.stdout + chk.stderr

    # Verify OpenUSD Plug.Registry + Usd.SchemaRegistry loads the standalone plugin with exact fallbacks.
    validate_schema_dir(out_dir)
    probe = (
        "import json\n"
        "from pxr import Plug, Usd\n"
        f"Plug.Registry().RegisterPlugins([{str(out_dir)!r}])\n"
        "d = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition('AcmeWinchAPI')\n"
        "assert d is not None\n"
        "props = sorted(d.GetPropertyNames())\n"
        "fallbacks = {n: d.GetAttributeFallbackValue(n) for n in props if d.GetAttributeDefinition(n)}\n"
        "print('>', json.dumps([props, fallbacks]))\n"
    )
    res = subprocess.run([sys.executable, "-c", probe], check=True, capture_output=True, text=True)
    line = next(r[2:] for r in res.stdout.splitlines() if r.startswith("> "))
    props, fallbacks = json.loads(line)
    assert props == [
        "nexus:cableLength",
        "nexus:inputs:controls",
        "nexus:maxLoad",
        "nexus:serialId",
    ]
    assert fallbacks == {
        "nexus:cableLength": pytest.approx(10.0),
        "nexus:maxLoad": pytest.approx(25.0),
        "nexus:serialId": "",
    }


def test_bundled_catalog_vehicles_are_pure_plant():
    """Bundled catalog vehicles (``quad``, ``astro_max_base``, ``astro_max_fpv``) carry zero non-plant schemas."""
    from pxr import Usd

    from nexus_uav._src.build.launch import resolve_vehicle_usd
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.usd import schema_names

    allowed = set(schema_names())
    assert len(allowed) == 15
    for vehicle_name in ("quad", "astro_max_base", "astro_max_fpv"):
        vehicle_usd, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle(vehicle_name).set_scene("empty"))
        stage = Usd.Stage.Open(vehicle_usd.cfg["usd_path"])
        applied = {
            schema for prim in stage.Traverse() for schema in prim.GetAppliedSchemas() if schema.startswith("Nexus")
        }
        assert applied <= allowed, f"{vehicle_name} has non-plant schemas: {applied - allowed}"
        for prim in stage.Traverse():
            assert prim.GetName() not in ("Controller", "Px4Sitl"), f"{vehicle_name} still has {prim.GetPath()}"
            assert not prim.HasRelationship("nexus:controller"), (
                f"{vehicle_name} still has nexus:controller on {prim.GetPath()}"
            )
