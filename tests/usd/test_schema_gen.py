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


def _authored_api_schemas(stage) -> set[str]:
    """Return every authored ``apiSchemas`` token across all composed prim specs, including unregistered schemas."""
    from pxr import Usd

    found: set[str] = set()
    for prim in stage.TraverseAll():
        for schema in prim.GetAppliedSchemas():
            found.add(str(schema))
        for spec in prim.GetPrimStack():
            list_op = spec.GetInfo("apiSchemas")
            if list_op is None:
                continue
            for items in (
                list_op.explicitItems,
                list_op.prependedItems,
                list_op.appendedItems,
                list_op.addedItems,
                list_op.orderedItems,
            ):
                for token in items:
                    found.add(str(token))
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        for schema in prim.GetAppliedSchemas():
            found.add(str(schema))
    return found


def test_schema_gen_preserves_round_trip_numbers_validates_fallbacks_and_rejects_crlf(tmp_path: Path):
    """``nexus gen-schema`` preserves double/vector/array precision, validates fallback values, and catches line-ending drift."""
    from nexus_uav.sdk import Attr, Schema

    class _PrecisionSensorAPI(Schema):
        """High-precision test schema."""

        schema_id = "PrecisionSensorAPI"
        applies_to = ("Xformable",)
        lat = Attr(47.397742, usd_type="double", doc="Geodetic latitude.")
        origin = Attr((47.397742, 8.545594, 488.123456), usd_type="double3", doc="Geodetic origin.")
        curve = Attr(((0.0, 21.125), (1.0, 25.875)), usd_type="float2[]", doc="Curve samples.")
        bias = Attr(1.2345678, usd_type="float", doc="Float bias.")

    out_dir = tmp_path / "prec_plugin"
    plug_path, usda_path = generate_schema_files(
        [_PrecisionSensorAPI],
        out_dir,
        plugin_name="prec_plugin",
        validate=True,
    )
    usda_text = usda_path.read_text(encoding="utf-8")
    assert "47.397742" in usda_text
    assert "8.545594" in usda_text
    assert "488.123456" in usda_text
    assert b"\r\n" not in plug_path.read_bytes()
    assert b"\r\n" not in usda_path.read_bytes()

    # Exact byte-for-byte check passes initially.
    generate_schema_files([_PrecisionSensorAPI], out_dir, plugin_name="prec_plugin", check=True, validate=True)

    # Replacing line feeds with carriage-return line-feed bytes must fail --check (byte-for-byte comparison).
    crlf_bytes = usda_path.read_bytes().replace(b"\n", b"\r\n")
    usda_path.write_bytes(crlf_bytes)
    with pytest.raises(ValueError, match="out of date"):
        generate_schema_files([_PrecisionSensorAPI], out_dir, plugin_name="prec_plugin", check=True, validate=False)

    # Tampering a fallback value in generatedSchema.usda must fail validate_schema_dir(..., schemas=...).
    tampered = usda_text.replace("47.397742", "47.0", 1)
    usda_path.write_bytes(tampered.encode("utf-8"))
    with pytest.raises(ValueError, match="fallback"):
        validate_schema_dir(out_dir, schemas=[_PrecisionSensorAPI])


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
        authored_nexus = {schema for schema in _authored_api_schemas(stage) if schema.startswith("Nexus")}
        assert authored_nexus <= allowed, f"{vehicle_name} has non-plant schemas: {authored_nexus - allowed}"
        for prim in stage.TraverseAll():
            assert prim.GetName() not in ("Controller", "Px4Sitl"), f"{vehicle_name} still has {prim.GetPath()}"
            assert not prim.HasRelationship("nexus:controller"), (
                f"{vehicle_name} still has nexus:controller on {prim.GetPath()}"
            )


def test_pure_plant_schema_audit_catches_unregistered_retired_schemas_in_referenced_layers(tmp_path: Path):
    """``_authored_api_schemas`` detects retired unregistered schemas even when composed through a reference."""
    from pxr import Usd

    from nexus_uav._src.usd import schema_names

    ref_file = tmp_path / "payload.usda"
    ref_file.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Payload"\n)\n'
        'def Xform "Payload" (\n    prepend apiSchemas = ["NexusControllerRoleAPI", "NexusPx4API_1"]\n) {}\n',
        encoding="utf-8",
    )
    root_file = tmp_path / "vehicle.usda"
    root_file.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Veh"\n)\n'
        f'def Xform "Veh" {{\n    def Xform "Mount" (prepend references = @{ref_file.name}@) {{}}\n}}\n',
        encoding="utf-8",
    )
    stage = Usd.Stage.Open(str(root_file))
    authored_nexus = {schema for schema in _authored_api_schemas(stage) if schema.startswith("Nexus")}
    disallowed = authored_nexus - set(schema_names())
    assert disallowed == {"NexusControllerRoleAPI", "NexusPx4API_1"}


def test_validate_schema_dir_rejects_missing_declared_default_and_mismatched_usd_type(tmp_path: Path):
    """``validate_schema_dir`` fails if a declared default disappears or a registered attribute changes type."""
    from nexus_uav.sdk import Attr, Schema

    class PrecisionGeoAPI(Schema):
        """Precision geographic coordinates."""

        applies_to = ("Gprim",)
        lat: float = Attr(47.397742, usd_type="double", doc="Latitude.", value_range="[-90, 90]", units="deg")
        count: int = Attr(3, doc="Count.", value_range="[0, inf)", units="none")

    out_dir = tmp_path / "strict_val"
    _, usda_path = generate_schema_files([PrecisionGeoAPI], out_dir, plugin_name="strict_val", validate=True)
    orig_text = usda_path.read_text(encoding="utf-8")

    # 1) Removing a declared attribute default fails validation even when prop.default is None.
    assert "double nexus:lat = 47.397742" in orig_text
    usda_path.write_bytes(orig_text.replace("double nexus:lat = 47.397742", "double nexus:lat").encode("utf-8"))
    with pytest.raises(ValueError, match="missing expected fallback"):
        validate_schema_dir(out_dir, schemas=[PrecisionGeoAPI])

    # 2) Changing the registered attribute type (double -> float) fails validation.
    usda_path.write_bytes(
        orig_text.replace("double nexus:lat = 47.397742", "float nexus:lat = 47.397742").encode("utf-8")
    )
    with pytest.raises(ValueError, match=r"registered type 'float' != expected 'double'"):
        validate_schema_dir(out_dir, schemas=[PrecisionGeoAPI])


def test_generate_schema_files_resolves_postponed_type_aliases_from_file_and_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Loading a ``.py`` file with ``from __future__ import annotations`` and local aliases matches module import."""
    import sys

    src_dir = tmp_path / "alias_pkg"
    src_dir.mkdir()
    src_file = src_dir / "alias_schemas.py"
    src_file.write_text(
        "from __future__ import annotations\n"
        "from nexus_uav.sdk import Attr, Schema\n\n"
        "Vec3 = tuple[float, float, float]\n\n"
        "class AliasSensorAPI(Schema):\n"
        '    """Sensor using postponed module-local type aliases."""\n'
        '    applies_to = ("Gprim",)\n'
        '    axis: Vec3 = Attr((0.0, 0.0, 1.0), doc="Axis.", value_range="[-1, 1]", units="none")\n',
        encoding="utf-8",
    )
    out_from_file = tmp_path / "out_file"
    out_from_mod = tmp_path / "out_mod"
    plug_file, usda_file = generate_schema_files(src_file, out_from_file, plugin_name="alias_plug", validate=True)

    monkeypatch.syspath_prepend(str(src_dir))
    try:
        plug_mod, usda_mod = generate_schema_files(
            "alias_schemas", out_from_mod, plugin_name="alias_plug", validate=True
        )
    finally:
        sys.modules.pop("alias_schemas", None)

    assert plug_file.read_bytes() == plug_mod.read_bytes()
    assert usda_file.read_bytes() == usda_mod.read_bytes()
    assert "float3 nexus:axis = (0, 0, 1)" in usda_file.read_text(encoding="utf-8")


def test_schema_gen_rejects_incompatible_and_lossy_typed_defaults():
    """``Schema`` rejects mismatched or lossy defaults such as string bools or float ints before emitting files."""
    from nexus_uav.sdk import Attr, Schema

    bad_cases = [
        ("bool", "false"),
        ("bool", 1),
        ("int", 1.5),
        ("int", True),
        ("uint", -1),
        ("float", "1.0"),
        ("float", True),
        ("double", float("nan")),
        ("string", 123),
        ("float3", (1.0, "bad", 3.0)),
        ("float3", (1.0, 2.0)),
        ("int[]", (1, 2.5)),
    ]
    for usd_type, bad_default in bad_cases:
        with pytest.raises(ValueError):

            class _BadSchema(Schema):
                val = Attr(bad_default, usd_type=usd_type, doc="Bad default.")


def test_generate_schema_files_validates_identifiers_and_preserves_existing_files_on_failure(tmp_path: Path):
    """Invalid identifiers fail up front and failed OpenUSD validation leaves pre-existing outputs untouched."""
    from nexus_uav._src.usd.schema_gen import NO_DEFAULT, AttrSpec, SchemaSpec
    from nexus_uav.sdk import Attr, Schema

    # 1) Invalid attribute name and schema_id fail at class definition.
    with pytest.raises(ValueError, match="invalid OpenUSD property name"):

        class _BadAttrAPI(Schema):
            val = Attr(1.0, name="bad-name", doc="Bad.")

    with pytest.raises(ValueError, match="invalid OpenUSD schema_id"):

        class _BadIdAPI(Schema):
            schema_id = "bad-schema"

    # 2) Valid initial generation writes outputs; a later failing generation keeps them byte-for-byte intact.
    class _GoodAPI(Schema):
        """Valid schema."""

        schema_id = "GoodAtomicAPI"
        applies_to = ("Gprim",)
        gain: float = Attr(1.0, doc="Gain.")

    out_dir = tmp_path / "atomic_plugin"
    plug_path, usda_path = generate_schema_files([_GoodAPI], out_dir, plugin_name="atomic_plug", validate=True)
    orig_plug = plug_path.read_bytes()
    orig_usda = usda_path.read_bytes()

    bad_no_default = SchemaSpec(
        schema_id="BadTypeAtomicAPI",
        type_name="BadTypeAtomicAPI",
        doc="Bad Universal Scene Description type.",
        applies_to=("Gprim",),
        builtin_schemas=(),
        schema_kind="singleApplyAPI",
        properties=(
            AttrSpec(
                name="nexus:bogus",
                usd_type="notAUsdType",
                default=NO_DEFAULT,
                doc="Bogus.",
                value_range="",
                units="",
            ),
        ),
    )
    with pytest.raises(ValueError, match="OpenUSD schema validation failed"):
        generate_schema_files([bad_no_default], out_dir, plugin_name="atomic_plug", validate=True)
    assert plug_path.read_bytes() == orig_plug
    assert usda_path.read_bytes() == orig_usda


def test_schema_rejects_unsupported_multiple_apply_api_kind():
    """``Schema`` rejects ``multipleApplyAPI`` and any unknown ``schema_kind``."""
    from nexus_uav.sdk import Attr, Schema

    with pytest.raises(ValueError, match="singleApplyAPI"):

        class _MultiApplyAPI(Schema):
            schema_kind = "multipleApplyAPI"  # type: ignore[assignment]
            gain: float = Attr(1.0, doc="Gain.")

    with pytest.raises(ValueError, match="singleApplyAPI"):

        class _UnknownKindAPI(Schema):
            schema_kind = "typedSchema"  # type: ignore[assignment]
            gain: float = Attr(1.0, doc="Gain.")


def test_schema_rejects_bare_string_and_invalid_identifiers_in_sequence_metadata():
    """``applies_to`` and ``builtin_schemas`` reject bare strings and invalid OpenUSD identifiers."""
    from nexus_uav.sdk import Attr, Schema

    with pytest.raises(TypeError, match=r"applies_to.*not str"):

        class _BareAppliesToAPI(Schema):
            applies_to = "Xformable"  # type: ignore[assignment]
            gain: float = Attr(1.0, doc="Gain.")

    with pytest.raises(TypeError, match=r"builtin_schemas.*not str"):

        class _BareBuiltinAPI(Schema):
            builtin_schemas = "NewtonSiteAPI"  # type: ignore[assignment]
            gain: float = Attr(1.0, doc="Gain.")

    with pytest.raises(ValueError, match="invalid OpenUSD applies_to"):

        class _BadAppliesToIdAPI(Schema):
            applies_to = ("Bad-Target",)
            gain: float = Attr(1.0, doc="Gain.")

    with pytest.raises(ValueError, match="invalid OpenUSD builtin_schemas"):

        class _BadBuiltinIdAPI(Schema):
            builtin_schemas = ("123Invalid",)
            gain: float = Attr(1.0, doc="Gain.")


def test_schema_rejects_non_nexus_namespace_foreign_attr_and_propertyless_schema(tmp_path: Path):
    """Schemas require ``namespace='nexus'``, ``nexus:`` properties, and at least one property."""
    from nexus_uav._src.usd.schema_gen import AttrSpec, SchemaSpec
    from nexus_uav.sdk import Attr, Rel, Schema

    with pytest.raises(ValueError, match="namespace='nexus'"):

        class _AcmeNsAPI(Schema):
            namespace = "acme"
            rate: float = Attr(100.0, doc="Rate.")

    with pytest.raises(ValueError, match="non-'nexus' namespace"):

        class _ForeignAttrAPI(Schema):
            rate: float = Attr(100.0, name="acme:rate", doc="Rate.")

    with pytest.raises(ValueError, match="non-'nexus' namespace"):

        class _ForeignRelAPI(Schema):
            target = Rel("acme:target", doc="Target.")

    with pytest.raises(ValueError, match="at least one 'nexus:' property"):

        class _EmptyPropsAPI(Schema):
            applies_to = ("Xformable",)

    empty_spec = SchemaSpec(
        schema_id="EmptyManualAPI",
        type_name="EmptyManualAPI",
        doc="Empty.",
        applies_to=("Xformable",),
        builtin_schemas=(),
        schema_kind="singleApplyAPI",
        properties=(),
    )
    with pytest.raises(ValueError, match="at least one 'nexus:' property"):
        generate_schema_files([empty_spec], tmp_path / "empty_spec", plugin_name="empty_spec", validate=False)

    foreign_spec = SchemaSpec(
        schema_id="ForeignManualAPI",
        type_name="ForeignManualAPI",
        doc="Foreign.",
        applies_to=("Xformable",),
        builtin_schemas=(),
        schema_kind="singleApplyAPI",
        properties=(AttrSpec(name="acme:rate", usd_type="float", default=1.0, doc="", value_range="", units=""),),
    )
    with pytest.raises(ValueError, match="must start with 'nexus:'"):
        generate_schema_files([foreign_spec], tmp_path / "foreign_spec", plugin_name="foreign_spec", validate=False)

    # Tampering generatedSchema.usda to drop nexus: properties fails validate_schema_dir.
    class _ValidOneAPI(Schema):
        schema_id = "ValidOneAPI"
        applies_to = ("Xformable",)
        gain: float = Attr(1.0, doc="Gain.")

    out_dir = tmp_path / "tamper_no_nexus_props"
    _, usda_path = generate_schema_files([_ValidOneAPI], out_dir, plugin_name="tamper_plug", validate=True)
    usda_path.write_text(usda_path.read_text(encoding="utf-8").replace("nexus:gain", "acme:gain"), encoding="utf-8")
    with pytest.raises(ValueError, match="defines no 'nexus:' properties"):
        validate_schema_dir(out_dir)


def test_schema_gen_rejects_unknown_builtin_schema_and_preserves_existing_files(tmp_path: Path):
    """Misspelled ``builtin_schemas`` fail OpenUSD validation loudly and leave existing generated files untouched."""
    from nexus_uav.sdk import Attr, Schema

    class _GoodSiteAPI(Schema):
        schema_id = "GoodSiteAPI"
        applies_to = ("Gprim",)
        builtin_schemas = ("NewtonSiteAPI",)
        rate: float = Attr(100.0, doc="Sample rate.")

    class _TypoBuiltinAPI(Schema):
        schema_id = "TypoBuiltinAPI"
        applies_to = ("Gprim",)
        builtin_schemas = ("NewtonSietAPI",)
        rate: float = Attr(100.0, doc="Sample rate.")

    out_dir = tmp_path / "ext_builtin_plug"
    plug_path, usda_path = generate_schema_files([_GoodSiteAPI], out_dir, plugin_name="ext_builtin_plug", validate=True)
    orig_plug = plug_path.read_bytes()
    orig_usda = usda_path.read_bytes()

    with pytest.raises(ValueError, match="NewtonSietAPI"):
        generate_schema_files([_TypoBuiltinAPI], out_dir, plugin_name="ext_builtin_plug", validate=True)
    assert plug_path.read_bytes() == orig_plug
    assert usda_path.read_bytes() == orig_usda

    # Standalone validate_schema_dir (with schemas=None) also rejects misspelled apiSchemas in generatedSchema.usda.
    usda_path.write_text(
        usda_path.read_text(encoding="utf-8").replace("NewtonSiteAPI", "NewtonSietAPI"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="NewtonSietAPI"):
        validate_schema_dir(out_dir)


def test_schema_gen_module_attr_preserves_plugin_metadata_byte_for_byte(tmp_path: Path):
    """``module:attr`` schema sources preserve ``PLUGIN_NAME``, ``LAYER_DOC``, and ``RETIRED_SCHEMAS``."""
    dir_mod = tmp_path / "from_mod"
    dir_attr = tmp_path / "from_attr"
    mod_plug, mod_usda = generate_schema_files("nexus_uav._src.usd.schemas", dir_mod, validate=False)
    attr_plug, attr_usda = generate_schema_files("nexus_uav._src.usd.schemas:SCHEMAS", dir_attr, validate=True)

    assert attr_plug.read_bytes() == mod_plug.read_bytes()
    assert attr_usda.read_bytes() == mod_usda.read_bytes()
    plug_json = json.loads(attr_plug.read_text(encoding="utf-8"))
    assert plug_json["Plugins"][0]["Name"] == "nexus"
    assert "NexusPx4API_1" in plug_json["Plugins"][0]["Info"]["NexusRetiredSchemas"]


def test_schema_gen_external_package_resolves_core_nexus_builtin_schema(tmp_path: Path):
    """External package schemas referencing core nexus schemas in ``builtin_schemas`` pass OpenUSD validation."""
    from nexus_uav.sdk import Attr, Schema

    class _ResidualAeroExtAPI(Schema):
        schema_id = "ResidualAeroExtAPI"
        applies_to = ("Xformable",)
        builtin_schemas = ("NexusDragAPI",)
        residual_gain: float = Attr(0.0, doc="Residual aerodynamic gain.")

    class _BadTypoExtAPI(Schema):
        schema_id = "BadTypoExtAPI"
        applies_to = ("Xformable",)
        builtin_schemas = ("NewtonSietAPI",)
        residual_gain: float = Attr(0.0, doc="Residual aerodynamic gain.")

    out_dir = tmp_path / "ext_aero_plug"
    plug_path, usda_path = generate_schema_files([_ResidualAeroExtAPI], out_dir, plugin_name="ext_aero", validate=True)
    assert plug_path.is_file() and usda_path.is_file()
    assert validate_schema_dir(out_dir) == ["ResidualAeroExtAPI"]

    with pytest.raises(ValueError, match="NewtonSietAPI"):
        generate_schema_files([_BadTypoExtAPI], tmp_path / "bad_typo_plug", plugin_name="bad_typo", validate=True)


def test_schema_gen_rejects_plugin_name_and_schema_collisions_with_core_and_installed_plugins(
    tmp_path: Path, monkeypatch
):
    """External schema generation fails loudly on ``Plugin.Name`` or schema collisions with core or other plugins."""
    import importlib.metadata
    from types import SimpleNamespace

    import nexus_uav._src.usd as usd_pkg
    from nexus_uav.sdk import Attr, Schema

    class _AcmeWinchAPI(Schema):
        schema_id = "AcmeWinchAPI"
        applies_to = ("Xformable",)
        max_load: float = Attr(10.0, doc="Maximum winch load.")

    class _CoreDragCollisionAPI(Schema):
        schema_id = "NexusDragAPI"
        applies_to = ("Xformable",)
        gain: float = Attr(1.0, doc="Colliding schema identifier.")

    # 1) External package colliding on core's Plugin.Name ("nexus") fails loudly.
    hijack_name_dir = tmp_path / "hijack_core_name"
    with pytest.raises(ValueError, match=r"plugin name collision.*nexus"):
        generate_schema_files([_AcmeWinchAPI], hijack_name_dir, plugin_name="nexus", validate=True)
    generate_schema_files([_AcmeWinchAPI], hijack_name_dir, plugin_name="nexus", validate=False)
    with pytest.raises(ValueError, match=r"plugin name collision.*nexus"):
        validate_schema_dir(hijack_name_dir)

    # 2) External package redefining an existing core schema identifier ("NexusDragAPI") fails loudly.
    hijack_schema_dir = tmp_path / "hijack_core_schema"
    with pytest.raises(ValueError, match=r"collision.*NexusDragAPI"):
        generate_schema_files([_CoreDragCollisionAPI], hijack_schema_dir, plugin_name="acme_plug", validate=True)
    generate_schema_files([_CoreDragCollisionAPI], hijack_schema_dir, plugin_name="acme_plug", validate=False)
    with pytest.raises(ValueError, match=r"collision.*NexusDragAPI"):
        validate_schema_dir(hijack_schema_dir)

    # 3) Regenerating core nexus_uav/_src/usd itself passes cleanly.
    generate_schema_files("nexus_uav._src.usd.schemas", PLUGIN_DIR, check=True, validate=True)
    assert "NexusDragAPI" in validate_schema_dir(PLUGIN_DIR)

    # 4) Colliding with an unrelated installed plugin fails loudly, while regenerating that plugin in place passes.
    installed_alpha_dir = tmp_path / "installed_alpha"
    generate_schema_files([_AcmeWinchAPI], installed_alpha_dir, plugin_name="alpha_plug", validate=True)

    fake_ep = SimpleNamespace(module="alpha_pkg.plugin")
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group=None: [fake_ep])
    monkeypatch.setattr(
        usd_pkg, "_package_dirs", lambda mod: [installed_alpha_dir] if mod == "alpha_pkg.plugin" else []
    )

    class _OtherSchemaAPI(Schema):
        schema_id = "BetaBeaconAPI"
        applies_to = ("Xformable",)
        rate: float = Attr(5.0, doc="Beacon rate.")

    with pytest.raises(ValueError, match=r"plugin name collision.*alpha_plug"):
        generate_schema_files([_OtherSchemaAPI], tmp_path / "beta_name_clash", plugin_name="alpha_plug", validate=True)
    with pytest.raises(ValueError, match=r"collision.*AcmeWinchAPI"):
        generate_schema_files([_AcmeWinchAPI], tmp_path / "beta_schema_clash", plugin_name="beta_plug", validate=True)

    # Regenerating installed_alpha_dir in place excludes itself and succeeds cleanly.
    generate_schema_files([_AcmeWinchAPI], installed_alpha_dir, plugin_name="alpha_plug", validate=True)
    assert validate_schema_dir(installed_alpha_dir) == ["AcmeWinchAPI"]


def test_schema_gen_rejects_bare_string_or_set_retired_schemas_and_sets_readable_mode(tmp_path: Path):
    """``RETIRED_SCHEMAS`` rejects bare strings and sets, and atomic output files keep readable permissions."""
    from nexus_uav.sdk import Attr, Schema

    class _SampleAPI(Schema):
        schema_id = "SamplePermAPI"
        applies_to = ("Xformable",)
        rate: float = Attr(10.0, doc="Rate.")

    # Direct bare string and unordered set rejected with TypeError before tuple coercion.
    with pytest.raises(TypeError, match=r"retired_schemas.*not str"):
        generate_schema_files(
            [_SampleAPI], tmp_path / "bad_str", plugin_name="bad_str", retired_schemas="OldSensorAPI", validate=False
        )
    with pytest.raises(TypeError, match=r"retired_schemas.*list or tuple.*set"):
        generate_schema_files(
            [_SampleAPI],
            tmp_path / "bad_set",
            plugin_name="bad_set",
            retired_schemas={"OldSensorAPI"},  # type: ignore[arg-type]
            validate=False,
        )

    # Module-level RETIRED_SCHEMAS = ("OldSensorAPI") (missing trailing comma) and set also fail loudly.
    bad_str_mod = tmp_path / "bad_str_schemas.py"
    bad_str_mod.write_text(
        "from nexus_uav.sdk import Attr, Schema\n"
        'PLUGIN_NAME = "bad_str_mod"\n'
        'RETIRED_SCHEMAS = ("OldSensorAPI")\n'
        "class ModSampleAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    rate: float = Attr(10.0, doc="Rate.")\n',
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match=r"retired_schemas.*not str"):
        generate_schema_files(bad_str_mod, tmp_path / "out_bad_str", validate=False)

    bad_set_mod = tmp_path / "bad_set_schemas.py"
    bad_set_mod.write_text(
        "from nexus_uav.sdk import Attr, Schema\n"
        'PLUGIN_NAME = "bad_set_mod"\n'
        'RETIRED_SCHEMAS = {"OldSensorAPI"}\n'
        "class ModSampleAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    rate: float = Attr(10.0, doc="Rate.")\n',
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match=r"retired_schemas.*list or tuple.*set"):
        generate_schema_files(bad_set_mod, tmp_path / "out_bad_set", validate=False)

    # Generated files are group/world-readable (0o644) rather than mkstemp's 0o600, and preserve existing modes.
    out_dir = tmp_path / "readable_plug"
    plug_path, usda_path = generate_schema_files([_SampleAPI], out_dir, plugin_name="readable_plug", validate=False)
    assert (plug_path.stat().st_mode & 0o777) == 0o644
    assert (usda_path.stat().st_mode & 0o777) == 0o644

    os.chmod(plug_path, 0o640)
    generate_schema_files([_SampleAPI], out_dir, plugin_name="readable_plug", validate=False)
    assert (plug_path.stat().st_mode & 0o777) == 0o640


def test_schema_gen_rejects_unordered_schemas_collections_and_keyword_collisions(tmp_path: Path):
    """Unordered ``SCHEMAS`` collections raise ``TypeError`` and snake_case keyword collisions raise ``ValueError``."""
    from nexus_uav._src.usd.schema_gen import AttrSpec, SchemaSpec, discover_schemas
    from nexus_uav.sdk import Attr, Schema

    class _OrderAAPI(Schema):
        schema_id = "OrderAAPI"
        applies_to = ("Xformable",)
        rate: float = Attr(10.0, doc="Rate.")

    class _OrderBAPI(Schema):
        schema_id = "OrderBAPI"
        applies_to = ("Xformable",)
        gain: float = Attr(1.0, doc="Gain.")

    # Direct set source rejected with TypeError.
    with pytest.raises(TypeError, match=r"list, or tuple.*set"):
        discover_schemas({_OrderAAPI, _OrderBAPI})  # type: ignore[arg-type]

    # Module-level SCHEMAS = {...} rejected with TypeError.
    unordered_mod = tmp_path / "unordered_schemas.py"
    unordered_mod.write_text(
        "from nexus_uav.sdk import Attr, Schema\n"
        'PLUGIN_NAME = "unordered_mod"\n'
        "class AlphaAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    rate: float = Attr(1.0, doc="Rate.")\n'
        "class BetaAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    gain: float = Attr(2.0, doc="Gain.")\n'
        "SCHEMAS = {AlphaAPI, BetaAPI}\n",
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match=r"SCHEMAS.*list or tuple.*set"):
        generate_schema_files(unordered_mod, tmp_path / "out_unordered", validate=False)

    # Python snake_case keyword collision across two attributes of one Schema raises ValueError.
    with pytest.raises(ValueError, match=r"collide on Python keyword 'gain_db'"):

        class _KwCollisionAPI(Schema):
            schema_id = "KwCollisionAPI"
            applies_to = ("Xformable",)
            gain_camel: float = Attr(1.0, name="gainDb", doc="Camel gain.")
            gain_snake: float = Attr(2.0, name="gain_db", doc="Snake gain.")

    # Manual SchemaSpec with colliding snake_case keywords also raises ValueError.
    bad_spec = SchemaSpec(
        schema_id="ManualKwCollisionAPI",
        type_name="ManualKwCollisionAPI",
        doc="Colliding keywords.",
        applies_to=("Xformable",),
        builtin_schemas=(),
        schema_kind="singleApplyAPI",
        properties=(
            AttrSpec(name="nexus:gainDb", usd_type="float", default=1.0, doc="", value_range="", units=""),
            AttrSpec(name="nexus:gain_db", usd_type="float", default=2.0, doc="", value_range="", units=""),
        ),
    )
    with pytest.raises(ValueError, match=r"collide on Python keyword 'gain_db'"):
        generate_schema_files([bad_spec], tmp_path / "out_kw_collision", plugin_name="kw_plug", validate=False)


def test_schema_gen_implicit_round_trip_and_builtin_schema_kwargs_isolation(tmp_path: Path):
    """Implicit ``Attr`` fields enforce exact attribute-to-keyword round-trip and ``read_stage`` isolates own kwargs."""
    import subprocess
    import sys

    from nexus_uav._src.usd.schema_gen import discover_schemas
    from nexus_uav.sdk import Attr, Schema

    # 1) Implicit field names that don't round-trip back to the same Python keyword fail at class definition.
    for bad_field in ("gain_1", "gain__a", "gain_", "gainDb"):
        with pytest.raises(ValueError, match=r"round-trip"):
            type(
                "_BadFieldAPI",
                (Schema,),
                {
                    "schema_id": f"Bad_{bad_field}_API",
                    "applies_to": ("Xformable",),
                    "__annotations__": {bad_field: float},
                    bad_field: Attr(1.0, doc="Non-round-tripping implicit field."),
                },
            )

    # Explicit name= opts into a custom attribute name matching the constructor parameter.
    class _ExplicitNameAPI(Schema):
        schema_id = "ExplicitNameAPI"
        applies_to = ("Xformable",)
        gain_1: float = Attr(1.0, name="gain1", doc="Explicit attribute name.")

    assert discover_schemas([_ExplicitNameAPI])[0][0].properties[0].name == "nexus:gain1"

    # 2) End-to-end read_stage() + resolve_components() + default Component.from_usd() on a schema declaring
    #    builtin_schemas=("NexusDragAPI",): ResidualAeroExtAPI receives only its own fields, never NexusDragAPI's.
    class _ResidualAeroExtAPI(Schema):
        schema_id = "ResidualAeroExtAPI"
        applies_to = ("Xformable",)
        builtin_schemas = ("NexusDragAPI",)
        residual_gain: float = Attr(0.25, doc="Residual aerodynamic gain.")
        wind_scale: float = Attr(1.5, doc="Wind scaling factor.")

    out_dir = tmp_path / "ext_aero_isolation"
    generate_schema_files([_ResidualAeroExtAPI], out_dir, plugin_name="ext_aero_iso", validate=True)

    probe_code = f"""
import json
from pxr import Gf, Plug, Sdf, Usd
import nexus_uav._src.usd
from nexus_uav._src.core.components import resolve_components
from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.usd.reader import read_stage

Plug.Registry().RegisterPlugins([{str(out_dir)!r}])

class _ResidualAero(Component):
    role = "force"
    def __init__(self, *, residual_gain: float = 0.0, wind_scale: float = 1.0) -> None:
        self.residual_gain = residual_gain
        self.wind_scale = wind_scale
    def stages(self) -> list[Stage]:
        return [Stage("residual", "host", lambda _t: None)]

class _DragStub(Component):
    role = "force"
    def __init__(self, *, linear_drag, drag_area) -> None:
        self.linear_drag = tuple(float(x) for x in linear_drag)
        self.drag_area = tuple(float(x) for x in drag_area)
    def stages(self) -> list[Stage]:
        return [Stage("drag", "host", lambda _t: None)]

stage = Usd.Stage.CreateInMemory()
body = stage.DefinePrim("/quad/body", "Xform")
body.ApplyAPI("ResidualAeroExtAPI")
body.CreateAttribute("nexus:residualGain", Sdf.ValueTypeNames.Float).Set(0.75)
body.CreateAttribute("nexus:windScale", Sdf.ValueTypeNames.Float).Set(2.25)
body.CreateAttribute("nexus:linearDrag", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.1, 0.2, 0.3))

stage_data = read_stage(stage)
reg = Registry({{"ResidualAeroExtAPI": _ResidualAero, "NexusDragAPI": _DragStub}})
specs = resolve_components(stage_data, reg)
ctx = BuildContext(stage=stage)
built = {{spec.schema: spec.cls.from_usd(ctx.for_prim(spec.prim), spec.kwargs) for spec in specs}}
aero = built["ResidualAeroExtAPI"]
drag = built["NexusDragAPI"]
print(json.dumps({{
    "schemas": sorted(built),
    "residual_gain": aero.residual_gain,
    "wind_scale": aero.wind_scale,
    "linear_drag": [round(x, 4) for x in drag.linear_drag],
}}))
"""
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())
    assert payload == {
        "schemas": ["NexusDragAPI", "ResidualAeroExtAPI"],
        "residual_gain": 0.75,
        "wind_scale": 2.25,
        "linear_drag": [0.1, 0.2, 0.3],
    }


def test_schema_gen_triple_quoted_doc_escapes_backslashes_and_quotes_losslessly(tmp_path: Path):
    """Triple-quoted docstrings escape backslashes, triple quotes, and trailing quotes cleanly for OpenUSD."""
    import subprocess
    import sys

    from nexus_uav.sdk import Attr, Schema

    class _EscapedDocAPI(Schema):
        schema_id = "EscapedDocAPI"
        applies_to = ("Xformable",)
        alpha_gain: float = Attr(0.0, doc=r"Gain in \alpha units.", units="none")
        quoted_gain: float = Attr(1.0, doc='Has """triple""" quotes and ends with "', units="none")
        multiline_note: float = Attr(2.0, doc='Line 1 with \\beta\nLine 2 ending with ""')

    out_dir = tmp_path / "esc_doc_plug"
    generate_schema_files([_EscapedDocAPI], out_dir, plugin_name="esc_doc_plug", validate=True)

    probe_code = f"""
import json
from pxr import Plug, Usd
import nexus_uav._src.usd

Plug.Registry().RegisterPlugins([{str(out_dir)!r}])
defn = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition("EscapedDocAPI")
assert defn is not None
docs = {{
    name: defn.GetAttributeDefinition(name).GetDocumentation()
    for name in ("nexus:alphaGain", "nexus:quotedGain", "nexus:multilineNote")
}}
print(json.dumps(docs))
"""
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    docs = json.loads(proc.stdout.strip())
    assert r"Gain in \alpha units." in docs["nexus:alphaGain"]
    assert "Units: none" in docs["nexus:alphaGain"]
    assert 'Has """triple""" quotes and ends with "' in docs["nexus:quotedGain"]
    assert "Line 1 with \\beta" in docs["nexus:multilineNote"]
    assert docs["nexus:multilineNote"].endswith('Line 2 ending with ""')


def test_schema_gen_rejects_property_overlap_with_builtin_schema(tmp_path: Path):
    """Schema validation fails loudly when a schema declares a property already defined by a ``builtin_schemas`` entry."""
    from nexus_uav.sdk import Attr, Schema

    class _OverlappingDragExtAPI(Schema):
        schema_id = "OverlappingDragExtAPI"
        applies_to = ("Xformable",)
        builtin_schemas = ("NexusDragAPI",)
        linear_drag: tuple[float, float, float] = Attr((0.1, 0.2, 0.3), doc="Colliding drag property.")

    out_dir = tmp_path / "overlap_plug"
    with pytest.raises(ValueError, match=r"property overlap with builtin schema 'NexusDragAPI'.*nexus:linearDrag"):
        generate_schema_files([_OverlappingDragExtAPI], out_dir, plugin_name="overlap_plug", validate=True)

    # Standalone validate_schema_dir() catches the same property overlap even when called without Schema classes.
    generate_schema_files([_OverlappingDragExtAPI], out_dir, plugin_name="overlap_plug", validate=False)
    with pytest.raises(ValueError, match=r"property overlap with builtin schema 'NexusDragAPI'.*nexus:linearDrag"):
        validate_schema_dir(out_dir)


def test_schema_gen_escapes_asset_default_paths_with_at_signs_and_rejects_control_chars(tmp_path: Path):
    """Asset defaults containing ``@`` or ``@@@`` use OpenUSD triple-at literals and round-trip via ``SchemaRegistry``."""
    from nexus_uav.sdk import Attr, Schema

    class _AssetPathsAPI(Schema):
        schema_id = "AssetPathsAPI"
        applies_to = ("Xformable",)
        rotor_tex: Path = Attr(Path("textures/rotor@2x.png"), doc="Single at-sign path.")
        triple_at: Path = Attr(Path("textures/a@@@b.png"), doc="Triple at-sign path.")
        trailing_at: Path = Attr(Path("textures/end@"), doc="Trailing at-sign path.")
        trailing_triple: Path = Attr(Path("textures/end@@@"), doc="Trailing triple at-sign path.")

    out_dir = tmp_path / "asset_paths_plug"
    _, usda_path = generate_schema_files([_AssetPathsAPI], out_dir, plugin_name="asset_paths_plug", validate=True)
    usda_text = usda_path.read_text(encoding="utf-8")
    assert "@@@textures/rotor@2x.png@@@" in usda_text
    assert r"@@@textures/a\@@@b.png@@@" in usda_text

    probe_code = f"""
import json
from pxr import Plug, Usd
import nexus_uav._src.usd

Plug.Registry().RegisterPlugins([{str(out_dir)!r}])
defn = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition("AssetPathsAPI")
assert defn is not None
out = {{
    name: defn.GetAttributeFallbackValue(name).path
    for name in ("nexus:rotorTex", "nexus:tripleAt", "nexus:trailingAt", "nexus:trailingTriple")
}}
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip())
    assert loaded == {
        "nexus:rotorTex": "textures/rotor@2x.png",
        "nexus:tripleAt": "textures/a@@@b.png",
        "nexus:trailingAt": "textures/end@",
        "nexus:trailingTriple": "textures/end@@@",
    }

    for bad_path in ("textures/bad\npath.png", "textures/bad\rpath.png", "textures/bad\x00path.png"):
        with pytest.raises(ValueError, match="NUL or line breaks"):

            class _BadAssetAPI(Schema):
                schema_id = "BadAssetAPI"
                applies_to = ("Xformable",)
                tex: Path = Attr(Path(bad_path), doc="Invalid path.")


def test_schema_gen_resolves_attr_annotations_independently_and_rejects_unresolved(tmp_path: Path):
    """Unrelated ``TYPE_CHECKING`` annotations don't break ``Attr`` resolution, and bad ``Attr`` hints fail loudly."""
    from nexus_uav.sdk import Attr, Schema

    # 1) Unrelated TYPE_CHECKING-only class annotation must not degrade postponed `Gain = float` to `int` from Attr(1).
    src_file = tmp_path / "type_checking_schemas.py"
    src_file.write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from nexus_uav.sdk import Attr, Schema\n\n"
        "if TYPE_CHECKING:\n"
        "    from nonexistent_helper_pkg import OnlyForStaticCheck\n\n"
        "Gain = float\n\n"
        "class TypedGainAPI(Schema):\n"
        '    """Schema mixing a TYPE_CHECKING helper annotation with a postponed alias Attr."""\n'
        '    applies_to = ("Xformable",)\n'
        "    _helper: OnlyForStaticCheck\n"
        '    gain: Gain = Attr(1, doc="Scalar gain.", value_range="[0, inf)", units="none")\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "typed_gain_plug"
    _, usda_path = generate_schema_files(src_file, out_dir, plugin_name="typed_gain_plug", validate=True)
    usda_text = usda_path.read_text(encoding="utf-8")
    assert "float nexus:gain = 1" in usda_text
    assert "int nexus:gain" not in usda_text

    # 2) An Attr with an unresolvable postponed annotation raises ValueError instead of falling back to type(default).
    bad_file = tmp_path / "unresolved_attr_schema.py"
    bad_file.write_text(
        "from __future__ import annotations\n"
        "from nexus_uav.sdk import Attr, Schema\n\n"
        "class BrokenAttrAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    bad: MissingType = Attr(1, doc="Broken annotation.")\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"BrokenAttrAPI\.bad.*MissingType"):
        generate_schema_files(bad_file, tmp_path / "broken_out", plugin_name="broken_plug", validate=False)

    # 3) An Attr with an unsupported resolved Python annotation also raises ValueError instead of falling back.
    with pytest.raises(ValueError, match=r"_UnsupportedAnnAPI\.bad.*unsupported Python type annotation"):

        class _UnsupportedAnnAPI(Schema):
            schema_id = "UnsupportedAnnAPI"
            applies_to = ("Xformable",)
            bad: dict[str, int] = Attr(1, doc="Unsupported dict annotation.")


def test_schema_gen_compiles_fresh_source_bytes_even_with_same_size_and_mtime(tmp_path: Path):
    """Overwriting a ``.py`` schema source with matching byte length and restored mtime still detects drift."""
    src_file = tmp_path / "mtime_schemas.py"
    v1 = (
        "from __future__ import annotations\n"
        "from nexus_uav.sdk import Attr, Schema\n\n"
        "class MtimeCheckAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    gain: float = Attr(1.0, doc="Gain.")\n'
    )
    v2 = (
        "from __future__ import annotations\n"
        "from nexus_uav.sdk import Attr, Schema\n\n"
        "class MtimeCheckAPI(Schema):\n"
        '    applies_to = ("Xformable",)\n'
        '    gain: float = Attr(2.0, doc="Gain.")\n'
    )
    assert len(v1.encode("utf-8")) == len(v2.encode("utf-8"))
    src_file.write_text(v1, encoding="utf-8")
    stat_before = src_file.stat()

    out_dir = tmp_path / "mtime_plug"
    generate_schema_files(src_file, out_dir, plugin_name="mtime_plug", validate=True)

    # Overwrite with the same byte length and restore exact (atime_ns, mtime_ns) so stale .pyc would fool loaders.
    src_file.write_text(v2, encoding="utf-8")
    os.utime(src_file, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))

    from nexus_uav._src.usd.schema_gen import discover_schemas

    fresh_specs, _ = discover_schemas(src_file)
    with pytest.raises(ValueError, match=r"fallback 1\.0 != expected 2\.0"):
        validate_schema_dir(out_dir, schemas=fresh_specs)
    with pytest.raises(ValueError, match="out of date"):
        generate_schema_files(src_file, out_dir, plugin_name="mtime_plug", check=True, validate=False)
