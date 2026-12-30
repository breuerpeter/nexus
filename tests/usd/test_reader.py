"""The build resolves each prim's applied nexus schemas to a class and its keyword arguments, and creates nothing.

The stand-in schema, `StandInAPI`, comes from the project under `stand_in/`, which the root conftest registers.
"""

import shutil
from pathlib import Path

import pytest
from pxr import Sdf, Usd, UsdGeom

from nexus_uav._src.build.components import resolve_components
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.usd import schema_names

FIXTURE = Path(__file__).with_name("conformance.usda")
IMU = "/Vehicle/body/Imu"


class StandIn:
    """A stand-in component class."""


def _imu(specs: list) -> list:
    """The specs the fixture's Inertial Measurement Unit (IMU) prim declares."""
    return [spec for spec in specs if spec.prim == IMU]


def _fixture_copy(tmp_path) -> Path:
    copy = tmp_path / "vehicle.usda"
    shutil.copy(FIXTURE, copy)
    return copy


def test_the_reader_names_each_schema_attribute_in_snake_case_without_its_namespace():
    """The reader names each `nexus:` attribute of a prim's schema in snake case, without the namespace."""
    from nexus_uav._src.usd.reader import read_declarations

    kwargs = {prim: kwargs for prim, _, kwargs in read_declarations(FIXTURE)}[IMU]
    assert sorted(kwargs) == ["acc_noise", "acc_range", "gyro_noise", "rate"]


def test_the_reader_fails_on_an_asset_path_that_resolves_to_no_file_and_names_the_prim(tmp_path):
    """The reader fails on an authored asset path that resolves to no file, and names the prim."""
    from nexus_uav._src.usd.reader import read_declarations

    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Xform.Define(stage, "/Vehicle/body/Ai").GetPrim()
    prim.ApplyAPI("StandInAPI")
    prim.GetAttribute("nexus:weights").Set(Sdf.AssetPath("missing.pt"))
    stage.GetRootLayer().Save()

    with pytest.raises(ValueError, match="/Vehicle/body/Ai"):
        read_declarations(vehicle)


def test_the_reader_fails_on_a_nexus_attribute_on_a_prim_with_no_nexus_schema_and_names_the_prim(tmp_path):
    """The reader fails on an authored `nexus:` attribute on a prim that applies no nexus schema."""
    from nexus_uav._src.usd.reader import read_declarations

    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Xform.Define(stage, "/Vehicle/body/Imu").GetPrim()
    prim.CreateAttribute("nexus:accNoise", Sdf.ValueTypeNames.Float).Set(0.05)
    stage.GetRootLayer().Save()

    with pytest.raises(ValueError, match="/Vehicle/body/Imu"):
        read_declarations(vehicle)


def _component_schemas() -> list[str]:
    """Every component schema the nexus plugin defines: each that states a role, not a peer's."""
    from nexus_uav._src.usd.reader import roles

    return [name for name in schema_names() if roles(name)]


def test_each_attribute_the_schema_defines_reaches_the_class_as_the_snake_case_keyword():
    """Each `nexus:` attribute the schema defines reaches the class as the snake-case keyword argument of the same name.

    Given the fixture prim applying the Inertial Measurement Unit (IMU) schema with a two-word attribute
    authored, when the build resolves it with a registry that maps the schema to a stand-in, then the
    stand-in's keyword arguments hold the snake-case name with the authored value.
    """
    (imu,) = _imu(resolve_components(FIXTURE, Registry(dict.fromkeys(_component_schemas(), StandIn))))
    assert imu.kwargs["acc_noise"] == pytest.approx(0.05)


def test_an_attribute_the_prim_does_not_author_takes_the_fallback_the_plugin_defines():
    """An attribute the prim doesn't author takes the fallback the plugin defines.

    Given the fixture prim with one attribute unauthored, when resolved, then the stand-in's keyword
    arguments hold that name at the plugin's fallback.
    """
    (imu,) = _imu(resolve_components(FIXTURE, Registry(dict.fromkeys(_component_schemas(), StandIn))))
    assert imu.kwargs["gyro_noise"] == pytest.approx(0.02)


def test_an_asset_path_attribute_resolves_against_the_layer_that_authored_it(tmp_path):
    """An asset-path attribute resolves against the layer that authored it.

    Given a layer under a subfolder that authors a relative asset path and a vehicle that sublayers it,
    when resolved, then the keyword is the absolute path beside the authoring layer.
    """
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "weights.pt").write_bytes(b"")
    mount = Usd.Stage.CreateNew(str(sub / "mount.usda"))
    prim = UsdGeom.Xform.Define(mount, "/Vehicle/body/Ai").GetPrim()
    prim.ApplyAPI("StandInAPI")
    prim.GetAttribute("nexus:weights").Set(Sdf.AssetPath("weights.pt"))
    mount.GetRootLayer().Save()
    vehicle = tmp_path / "vehicle.usda"
    root = Usd.Stage.CreateNew(str(vehicle))
    root.SetDefaultPrim(UsdGeom.Xform.Define(root, "/Vehicle").GetPrim())
    root.GetRootLayer().subLayerPaths.append("sub/mount.usda")
    root.GetRootLayer().Save()

    (ai,) = resolve_components(vehicle, Registry({"StandInAPI": StandIn}))
    assert Path(ai.kwargs["weights"]) == sub / "weights.pt"


def test_a_newton_schema_on_a_prim_is_not_a_nexus_component(tmp_path):
    """A Newton schema on a prim isn't a nexus component, and the reader skips its attributes.

    Given a prim applying `NewtonPIDControlAPI` and no nexus schema, when resolved, then the build returns
    no component and raises nothing.
    """
    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    rotor = stage.DefinePrim("/Vehicle/rotor0", "NewtonActuator")
    rotor.ApplyAPI("NewtonPIDControlAPI")
    rotor.GetAttribute("newton:kp").Set(2.0)
    stage.GetRootLayer().Save()

    assert resolve_components(vehicle, Registry({})) == []


def test_a_schema_no_class_claims_fails_the_build_and_names_the_prim(tmp_path):
    """A schema no class claims fails the build and names the prim.

    Given a vehicle whose prim applies the stand-in schema, which the registry doesn't map and no installed
    package claims, when resolved, then the build fails naming the prim path and the schema.
    """
    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    UsdGeom.Xform.Define(stage, "/Vehicle/body/Ai").GetPrim().AddAppliedSchema("StandInAPI")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError) as e:
        resolve_components(vehicle, Registry({}))
    assert "/Vehicle/body/Ai" in str(e.value) and "StandInAPI" in str(e.value)


def test_an_authored_attribute_the_schema_does_not_define_fails_the_build_and_names_the_prim(tmp_path):
    """An authored `nexus:` attribute the schema doesn't define fails the build and names the prim.

    Given `nexus:bogus` authored on the fixture's IMU prim, when resolved, then the build fails naming the
    prim path and the attribute.
    """
    vehicle = _fixture_copy(tmp_path)
    stage = Usd.Stage.Open(str(vehicle))
    stage.GetPrimAtPath(IMU).CreateAttribute("nexus:bogus", Sdf.ValueTypeNames.Float, custom=True).Set(1.0)
    stage.GetRootLayer().Save()

    with pytest.raises(ValueError) as e:
        resolve_components(vehicle, Registry({"NexusImuAPI": StandIn}))
    assert IMU in str(e.value) and "nexus:bogus" in str(e.value)


def test_a_connection_the_schema_declares_reads_as_its_signal_and_the_prim_it_names(tmp_path):
    """A connection the schema declares reads as its signal and the prim it names, not as a keyword argument.

    Given a scope applying the stand-in estimator schema, which declares the relationship `nexus:inputs:imu`,
    authored to name the prim `/Vehicle/body/Imu`, when the reader reads the file, then the scope's connections
    map `imu` to that prim, and its keyword arguments name no input.
    """
    from nexus_uav._src.usd.reader import read_connections, read_declarations

    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Scope.Define(stage, "/Vehicle/Estimator").GetPrim()
    prim.ApplyAPI("StandInEstimatorAPI")
    prim.GetRelationship("nexus:inputs:imu").SetTargets([Sdf.Path("/Vehicle/body/Imu")])
    stage.GetRootLayer().Save()
    (kwargs,) = [kw for path, _, kw in read_declarations(vehicle) if path == "/Vehicle/Estimator"]

    assert (read_connections(vehicle), sorted(kwargs)) == (
        {"/Vehicle/Estimator": {"imu": ["/Vehicle/body/Imu"]}},
        ["position"],
    )


def test_a_connection_on_a_peers_scope_reads_every_prim_it_targets_in_authored_order(tmp_path):
    """A connection on a peer's scope reads every prim it targets, in the authored order, since a peer's input
    takes each writer the vehicle plugs into it.

    Given a scope applying the stand-in peer schema, which declares the relationship `nexus:inputs:camera`,
    authored to target the prims `/Vehicle/body/Cam` and `/Vehicle/body/Cam2`, when the reader reads the file,
    then the scope's connections map `camera` to both prims in that order.
    """
    from nexus_uav._src.usd.reader import read_connections

    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Scope.Define(stage, "/Vehicle/Companion").GetPrim()
    prim.ApplyAPI("StandInPeerAPI")
    prim.GetRelationship("nexus:inputs:camera").SetTargets(
        [Sdf.Path("/Vehicle/body/Cam"), Sdf.Path("/Vehicle/body/Cam2")]
    )
    stage.GetRootLayer().Save()

    assert read_connections(vehicle) == {"/Vehicle/Companion": {"camera": ["/Vehicle/body/Cam", "/Vehicle/body/Cam2"]}}


def test_a_serial_line_the_schema_declares_reads_as_its_name_and_the_prim_it_targets(tmp_path):
    """A serial line the schema declares reads as its name and the prim it targets, not as a keyword argument.

    Given a scope applying the stand-in peer schema, which declares the relationship `nexus:serial:autopilot`,
    authored to target the prim `/Vehicle/Px4Sitl`, when the reader reads the file, then the scope's serial lines
    map `autopilot` to that prim, its connections are none, and its keyword arguments name no line.
    """
    from nexus_uav._src.usd.reader import read_connections, read_declarations, read_serial_lines

    vehicle = tmp_path / "vehicle.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Scope.Define(stage, "/Vehicle/Companion").GetPrim()
    prim.ApplyAPI("StandInPeerAPI")
    prim.GetRelationship("nexus:serial:autopilot").SetTargets([Sdf.Path("/Vehicle/Px4Sitl")])
    stage.GetRootLayer().Save()
    (kwargs,) = [kw for path, _, kw in read_declarations(vehicle) if path == "/Vehicle/Companion"]

    assert (read_serial_lines(vehicle), read_connections(vehicle), sorted(kwargs)) == (
        {"/Vehicle/Companion": {"autopilot": "/Vehicle/Px4Sitl"}},
        {},
        ["greeting"],
    )


def test_open_serial_schema_accepts_custom_serial_relationship_and_still_rejects_bad_properties(tmp_path):
    """``NexusSerialBridgeAPI`` accepts custom ``nexus:serial:<name>`` relationships while rejecting unknown attributes."""
    from nexus_uav._src.usd.reader import read_declarations, read_serial_lines

    vehicle = tmp_path / "radio.usda"
    stage = Usd.Stage.CreateNew(str(vehicle))
    prim = UsdGeom.Scope.Define(stage, "/Vehicle/Radio").GetPrim()
    prim.ApplyAPI("NexusSerialBridgeAPI")
    prim.CreateRelationship("nexus:serial:radio").SetTargets([Sdf.Path("/Vehicle/Px4Sitl")])
    stage.GetRootLayer().Save()
    assert read_serial_lines(vehicle) == {"/Vehicle/Radio": {"radio": "/Vehicle/Px4Sitl"}}

    prim.CreateAttribute("nexus:serial:badAttr", Sdf.ValueTypeNames.String, custom=True).Set("x")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="nexus:serial:badAttr"):
        read_declarations(vehicle)

    comp_path = tmp_path / "comp.usda"
    comp_stage = Usd.Stage.CreateNew(str(comp_path))
    comp = UsdGeom.Scope.Define(comp_stage, "/Vehicle/Companion").GetPrim()
    comp.ApplyAPI("NexusCompanionAPI")
    comp.CreateRelationship("nexus:serial:radio").SetTargets([Sdf.Path("/Vehicle/Px4Sitl")])
    comp_stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="nexus:serial:radio"):
        read_declarations(comp_path)


def test_resolve_enclosing_body_prefers_prefixed_clone_ancestor_over_root_replaced_child():
    """Prefixed clone matches on a higher ancestor beat root-replaced suffix matches on a lower ancestor."""
    from nexus_uav._src.usd.reader import resolve_enclosing_body

    bodies = ["/World/env_0/Other/body/Pod", "/World/env_0/quad/body"]
    assert resolve_enclosing_body("/quad/body/Pod/Mount/Camera", bodies) == ("/quad/body", [1])

    multi_env = [
        "/World/env_0/Other/body/Pod",
        "/World/env_1/Other/body/Pod",
        "/World/env_0/quad/body",
        "/World/env_1/quad/body",
    ]
    assert resolve_enclosing_body("/quad/body/Pod/Mount/Camera", multi_env, world_count=2) == ("/quad/body", [2, 3])

    cloned_root = ["/World/env_0/Other/body/Pod", "/World/env_0/quad_1/body"]
    assert resolve_enclosing_body("/quad/body/Pod/Mount/Camera", cloned_root) == ("/quad/body", [1])

    # Root-replaced fallback still works when no exact, prefixed, or clone match exists anywhere in the hierarchy.
    root_replaced_only = ["/World/env_0/Other/body"]
    assert resolve_enclosing_body("/quad/body/Pod/Mount/Camera", root_replaced_only) == ("/quad/body", [0])


def test_resolve_enclosing_body_ignores_unrelated_descendant_matching_root_prefix():
    """Unrelated descendants beneath another parent never masquerade as single-segment root clones."""
    from nexus_uav._src.usd.reader import resolve_enclosing_body

    # Non-numeric suffix beneath a sibling robot can't steal /quad/body from the root-replaced /Robot/body match.
    bodies_word = ["/World/env_0/Robot/body", "/World/env_0/Robot/quad_motor"]
    assert resolve_enclosing_body("/quad/body/Pod/Camera", bodies_word) == ("/quad/body", [0])

    # Numeric suffix beneath an unrelated non-env parent also can't steal /quad/body from /Robot/body.
    bodies_num = ["/World/env_0/Robot/body", "/World/env_0/Robot/quad_1"]
    assert resolve_enclosing_body("/quad/body/Pod/Camera", bodies_num) == ("/quad/body", [0])

    # Genuine single-segment numeric clones at root or direct env_N level still match single-body vehicles.
    assert resolve_enclosing_body("/quad/Imu", ["/quad_0", "/quad_1"]) == ("/quad", [0, 1])
    assert resolve_enclosing_body("/quad/Imu", ["/World/env_0/quad_1", "/World/env_1/quad_1"]) == ("/quad", [0, 1])
    # Non-env parent with numeric single-segment child never matches /quad.
    assert resolve_enclosing_body("/quad/Imu", ["/World/env_0/Robot/quad_1"]) == (None, [])
