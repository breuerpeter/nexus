"""``scripts/assets/scene_root.py`` puts a scene layer under one root prim, the default prim, with
the sky beneath it. A re-root keeps every mesh bound to its material and every shader network
connected.
"""

import importlib.util
import pathlib
import shutil
import tempfile
import zipfile

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ROOT = pathlib.Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("scene_root", ROOT / "scripts" / "assets" / "scene_root.py")
scene_root = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scene_root)


def _bound_mesh(stage, mesh_path, material_path):
    """Define a mesh bound to a material whose preview surface reads its color from a texture."""
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    material = UsdShade.Material.Define(stage, material_path)
    surface = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    surface.CreateIdAttr("UsdPreviewSurface")
    texture = UsdShade.Shader.Define(stage, f"{material_path}/Tex")
    texture.CreateIdAttr("UsdUVTexture")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _new_stage(path):
    """Create a Z-up metre stage matching the scene convention."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def _scene_with_meshes(path, *, up_axis_op=True):
    """A scene layer with a ``/World`` holding two bound meshes, plus an up-axis rotate op on
    ``/World`` unless ``up_axis_op`` is false.
    """
    stage = _new_stage(path)
    world = UsdGeom.Xform.Define(stage, "/World")
    if up_axis_op:
        world.AddRotateXOp().Set(90.0)
    _bound_mesh(stage, "/World/site/mesh", "/World/Looks/ground")
    _bound_mesh(stage, "/World/site/mesh1", "/World/Looks/box")
    stage.Save()
    return str(path)


def _bindings(path):
    stage = Usd.Stage.Open(path)
    return {
        str(p.GetPath()): [str(t) for t in UsdShade.MaterialBindingAPI(p).GetDirectBindingRel().GetTargets()]
        for p in stage.Traverse()
        if p.IsA(UsdGeom.Mesh)
    }


def test_a_rerooted_mesh_stays_bound_to_its_material(tmp_path):
    """A re-rooted mesh stays bound to its material: each mesh's binding targets the same
    ``Material`` prim at its new path, one the stage holds.
    """
    path = _scene_with_meshes(tmp_path / "scene.usda")

    scene_root.finalize_scene_layer(path)

    assert _bindings(path) == {
        "/World/Asset/site/mesh": ["/World/Asset/Looks/ground"],
        "/World/Asset/site/mesh1": ["/World/Asset/Looks/box"],
    }


def test_a_rerooted_material_keeps_its_shader_network_connected(tmp_path):
    """A re-rooted material keeps its shader network connected: every connection resolves to an
    attribute the stage holds.
    """
    path = _scene_with_meshes(tmp_path / "scene.usda")

    scene_root.finalize_scene_layer(path)

    stage = Usd.Stage.Open(path)
    dangling = [
        (str(a.GetPath()), str(src))
        for p in stage.Traverse()
        for a in p.GetAttributes()
        for src in a.GetConnections()
        if not stage.GetAttributeAtPath(src)
    ]
    assert dangling == []


def test_a_clean_single_root_keeps_its_paths_and_bindings(tmp_path):
    """A layer with one transform-free root ``Xform`` keeps its paths and bindings: no prim moves,
    the binding stays, ``/World`` is the default prim and holds the sky.
    """
    path = _scene_with_meshes(tmp_path / "scene.usda", up_axis_op=False)

    scene_root.finalize_scene_layer(path)

    stage = Usd.Stage.Open(path)
    assert (
        str(stage.GetDefaultPrim().GetPath()),
        [str(p.GetPath()) for p in stage.GetPseudoRoot().GetChildren()],
        _bindings(path),
        [str(p.GetPath()) for p in stage.GetPrimAtPath("/World").GetChildren() if p.GetName().startswith("Env")],
    ) == (
        "/World",
        ["/World"],
        {"/World/site/mesh": ["/World/Looks/ground"], "/World/site/mesh1": ["/World/Looks/box"]},
        ["/World/EnvSky", "/World/EnvSun"],
    )


def test_a_splat_typed_root_moves_under_a_fresh_root_xform(tmp_path):
    """A splat's typed root still moves under a fresh root ``Xform``: that prim sits under a new
    ``/World`` ``Xform``, which is the default prim and holds the sky.
    """
    path = str(tmp_path / "splat.usda")
    stage = _new_stage(path)
    splat = stage.DefinePrim("/GaussianSplat", "ParticleField3DGaussianSplat")
    UsdGeom.Xformable(splat).AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    stage.Save()

    scene_root.finalize_scene_layer(path)

    stage = Usd.Stage.Open(path)
    world = stage.GetDefaultPrim()
    assert (
        str(world.GetPath()),
        world.GetTypeName(),
        [(str(p.GetPath()), p.GetTypeName()) for p in world.GetChildren()],
    ) == (
        "/World",
        "Xform",
        [
            ("/World/GaussianSplat", "ParticleField3DGaussianSplat"),
            ("/World/EnvSky", "DomeLight"),
            ("/World/EnvSun", "DistantLight"),
        ],
    )


def test_finalize_and_author_origin_keeps_world_root_and_origin_layer_override(tmp_path, monkeypatch):
    """Re-rooting a transformed `/World` keeps `defaultPrim == "World"`, `/World/PhysicsScene`, and `origin_layer()` overrides."""
    import newton

    from nexus_uav._src.scene import ingest, world
    from nexus_uav.examples._lib.origin import origin_layer

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    author_origin_spec = importlib.util.spec_from_file_location(
        "author_scene_origin", ROOT / "scripts" / "assets" / "author_scene_origin.py"
    )
    # author_scene_origin imports `scene_root` from its sibling directory.
    import sys

    scripts_dir = str(ROOT / "scripts" / "assets")
    added = scripts_dir not in sys.path
    if added:
        sys.path.insert(0, scripts_dir)
    try:
        author_scene_origin = importlib.util.module_from_spec(author_origin_spec)
        author_origin_spec.loader.exec_module(author_scene_origin)
    finally:
        if added:
            sys.path.remove(scripts_dir)

    raw = pathlib.Path(_scene_with_meshes(tmp_path / "rerooted.usda"))
    pkg = tmp_path / "rerooted.usdz"
    with_origin = tmp_path / "with_origin.usdz"

    assert scene_root.main([str(raw), "--out", str(pkg)]) == 0
    origin_path = author_scene_origin.author(pkg, with_origin, (47.5, -122.2, 12.0))

    reopened = Usd.Stage.Open(str(with_origin))
    roots = [str(p.GetPath()) for p in reopened.GetPseudoRoot().GetChildren()]
    assert str(reopened.GetDefaultPrim().GetPath()) == "/World"
    assert roots == ["/World"]
    assert origin_path == "/World/PhysicsScene"
    assert reopened.GetPrimAtPath("/World/PhysicsScene").GetTypeName() == "PhysicsScene"
    assert not UsdGeom.Xformable(reopened.GetPrimAtPath("/World")).GetOrderedXformOps()

    # Sublayering origin_layer() (`over "World" { over "PhysicsScene" ... }`) must override the origin.
    override_geo = (37.7942, -122.3954, 10.0)
    override_path = origin_layer(*override_geo)
    composed = tmp_path / "composed.usda"
    composed.write_text(f"#usda 1.0\n(\n    subLayers = [@{override_path}@, @{with_origin}@]\n)\n")
    builder = newton.ModelBuilder()
    ingest.add_scene(builder, {"scene_usd_path": str(composed)})
    assert world.origin(builder) == pytest.approx(override_geo)


@pytest.mark.parametrize("shape", ["transformed-world", "multi-root", "clean-root-noncanonical-physics"])
def test_finalize_preserves_existing_physics_scene_and_origin_override(tmp_path, monkeypatch, shape):
    """Normalizing a stage that already carries a `PhysicsScene` canonicalizes it to `/World/PhysicsScene` so
    authored origins survive and `origin_layer()` overrides them.
    """
    import newton
    from pxr import UsdPhysics

    from nexus_uav._src.scene import ingest, world
    from nexus_uav.examples._lib.origin import origin_layer

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    authored_geo = (47.5, -122.2, 12.0)
    raw = tmp_path / f"{shape}.usda"
    stage = _new_stage(raw)
    root = UsdGeom.Xform.Define(stage, "/World")
    if shape == "transformed-world":
        root.AddRotateXOp().Set(90.0)
    elif shape == "multi-root":
        UsdGeom.Xform.Define(stage, "/Extra")
    _bound_mesh(stage, "/World/site/mesh", "/World/Looks/ground")
    stage.SetDefaultPrim(root.GetPrim())
    phys_path = "/World/Physics" if shape == "clean-root-noncanonical-physics" else "/World/PhysicsScene"
    phys = UsdPhysics.Scene.Define(stage, phys_path).GetPrim()
    phys.AddAppliedSchema("NexusSceneAPI")
    phys.CreateAttribute("nexus:geodeticOrigin", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*authored_geo))
    stage.Save()

    pkg = tmp_path / f"{shape}.usdz"
    assert scene_root.main([str(raw), "--out", str(pkg)]) == 0

    reopened = Usd.Stage.Open(str(pkg))
    assert str(reopened.GetDefaultPrim().GetPath()) == "/World"
    assert not reopened.GetPrimAtPath("/World/Asset/PhysicsScene").IsValid()
    assert not reopened.GetPrimAtPath("/World/Physics").IsValid()
    scene_prim = reopened.GetPrimAtPath("/World/PhysicsScene")
    assert scene_prim.IsValid()
    assert scene_prim.GetTypeName() == "PhysicsScene"
    assert tuple(scene_prim.GetAttribute("nexus:geodeticOrigin").Get()) == pytest.approx(authored_geo)

    override_geo = (37.7942, -122.3954, 10.0)
    override_path = origin_layer(*override_geo)
    composed = tmp_path / f"{shape}_composed.usda"
    composed.write_text(f"#usda 1.0\n(\n    subLayers = [@{override_path}@, @{pkg}@]\n)\n")
    builder = newton.ModelBuilder()
    ingest.add_scene(builder, {"scene_usd_path": str(composed)})
    assert world.origin(builder) == pytest.approx(override_geo)


def test_cli_out_preserves_input_and_is_idempotent(tmp_path):
    """Packaging with `--out` leaves the input untouched, and repeated packaging or in-place runs succeed."""
    layer = pathlib.Path(_scene_with_meshes(tmp_path / "raw.usda"))
    before = layer.read_text()
    pkg = tmp_path / "raw.usdz"

    assert scene_root.main([str(layer), "--sky", "--out", str(pkg)]) == 0
    assert layer.read_text() == before
    assert scene_root.main([str(layer), "--sky", "--out", str(pkg)]) == 0
    assert layer.read_text() == before

    stage = Usd.Stage.Open(str(pkg))
    default_prim = stage.GetDefaultPrim()
    assert str(default_prim.GetPath()) == "/World"
    assert stage.GetPrimAtPath("/World/EnvSky").IsValid()
    assert stage.GetPrimAtPath("/World/EnvSun").IsValid()
    assert stage.GetPrimAtPath("/World/Asset/site/mesh").IsValid()

    # Repeated in-place finalization with sky stays idempotent and creates no duplicate rotate ops.
    assert scene_root.main([str(layer), "--sky"]) == 0
    assert scene_root.main([str(layer), "--sky"]) == 0
    in_place = Usd.Stage.Open(str(layer))
    assert len(UsdGeom.Xformable(in_place.GetPrimAtPath("/World/EnvSky")).GetOrderedXformOps()) == 1
    assert len(UsdGeom.Xformable(in_place.GetPrimAtPath("/World/EnvSun")).GetOrderedXformOps()) == 1

    no_sky_layer = _scene_with_meshes(tmp_path / "no_sky.usda", up_axis_op=False)
    assert scene_root.main([no_sky_layer, "--no-sky"]) == 0
    no_sky_stage = Usd.Stage.Open(no_sky_layer)
    assert str(no_sky_stage.GetDefaultPrim().GetPath()) == "/World"
    assert not no_sky_stage.GetPrimAtPath("/World/EnvSky").IsValid()


def test_package_scene_bundles_parent_relative_textures_after_source_deletion(tmp_path):
    """A scene referencing `@../textures/ground.png@` packages into a self-contained `.usdz` that resolves after deleting the source tree."""
    src_root = tmp_path / "source"
    scenes_dir = src_root / "scenes"
    textures_dir = src_root / "textures"
    scenes_dir.mkdir(parents=True)
    textures_dir.mkdir(parents=True)
    tex_file = textures_dir / "ground.png"
    tex_file.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_TEXTURE_DATA")

    raw = scenes_dir / "site.usda"
    stage = _new_stage(raw)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddRotateXOp().Set(90.0)
    _bound_mesh(stage, "/World/site/mesh", "/World/Looks/ground")
    tex_prim = stage.GetPrimAtPath("/World/Looks/ground/Tex")
    tex_prim.CreateAttribute("inputs:file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../textures/ground.png"))
    stage.Save()
    before = raw.read_text()

    pkg = tmp_path / "site.usdz"
    assert scene_root.main([str(raw), "--out", str(pkg)]) == 0
    assert raw.read_text() == before

    # Delete the entire original source tree (scenes/ and textures/) before inspecting the package.
    shutil.rmtree(src_root)
    assert not src_root.exists()

    with zipfile.ZipFile(pkg) as zf:
        names = zf.namelist()
    assert names[0] == "site.usda"
    assert any(name.endswith("ground.png") for name in names)

    opened = Usd.Stage.Open(str(pkg))
    assert str(opened.GetDefaultPrim().GetPath()) == "/World"
    packed_tex = opened.GetPrimAtPath("/World/Asset/Looks/ground/Tex").GetAttribute("inputs:file").Get()
    assert packed_tex.resolvedPath
    assert packed_tex.resolvedPath.endswith("ground.png]")


def test_package_scene_normalizes_sublayered_geometry_without_mutating_source(tmp_path):
    """Packaging a root layer that sublayers `geometry.usda` defining `/Terrain` moves `/Terrain` under `/World`
    in the output package without touching the source layers, and resolves after deleting the source tree.
    """
    src_root = tmp_path / "source"
    src_root.mkdir()
    geo = src_root / "geometry.usda"
    geo_stage = _new_stage(geo)
    UsdGeom.Mesh.Define(geo_stage, "/Terrain")
    geo_stage.Save()
    geo_before = geo.read_text()

    raw = src_root / "site.usda"
    stage = _new_stage(raw)
    stage.GetRootLayer().subLayerPaths.append("./geometry.usda")
    _bound_mesh(stage, "/World/site/mesh", "/World/Looks/ground")
    stage.Save()
    raw_before = raw.read_text()

    pkg = tmp_path / "site.usdz"
    assert scene_root.main([str(raw), "--out", str(pkg)]) == 0
    assert raw.read_text() == raw_before
    assert geo.read_text() == geo_before

    shutil.rmtree(src_root)
    assert not src_root.exists()

    opened = Usd.Stage.Open(str(pkg))
    assert str(opened.GetDefaultPrim().GetPath()) == "/World"
    assert [str(p.GetPath()) for p in opened.GetPseudoRoot().GetChildren()] == ["/World"]
    assert opened.GetPrimAtPath("/World/Terrain").IsValid()
    assert not opened.GetPrimAtPath("/Terrain").IsValid()
    assert opened.GetPrimAtPath("/World/Asset/site/mesh").IsValid()


@pytest.mark.parametrize(
    ("up_axis", "meters_per_unit"),
    [(UsdGeom.Tokens.y, 1.0), (UsdGeom.Tokens.z, 0.01)],
    ids=["y-up", "centimetres"],
)
def test_finalize_rejects_non_z_up_or_non_metre_stages(tmp_path, up_axis, meters_per_unit):
    """Non-Z-up or non-metre stages fail normalization loudly instead of silently misplacing geometry or origins."""
    raw = tmp_path / "bad_units.usda"
    stage = Usd.Stage.CreateNew(str(raw))
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    UsdGeom.Xform.Define(stage, "/World")
    stage.Save()

    with pytest.raises(ValueError, match="Z-up in metres"):
        scene_root.finalize_scene_layer(str(raw))


def test_package_scene_rejects_usdz_and_never_mutates_external_sublayer(tmp_path):
    """Packaging rejects `.usdz` inputs and preserves an external absolute sublayer outside the temp dir."""
    ext_dir = tmp_path / "shared"
    ext_dir.mkdir()
    ext_layer = ext_dir / "shared_terrain.usda"
    ext_stage = _new_stage(ext_layer)
    UsdGeom.Mesh.Define(ext_stage, "/SharedTerrain")
    ext_stage.Save()
    ext_before = ext_layer.read_text()

    raw = tmp_path / "scene.usda"
    stage = _new_stage(raw)
    stage.GetRootLayer().subLayerPaths.append(str(ext_layer.resolve()))
    UsdGeom.Xform.Define(stage, "/World")
    stage.Save()

    pkg = tmp_path / "out.usdz"
    assert scene_root.main([str(raw), "--out", str(pkg)]) == 0
    assert ext_layer.read_text() == ext_before

    with pytest.raises(ValueError, match=r"rather than a \.usdz"):
        scene_root.main([str(pkg), "--out", str(tmp_path / "again.usdz")])

    # Packaging refuses destinations that alias the input or a referenced dependency.
    with pytest.raises(ValueError, match="aliases the input scene"):
        scene_root.main([str(raw), "--out", str(ext_layer)])
    assert ext_layer.read_text() == ext_before

    # In-place normalization refuses scenes with sublayers so shared files never mutate.
    raw_before = raw.read_text()
    with pytest.raises(ValueError, match="in-place normalization refuses scenes with sublayers"):
        scene_root.finalize_scene_layer(str(raw))
    assert raw.read_text() == raw_before
    assert ext_layer.read_text() == ext_before


def test_finalize_clears_reset_xform_stack_on_reparented_root(tmp_path):
    """Reparenting a root prim with `!resetXformStack!` clears the reset so `/World` placement transforms compose."""
    raw = tmp_path / "reset_root.usda"
    stage = _new_stage(raw)
    scan = UsdGeom.Xform.Define(stage, "/Scan")
    scan.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    scan.SetResetXformStack(True)
    stage.Save()

    scene_root.finalize_scene_layer(str(raw))

    reopened = Usd.Stage.Open(str(raw))
    moved = reopened.GetPrimAtPath("/World/Scan")
    assert moved.IsValid()
    assert not UsdGeom.Xformable(moved).GetResetXformStack()
    UsdGeom.Xformable(reopened.GetPrimAtPath("/World")).AddTranslateOp().Set(Gf.Vec3d(-10.0, 0.0, 0.0))
    pos = UsdGeom.XformCache().GetLocalToWorldTransform(moved).ExtractTranslation()
    assert tuple(pos) == pytest.approx((-9.0, 2.0, 3.0))


def test_finalize_rejects_multiple_physics_scenes(tmp_path):
    """A stage carrying more than one `PhysicsScene` fails normalization before saving."""
    from pxr import UsdPhysics

    raw = tmp_path / "ambiguous.usda"
    stage = _new_stage(raw)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddRotateXOp().Set(90.0)
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    UsdGeom.Xform.Define(stage, "/Other")
    UsdPhysics.Scene.Define(stage, "/Other/PhysicsScene")
    stage.Save()
    before = raw.read_text()

    with pytest.raises(ValueError, match="expected at most one PhysicsScene"):
        scene_root.finalize_scene_layer(str(raw))
    assert raw.read_text() == before


def test_author_origin_rejects_non_world_root_stage(tmp_path):
    """`author_origin` rejects a stage whose `defaultPrim` isn't `/World` so `origin_layer()` never misses."""
    raw = tmp_path / "scan.usda"
    stage = _new_stage(raw)
    scan = UsdGeom.Xform.Define(stage, "/Scan")
    stage.SetDefaultPrim(scan.GetPrim())

    with pytest.raises(ValueError, match="expected /World"):
        scene_root.author_origin(stage, (47.5, -122.2, 12.0))
