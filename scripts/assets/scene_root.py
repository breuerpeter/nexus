"""Shared scene-asset finalization: the one root prim + the authored sky, the stage-5 conventions.

Every scene asset ships as one self-contained ``.usdz`` whose root layer obeys:

* **One root prim**: a plain ``Xform`` with no xformOps, set as the ``defaultPrim``, holding
  everything: geometry, splat, obstacle prims, and lights. The runtime opens the scene Universal
  Scene Description (USD) as the root stage and applies the catalog ``start`` as a single
  ``-start`` translate on this prim on the session layer, runtime-only, never dirtying the asset,
  while the vehicle composes in at the origin, the drone-spawns-at-origin convention.
* **The sky lives in the asset**: a dome + sun authored under the root prim. The runtime's old
  ``_add_sky`` no longer exists; a scene USD is the single authority on its own lighting.
  Deliberately not a photo High Dynamic Range Image (HDRI): a captured-scene HDRI reads as "the
  environment" and masks the actual scene.

``pxr``-only: runs host-side.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path

# The plain lit sky, dome + sun: the values the runtime's _add_sky used to author per run.
SKY_DOME_INTENSITY = 1200.0
SKY_DOME_COLOR = (0.55, 0.68, 0.92)
SKY_SUN_INTENSITY = 2200.0
SKY_SUN_ANGLE = 0.5
SKY_SUN_ROTATE = (-50.0, 0.0, 35.0)


# Where every shipped scene's PhysicsScene sits: under `/World`, never at `/PhysicsScene`, where a
# vehicle keeps its own, so a layer that moves the origin composes over the scene alone.
PHYSICS_SCENE = "/World/PhysicsScene"
# The origin the shipped flat scenes sit at: Woodinville, latitude and longitude in degrees and the
# altitude over mean sea level in metres.
WOODINVILLE = (47.747944, -122.163917, 5.02)


def author_origin(stage, origin: tuple[float, float, float]) -> None:
    """Author where the scene sits on Earth: a ``PhysicsScene`` prim at :data:`PHYSICS_SCENE` that applies
    ``NexusSceneAPI`` and sets ``nexus:geodeticOrigin`` to ``origin``, latitude, longitude and altitude.

    Defines ``/World`` as an ``Xform`` when the stage has none. Applies the schema by name, so it
    runs even where the nexus plugin isn't registered.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    parent = PHYSICS_SCENE.rsplit("/", 1)[0]
    if not stage.GetPrimAtPath(parent):
        UsdGeom.Xform.Define(stage, parent)
    prim = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE).GetPrim()
    prim.AddAppliedSchema("NexusSceneAPI")
    prim.CreateAttribute("nexus:geodeticOrigin", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*origin))


def author_sky(stage, root_path: str, *, dome_intensity: float = SKY_DOME_INTENSITY) -> None:
    """Author the plain lit sky, dome + sun and no geometry, under ``root_path``.

    Image-based lighting for the vehicle and the scene geometry; riding under the scene root means
    the runtime's ``-start`` translate moves the lights with the scene, which is harmless: a dome
    light is positionless and a distant light only has direction.
    """
    from pxr import Gf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Define(stage, f"{root_path}/EnvSky")
    dome.CreateIntensityAttr(float(dome_intensity))
    dome.CreateColorAttr(Gf.Vec3f(*SKY_DOME_COLOR))
    UsdGeom.Xformable(dome.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, 0.0))  # horizon level, Z-up
    sun = UsdLux.DistantLight.Define(stage, f"{root_path}/EnvSun")
    sun.CreateIntensityAttr(SKY_SUN_INTENSITY)
    sun.CreateAngleAttr(SKY_SUN_ANGLE)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(*SKY_SUN_ROTATE))


def finalize_scene_layer(usd_path: str, *, root_name: str = "World", sky: bool = True) -> str:
    """Normalize a converted/authored scene layer onto the stage-5 conventions, in place.

    Ensures exactly one root prim: an existing single root ``Xform`` stays, provided its xformOps
    are clear, since the runtime's session translate must be the only opinion; any other shape,
    whether more than one root or a typed root such as a splat's ``ParticleField3DGaussianSplat``,
    moves under a fresh ``/<root_name>`` Xform via a namespace edit. Sets ``defaultPrim`` to the
    root and authors the sky beneath it. Returns the root prim path.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"could not open USD stage: {usd_path}")
    layer = stage.GetRootLayer()

    roots = list(stage.GetPseudoRoot().GetChildren())
    clean_single_root = (
        len(roots) == 1 and roots[0].IsA(UsdGeom.Xform) and not UsdGeom.Xformable(roots[0]).GetOrderedXformOps()
    )
    if clean_single_root:
        root_path = str(roots[0].GetPath())
    else:
        # Re-root: move every existing root under a fresh, transform-free Xform via a stage namespace
        # edit. Covers a typed root such as a splat's ParticleField, more than one root, and a root
        # that authors xformOps: the asset converter bakes its up-axis correction on /World, and
        # those ops must compose beneath the runtime's session start-translate, not fight it. The
        # stage editor, unlike a layer edit, also moves the material bindings and shader connections
        # that point into the moved prims.
        taken = {str(p.GetName()) for p in roots}
        root_path = "/" + next(n for n in (root_name, "Scene", "SceneRoot") if n not in taken)
        new_root = stage.DefinePrim(root_path, "Xform")
        editor = Usd.NamespaceEditor(stage)
        for p in roots:
            if not (editor.ReparentPrim(p, new_root) and editor.ApplyEdits()):
                raise RuntimeError(f"namespace re-root failed for {usd_path}")

    stage.SetDefaultPrim(stage.GetPrimAtPath(root_path))
    if sky:
        author_sky(stage, root_path)
    layer.Save()
    return root_path


@contextlib.contextmanager
def authored_scene(out_path: str | Path):
    """Create a fresh Stage-5 scene (Z-up, 1 m/unit, ``/World`` root, sky, origin) and atomically write ``out_path``."""
    from pxr import Sdf, Usd, UsdGeom, UsdUtils

    out = Path(out_path)
    if out.suffix not in (".usdz", ".usda", ".usdc"):
        raise ValueError(f"output path must end with .usdz, .usda, or .usdc, got {str(out)!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp_dir:
        tmp_root = Path(tmp_dir)
        stage_path = str(tmp_root / (f"{out.stem}.usdc" if out.suffix == ".usdz" else out.name))
        stage = Usd.Stage.CreateNew(stage_path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        author_sky(stage, "/World")
        author_origin(stage, WOODINVILLE)
        yield stage
        if not stage.GetRootLayer().Save():
            raise RuntimeError(f"saving USD layer failed for {stage_path}")
        if out.suffix == ".usdz":
            staged_out = tmp_root / out.name
            if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(stage_path), str(staged_out)):
                raise RuntimeError(f"usdz packaging failed for {stage_path}")
            os.replace(staged_out, out)
        else:
            os.replace(stage_path, out)


def add_box_slab(
    stage,
    path: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    color: tuple[float, float, float],
    *,
    rot_y: float = 0.0,
    collide: bool = True,
):
    """Define a scaled ``UsdGeom.Cube`` slab at ``path`` with optional ``UsdPhysics.CollisionAPI``."""
    from pxr import Gf, UsdGeom, UsdPhysics

    slab = UsdGeom.Cube.Define(stage, path)
    slab.CreateSizeAttr(1.0)
    slab.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xf = UsdGeom.Xformable(slab.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_y != 0.0:
        xf.AddRotateYOp().Set(float(rot_y))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    if collide:
        UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
    return slab.GetPrim()
