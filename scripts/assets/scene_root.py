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

import argparse
import math
import sys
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
ROOT_NAME = "World"
PHYSICS_SCENE = "/World/PhysicsScene"
# The origin the shipped flat scenes sit at: Woodinville, latitude and longitude in degrees and the
# altitude over mean sea level in metres.
WOODINVILLE = (47.747944, -122.163917, 5.02)


def check_stage_units(stage, label: str) -> None:
    """Reject a scene stage that isn't Z-up in metres so downstream placement and geodetic origins agree."""
    from pxr import UsdGeom

    up_axis = UsdGeom.GetStageUpAxis(stage)
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    if up_axis != UsdGeom.Tokens.z or not math.isclose(meters_per_unit, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"{label}: scene must be Z-up in metres (got upAxis={up_axis!r}, metersPerUnit={meters_per_unit:g}); "
            "export or convert the scene to Z-up metres first"
        )


def author_origin(stage, origin: tuple[float, float, float]) -> str:
    """Author where the scene sits on Earth: a ``PhysicsScene`` prim at ``/World/PhysicsScene`` that
    applies ``NexusSceneAPI`` and sets ``nexus:geodeticOrigin`` to ``origin``, latitude, longitude and
    altitude.

    Defines ``/World`` as an ``Xform`` when the stage has no roots yet, and rejects any stage whose
    ``defaultPrim`` or existing roots aren't ``/World`` so override layers always match. Applies the
    schema by name, so it runs even where the nexus plugin isn't registered. Returns
    ``"/World/PhysicsScene"``.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    root_path = f"/{ROOT_NAME}"
    default = stage.GetDefaultPrim()
    if default and default.IsValid() and str(default.GetPath()) != root_path:
        raise ValueError(
            f"defaultPrim is {default.GetPath()}, expected {root_path}; normalize the scene with scene_root.py first"
        )
    other_roots = [str(p.GetPath()) for p in stage.GetPseudoRoot().GetChildren() if p.GetName() != ROOT_NAME]
    if other_roots:
        raise ValueError(
            f"stage has non-World root(s) {', '.join(other_roots)}; normalize the scene with scene_root.py first"
        )
    if not stage.GetPrimAtPath(root_path):
        UsdGeom.Xform.Define(stage, root_path)
    prim = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE).GetPrim()
    prim.AddAppliedSchema("NexusSceneAPI")
    prim.CreateAttribute("nexus:geodeticOrigin", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*origin))
    return PHYSICS_SCENE


def _set_rotate_xyz(prim, vec) -> None:
    """Set ``xformOp:rotateXYZ`` on ``prim``, reusing an existing rotateXYZ op so authoring is idempotent."""
    from pxr import UsdGeom

    xf = UsdGeom.Xformable(prim)
    op = next((o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ), None)
    if op is None:
        op = xf.AddRotateXYZOp()
    op.Set(vec)


def author_sky(stage, root_path: str, *, dome_intensity: float = SKY_DOME_INTENSITY) -> None:
    """Author the plain lit sky, dome + sun and no geometry, under ``root_path``.

    Image-based lighting for the vehicle and the scene geometry; riding under the scene root means
    the runtime's ``-start`` translate moves the lights with the scene, which is harmless: a dome
    light is positionless and a distant light only has direction. Safe to call repeatedly.
    """
    from pxr import Gf, UsdLux

    dome = UsdLux.DomeLight.Define(stage, f"{root_path}/EnvSky")
    dome.CreateIntensityAttr(float(dome_intensity))
    dome.CreateColorAttr(Gf.Vec3f(*SKY_DOME_COLOR))
    _set_rotate_xyz(dome.GetPrim(), Gf.Vec3f(90.0, 0.0, 0.0))  # horizon level, Z-up
    sun = UsdLux.DistantLight.Define(stage, f"{root_path}/EnvSun")
    sun.CreateIntensityAttr(SKY_SUN_INTENSITY)
    sun.CreateAngleAttr(SKY_SUN_ANGLE)
    _set_rotate_xyz(sun.GetPrim(), Gf.Vec3f(*SKY_SUN_ROTATE))


def finalize_scene_layer(usd_path: str, *, sky: bool = True, _allow_sublayers: bool = False) -> str:
    """Normalize a Z-up metre scene layer onto the stage-5 conventions, in place.

    Ensures exactly one transform-free root ``Xform`` named ``/World``: an existing single root
    ``Xform`` named ``/World`` with no xformOps stays, since the runtime's session translate must
    be the only opinion; any other shape, including a transformed ``/World``, more than one root,
    or a typed root such as a splat's ``ParticleField3DGaussianSplat``, moves under a fresh
    ``/World`` Xform via a namespace edit (renaming a colliding ``/World`` to ``/World/Asset``) and
    clears ``resetXformStack`` on reparented roots so ``/World`` placement transforms always compose.
    Canonicalizes any single existing ``PhysicsScene`` to ``/World/PhysicsScene``, sets
    ``defaultPrim`` to ``/World``, and authors the sky beneath it. Returns ``"/World"``.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"could not open USD stage: {usd_path}")
    layers = stage.GetLayerStack(includeSessionLayers=False)
    if not _allow_sublayers and len(layers) > 1:
        raise ValueError(
            f"{usd_path}: in-place normalization refuses scenes with sublayers; pass --out <file.usdz> instead"
        )
    check_stage_units(stage, str(usd_path))
    initial_physics = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(initial_physics) > 1:
        found = ", ".join(str(p.GetPath()) for p in initial_physics)
        raise ValueError(f"{usd_path}: expected at most one PhysicsScene, found {found}")

    roots = list(stage.GetPseudoRoot().GetChildren())
    clean_single_root = (
        len(roots) == 1
        and roots[0].GetName() == ROOT_NAME
        and roots[0].IsA(UsdGeom.Xform)
        and not UsdGeom.Xformable(roots[0]).GetOrderedXformOps()
        and not UsdGeom.Xformable(roots[0]).GetResetXformStack()
    )
    root_path = f"/{ROOT_NAME}"
    if not clean_single_root:
        # Re-root: move every existing root under a fresh, transform-free /World Xform via a stage
        # namespace edit so defaultPrim stays /World and /World/PhysicsScene stays valid for
        # override layers such as origin_layer(). When /World already exists (for example an
        # imported /World with a baked up-axis rotate op), rename it to /Asset first, then
        # reparent it under the new /World -> /World/Asset. The stage namespace editor also
        # updates material bindings and shader connections pointing into moved prims.
        editor = Usd.NamespaceEditor(stage)
        taken = {str(p.GetName()) for p in roots}
        if ROOT_NAME in taken:
            asset_name = next(n for n in ("Asset", *(f"Asset{i}" for i in range(100))) if n not in taken)
            if not (editor.MovePrimAtPath(Sdf.Path(root_path), Sdf.Path(f"/{asset_name}")) and editor.ApplyEdits()):
                raise RuntimeError(f"namespace rename failed for {usd_path}")
            roots = list(stage.GetPseudoRoot().GetChildren())
        new_root = stage.DefinePrim(root_path, "Xform")
        for p in roots:
            name = p.GetName()
            if not (editor.ReparentPrim(p, new_root) and editor.ApplyEdits()):
                raise RuntimeError(f"namespace re-root failed for {usd_path}")
            moved = stage.GetPrimAtPath(f"{root_path}/{name}")
            if moved and moved.IsA(UsdGeom.Xformable):
                xf = UsdGeom.Xformable(moved)
                if xf.GetResetXformStack():
                    xf.SetResetXformStack(False)

    # Canonicalize any single existing PhysicsScene to /World/PhysicsScene regardless of whether
    # the root needed moving, so override layers such as origin_layer() always match it.
    physics_scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    if len(physics_scenes) == 1 and str(physics_scenes[0].GetPath()) != PHYSICS_SCENE:
        scene_editor = Usd.NamespaceEditor(stage)
        if not (
            scene_editor.MovePrimAtPath(physics_scenes[0].GetPath(), Sdf.Path(PHYSICS_SCENE))
            and scene_editor.ApplyEdits()
        ):
            raise RuntimeError(f"namespace PhysicsScene move failed for {usd_path}")

    stage.SetDefaultPrim(stage.GetPrimAtPath(root_path))
    if sky:
        author_sky(stage, root_path)
    stage.Save()
    return root_path


def _package_scene(usd: Path, out: Path, *, sky: bool) -> str:
    """Normalize an isolated localized copy of ``usd`` and its layer stack, then package it into ``out``."""
    from pxr import Ar, Sdf, UsdUtils

    src = usd.resolve()
    if src.suffix.lower() == ".usdz":
        raise ValueError(f"{usd}: pass an editable .usd/.usda/.usdc layer rather than a .usdz package")
    dest = out.resolve()
    layers, assets, _unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(src)))
    deps = {src}
    deps.update(Path(Ar.SplitPackageRelativePathOuter(lyr.realPath)[0]).resolve() for lyr in layers if lyr.realPath)
    deps.update(Path(Ar.SplitPackageRelativePathOuter(asset)[0]).resolve() for asset in assets if asset)
    if dest in deps:
        raise ValueError(f"{out}: output path aliases the input scene or one of its dependencies")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp).resolve()
        if not UsdUtils.LocalizeAsset(Sdf.AssetPath(str(src)), str(tmp_root)):
            raise RuntimeError(f"asset localization failed for {usd}")
        staged = (tmp_root / src.name).resolve()
        root_path = finalize_scene_layer(str(staged), sky=sky, _allow_sublayers=True)
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(staged)), str(dest), firstLayerName=src.name):
            raise RuntimeError(f"usdz packaging failed for {usd}")
    return root_path


def main(argv=None) -> int:
    """Normalize a Z-up metre scene USD layer in place, or normalize a localized copy into ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("usd", type=Path, help="editable Z-up metre scene .usd/.usda/.usdc layer to normalize")
    parser.add_argument(
        "--sky",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="author the default dome and sun under /World (default: true)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional .usdz package to write from an isolated normalized copy without modifying the input",
    )
    args = parser.parse_args(argv)
    if args.out is not None:
        root_path = _package_scene(args.usd, args.out, sky=args.sky)
        print(f"packaged {args.out}: defaultPrim={root_path} sky={args.sky}")
    else:
        root_path = finalize_scene_layer(str(args.usd), sky=args.sky)
        print(f"finalized {args.usd}: defaultPrim={root_path} sky={args.sky}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
