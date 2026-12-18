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
import os
import shutil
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
PHYSICS_SCENE = "/World/PhysicsScene"
# The origin the shipped flat scenes sit at: Woodinville, latitude and longitude in degrees and the
# altitude over mean sea level in metres.
WOODINVILLE = (47.747944, -122.163917, 5.02)


def author_origin(stage, origin: tuple[float, float, float]) -> str:
    """Author where the scene sits on Earth: a ``PhysicsScene`` prim under the stage's
    ``defaultPrim`` (or ``/World`` when the stage has no default prim) that applies
    ``NexusSceneAPI`` and sets ``nexus:geodeticOrigin`` to ``origin``, latitude, longitude and
    altitude.

    Defines ``/World`` as an ``Xform`` when the stage has no default prim and no ``/World``.
    Applies the schema by name, so it runs even where the nexus plugin isn't registered.
    Returns the authored ``PhysicsScene`` prim path.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    default = stage.GetDefaultPrim()
    if default and default.IsValid():
        parent = str(default.GetPath())
    else:
        parent = PHYSICS_SCENE.rsplit("/", 1)[0]
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Xform.Define(stage, parent)
    scene_path = f"{parent}/PhysicsScene"
    prim = UsdPhysics.Scene.Define(stage, scene_path).GetPrim()
    prim.AddAppliedSchema("NexusSceneAPI")
    prim.CreateAttribute("nexus:geodeticOrigin", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*origin))
    return scene_path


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


def finalize_scene_layer(usd_path: str, *, root_name: str = "World", sky: bool = True) -> str:
    """Normalize a scene layer onto the stage-5 conventions, in place.

    Ensures exactly one transform-free root ``Xform`` named ``/<root_name>``: an existing single
    root ``Xform`` with that name and no xformOps stays, since the runtime's session translate must
    be the only opinion; any other shape, including a transformed ``/World``, more than one root,
    or a typed root such as a splat's ``ParticleField3DGaussianSplat``, moves under a fresh
    ``/<root_name>`` Xform via a namespace edit (renaming a colliding ``/<root_name>`` to
    ``/<root_name>/Asset``). Sets ``defaultPrim`` to ``/<root_name>`` and authors the sky beneath
    it. Returns the root prim path.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"could not open USD stage: {usd_path}")
    layer = stage.GetRootLayer()

    roots = list(stage.GetPseudoRoot().GetChildren())
    clean_single_root = (
        len(roots) == 1
        and roots[0].GetName() == root_name
        and roots[0].IsA(UsdGeom.Xform)
        and not UsdGeom.Xformable(roots[0]).GetOrderedXformOps()
    )
    root_path = f"/{root_name}"
    if not clean_single_root:
        # Re-root: move every existing root under a fresh, transform-free /<root_name> Xform via
        # a stage namespace edit so defaultPrim stays /World and /World/PhysicsScene stays valid
        # for override layers such as origin_layer(). When /<root_name> already exists (for
        # example an imported /World with a baked up-axis rotate op), rename it to /Asset first,
        # then reparent it under the new /<root_name> -> /<root_name>/Asset. The stage namespace
        # editor also updates material bindings and shader connections pointing into moved prims.
        editor = Usd.NamespaceEditor(stage)
        taken = {str(p.GetName()) for p in roots}
        if root_name in taken:
            asset_name = next(n for n in ("Asset", *(f"Asset{i}" for i in range(100))) if n not in taken)
            if not (editor.MovePrimAtPath(Sdf.Path(root_path), Sdf.Path(f"/{asset_name}")) and editor.ApplyEdits()):
                raise RuntimeError(f"namespace rename failed for {usd_path}")
            roots = list(stage.GetPseudoRoot().GetChildren())
        new_root = stage.DefinePrim(root_path, "Xform")
        for p in roots:
            if not (editor.ReparentPrim(p, new_root) and editor.ApplyEdits()):
                raise RuntimeError(f"namespace re-root failed for {usd_path}")
        # Keep an existing PhysicsScene at /<root_name>/PhysicsScene so override layers such as
        # origin_layer() keep matching its authored nexus:geodeticOrigin.
        canonical_scene = f"{root_path}/PhysicsScene"
        physics_scenes = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
        if len(physics_scenes) == 1 and str(physics_scenes[0].GetPath()) != canonical_scene:
            if not (
                editor.MovePrimAtPath(physics_scenes[0].GetPath(), Sdf.Path(canonical_scene)) and editor.ApplyEdits()
            ):
                raise RuntimeError(f"namespace PhysicsScene move failed for {usd_path}")

    stage.SetDefaultPrim(stage.GetPrimAtPath(root_path))
    if sky:
        author_sky(stage, root_path)
    layer.Save()
    return root_path


def _package_scene(usd: Path, out: Path, *, root_name: str, sky: bool) -> str:
    """Normalize a copy of ``usd`` and package it into ``out`` without modifying ``usd``."""
    from pxr import Sdf, UsdUtils

    src = usd.resolve()
    dest = out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Keep the working copy in src.parent so relative asset paths (including ../) resolve in the
    # original directory context, and pass firstLayerName=src.name for a clean root inside .usdz.
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{src.stem}.", suffix=src.suffix, dir=src.parent)
        os.close(fd)
        staged = Path(tmp_name)
        tmp_ctx = None
    except OSError:
        tmp_ctx = tempfile.TemporaryDirectory()
        staged = Path(tmp_ctx.name) / src.name
    try:
        shutil.copy2(src, staged)
        if tmp_ctx is not None:
            layer = Sdf.Layer.FindOrOpen(str(staged))
            if layer is not None:

                def _absolutize(asset_path: str) -> str:
                    if not asset_path or Path(asset_path).is_absolute() or "://" in asset_path:
                        return asset_path
                    candidate = (src.parent / asset_path).resolve()
                    return str(candidate) if candidate.exists() else asset_path

                UsdUtils.ModifyAssetPaths(layer, _absolutize)
                layer.Save()
        root_path = finalize_scene_layer(str(staged), root_name=root_name, sky=sky)
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(staged)), str(dest), firstLayerName=src.name):
            raise RuntimeError(f"usdz packaging failed for {usd}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        else:
            staged.unlink(missing_ok=True)
    return root_path


def main(argv=None) -> int:
    """Normalize a scene USD layer in place, or normalize a copy and package it into ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("usd", type=Path, help="scene .usd/.usda/.usdc layer to normalize")
    parser.add_argument("--root-name", default="World", help="root Xform name when re-rooting (default: World)")
    parser.add_argument(
        "--sky",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="author the default dome and sun under the root prim (default: true)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional .usdz package to write from a normalized copy without modifying the input",
    )
    args = parser.parse_args(argv)
    if args.out is not None:
        root_path = _package_scene(args.usd, args.out, root_name=args.root_name, sky=args.sky)
        print(f"packaged {args.out}: defaultPrim={root_path} sky={args.sky}")
    else:
        root_path = finalize_scene_layer(str(args.usd), root_name=args.root_name, sky=args.sky)
        print(f"finalized {args.usd}: defaultPrim={root_path} sky={args.sky}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
