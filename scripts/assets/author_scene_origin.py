"""Author where a scene sits on Earth into a scene package: its ``PhysicsScene`` prim and ``nexus:geodeticOrigin``.

A run fails on a scene whose ``PhysicsScene`` authors no origin. This adds the prim under the
stage's ``defaultPrim`` (or ``/World`` when the stage has none), with ``NexusSceneAPI``, to a scene
``.usdz`` that has none, and writes a new package beside it, every other file unchanged:

    uv run python scripts/assets/author_scene_origin.py <scene.usdz> <out.usdz> --origin <lat>,<lon>,<alt>

The latitude and the longitude are degrees, and the altitude is metres over mean sea level.
``spawn_site.py --origin`` gives a scan's origin at its start. Then prepare the package for upload
with ``prepare_asset_upload.py --scene``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

from scene_root import author_origin


def author(scene: Path, out: Path, origin: tuple[float, float, float]) -> str:
    """Write `out`, the package `scene` with a ``PhysicsScene`` that authors `origin`.

    Raises:
        ValueError: `scene` already holds a ``PhysicsScene`` prim.
        RuntimeError: Packaging failed.
    """
    from pxr import Sdf, Usd, UsdUtils

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(scene) as package:
        package.extractall(tmp)
        root = Path(tmp) / package.namelist()[0]  # a package's first file is its root layer
        stage = Usd.Stage.Open(str(root))
        held = [str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == "PhysicsScene"]
        if held:
            raise ValueError(f"{scene}: already holds {', '.join(held)}; edit its nexus:geodeticOrigin instead")
        scene_path = author_origin(stage, origin)
        stage.GetRootLayer().Save()
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(root)), str(out)):
            raise RuntimeError(f"usdz packaging failed for {root}")
        return scene_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", type=Path, help="the scene .usdz to read")
    parser.add_argument("out", type=Path, help="the .usdz to write")
    parser.add_argument("--origin", required=True, metavar="LAT,LON,ALT", help="degrees, degrees, metres")
    args = parser.parse_args(argv)
    lat, lon, alt = (float(v) for v in args.origin.split(","))
    scene_path = author(args.scene, args.out, (lat, lon, alt))
    print(f"wrote {args.out}: {scene_path} at {lat}, {lon}, {alt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
