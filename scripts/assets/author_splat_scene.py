"""Author a deterministic 3D Gaussian Splatting (3DGS) scene as a Universal Scene Description (USD) asset.

Generates a self-contained USD or ``.usdz`` scene holding a neutral ground collision slab, a
preview camera, Stage-5 sky and geodetic origin, and a ``UsdVol.ParticleField3DGaussianSplat``
prim with seeded positions, unit-quaternion orientations, scales, opacities, degree-0 spherical
harmonics radiance coefficients, and authored bounding extent.

    uv run python scripts/assets/author_splat_scene.py --out /tmp/splat.usdz --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path

GROUND_SIZE = 20.0
GROUND_THICKNESS = 0.2


def _scene_root():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import scene_root

    return scene_root


def _check_center(center: Sequence[float]) -> tuple[float, float, float]:
    if isinstance(center, (str, bytes)):
        raise ValueError(f"center must have 3 finite coordinates, got {center!r}")
    try:
        vals = list(center)
    except TypeError as exc:
        raise ValueError(f"center must have 3 finite coordinates, got {center!r}") from exc
    bad = any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals)
    if len(vals) != 3 or bad:
        raise ValueError(f"center must have 3 finite coordinates, got {center!r}")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def author(
    out_path: str | Path,
    *,
    seed: int = 42,
    count: int = 64,
    center: Sequence[float] = (0.0, 0.0, 1.0),
    cloud_radius: float = 1.2,
) -> str:
    """Author a deterministic 3DGS scene to ``out_path`` (``.usdz``, ``.usda``, or ``.usdc``)."""
    from pxr import Gf, UsdGeom, UsdVol, Vt

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be an integer >= 1, got {count!r}")
    bad_r = isinstance(cloud_radius, bool) or not isinstance(cloud_radius, (int, float))
    if bad_r or not math.isfinite(cloud_radius) or cloud_radius <= 0.0:
        raise ValueError(f"cloud_radius must be a finite positive number, got {cloud_radius!r}")
    cx, cy, cz = _check_center(center)
    sr, rng = _scene_root(), random.Random(seed)

    with sr.authored_scene(out_path) as stage:
        g_sz = (GROUND_SIZE, GROUND_SIZE, GROUND_THICKNESS)
        sr.add_box_collider(stage, "/World/Ground", g_sz, (0.0, 0.0, -0.5 * GROUND_THICKNESS), (0.25, 0.25, 0.25))
        positions, orientations, scales, opacities, sh0 = [], [], [], [], []
        max_scale = 0.0
        for idx in range(count):
            if idx == 0:
                px, py, pz = cx, cy, cz
            else:
                u, phi = rng.uniform(-1.0, 1.0), rng.uniform(0.0, 2.0 * math.pi)
                rad = float(cloud_radius) * (rng.random() ** (1.0 / 3.0))
                s = math.sqrt(max(0.0, 1.0 - u * u))
                px, py, pz = cx + rad * s * math.cos(phi), cy + rad * s * math.sin(phi), cz + rad * u * 0.5
            positions.append(Gf.Vec3f(px, py, pz))
            q = [rng.gauss(0.0, 1.0) for _ in range(4)]
            qn = math.sqrt(sum(c * c for c in q)) or 1.0
            orientations.append(Gf.Quatf(q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn))
            sx, sy, sz = (rng.uniform(0.18, 0.30) for _ in range(3))
            max_scale = max(max_scale, sx, sy, sz)
            scales.append(Gf.Vec3f(sx, sy, sz))
            opacities.append(0.95)
            sh0.append(Gf.Vec3f(3.5, -1.5, -1.5))

        splat = UsdVol.ParticleField3DGaussianSplat.Define(stage, "/World/SplatCloud")
        splat.CreatePositionsAttr(Vt.Vec3fArray(positions))
        splat.CreateOrientationsAttr(Vt.QuatfArray(orientations))
        splat.CreateScalesAttr(Vt.Vec3fArray(scales))
        splat.CreateOpacitiesAttr(Vt.FloatArray(opacities))
        splat.CreateRadianceSphericalHarmonicsDegreeAttr(0)
        splat.CreateRadianceSphericalHarmonicsCoefficientsAttr(Vt.Vec3fArray(sh0))
        pad = 3.0 * max_scale
        lo = Gf.Vec3f(*(min(p[i] for p in positions) - pad for i in range(3)))
        hi = Gf.Vec3f(*(max(p[i] for p in positions) + pad for i in range(3)))
        splat.CreateExtentAttr(Vt.Vec3fArray([lo, hi]))

        cam = UsdGeom.Camera.Define(stage, "/World/PreviewCamera")
        cam.CreateFocalLengthAttr(24.0)
        cam_x = UsdGeom.Xformable(cam.GetPrim())
        cam_x.AddTranslateOp().Set(Gf.Vec3d(cx, cy - 4.5, cz + 1.5))
        cam_x.AddRotateXOp().Set(72.0)
    return str(out_path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Author a deterministic 3DGS USD scene.")
    p.add_argument("--out", default="/tmp/splat.usdz", help="Output .usdz, .usda, or .usdc path.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    p.add_argument("--count", type=int, default=64, help="Number of 3D Gaussians.")
    a = p.parse_args(argv)
    print(author(a.out, seed=a.seed, count=a.count))


if __name__ == "__main__":
    main()
