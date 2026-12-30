"""Author a procedural thin-branch forest scene as a Universal Scene Description (USD) asset.

Generates a deterministic, seeded forest scene with a flat ground collider, tree trunks, thin
canopy branches (2 to 8 cm radius capsules at varied pitches and azimuths), a clear takeoff zone
around the world origin, and a navigable canopy corridor along ``+X``. Ground, trunk, and branch
prims apply ``UsdPhysics.CollisionAPI`` so Newton contacts and ray-cast lidar sensors intersect
the thin branches.

    uv run python scripts/assets/author_forest_scene.py --out /tmp/forest.usdz --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

BRANCH_RADIUS_RANGE = (0.02, 0.08)
TRUNK_RADIUS_RANGE = (0.14, 0.28)
FOREST_RADIUS = 18.0
GROUND_SIZE = 44.0
GROUND_THICKNESS = 0.2


def _add_capsule(stage, path: str, radius: float, height: float, color, pos, orient=None) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics

    cap = UsdGeom.Capsule.Define(stage, path)
    cap.CreateAxisAttr("Z")
    cap.CreateRadiusAttr(float(radius))
    cap.CreateHeightAttr(float(height))
    cap.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xf = UsdGeom.Xformable(cap.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if orient is not None:
        xf.AddOrientOp().Set(orient)
    UsdPhysics.CollisionAPI.Apply(cap.GetPrim())


def _quat_from_z(direction: tuple[float, float, float]):
    """Return a unit ``Gf.Quatf`` rotating ``+Z`` onto unit vector ``direction``."""
    from pxr import Gf

    dx, dy, dz = direction
    if dz >= 0.999999:
        return Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    if dz <= -0.999999:
        return Gf.Quatf(0.0, 1.0, 0.0, 0.0)
    w, qx, qy = 1.0 + dz, -dy, dx
    inv = 1.0 / math.sqrt(w * w + qx * qx + qy * qy)
    return Gf.Quatf(float(w * inv), float(qx * inv), float(qy * inv), 0.0)


def _segment_clears_zones(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    clearing_radius: float,
    corridor_half_width: float,
) -> bool:
    """Return whether the capsule segment ``[start, end]`` clears the takeoff disk and ``+X`` corridor."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    seg_sq = dx * dx + dy * dy
    t_near = 0.0 if seg_sq <= 1.0e-12 else max(0.0, min(1.0, -(start[0] * dx + start[1] * dy) / seg_sq))
    if math.hypot(start[0] + t_near * dx, start[1] + t_near * dy) < clearing_radius + radius:
        return False
    if corridor_half_width <= 0.0:
        return True
    # Exact slab check against convex corridor {x > -radius, |y| < corridor_half_width + radius}.
    limit = corridor_half_width + radius
    t_lo, t_hi = 0.0, 1.0
    if abs(dy) <= 1.0e-12:
        if abs(start[1]) >= limit:
            return True
    else:
        ta, tb = (-limit - start[1]) / dy, (limit - start[1]) / dy
        t_lo, t_hi = max(t_lo, min(ta, tb)), min(t_hi, max(ta, tb))
    if t_lo > t_hi:
        return True
    return max(start[0] + t_lo * dx, start[0] + t_hi * dx) <= -radius


def _place_trees(rng: random.Random, trees: int, clearing_r: float, corridor_half: float) -> list[tuple[float, float]]:
    r_min = clearing_r + 1.2
    if r_min >= FOREST_RADIUS:
        raise ValueError(f"clearing_radius={clearing_r:g} leaves no room inside forest radius {FOREST_RADIUS:g}")
    positions: list[tuple[float, float]] = []
    near_target = min(trees, max(6, min(trees // 3, 12)))
    near_hi = min(FOREST_RADIUS, r_min + 4.5)
    for target, r_hi, budget in ((near_target, near_hi, near_target * 25), (trees, FOREST_RADIUS, trees * 60)):
        for _ in range(budget):
            if len(positions) >= target:
                break
            r, ang = math.sqrt(rng.uniform(r_min * r_min, r_hi * r_hi)), rng.uniform(0.0, 2.0 * math.pi)
            tx, ty = r * math.cos(ang), r * math.sin(ang)
            if corridor_half > 0.0 and tx > -0.5 and abs(ty) < corridor_half + 1.4:
                continue
            if any(math.hypot(tx - px, ty - py) < 2.2 for px, py in positions):
                continue
            positions.append((tx, ty))
    if len(positions) < trees:
        raise ValueError(
            f"only placed {len(positions)} of {trees} trees outside clearing_radius={clearing_r:g} "
            f"and corridor_width={2.0 * corridor_half:g}"
        )
    return positions


def author(
    out_path: str | Path,
    *,
    seed: int = 42,
    trees: int = 28,
    branches_per_tree: int = 5,
    clearing_radius: float = 3.5,
    corridor_width: float = 3.6,
) -> str:
    """Author a deterministic thin-branch forest scene to ``out_path`` (``.usdz``, ``.usda``, or ``.usdc``)."""
    from pxr import UsdGeom
    from scene_root import add_box_collider, authored_scene

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    for name, val in (("trees", trees), ("branches_per_tree", branches_per_tree)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    for name, val in (("clearing_radius", clearing_radius), ("corridor_width", corridor_width)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
    clearing_radius, corridor_half = float(clearing_radius), 0.5 * float(corridor_width)
    rng = random.Random(seed)
    trunks = _place_trees(rng, trees, clearing_radius, corridor_half)

    with authored_scene(out_path) as stage:
        g_sz = (GROUND_SIZE, GROUND_SIZE, GROUND_THICKNESS)
        add_box_collider(stage, "/World/Ground", g_sz, (0.0, 0.0, -0.5 * GROUND_THICKNESS), (0.22, 0.28, 0.18))
        UsdGeom.Xform.Define(stage, "/World/Trees")
        for i, (tx, ty) in enumerate(trunks):
            t_path = f"/World/Trees/tree_{i:02d}"
            UsdGeom.Xform.Define(stage, t_path)
            trunk_r, trunk_h = rng.uniform(*TRUNK_RADIUS_RANGE), rng.uniform(5.5, 9.5)
            _add_capsule(stage, f"{t_path}/trunk", trunk_r, trunk_h, (0.32, 0.22, 0.14), (tx, ty, 0.5 * trunk_h))
            outward_az = math.atan2(ty, tx)
            for j in range(branches_per_tree):
                br_r, br_len = rng.uniform(*BRANCH_RADIUS_RANGE), rng.uniform(1.4, 2.8)
                z0, pitch = rng.uniform(1.5, min(5.5, trunk_h - 0.8)), math.radians(rng.uniform(8.0, 48.0))
                chosen = None
                for attempt in range(10):
                    az = rng.uniform(0.0, 2.0 * math.pi) if attempt < 8 else outward_az + (attempt - 8) * 0.4
                    d = (math.cos(pitch) * math.cos(az), math.cos(pitch) * math.sin(az), math.sin(pitch))
                    s = (tx + d[0] * trunk_r, ty + d[1] * trunk_r, z0 + d[2] * trunk_r)
                    e = (s[0] + d[0] * br_len, s[1] + d[1] * br_len, s[2] + d[2] * br_len)
                    if _segment_clears_zones(s, e, br_r, clearing_radius, corridor_half):
                        chosen = (d, s, e)
                        break
                if chosen is None:
                    continue
                d, s, e = chosen
                mid = tuple(0.5 * (s[k] + e[k]) for k in range(3))
                _add_capsule(stage, f"{t_path}/branch_{j:02d}", br_r, br_len, (0.18, 0.34, 0.14), mid, _quat_from_z(d))
    return str(out_path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Author a procedural thin-branch forest USD scene.")
    p.add_argument("--out", default="/tmp/forest.usdz", help="Output .usdz, .usda, or .usdc path.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trees", type=int, default=28)
    p.add_argument("--branches-per-tree", type=int, default=5)
    p.add_argument("--clearing-radius", type=float, default=3.5)
    p.add_argument("--corridor-width", type=float, default=3.6)
    a = p.parse_args(argv)
    kw = {"seed": a.seed, "trees": a.trees, "branches_per_tree": a.branches_per_tree}
    print(author(a.out, **kw, clearing_radius=a.clearing_radius, corridor_width=a.corridor_width))


if __name__ == "__main__":
    main()
