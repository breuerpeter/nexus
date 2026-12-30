"""Author sloped landing pad and soft-ground terrain scenes as Universal Scene Description (USD) assets.

Generates deterministic terrain scenes for touchdown and ground-contact testing:

* ``sloped``: a raised flat launch apron (top at ``z = 0.25 m``) hinged flush to an adjacent
  sloped landing pad (default 12 deg tilt) with ``UsdPhysics.CollisionAPI`` and bound friction
  materials, elevated over Newton's default ``z = 0`` ground plane so contact uses the pad alone.
* ``soft``: a raised compliant, high-damping ground pad (top at ``z = 0.25 m``, clear of Newton's
  default ``z = 0`` plane) binding ``UsdPhysics.MaterialAPI`` (high friction, low restitution) and
  ``NewtonMaterialAPI`` contact stiffness and damping attributes that Newton's
  ``ModelBuilder.add_usd`` loads natively.

    uv run python scripts/assets/author_terrain_scenes.py --kind all --out /tmp/terrain_scenes
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

APRON_SIZE, PAD_SIZE, SLAB_THICKNESS = 8.0, 6.0, 0.25
SOFT_GROUND_SIZE, DEFAULT_SLOPE_DEG, _DEFAULT_OUT_DIR = 30.0, 12.0, Path("/tmp")


def _default_out(kind: str) -> Path:
    names = {"sloped": "sloped_pad.usdz", "soft": "soft_ground.usdz"}
    return _DEFAULT_OUT_DIR / names.get(kind, "terrain_scenes")


def _check_finite(name: str, value: float, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if (low is not None and val < low) or (high is not None and val > high):
        raise ValueError(f"{name}={val:g} outside valid range")
    return val


def _bind_physics_material(
    stage, prim, mat_path: str, *, mu_s: float, mu_d: float, restitution: float, newton_attrs=None
) -> None:
    """Define a physics material with ``UsdPhysics.MaterialAPI`` and optional ``NewtonMaterialAPI``."""
    from pxr import Sdf, UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, mat_path)
    mat_prim = mat.GetPrim()
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    phys_mat.CreateStaticFrictionAttr(float(mu_s))
    phys_mat.CreateDynamicFrictionAttr(float(mu_d))
    phys_mat.CreateRestitutionAttr(float(restitution))
    if newton_attrs:
        mat_prim.AddAppliedSchema("NewtonMaterialAPI")
        for attr_name, val in newton_attrs.items():
            mat_prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float).Set(float(val))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def author_sloped_pad(out_path: str | Path, *, slope_deg: float = DEFAULT_SLOPE_DEG) -> str:
    """Author a flat launch apron plus an adjacent tilted landing pad (``0 < slope_deg < 45``)."""
    from pxr import UsdGeom
    from scene_root import add_box_slab, authored_scene

    angle_deg = _check_finite("slope_deg", slope_deg)
    if not (0.0 < angle_deg < 45.0):
        raise ValueError(f"slope_deg must lie in (0, 45), got {angle_deg:g}")

    with authored_scene(out_path) as stage:
        UsdGeom.Scope.Define(stage, "/World/Materials")
        apron_sz, z_mid = (APRON_SIZE, APRON_SIZE, SLAB_THICKNESS), 0.5 * SLAB_THICKNESS
        apron = add_box_slab(stage, "/World/LaunchApron", apron_sz, (0.0, 0.0, z_mid), (0.35, 0.37, 0.39))
        _bind_physics_material(stage, apron, "/World/Materials/ApronPhysics", mu_s=0.9, mu_d=0.8, restitution=0.05)

        # Rotate -slope_deg about +Y so local +X climbs upward from (4, 0, SLAB_THICKNESS) with normal (-sin(a), 0, cos(a)).
        rad, half_len, half_t = math.radians(angle_deg), 0.5 * PAD_SIZE, 0.5 * SLAB_THICKNESS
        cx = 0.5 * APRON_SIZE + half_len * math.cos(rad) + half_t * math.sin(rad)
        cz = SLAB_THICKNESS + half_len * math.sin(rad) - half_t * math.cos(rad)
        pad_sz = (PAD_SIZE, PAD_SIZE, SLAB_THICKNESS)
        pad = add_box_slab(stage, "/World/SlopedPad", pad_sz, (cx, 0.0, cz), (0.62, 0.45, 0.22), rot_y=-angle_deg)
        _bind_physics_material(stage, pad, "/World/Materials/PadPhysics", mu_s=0.85, mu_d=0.75, restitution=0.05)
    return str(out_path)


def author_soft_ground(
    out_path: str | Path,
    *,
    static_friction: float = 1.35,
    dynamic_friction: float = 1.15,
    restitution: float = 0.02,
    contact_stiffness: float = 800.0,
    contact_damping: float = 350.0,
    torsional_friction: float = 0.5,
    rolling_friction: float = 0.2,
) -> str:
    """Author a compliant, high-damping soft-ground pad with ``UsdPhysics`` and ``NewtonMaterialAPI``."""
    from pxr import UsdGeom
    from scene_root import add_box_slab, authored_scene

    mu_s = _check_finite("static_friction", static_friction, low=0.0)
    mu_d = _check_finite("dynamic_friction", dynamic_friction, low=0.0)
    rest = _check_finite("restitution", restitution, low=0.0, high=1.0)
    n_attrs = {
        "newton:contactStiffness": _check_finite("contact_stiffness", contact_stiffness, low=1.0e-6),
        "newton:contactDamping": _check_finite("contact_damping", contact_damping, low=0.0),
        "newton:torsionalFriction": _check_finite("torsional_friction", torsional_friction, low=0.0),
        "newton:rollingFriction": _check_finite("rolling_friction", rolling_friction, low=0.0),
    }
    with authored_scene(out_path) as stage:
        UsdGeom.Scope.Define(stage, "/World/Materials")
        sz, pos = (SOFT_GROUND_SIZE, SOFT_GROUND_SIZE, SLAB_THICKNESS), (0.0, 0.0, 0.5 * SLAB_THICKNESS)
        slab = add_box_slab(stage, "/World/SoftGround", sz, pos, (0.32, 0.27, 0.20))
        mat = "/World/Materials/SoftGroundPhysics"
        _bind_physics_material(stage, slab, mat, mu_s=mu_s, mu_d=mu_d, restitution=rest, newton_attrs=n_attrs)
    return str(out_path)


def author(out_path: str | Path, *, kind: str = "all", slope_deg: float = DEFAULT_SLOPE_DEG) -> list[str]:
    """Author ``sloped``, ``soft``, or ``all`` terrain scenes and return the written file paths."""
    if kind == "sloped":
        return [author_sloped_pad(out_path, slope_deg=slope_deg)]
    if kind == "soft":
        return [author_soft_ground(out_path)]
    if kind != "all":
        raise ValueError(f"kind must be 'sloped', 'soft', or 'all', got {kind!r}")
    out_dir = Path(out_path)
    if out_dir.suffix in (".usdz", ".usda", ".usdc"):
        raise ValueError(f"kind='all' requires an output directory, got file path {str(out_dir)!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sloped = author_sloped_pad(out_dir / "sloped_pad.usdz", slope_deg=slope_deg)
    return [sloped, author_soft_ground(out_dir / "soft_ground.usdz")]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Author sloped landing pad and soft-ground USD terrain scenes.")
    p.add_argument("--kind", choices=("sloped", "soft", "all"), default="all", help="Which terrain scene to build.")
    p.add_argument("--out", default=None, help="Output file path (or directory for --kind all).")
    p.add_argument("--slope-deg", type=float, default=DEFAULT_SLOPE_DEG, help="Landing pad tilt in degrees.")
    a = p.parse_args(argv)
    target = _default_out(a.kind) if a.out is None else a.out
    for written in author(target, kind=a.kind, slope_deg=a.slope_deg):
        print(written)


if __name__ == "__main__":
    main()
