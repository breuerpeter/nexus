"""Extract triangle meshes and instanced shape batches from Newton public model arrays.

Replaces subclassing ``newton.viewer.ViewerBase`` with direct reads of ``model.shape_*`` and calls
to ``newton.Mesh.create_*`` and ``newton.utils.solidify_mesh``. Imports neither ``rerun`` nor
``newton.viewer``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SceneMesh:
    """One triangle mesh extracted from a Newton model: ``(V, 3)`` points and normals, ``(T, 3)`` indices."""

    points: np.ndarray
    indices: np.ndarray
    normals: np.ndarray


@dataclass(frozen=True, slots=True)
class ShapeBatch:
    """One instanced batch of visible model shapes sharing one geometry.

    ``parents`` holds body indices (``-1`` for static), ``xforms`` holds ``(N, 7)`` local transforms
    (position, then ``xyzw`` quaternion), ``scales`` holds ``(N, 3)`` scales, ``colors`` holds
    ``(N, 3)`` Red Green Blue (RGB) values in ``[0, 1]``, ``opacities`` holds ``(N,)`` values in
    ``[0, 1]``, and ``materials`` holds ``(N, 2)`` ``[roughness, metallic]`` pairs.
    """

    name: str
    mesh: SceneMesh
    static: bool
    parents: np.ndarray
    xforms: np.ndarray
    scales: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    materials: np.ndarray


def vertex_normals(points: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted per-vertex normals for a triangle mesh."""
    tri = points[indices]  # (T, 3, 3)
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(points, dtype=np.float64)
    for k in range(3):
        np.add.at(out, indices[:, k], face)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return (out / norm).astype(np.float32)


def _to_scene_mesh(points, indices, normals=None, *, flip_winding: bool = False) -> SceneMesh | None:
    """Normalize raw vertex, index, and optional normal arrays into a :class:`SceneMesh`."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)
    if len(pts) == 0 or len(idx) == 0:
        return None
    nrm = None
    if normals is not None:
        cand = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        if len(cand) == len(pts):
            nrm = cand
    if nrm is None:
        # Compute before reversing winding so mirrored instances keep outward shading under (S^-1)^T.
        nrm = vertex_normals(pts, idx)
    if flip_winding:
        idx = idx.copy()
        idx[:, [1, 2]] = idx[:, [2, 1]]
    return SceneMesh(points=pts, indices=idx, normals=nrm)


def _source_key(src) -> tuple:
    """Return a content-based cache key for a ``newton.Mesh`` or ``newton.Heightfield``."""
    try:
        content_hash = hash(src)
    except TypeError:
        content_hash = id(src)
    normals = getattr(src, "normals", None)
    normals_hash = None if normals is None else hash(np.ascontiguousarray(normals, dtype=np.float32).tobytes())
    return (content_hash, normals_hash)


def _build_mesh(geo_type: int, scale: tuple[float, ...], margin: float, is_solid: bool, src, *, mirror: bool):
    """Build a :class:`SceneMesh` for one Newton shape using public ``newton.Mesh`` builders."""
    import newton

    if geo_type in (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH)):
        if src is None:
            return None
        if not is_solid:
            indices, points = newton.utils.solidify_mesh(src.indices, src.vertices, margin)
            normals = None
        else:
            indices, points, normals = src.indices, src.vertices, src.normals
        return _to_scene_mesh(points, indices, normals, flip_winding=mirror)

    if geo_type == int(newton.GeoType.HFIELD):
        if src is None:
            return None
        heights = src.min_z + src.data * (src.max_z - src.min_z)
        mesh = newton.Mesh.create_heightfield(
            heightfield=heights.T,
            extent_x=src.hx * 2.0,
            extent_y=src.hy * 2.0,
            ground_z=src.min_z,
            compute_inertia=False,
        )
        return _to_scene_mesh(mesh.vertices, mesh.indices, mesh.normals)

    if geo_type == int(newton.GeoType.PLANE):
        width = scale[0] if scale and scale[0] > 0.0 else 1000.0
        length = scale[1] if len(scale) > 1 and scale[1] > 0.0 else 1000.0
        mesh = newton.Mesh.create_plane(width, length, compute_inertia=False)
    elif geo_type == int(newton.GeoType.SPHERE):
        mesh = newton.Mesh.create_sphere(scale[0], compute_inertia=False)
    elif geo_type == int(newton.GeoType.CAPSULE):
        mesh = newton.Mesh.create_capsule(scale[0], scale[1], up_axis=newton.Axis.Z, compute_inertia=False)
    elif geo_type == int(newton.GeoType.CYLINDER):
        barrel = scale[2] if len(scale) > 2 else 0.0
        mesh = newton.Mesh.create_cylinder(
            scale[0], scale[1], up_axis=newton.Axis.Z, barrel_radius=barrel, compute_inertia=False
        )
    elif geo_type == int(newton.GeoType.CONE):
        mesh = newton.Mesh.create_cone(scale[0], scale[1], up_axis=newton.Axis.Z, compute_inertia=False)
    elif geo_type == int(newton.GeoType.BOX):
        ext = (scale[0],) * 3 if len(scale) == 1 else scale[:3]
        mesh = newton.Mesh.create_box(ext[0], ext[1], ext[2], duplicate_vertices=True, compute_inertia=False)
    elif geo_type == int(newton.GeoType.ELLIPSOID):
        rx = scale[0] if scale else 1.0
        ry = scale[1] if len(scale) > 1 else rx
        rz = scale[2] if len(scale) > 2 else rx
        mesh = newton.Mesh.create_ellipsoid(rx, ry, rz, compute_inertia=False)
    else:
        return None
    return _to_scene_mesh(mesh.vertices, mesh.indices, mesh.normals)


def _shape_color(geo_type: int, src, color_row: np.ndarray | None, plane_type: int) -> np.ndarray:
    if color_row is not None:
        return np.asarray(color_row[:3], dtype=np.float32)
    if src is not None and getattr(src, "color", None) is not None:
        return np.asarray(src.color[:3], dtype=np.float32)
    return np.array([0.125, 0.125, 0.15] if geo_type == plane_type else [0.5, 0.5, 0.5], dtype=np.float32)


def _shape_opacity(src, opacity_val: float | None) -> float:
    raw = opacity_val if opacity_val is not None else getattr(src, "opacity", None)
    return 1.0 if raw is None else float(np.clip(raw, 0.0, 1.0))


def _shape_material(src) -> np.ndarray:
    roughness = getattr(src, "roughness", None) if src is not None else None
    metallic = getattr(src, "metallic", None) if src is not None else None
    return np.array(
        [0.5 if roughness is None else float(roughness), 0.0 if metallic is None else float(metallic)],
        dtype=np.float32,
    )


def extract_scene(
    model, *, visible_worlds: Iterable[int] | None = None, world_offsets: np.ndarray | None = None
) -> list[ShapeBatch]:
    """Extract visible triangle shape batches directly from a finalized Newton ``Model``.

    Walks Newton's public ``model.shape_*`` arrays, hides collision-only shapes and site markers,
    builds meshes through ``newton.Mesh.create_*`` and ``newton.utils.solidify_mesh``, and batches
    shapes sharing one geometry under ``/model/shapes/shape_<N>``.

    Args:
        model: Finalized ``newton.Model`` instance.
        visible_worlds: Optional world indices to keep; ``None`` keeps all worlds.
        world_offsets: Optional ``(W, 3)`` per-world translation offsets applied to static shapes.

    Returns:
        Ordered list of :class:`ShapeBatch` records ready for recording sinks.
    """
    import newton

    count = int(getattr(model, "shape_count", 0))
    if count == 0:
        return []

    def _opt(attr: str):
        arr = getattr(model, attr, None)
        return arr.numpy() if arr is not None else None

    shape_body, shape_type = model.shape_body.numpy(), model.shape_type.numpy()
    shape_scale, shape_transform = model.shape_scale.numpy(), model.shape_transform.numpy()
    shape_flags, shape_source = model.shape_flags.numpy(), model.shape_source
    shape_color, shape_opacity = _opt("shape_color"), _opt("shape_opacity")
    shape_margin, shape_is_solid, shape_world = _opt("shape_margin"), _opt("shape_is_solid"), _opt("shape_world")

    visible_flag, site_flag = int(newton.ShapeFlags.VISIBLE), int(newton.ShapeFlags.SITE)
    mesh_types = (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH))
    hfield_type, plane_type = int(newton.GeoType.HFIELD), int(newton.GeoType.PLANE)
    allowed_worlds = None if visible_worlds is None else {int(w) for w in visible_worlds}

    mesh_cache: dict[tuple, SceneMesh] = {}
    batches: dict[tuple, dict] = {}

    for s in range(count):
        flags = int(shape_flags[s])
        if not (flags & visible_flag) or (flags & site_flag):
            continue
        world = int(shape_world[s]) if shape_world is not None else -1
        if allowed_worlds is not None and world >= 0 and world not in allowed_worlds:
            continue

        geo_type = int(shape_type[s])
        scale = tuple(float(v) for v in shape_scale[s])
        src = shape_source[s]
        margin = float(shape_margin[s]) if shape_margin is not None else 0.0
        is_solid = bool(shape_is_solid[s]) if shape_is_solid is not None else True
        uses_scale = geo_type in mesh_types
        mirror = uses_scale and (scale[0] * scale[1] * scale[2] < 0.0)

        if uses_scale:
            geo_key: tuple = (geo_type, _source_key(src), is_solid, 0.0 if is_solid else round(margin, 6), mirror)
        elif geo_type == hfield_type:
            geo_key = (geo_type, _source_key(src))
        else:
            geo_key = (geo_type, tuple(round(v, 6) for v in scale))

        mesh = mesh_cache.get(geo_key)
        if mesh is None:
            mesh = _build_mesh(geo_type, scale, margin, is_solid, src, mirror=mirror)
            if mesh is None:
                continue
            mesh_cache[geo_key] = mesh

        parent = int(shape_body[s])
        static = parent < 0
        entry = batches.setdefault(
            (geo_key, static, flags),
            {
                "name": f"/model/shapes/shape_{len(batches)}",
                "mesh": mesh,
                "static": static,
                "parents": [],
                "xforms": [],
                "scales": [],
                "colors": [],
                "opacities": [],
                "materials": [],
            },
        )

        xf = np.asarray(shape_transform[s], dtype=np.float32).copy()
        if static and world_offsets is not None and 0 <= world < len(world_offsets):
            xf[:3] += np.asarray(world_offsets[world], dtype=np.float32)
        entry["parents"].append(parent)
        entry["xforms"].append(xf)
        entry["scales"].append(np.asarray(scale, dtype=np.float32) if uses_scale else np.ones(3, dtype=np.float32))
        entry["colors"].append(_shape_color(geo_type, src, None if shape_color is None else shape_color[s], plane_type))
        entry["opacities"].append(_shape_opacity(src, None if shape_opacity is None else float(shape_opacity[s])))
        entry["materials"].append(_shape_material(src))

    return [
        ShapeBatch(
            name=e["name"],
            mesh=e["mesh"],
            static=e["static"],
            parents=np.asarray(e["parents"], dtype=np.int32),
            xforms=np.stack(e["xforms"]).astype(np.float32),
            scales=np.stack(e["scales"]).astype(np.float32),
            colors=np.stack(e["colors"]).astype(np.float32),
            opacities=np.asarray(e["opacities"], dtype=np.float32),
            materials=np.stack(e["materials"]).astype(np.float32),
        )
        for e in batches.values()
    ]


__all__ = ["SceneMesh", "ShapeBatch", "extract_scene", "vertex_normals"]
