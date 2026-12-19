"""Direct scene mesh extraction from Newton 1.9 public shape arrays without ``newton.viewer``."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("newton")

import newton
import warp as wp

pytestmark = pytest.mark.usefixtures("warp_cpu")

ROOT = Path(__file__).resolve().parents[2]


def _tetrahedron_mesh(*, color=None, roughness=None, metallic=None) -> newton.Mesh:
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    indices = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.int32)
    return newton.Mesh(verts, indices, color=color, roughness=roughness, metallic=metallic, compute_inertia=False)


def test_extract_scene_covers_every_public_newton_geometry_type():
    """Verify ``extract_scene`` converts all public Newton geometry types with expected bounds."""
    from nexus_uav._src.logging.scene import extract_scene

    mb = newton.ModelBuilder()
    mb.add_ground_plane()
    mb.add_shape_plane(width=4.0, length=6.0)
    body = mb.add_body()
    mb.add_shape_box(body, hx=0.2, hy=0.3, hz=0.4)
    mb.add_shape_sphere(body, radius=0.15)
    mb.add_shape_capsule(body, radius=0.1, half_height=0.25)
    mb.add_shape_cylinder(body, radius=0.12, half_height=0.2)
    mb.add_shape_cone(body, radius=0.15, half_height=0.3)
    mb.add_shape_ellipsoid(body, rx=0.1, ry=0.2, rz=0.3)
    mb.add_shape_mesh(body, mesh=_tetrahedron_mesh())
    mb.add_shape_convex_hull(body, mesh=_tetrahedron_mesh())
    hfield = newton.Heightfield(
        data=np.array([[0.0, 0.25], [0.75, 1.0]], dtype=np.float32),
        nrow=2,
        ncol=2,
        hx=2.0,
        hy=3.0,
        min_z=1.0,
        max_z=5.0,
    )
    mb.add_shape_heightfield(heightfield=hfield)

    batches = extract_scene(mb.finalize())

    assert len(batches) == 11
    assert batches[0].static is True and np.allclose(batches[0].mesh.points.max(axis=0), [500.0, 500.0, 0.0])
    assert np.allclose(batches[1].mesh.points.min(axis=0), [-2.0, -3.0, 0.0])
    assert np.allclose(batches[1].mesh.points.max(axis=0), [2.0, 3.0, 0.0])
    assert np.allclose(batches[2].mesh.points.min(axis=0), [-0.2, -0.3, -0.4])
    assert np.allclose(batches[2].mesh.points.max(axis=0), [0.2, 0.3, 0.4])
    assert np.allclose(batches[4].mesh.points.max(axis=0), [0.1, 0.1, 0.35], atol=1e-4)
    assert np.allclose(batches[7].mesh.points.max(axis=0), [0.1, 0.2, 0.3], atol=1e-4)
    assert batches[10].static is True
    hf_pts = batches[10].mesh.points
    assert np.allclose(hf_pts.min(axis=0), [-2.0, -3.0, 1.0])
    assert np.allclose(hf_pts.max(axis=0), [2.0, 3.0, 5.0])
    # Asymmetric corners confirm row=Y, col=X transpose: (+x, -y) -> data[0, 1] = 2.0; (-x, +y) -> data[1, 0] = 4.0.
    pos_x_neg_y = hf_pts[(hf_pts[:, 0] > 1.9) & (hf_pts[:, 1] < -2.9)]
    neg_x_pos_y = hf_pts[(hf_pts[:, 0] < -1.9) & (hf_pts[:, 1] > 2.9)]
    assert np.allclose(pos_x_neg_y[:, 2].max(), 2.0)
    assert np.allclose(neg_x_pos_y[:, 2].max(), 4.0)

    for i, b in enumerate(batches):
        assert b.name == f"/model/shapes/shape_{i}"
        assert b.mesh.points.ndim == 2 and b.mesh.points.shape[1] == 3 and b.mesh.points.dtype == np.float32
        assert b.mesh.indices.ndim == 2 and b.mesh.indices.shape[1] == 3 and b.mesh.indices.dtype == np.uint32
        assert len(b.mesh.points) > 0 and len(b.mesh.indices) > 0 and int(b.mesh.indices.max()) < len(b.mesh.points)
        assert b.mesh.normals.shape == b.mesh.points.shape
        assert np.allclose(np.linalg.norm(b.mesh.normals, axis=1), 1.0, atol=1e-4)
        n = len(b.parents)
        assert (b.xforms.shape, b.scales.shape, b.colors.shape, b.opacities.shape, b.materials.shape) == (
            (n, 7), (n, 3), (n, 3), (n,), (n, 2)
        )  # fmt: skip


def test_extract_scene_skips_collision_only_shapes_and_sensor_sites():
    """Verify ``extract_scene`` hides collision-only shapes and site markers while keeping visual shapes."""
    from nexus_uav._src.logging.scene import extract_scene

    mb = newton.ModelBuilder()
    body = mb.add_body()
    visual_cfg = newton.ModelBuilder.ShapeConfig(is_visible=True, has_shape_collision=False)
    collider_cfg = newton.ModelBuilder.ShapeConfig(is_visible=False, has_shape_collision=True)

    mb.add_shape_box(body, hx=0.2, hy=0.2, hz=0.2, cfg=visual_cfg)
    mb.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5, cfg=collider_cfg)
    mb.add_shape_box(-1, hx=1.0, hy=1.0, hz=1.0, cfg=collider_cfg)
    mb.add_site(body, visible=True)
    mb.add_site(body, visible=False)

    batches = extract_scene(mb.finalize())
    assert len(batches) == 1 and batches[0].static is False and batches[0].parents.tolist() == [0]


def test_extract_scene_deduplicates_identical_meshes_and_flips_mirrored_winding():
    """Verify meshes with the same geometry batch together while mirrored meshes split with flipped winding."""
    from nexus_uav._src.logging.scene import extract_scene

    mb = newton.ModelBuilder()
    b0, b1 = mb.add_body(), mb.add_body()
    m_a = _tetrahedron_mesh(roughness=0.25, metallic=0.8)
    m_b = _tetrahedron_mesh(roughness=0.25, metallic=0.8)
    assert m_a is not m_b

    mb.add_shape_mesh(b0, mesh=m_a, xform=wp.transform((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)), color=(0.9, 0.1, 0.2))
    mb.add_shape_mesh(b1, mesh=m_b, scale=(2.0, 2.0, 2.0), color=(0.1, 0.2, 0.9), opacity=0.4)
    mb.add_shape_mesh(b0, mesh=m_a, scale=(-1.0, 1.0, 1.0))

    normal_batch, mirrored_batch = extract_scene(mb.finalize())
    assert normal_batch.parents.tolist() == [0, 1]
    assert np.allclose(normal_batch.xforms[0, :3], [1.0, 2.0, 3.0])
    assert np.allclose(normal_batch.scales, [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    assert np.allclose(normal_batch.colors, [[0.9, 0.1, 0.2], [0.1, 0.2, 0.9]])
    assert np.allclose(normal_batch.opacities, [1.0, 0.4])
    assert np.allclose(normal_batch.materials, [[0.25, 0.8], [0.25, 0.8]])

    assert mirrored_batch.parents.tolist() == [0] and np.allclose(mirrored_batch.scales[0], [-1.0, 1.0, 1.0])
    assert np.array_equal(mirrored_batch.mesh.indices, normal_batch.mesh.indices[:, [0, 2, 1]])
    assert np.allclose(mirrored_batch.mesh.normals, normal_batch.mesh.normals, atol=1e-5)

    # Verify mirrored world-space winding agrees with (S^-1)^T-transformed vertex normals.
    from nexus_uav._src.logging.scene import vertex_normals

    scale = mirrored_batch.scales[0]
    world_pts = mirrored_batch.mesh.points * scale
    expected_world_normals = vertex_normals(world_pts, mirrored_batch.mesh.indices)
    transformed_normals = mirrored_batch.mesh.normals / scale
    transformed_normals /= np.linalg.norm(transformed_normals, axis=1, keepdims=True)
    assert np.allclose(transformed_normals, expected_world_normals, atol=1e-5)

    # Explicit +Z normals on a mirrored XY triangle also stay +Z after (S^-1)^T.
    mb_exp = newton.ModelBuilder()
    tri_mesh = newton.Mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        indices=np.array([0, 1, 2], dtype=np.int32),
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        compute_inertia=False,
    )
    mb_exp.add_shape_mesh(mb_exp.add_body(), mesh=tri_mesh, scale=(-1.0, 1.0, 1.0))
    (exp_batch,) = extract_scene(mb_exp.finalize())
    assert exp_batch.mesh.indices.tolist() == [[0, 2, 1]]
    assert np.allclose(exp_batch.mesh.normals / exp_batch.scales[0], [[0.0, 0.0, 1.0]] * 3)


def test_extract_scene_solidifies_non_solid_meshes():
    """Verify ``extract_scene`` thickens non-solid meshes through ``newton.utils.solidify_mesh``."""
    from nexus_uav._src.logging.scene import extract_scene

    mb = newton.ModelBuilder()
    shell = newton.Mesh(
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        indices=np.array([0, 1, 2], dtype=np.int32),
        is_solid=False,
        compute_inertia=False,
    )
    mb.add_shape_mesh(mb.add_body(), mesh=shell, cfg=newton.ModelBuilder.ShapeConfig(is_solid=False, margin=0.05))

    (batch,) = extract_scene(mb.finalize())
    assert len(batch.mesh.indices) == 8
    assert np.allclose([batch.mesh.points[:, 2].min(), batch.mesh.points[:, 2].max()], [-0.05, 0.05])


def test_extract_scene_filters_visible_worlds_and_applies_static_world_offsets():
    """Verify ``visible_worlds`` filters per-world shapes and ``world_offsets`` shifts static shapes."""
    from nexus_uav._src.logging.scene import extract_scene

    w0 = newton.ModelBuilder()
    w0.add_shape_box(-1, hx=0.2, hy=0.2, hz=0.2, xform=wp.transform((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)))
    root = newton.ModelBuilder()
    root.add_ground_plane()
    root.add_world(w0)
    root.add_world(w0)

    offsets = np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 0.0]], dtype=np.float32)
    plane_batch, box_batch = extract_scene(root.finalize(), visible_worlds=[1], world_offsets=offsets)

    assert plane_batch.static is True and np.allclose(plane_batch.xforms[0, :3], [0.0, 0.0, 0.0])
    assert box_batch.static is True and len(box_batch.parents) == 1
    assert np.allclose(box_batch.xforms[0, :3], [10.0, 20.0, 1.0])


def test_extract_scene_returns_empty_for_model_without_shapes():
    """Verify an empty model with no shapes returns an empty batch list."""
    from nexus_uav._src.logging.scene import extract_scene

    assert extract_scene(newton.ModelBuilder().finalize()) == []


_NO_VIEWER_SUBPROCESS = """
import json, sys, newton, warp as wp
from nexus_uav._src.logging.scene import extract_scene
with wp.ScopedDevice("cpu"):
    mb = newton.ModelBuilder()
    mb.add_ground_plane()
    mb.add_shape_box(mb.add_body(), hx=0.1, hy=0.1, hz=0.1)
    batches = extract_scene(mb.finalize())
viewer_mods = sorted(m for m in sys.modules if m == "newton.viewer" or m.startswith("newton.viewer."))
print("RESULT:" + json.dumps({"batches": len(batches), "viewer_mods": viewer_mods, "rerun": "rerun" in sys.modules}))
"""


def test_extract_scene_imports_neither_newton_viewer_nor_rerun():
    """Verify ``extract_scene`` runs without importing ``newton.viewer`` or ``rerun``."""
    proc = subprocess.run(
        [sys.executable, "-c", _NO_VIEWER_SUBPROCESS], cwd=ROOT, capture_output=True, text=True, check=True
    )
    line = next(row for row in proc.stdout.splitlines() if row.startswith("RESULT:"))
    assert json.loads(line[len("RESULT:") :]) == {"batches": 2, "viewer_mods": [], "rerun": False}


def test_nexus_uav_package_never_imports_newton_viewer():
    """Verify no Python module under ``nexus_uav`` imports ``newton.viewer``."""
    offenders: list[str] = []
    for path in sorted((ROOT / "nexus_uav").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import) and any(
                a.name == "newton.viewer" or a.name.startswith("newton.viewer.") for a in node.names
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "newton.viewer"
                    or mod.startswith("newton.viewer.")
                    or (mod == "newton" and any(a.name == "viewer" for a in node.names))
                ):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []
