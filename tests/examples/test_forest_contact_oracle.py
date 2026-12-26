"""Unit tests for the vectorized forest contact oracle and layout sampler."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ORACLE_PATH = Path(__file__).resolve().parents[2] / "nexus-rl/src/nexus_rl/tasks/direct/forest/contact_oracle.py"


def _load_oracle():
    spec = importlib.util.spec_from_file_location("forest_contact_oracle", ORACLE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_signed_clearance_and_swept_collision_match_hand_calculated_geometry():
    """Verify exact clearance, tunneling detection, vertical bounds, and miss passes."""
    mod, t = _load_oracle(), torch.tensor
    oracle = mod.ContactOracle(t([[[2.0, 0.0]]]), t([[0.25]]), t([[5.0]]), 0.35, 0.15)
    assert float(oracle.signed_clearance(t([[1.0, 0.0, 1.5]]))[0]) == pytest.approx(0.40, abs=1e-6)
    assert float(oracle.signed_clearance(t([[1.5, 0.0, 1.5]]))[0]) == pytest.approx(-0.10, abs=1e-6)
    assert float(oracle.signed_clearance(t([[2.0, 0.0, 6.0]]))[0]) == pytest.approx(0.85, abs=1e-6)
    diag = (0.40**2 + 0.85**2) ** 0.5
    assert float(oracle.signed_clearance(t([[3.0, 0.0, 6.0]]))[0]) == pytest.approx(diag, abs=1e-5)
    # Tunneling across trunk and diagonal clip of the top edge both trigger collision.
    assert bool(oracle.swept_collision(t([[1.0, 0.0, 1.5]]), t([[3.0, 0.0, 1.5]]))[0]) is True
    assert bool(oracle.swept_collision(t([[1.0, 0.0, 4.0]]), t([[2.0, 0.0, 6.0]]))[0]) is True
    # Wide lateral pass and high pass over the trunk top both stay clear.
    assert bool(oracle.swept_collision(t([[1.0, 1.0, 1.5]]), t([[3.0, 1.0, 1.5]]))[0]) is False
    assert bool(oracle.swept_collision(t([[1.0, 0.0, 5.5]]), t([[3.0, 0.0, 5.5]]))[0]) is False


def test_nearest_obstacles_empty_forest_and_validation():
    """Verify nearest trunk sorting, zero-tree edge behavior, and argument checks."""
    mod, t = _load_oracle(), torch.tensor
    centers, radii, heights = t([[[5.0, 0.0], [2.0, 1.0], [3.0, -0.5]]]), t([[0.2, 0.3, 0.25]]), t([[4.0, 4.0, 4.0]])
    nearest = mod.ContactOracle(centers, radii, heights, 0.3, 0.1).nearest_obstacles(t([[1.0, 0.0, 1.5]]), k=2)
    assert nearest.shape == (1, 2, 3)
    assert nearest[0, 0].tolist() == pytest.approx([1.0, 1.0, 2.0**0.5 - 0.6], abs=1e-5)
    assert nearest[0, 1].tolist() == pytest.approx([2.0, -0.5, 4.25**0.5 - 0.55], abs=1e-5)
    empty = mod.ContactOracle(torch.zeros((2, 0, 2)), torch.zeros((2, 0)), torch.zeros((2, 0)), 0.3, 0.1)
    pos = torch.zeros((2, 3))
    assert torch.isinf(empty.signed_clearance(pos)).all() and not empty.swept_collision(pos, pos + 1.0).any()
    assert empty.nearest_obstacles(pos, k=2, pad_distance=50.0)[:, :, 2].tolist() == [[50.0, 50.0], [50.0, 50.0]]
    with pytest.raises(ValueError, match="airframe_radius"):
        mod.ContactOracle(centers, radii, heights, -0.1, 0.1)


def test_sample_forest_layout_enforces_clear_zones_spacing_and_determinism():
    """Verify sampled trees respect bounds, spacing, clear zones, and fixed seeds."""
    mod = _load_oracle()
    zones = ((0.0, 0.0, 1.5), (12.0, 0.0, 1.5))
    args = (8, 6, (1.0, 11.0), (-3.5, 3.5), (0.15, 0.35), (4.0, 6.0))
    c1, r1, h1 = mod.sample_forest_layout(*args, 0.6, zones, torch.Generator().manual_seed(7))
    c2, r2, h2 = mod.sample_forest_layout(*args, 0.6, zones, torch.Generator().manual_seed(7))
    assert torch.equal(c1, c2) and torch.equal(r1, r2) and torch.equal(h1, h2)
    assert (c1.shape, r1.shape, h1.shape) == ((8, 6, 2), (8, 6), (8, 6))
    assert ((c1[..., 0] >= 1.0) & (c1[..., 0] <= 11.0) & (c1[..., 1] >= -3.5) & (c1[..., 1] <= 3.5)).all()
    assert ((r1 >= 0.15) & (r1 <= 0.35) & (h1 >= 4.0) & (h1 <= 6.0)).all()
    for zx, zy, zr in zones:
        assert (torch.hypot(c1[..., 0] - zx, c1[..., 1] - zy) >= r1 + zr - 1e-6).all()
    dist = torch.linalg.vector_norm(c1[:, :, None, :] - c1[:, None, :, :], dim=-1)
    off = (~torch.eye(6, dtype=torch.bool).unsqueeze(0)).expand_as(dist)
    assert (dist[off] >= (r1[:, :, None] + r1[:, None, :] + 0.6 - 1e-6)[off]).all()
    with pytest.raises(RuntimeError, match="Failed to place"):
        mod.sample_forest_layout(1, 5, (0.0, 0.5), (0.0, 0.5), (0.3, 0.3), (4.0, 4.0), 1.0, max_attempts=5)
