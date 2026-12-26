"""Unit tests for the vectorized forest contact oracle and layout sampler."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
RL_SRC = str(Path(__file__).resolve().parents[2] / "nexus-rl/src")
if RL_SRC not in sys.path:
    sys.path.insert(0, RL_SRC)

from nexus_rl.tasks.direct.forest import ContactOracle, sample_forest_layout  # noqa: E402
from nexus_rl.tasks.direct.forest.contact_oracle import ContactOracle as DirectOracle  # noqa: E402


def test_signed_clearance_and_swept_collision_match_hand_calculated_geometry():
    """Verify package import without Isaac Lab, exact clearance, tunneling detection, and miss passes."""
    assert ContactOracle is DirectOracle
    if importlib.util.find_spec("isaaclab") is None:
        assert "isaaclab" not in sys.modules
    t = torch.tensor
    oracle = ContactOracle(t([[[2.0, 0.0]]]), t([[0.25]]), t([[5.0]]), 0.35, 0.15)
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
    t = torch.tensor
    centers, radii, heights = t([[[5.0, 0.0], [2.0, 1.0], [3.0, -0.5]]]), t([[0.2, 0.3, 0.25]]), t([[4.0, 4.0, 4.0]])
    nearest = ContactOracle(centers, radii, heights, 0.3, 0.1).nearest_obstacles(t([[1.0, 0.0, 1.5]]), k=2)
    assert nearest.shape == (1, 2, 3)
    assert nearest[0, 0].tolist() == pytest.approx([1.0, 1.0, 2.0**0.5 - 0.6], abs=1e-5)
    assert nearest[0, 1].tolist() == pytest.approx([2.0, -0.5, 4.25**0.5 - 0.55], abs=1e-5)
    empty = ContactOracle(torch.zeros((2, 0, 2)), torch.zeros((2, 0)), torch.zeros((2, 0)), 0.3, 0.1)
    pos = torch.zeros((2, 3))
    assert torch.isinf(empty.signed_clearance(pos)).all() and not empty.swept_collision(pos, pos + 1.0).any()
    assert empty.nearest_obstacles(pos, k=2, pad_distance=50.0)[:, :, 2].tolist() == [[50.0, 50.0], [50.0, 50.0]]
    with pytest.raises(ValueError, match="airframe_radius"):
        ContactOracle(centers, radii, heights, -0.1, 0.1)


def test_sample_forest_layout_enforces_clear_zones_spacing_and_determinism():
    """Verify sampled trees respect bounds, spacing, point or box clear zones, and fixed seeds."""
    zones = ((-0.5, 0.5, -0.5, 0.5, 1.5), (11.5, 13.0, -2.0, 2.0, 1.5))
    args = (32, 10, (2.0, 10.0), (-3.5, 3.5), (0.15, 0.35), (4.0, 6.0))
    c1, r1, h1 = sample_forest_layout(*args, 0.8, zones, torch.Generator().manual_seed(7))
    c2, r2, h2 = sample_forest_layout(*args, 0.8, zones, torch.Generator().manual_seed(7))
    assert torch.equal(c1, c2) and torch.equal(r1, r2) and torch.equal(h1, h2)
    assert (c1.shape, r1.shape, h1.shape) == ((32, 10, 2), (32, 10), (32, 10))
    assert ((c1[..., 0] >= 2.0) & (c1[..., 0] <= 10.0) & (c1[..., 1] >= -3.5) & (c1[..., 1] <= 3.5)).all()
    assert ((r1 >= 0.15) & (r1 <= 0.35) & (h1 >= 4.0) & (h1 <= 6.0)).all()
    for x_lo, x_hi, y_lo, y_hi, zr in zones:
        dx, dy = c1[..., 0] - c1[..., 0].clamp(x_lo, x_hi), c1[..., 1] - c1[..., 1].clamp(y_lo, y_hi)
        assert (torch.hypot(dx, dy) >= r1 + zr - 1e-6).all()
    # Point 3-tuple clear zone remains supported too.
    cp, rp, _ = sample_forest_layout(4, 4, (0.0, 6.0), (-2.0, 2.0), (0.2, 0.2), (4.0, 4.0), 0.5, ((0.0, 0.0, 1.5),))
    assert (torch.hypot(cp[..., 0], cp[..., 1]) >= rp + 1.5 - 1e-6).all()
    dist = torch.linalg.vector_norm(c1[:, :, None, :] - c1[:, None, :, :], dim=-1)
    off = (~torch.eye(10, dtype=torch.bool).unsqueeze(0)).expand_as(dist)
    assert (dist[off] >= (r1[:, :, None] + r1[:, None, :] + 0.8 - 1e-6)[off]).all()
    with pytest.raises(RuntimeError, match="Failed to place"):
        sample_forest_layout(1, 5, (0.0, 0.5), (0.0, 0.5), (0.3, 0.3), (4.0, 4.0), 1.0, max_attempts=5)
