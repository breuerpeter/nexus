"""Vectorized swept-volume contact oracle and procedural layout sampler for vertical tree trunks.

Imports only the Python standard library and PyTorch so CPU unit tests run without Isaac Lab.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def _nonneg(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
    return float(val)


def _normalize_clear_zones(
    clear_zones: Sequence[tuple[float, float, float] | tuple[float, float, float, float, float]],
) -> list[tuple[float, float, float, float, float]]:
    """Normalize point ``(x, y, r)`` and box ``(x_lo, x_hi, y_lo, y_hi, r)`` clear zones."""
    normalized: list[tuple[float, float, float, float, float]] = []
    for zone in clear_zones:
        if len(zone) == 3:
            x, y, zr = zone
            x_lo, x_hi, y_lo, y_hi = x, x, y, y
        elif len(zone) == 5:
            x_lo, x_hi, y_lo, y_hi, zr = zone
        else:
            raise ValueError(f"clear_zones entry must have 3 or 5 elements, got {zone!r}")
        if not all(math.isfinite(v) for v in (x_lo, x_hi, y_lo, y_hi, zr)) or x_lo > x_hi or y_lo > y_hi or zr < 0.0:
            raise ValueError(f"invalid clear_zones entry: {zone!r}")
        normalized.append((float(x_lo), float(x_hi), float(y_lo), float(y_hi), float(zr)))
    return normalized


class ContactOracle:
    """Batched 3D signed-clearance and continuous swept-collision oracle against vertical cylinders."""

    def __init__(self, centers_xy, radii, heights, airframe_radius: float, airframe_half_height: float) -> None:
        self.airframe_radius = _nonneg(airframe_radius, "airframe_radius")
        self.airframe_half_height = _nonneg(airframe_half_height, "airframe_half_height")
        self.centers_xy, self.radii, self.heights = self._check(centers_xy, radii, heights)
        self.num_envs, self.num_trees = int(self.centers_xy.shape[0]), int(self.centers_xy.shape[1])
        self.active_mask = torch.ones((self.num_envs, self.num_trees), dtype=torch.bool, device=self.centers_xy.device)

    def set_active_mask(self, active_mask: torch.Tensor) -> None:
        """Replace per-environment active trunk mask ``(N, M)`` in place."""
        mask = torch.as_tensor(active_mask, dtype=torch.bool, device=self.centers_xy.device)
        if mask.shape != (self.num_envs, self.num_trees):
            raise ValueError(f"active_mask must have shape {(self.num_envs, self.num_trees)}, got {tuple(mask.shape)}")
        self.active_mask.copy_(mask)

    @staticmethod
    def _check(centers_xy, radii, heights) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.as_tensor(centers_xy, dtype=torch.float32)
        r = torch.as_tensor(radii, dtype=torch.float32, device=c.device)
        h = torch.as_tensor(heights, dtype=torch.float32, device=c.device)
        if c.ndim != 3 or c.shape[2] != 2 or c.shape[0] < 1 or r.shape != c.shape[:2] or h.shape != c.shape[:2]:
            raise ValueError(f"invalid forest shapes: {tuple(c.shape)}, {tuple(r.shape)}, {tuple(h.shape)}")
        if not (torch.isfinite(c).all() and torch.isfinite(r).all() and torch.isfinite(h).all()):
            raise ValueError("forest geometry tensors must be finite")
        if (r < 0.0).any() or (h < 0.0).any():
            raise ValueError("tree radii and heights must be non-negative")
        return c.clone(), r.clone(), h.clone()

    def _as_pos(self, pos_xyz: torch.Tensor) -> torch.Tensor:
        pos = torch.as_tensor(pos_xyz, dtype=torch.float32, device=self.centers_xy.device)
        if pos.shape != (self.num_envs, 3):
            raise ValueError(f"pos_xyz must have shape ({self.num_envs}, 3), got {tuple(pos.shape)}")
        return pos

    def update(self, centers_xy: torch.Tensor, radii: torch.Tensor, heights: torch.Tensor) -> None:
        """Replace all environments' trunk geometry in place."""
        c, r, h = self._check(centers_xy, radii, heights)
        if c.shape != self.centers_xy.shape:
            raise ValueError(f"expected geometry shape {tuple(self.centers_xy.shape)}, got {tuple(c.shape)}")
        dev = self.centers_xy.device
        self.centers_xy.copy_(c.to(dev))
        self.radii.copy_(r.to(dev))
        self.heights.copy_(h.to(dev))

    def _per_tree_clearance(self, pos: torch.Tensor) -> torch.Tensor:
        d_xy = torch.linalg.vector_norm(pos[:, None, :2] - self.centers_xy, dim=-1) - (self.radii + self.airframe_radius)  # fmt: skip
        z, hh = pos[:, None, 2], self.airframe_half_height
        d_z = torch.maximum(z - (self.heights + hh), -(z + hh))
        clr = torch.hypot(d_xy.clamp_min(0.0), d_z.clamp_min(0.0)) + torch.maximum(d_xy, d_z).clamp_max(0.0)
        return torch.where(self.active_mask, clr, torch.full_like(clr, float("inf")))

    def signed_clearance(self, pos_xyz: torch.Tensor) -> torch.Tensor:
        """Return exact 3D Euclidean signed clearance ``(N,)`` to the nearest trunk (``<= 0`` collides)."""
        pos = self._as_pos(pos_xyz)
        if self.num_trees == 0:
            return torch.full((self.num_envs,), float("inf"), dtype=torch.float32, device=pos.device)
        return self._per_tree_clearance(pos).amin(dim=1)

    def nearest_obstacles(self, pos_xyz: torch.Tensor, k: int, *, pad_distance: float = 100.0) -> torch.Tensor:
        """Return ``(N, k, 3)`` relative ``(dx, dy, clearance)`` for the ``k`` nearest trunks."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an integer >= 1, got {k!r}")
        pos = self._as_pos(pos_xyz)
        out = torch.zeros((self.num_envs, k, 3), dtype=torch.float32, device=pos.device)
        out[:, :, 2] = float(pad_distance)
        if self.num_trees == 0:
            return out
        k_eff = min(k, self.num_trees)
        vals, idx = torch.topk(self._per_tree_clearance(pos), k_eff, dim=1, largest=False, sorted=True)
        valid = torch.isfinite(vals)
        dx = self.centers_xy[..., 0].gather(1, idx) - pos[:, :1]
        dy = self.centers_xy[..., 1].gather(1, idx) - pos[:, 1:2]
        out[:, :k_eff, 0] = torch.where(valid, dx, torch.zeros_like(dx))
        out[:, :k_eff, 1] = torch.where(valid, dy, torch.zeros_like(dy))
        out[:, :k_eff, 2] = torch.where(valid, vals, torch.full_like(vals, float(pad_distance)))
        return out

    def swept_collision(self, prev_pos_xyz: torch.Tensor, curr_pos_xyz: torch.Tensor) -> torch.Tensor:
        """Return ``(N,)`` booleans for continuous segment intersection over ``[prev_pos, curr_pos]``."""
        p0, p1 = self._as_pos(prev_pos_xyz), self._as_pos(curr_pos_xyz)
        if self.num_trees == 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=p0.device)
        d, hh = p1 - p0, self.airframe_half_height
        z_min, z_max, p0_z, d_z = -hh, self.heights + hh, p0[:, None, 2], d[:, None, 2]
        dz_nz = d_z.abs() > 1e-12
        dz_safe = torch.where(dz_nz, d_z, torch.ones_like(d_z))
        ta, tb = (z_min - p0_z) / dz_safe, (z_max - p0_z) / dz_safe
        z0, z1 = torch.zeros_like(z_max), torch.ones_like(z_max)
        lo = torch.where(dz_nz, torch.maximum(torch.minimum(ta, tb), z0), z0)
        hi = torch.where(dz_nz, torch.minimum(torch.maximum(ta, tb), z1), torch.where((p0_z >= z_min) & (p0_z <= z_max), z1, -z1))  # fmt: skip
        rel0, d_xy = p0[:, None, :2] - self.centers_xy, d[:, None, :2]
        a, b = (d_xy * d_xy).sum(dim=-1), (rel0 * d_xy).sum(dim=-1)
        t_raw = torch.where(a > 1e-12, -b / torch.where(a > 1e-12, a, torch.ones_like(a)), lo)
        closest = rel0 + torch.minimum(torch.maximum(t_raw, lo), hi).unsqueeze(-1) * d_xy
        hit = self.active_mask & (lo <= hi) & ((closest * closest).sum(dim=-1) <= (self.radii + self.airframe_radius).square())  # fmt: skip
        return hit.any(dim=1)


def sample_forest_layout(
    num_envs: int, num_trees: int, x_range: tuple[float, float], y_range: tuple[float, float],
    radius_range: tuple[float, float], height_range: tuple[float, float], min_spacing: float = 0.0,
    clear_zones: Sequence[tuple[float, float, float] | tuple[float, float, float, float, float]] = (),
    generator: torch.Generator | None = None, *, device: str | torch.device = "cpu", max_attempts: int = 200,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """Sample non-overlapping per-environment cylinder forests with clear start and goal zones."""
    if num_envs < 1 or num_trees < 0 or max_attempts < 1:
        raise ValueError(f"invalid counts: {num_envs}, {num_trees}, {max_attempts}")
    for b in (x_range, y_range, radius_range, height_range):
        if len(b) != 2 or not (math.isfinite(b[0]) and math.isfinite(b[1])) or b[0] > b[1]:
            raise ValueError(f"range must be a finite (low, high) pair with low <= high, got {b!r}")
    _nonneg(radius_range[0], "radius_range[0]")
    _nonneg(height_range[0], "height_range[0]")
    _nonneg(min_spacing, "min_spacing")
    zones = _normalize_clear_zones(clear_zones)

    gdev = generator.device if generator is not None else torch.device("cpu")
    centers = torch.zeros((num_envs, num_trees, 2), dtype=torch.float32, device=gdev)
    radii = torch.zeros((num_envs, num_trees), dtype=torch.float32, device=gdev)
    heights = torch.zeros((num_envs, num_trees), dtype=torch.float32, device=gdev)
    bounds = (x_range, y_range, radius_range, height_range)
    for j in range(num_trees):
        pending = torch.arange(num_envs, device=gdev)
        for _ in range(max_attempts):
            count = int(pending.numel())
            if count == 0:
                break
            cx, cy, r, h = (lo + (hi - lo) * torch.rand(count, device=gdev, generator=generator) for lo, hi in bounds)
            ok = torch.ones(count, dtype=torch.bool, device=gdev)
            for x_lo, x_hi, y_lo, y_hi, zr in zones:
                dx = cx - cx.clamp(x_lo, x_hi)
                dy = cy - cy.clamp(y_lo, y_hi)
                ok &= torch.hypot(dx, dy) >= r + zr
            if j > 0:
                pc, pr = centers[pending, :j], radii[pending, :j]
                d_prev = torch.hypot(cx[:, None] - pc[..., 0], cy[:, None] - pc[..., 1])
                ok &= (d_prev >= r[:, None] + pr + min_spacing).all(dim=1)
            acc = pending[ok]
            if acc.numel() > 0:
                centers[acc, j, 0], centers[acc, j, 1], radii[acc, j], heights[acc, j] = cx[ok], cy[ok], r[ok], h[ok]
            pending = pending[~ok]
        if pending.numel() > 0:
            raise RuntimeError(f"Failed to place tree {j} after {max_attempts} attempts")
    dev = torch.device(device)
    return centers.to(dev), radii.to(dev), heights.to(dev)
