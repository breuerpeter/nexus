"""Open-loop short-horizon sim2real rollout scorer over PX4 ULog flight windows.

Operates over :func:`nexus_uav.rollout_open_loop` for multirotor Pure Plant Universal Scene Description (USD)
vehicles declaring rotor propulsion, airframe drag, and batteries. ``rollout_open_loop`` rejects vehicles
declaring non-rotor actuators such as ``NexusTorqueMotorAPI`` gimbals unless an overlay layer deactivates them.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from nexus_uav._src.api.rollout import RolloutResult, RolloutState, rollout_open_loop
from nexus_uav._src.sim2real.config import (
    DEFAULT_PWM_PREFIXES,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    FlightConfig,
    VehicleSpec,
    _ensure_ulog,
    _normalize_layers,
    load_vehicle_spec,
    recover_flight_config,
)
from nexus_uav._src.sim2real.hover import (
    DEFAULT_HOVER_GATE,
    HoverEstimate,
    HoverGateConfig,
    _compute_ground_z,
    _dedup_sort,
    _interp_cols,
    _resolve_esc_channel_indices,
    _sample_zoh,
    _topic_by_name,
    _topic_timestamps_us,
    estimate_hover,
    extract_command_trace_us,
    steady_state_rpm_from_command,
)
from nexus_uav._src.sim2real.usda import PrimOverride, render_usda_overrides

DEFAULT_HORIZONS_S: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)


def _validate_horizons(horizons_s: Sequence[float], dt_s: float) -> list[tuple[float, int]]:
    """Check that ``dt_s`` is an integer number of microseconds and every horizon divides evenly by ``dt_s``."""
    if dt_s <= 0.0 or not np.isfinite(dt_s):
        raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
    dt_us = round(dt_s * 1e6)
    if dt_us < 1 or abs(dt_s * 1e6 - dt_us) > 1e-6:
        raise ValueError(f"dt_s must be an integer number of microseconds, got {dt_s!r}")
    if not horizons_s:
        raise ValueError("horizons_s must contain at least one positive horizon")
    resolved: list[tuple[float, int]] = []
    for raw_h in horizons_s:
        h = float(raw_h)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError(f"horizon must be finite and positive, got {raw_h!r}")
        ratio = h / dt_s
        step = round(ratio)
        if step < 1 or abs(ratio - step) > 1e-6:
            raise ValueError(
                f"horizon {h:g}s is not an integer multiple of dt={dt_s:g}s (ratio={ratio:.6f}); "
                "pick a compatible dt or horizon"
            )
        resolved.append((round(step * dt_s, 9), step))
    return resolved


@dataclass(frozen=True)
class ScorerConfig:
    """Configuration for gap-free window slicing and batched open-loop rollouts."""

    dt_s: float = 0.005
    substeps: int = 2
    horizons_s: tuple[float, ...] = DEFAULT_HORIZONS_S
    stride_s: float = 1.0
    max_windows: int = 64
    batch_size: int = 64
    min_altitude_m: float = 1.0
    max_topic_gap_s: float = 0.35
    max_esc_gap_s: float = 0.55
    max_battery_gap_s: float = 0.60
    min_cmd_mean: float = 0.05
    min_rpm: float = 1000.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}")
        if self.substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {self.substeps!r}")
        if self.max_windows < 0:
            raise ValueError(f"max_windows must be >= 0, got {self.max_windows!r}")
        _validate_horizons(self.horizons_s, self.dt_s)


DEFAULT_SCORER_CONFIG = ScorerConfig()


@dataclass(frozen=True)
class WindowBatch:
    """Gap-free resampled flight windows in Newton world North West Up (NWU) and body Forward Right Down (FRD) frames."""

    window_starts_s: np.ndarray
    dt_s: float
    position_nwu: np.ndarray
    orientation_nwu_xyzw: np.ndarray
    linear_velocity_nwu: np.ndarray
    angular_velocity_nwu: np.ndarray
    body_rate_frd: np.ndarray
    specific_force_frd: np.ndarray
    commands: np.ndarray
    rotor_rpm: np.ndarray | None
    bus_voltage_v: np.ndarray | None
    regime_hover: np.ndarray
    command_source: str
    specific_force_source: str
    rotor_init_source: str

    @property
    def count(self) -> int:
        """Number of flight windows in this batch."""
        return int(self.window_starts_s.shape[0])

    @property
    def steps(self) -> int:
        """Number of control ticks per window."""
        return int(self.commands.shape[1])


@dataclass(frozen=True)
class HorizonMetrics:
    """Root Mean Square Error (RMSE) and p95 errors at one rollout horizon."""

    horizon_s: float
    position_rmse_m: float
    position_p95_m: float
    velocity_rmse_m_s: float
    velocity_p95_m_s: float
    specific_force_rmse_m_s2: float
    specific_force_p95_m_s2: float
    attitude_rmse_deg: float
    attitude_p95_deg: float
    body_rate_rmse_rad_s: float
    body_rate_p95_rad_s: float
    rotor_rpm_rmse: float | None
    rotor_rpm_p95: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize horizon metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RolloutEvaluation:
    """Scored open-loop rollout summary for one model and voltage configuration."""

    label: str
    vehicle: str
    bus_voltage_mode: str
    nuisance_adjusted: bool
    num_windows: int
    num_hover_windows: int
    num_maneuver_windows: int
    dt_s: float
    substeps: int
    horizons: tuple[HorizonMetrics, ...]
    hover_horizons: tuple[HorizonMetrics, ...]
    maneuver_horizons: tuple[HorizonMetrics, ...]
    worst_window_index: int | None
    best_window_index: int | None
    com_offset_frd_m: tuple[float, float, float] | tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize rollout evaluation metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FlightEvaluation:
    """Complete config recovery, hover diagnostics, and rollout gap scores for one flight log."""

    log_name: str
    flight_id: str
    split: str
    vehicle: str
    config: FlightConfig
    hover: HoverEstimate
    skipped_reason: str | None
    rollouts: dict[str, RolloutEvaluation]
    weighed_mass_kg: float | None = None
    mass_source: str = "hover_inferred"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this flight evaluation to a JSON-compatible dictionary."""
        return {
            "log_name": self.log_name,
            "flight_id": self.flight_id,
            "split": self.split,
            "vehicle": self.vehicle,
            "weighed_mass_kg": self.weighed_mass_kg,
            "mass_source": self.mass_source,
            "config": self.config.to_dict(),
            "hover": self.hover.to_dict(),
            "skipped_reason": self.skipped_reason,
            "rollouts": {name: ev.to_dict() for name, ev in self.rollouts.items()},
        }


def ned_to_nwu_vec(vec: np.ndarray) -> np.ndarray:
    """Convert vectors between North East Down (NED) and North West Up (NWU) by negating Y and Z."""
    out = np.asarray(vec, dtype=np.float64).copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


def quat_ned_wxyz_to_nwu_xyzw(q_ned_wxyz: np.ndarray) -> np.ndarray:
    """Convert PX4 NED ``[w, x, y, z]`` quaternions to Newton NWU ``[x, y, z, w]`` quaternions.

    World NWU to NED is a half turn about X, ``q_half_x = [w=0, x=1, y=0, z=0]``. Left-multiplying
    maps body FRD to world NWU via ``[w, -z, y, -x]`` in ``[x, y, z, w]`` order.
    """
    q = np.asarray(q_ned_wxyz, dtype=np.float64)
    out = np.stack([q[..., 0], -q[..., 3], q[..., 2], -q[..., 1]], axis=-1)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def quat_nwu_xyzw_to_ned_wxyz(q_nwu_xyzw: np.ndarray) -> np.ndarray:
    """Convert Newton NWU ``[x, y, z, w]`` quaternions back to PX4 NED ``[w, x, y, z]`` order."""
    q = np.asarray(q_nwu_xyzw, dtype=np.float64)
    out = np.stack([-q[..., 0], q[..., 3], -q[..., 2], q[..., 1]], axis=-1)
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-12)


def quat_rotate_xyzw(q_xyzw: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors from body frame to world frame using ``[x, y, z, w]`` unit quaternions."""
    u = q_xyzw[..., :3]
    w = q_xyzw[..., 3:4]
    t = 2.0 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def _quat_rotate_inv_xyzw(q_xyzw: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vectors from world frame to body frame using ``[x, y, z, w]`` unit quaternions."""
    u = -q_xyzw[..., :3]
    w = q_xyzw[..., 3:4]
    t = 2.0 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def quat_geodesic_deg(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> np.ndarray:
    """Compute SO(3) geodesic angle error in degrees between ``[x, y, z, w]`` unit quaternions."""
    n1 = q1_xyzw / np.maximum(np.linalg.norm(q1_xyzw, axis=-1, keepdims=True), 1e-12)
    n2 = q2_xyzw / np.maximum(np.linalg.norm(q2_xyzw, axis=-1, keepdims=True), 1e-12)
    dot = np.abs(np.sum(n1 * n2, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def _normalize_com_3d(
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None,
    *,
    default_z: float = 0.0,
) -> tuple[float, float, float]:
    """Normalize a 2D or 3D Center of Mass (CoM) offset in body FRD coordinates to a 3-tuple."""
    if com_offset_frd_m is None:
        return (0.0, 0.0, float(default_z))
    if len(com_offset_frd_m) == 2:
        return (float(com_offset_frd_m[0]), float(com_offset_frd_m[1]), float(default_z))
    return (float(com_offset_frd_m[0]), float(com_offset_frd_m[1]), float(com_offset_frd_m[2]))


def _effective_body_com_frd(
    spec: VehicleSpec,
    *,
    total_mass_kg: float | None = None,
    cg_offset_frd_m: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Return full 3D base body CoM ``(cx, cy, cz)`` in body FRD, always preserving authored ``cz``."""
    xy = body_com_offset_frd_m(spec, total_mass_kg=total_mass_kg, cg_offset_frd_m=cg_offset_frd_m)
    if xy is not None:
        return (float(xy[0]), float(xy[1]), float(spec.base_com_frd_m[2]))
    return (float(spec.base_com_frd_m[0]), float(spec.base_com_frd_m[1]), float(spec.base_com_frd_m[2]))


def _specific_force_at_imu(
    result: RolloutResult,
    dt_s: float,
    *,
    imu_position_frd_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Transform rollout CoM specific force ``(N, T, 3)`` to the primary Inertial Measurement Unit (IMU) position in body FRD.

    Matches :func:`~nexus_uav._src.vehicle.sensors.sensors.imu_kernel`: adds the lever-arm
    acceleration ``alpha x r + omega x (omega x r)`` with ``r = p_imu - p_com`` in body FRD.
    """
    sf = np.asarray(result.specific_force, dtype=np.float64)
    com_vec = _normalize_com_3d(com_offset_frd_m)
    r_lever = np.asarray(imu_position_frd_m, dtype=np.float64) - np.asarray(com_vec, dtype=np.float64)
    if np.any(np.abs(r_lever) > 1e-12):
        ang_w = np.asarray(result.angular_velocity, dtype=np.float64)
        alpha_w = (ang_w[:, 1:, :] - ang_w[:, :-1, :]) / float(dt_s)
        q_end = np.asarray(result.orientation[:, 1:, :], dtype=np.float64)
        alpha_b = _quat_rotate_inv_xyzw(q_end, alpha_w)
        omega_b = np.asarray(result.body_rate[:, 1:, :], dtype=np.float64)
        r_b = np.broadcast_to(r_lever, omega_b.shape)
        sf = sf + np.cross(alpha_b, r_b) + np.cross(omega_b, np.cross(omega_b, r_b))
    return sf


def velocity_at_com(
    linear_velocity_nwu: np.ndarray,
    orientation_nwu_xyzw: np.ndarray,
    angular_velocity_nwu: np.ndarray,
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None,
) -> np.ndarray:
    """Shift body-origin world linear velocity to the body Center of Mass (CoM) using full 3D offset."""
    vel = np.asarray(linear_velocity_nwu, dtype=np.float64)
    if com_offset_frd_m is None:
        return vel
    cx, cy, cz = _normalize_com_3d(com_offset_frd_m)
    if cx == 0.0 and cy == 0.0 and cz == 0.0:
        return vel
    r_body = np.broadcast_to(np.array([cx, cy, cz], dtype=np.float64), vel.shape)
    r_world = quat_rotate_xyzw(np.asarray(orientation_nwu_xyzw, dtype=np.float64), r_body)
    return vel + np.cross(np.asarray(angular_velocity_nwu, dtype=np.float64), r_world)


def _unwrap_quaternions(q: np.ndarray) -> np.ndarray:
    """Flip consecutive antipodal quaternions so linear interpolation follows the shortest path."""
    out = np.asarray(q, dtype=np.float64).copy()
    if out.shape[0] <= 1:
        return out
    dots = np.sum(out[1:] * out[:-1], axis=-1)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    out[1:] *= flips[:, None]
    return out


def flight_identifier(path: str | Path) -> str:
    """Return a canonical, unambiguous flight identifier independent of relative path aliases."""
    if isinstance(path, str) and path == "<in-memory>":
        return path
    return Path(path).expanduser().resolve(strict=False).as_posix()


def _validate_total_mass_kg(spec: VehicleSpec, total_mass_kg: float | None, *, label: str = "total_mass_kg") -> None:
    """Reject non-finite or physically incompatible total vehicle masses below modeled non-base mass."""
    if total_mass_kg is None:
        return
    mass_val = float(total_mass_kg)
    if not math.isfinite(mass_val):
        raise ValueError(f"{label} must be finite, got {total_mass_kg!r}")
    non_base = spec.non_base_mass_kg
    min_body = min(0.05, max(0.1 * spec.base_body_mass_kg, 1e-3))
    min_total = non_base + min_body
    if mass_val < min_total:
        raise ValueError(
            f"{label}={mass_val:.4f} kg is below modeled non-base mass ({non_base:.4f} kg) "
            f"plus base airframe minimum ({min_body:.4f} kg)"
        )


def _effective_body_mass(spec: VehicleSpec, total_mass_kg: float | None) -> tuple[float, float]:
    """Return ``(effective_total_mass_kg, base_body_mass_kg)`` preserving non-base articulated masses."""
    _validate_total_mass_kg(spec, total_mass_kg)
    non_base = spec.non_base_mass_kg
    min_body = min(0.05, max(0.1 * spec.base_body_mass_kg, 1e-3))
    eff_total = spec.base_mass_kg if total_mass_kg is None else float(total_mass_kg)
    body_mass = max(eff_total - non_base, min_body)
    return eff_total, body_mass


def body_com_offset_frd_m(
    spec: VehicleSpec,
    *,
    total_mass_kg: float | None,
    cg_offset_frd_m: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Compute the base rigid-body CoM offset yielding ``cg_offset_frd_m`` on the whole craft."""
    if cg_offset_frd_m is None:
        return None
    eff_total, body_mass = _effective_body_mass(spec, total_mass_kg)
    mx, my = spec.non_base_mass_moment_xy_frd_kg_m
    cx = (eff_total * float(cg_offset_frd_m[0]) - mx) / body_mass
    cy = (eff_total * float(cg_offset_frd_m[1]) - my) / body_mass
    return (round(cx, 6), round(cy, 6))


def split_flights(paths: Sequence[str | Path], *, held_out_fraction: float = 0.25) -> dict[str, str]:
    """Assign each flight stably to ``train`` or ``held_out`` using an independent per-flight hash threshold."""
    if not (0.0 <= held_out_fraction <= 1.0):
        raise ValueError(f"held_out_fraction must be in [0, 1], got {held_out_fraction!r}")
    if not paths:
        return {}
    ids = sorted({flight_identifier(p) for p in paths})
    if held_out_fraction == 0.0:
        return dict.fromkeys(ids, "train")
    if held_out_fraction == 1.0:
        return dict.fromkeys(ids, "held_out")
    out: dict[str, str] = {}
    denom = float(1 << 64)
    for fid in ids:
        digest = hashlib.sha256(fid.encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "big") / denom
        out[fid] = "held_out" if u < held_out_fraction else "train"
    return out


def build_nuisance_layer_usda(
    spec: VehicleSpec,
    *,
    total_mass_kg: float | None = None,
    cg_offset_frd_m: tuple[float, float] | None = None,
    rho_kg_m3: float | None = None,
    ct_scale: float = 1.0,
) -> str:
    """Build a Universal Scene Description (USD) override layer applying per-flight mass, CG, and air density."""
    _eff_total, body_mass = _effective_body_mass(spec, total_mass_kg)
    density_ratio = 1.0 if rho_kg_m3 is None else float(rho_kg_m3) / RHO_STD_KG_M3

    body_attrs: list[str] = []
    body_schemas: list[str] = []
    if total_mass_kg is not None:
        body_attrs.append(f"float physics:mass = {body_mass:.6f}")
    body_com = body_com_offset_frd_m(spec, total_mass_kg=total_mass_kg, cg_offset_frd_m=cg_offset_frd_m)
    if body_com is not None:
        cz = float(spec.base_com_frd_m[2])
        body_attrs.append(f"point3f physics:centerOfMass = ({body_com[0]:.6f}, {body_com[1]:.6f}, {cz:.6f})")
    if rho_kg_m3 is not None and any(v > 0.0 for v in spec.drag_area_m2):
        body_schemas.append("NexusDragAPI")
        da_scaled = tuple(float(v) * density_ratio for v in spec.drag_area_m2)
        body_attrs.append(f"float3 nexus:dragArea = ({da_scaled[0]:.8g}, {da_scaled[1]:.8g}, {da_scaled[2]:.8g})")

    overrides: list[tuple[str, PrimOverride]] = []
    if body_attrs or body_schemas:
        overrides.append((spec.body_path, PrimOverride(api_schemas=tuple(body_schemas), attrs=tuple(body_attrs))))

    if rho_kg_m3 is not None or ct_scale != 1.0:
        for rotor in spec.rotors:
            eff_ct = float(rotor.ct) * density_ratio * float(ct_scale)
            rattrs = [f"float nexus:ct = {eff_ct:.10g}"]
            if rho_kg_m3 is not None:
                if rotor.aero_h > 0.0:
                    rattrs.append(f"float nexus:aeroH = {rotor.aero_h * density_ratio:.10g}")
                if rotor.aero_hforce > 0.0:
                    rattrs.append(f"float nexus:aeroHforce = {rotor.aero_hforce * density_ratio:.10g}")
                if rotor.translational_lift > 0.0:
                    rattrs.append(f"float nexus:translationalLift = {rotor.translational_lift * density_ratio:.10g}")
                if rotor.axial_inflow > 0.0:
                    rattrs.append(f"float nexus:axialInflow = {rotor.axial_inflow * density_ratio:.10g}")
            overrides.append((rotor.prim, PrimOverride(attrs=tuple(rattrs))))

    return render_usda_overrides(spec.default_prim, overrides)


def _windows_gap_free_us(starts_us: np.ndarray, horizon_us: int, t_topic_us: np.ndarray, max_gap_us: int) -> np.ndarray:
    """Return True for every window ``[t0, t0 + horizon_us]`` covered by ``t_topic_us`` within ``max_gap_us``."""
    if t_topic_us.size < 2 or starts_us.size == 0:
        return np.zeros(starts_us.shape, dtype=bool)
    ends_us = starts_us + horizon_us
    inside = (starts_us >= t_topic_us[0]) & (ends_us <= t_topic_us[-1])
    diffs = np.diff(t_topic_us)
    bad_gaps = np.concatenate(([0], np.cumsum(diffs > max_gap_us)))
    left_i = np.clip(np.searchsorted(t_topic_us, starts_us, side="right") - 1, 0, t_topic_us.size - 1)
    right_i = np.clip(np.searchsorted(t_topic_us, ends_us, side="left"), 0, t_topic_us.size - 1)
    return inside & ((bad_gaps[right_i] - bad_gaps[left_i]) == 0)


def _windows_all_valid_native_us(
    starts_us: np.ndarray, horizon_us: int, t_topic_us: np.ndarray, ok_bool: np.ndarray
) -> np.ndarray:
    """Return True for windows where the entering zero-order hold and native samples in ``[t0, t1]`` are valid."""
    if t_topic_us.size == 0 or starts_us.size == 0:
        return np.zeros(starts_us.shape, dtype=bool)
    ends_us = starts_us + horizon_us
    bad = (~np.asarray(ok_bool, dtype=bool)).astype(np.int64)
    pref = np.concatenate(([0], np.cumsum(bad)))
    i0 = np.searchsorted(t_topic_us, starts_us, side="right") - 1
    i1 = np.searchsorted(t_topic_us, ends_us, side="right") - 1
    covered = (i0 >= 0) & (i1 >= i0)
    c0 = np.clip(i0, 0, t_topic_us.size - 1)
    c1 = np.clip(i1, 0, t_topic_us.size - 1)
    return covered & ((pref[c1 + 1] - pref[c0]) == 0)


def _windows_all_valid_interpolated_us(
    starts_us: np.ndarray, horizon_us: int, t_topic_us: np.ndarray, ok_bool: np.ndarray
) -> np.ndarray:
    """Return True for every window where every native sample bracketing ``[t0, t1]`` is valid."""
    if t_topic_us.size == 0 or starts_us.size == 0:
        return np.zeros(starts_us.shape, dtype=bool)
    ends_us = starts_us + horizon_us
    bad = (~np.asarray(ok_bool, dtype=bool)).astype(np.int64)
    pref = np.concatenate(([0], np.cumsum(bad)))
    i0 = np.searchsorted(t_topic_us, starts_us, side="right") - 1
    i1 = np.searchsorted(t_topic_us, ends_us, side="left")
    covered = (i0 >= 0) & (i1 < t_topic_us.size) & (i1 >= i0)
    c0 = np.clip(i0, 0, t_topic_us.size - 1)
    c1 = np.clip(i1, 0, t_topic_us.size - 1)
    return covered & ((pref[c1 + 1] - pref[c0]) == 0)


def _windows_constant_counter_us(
    starts_us: np.ndarray, horizon_us: int, t_topic_us: np.ndarray, counter: np.ndarray
) -> np.ndarray:
    """Return True for every window whose bracketing native samples in ``t_topic_us`` share one reset counter."""
    if t_topic_us.size == 0 or starts_us.size == 0:
        return np.zeros(starts_us.shape, dtype=bool)
    ends_us = starts_us + horizon_us
    changes_prefix = np.concatenate(([0], np.cumsum((np.diff(counter) != 0).astype(np.int64))))
    i0 = np.searchsorted(t_topic_us, starts_us, side="right") - 1
    i1 = np.searchsorted(t_topic_us, ends_us, side="left")
    covered = (i0 >= 0) & (i1 < t_topic_us.size) & (i1 >= i0)
    c0 = np.clip(i0, 0, t_topic_us.size - 1)
    c1 = np.clip(i1, 0, t_topic_us.size - 1)
    return covered & ((changes_prefix[c1] - changes_prefix[c0]) == 0)


def _extract_per_channel_bus_voltage(
    ulog: Any,
    spec: VehicleSpec,
    starts_us: np.ndarray,
    horizon_us: int,
    t_grid_cmd_us: np.ndarray,
    esc_gap_us: int,
    bat_gap_us: int,
) -> np.ndarray | None:
    """Build ``(N, T, K)`` measured bus voltage per rotor, falling back per channel to its wired battery pack."""
    k_rotors = spec.rotor_count
    n_win, steps = t_grid_cmd_us.shape
    min_valid_v = spec.min_valid_bus_voltage_v

    esc = _topic_by_name(ulog, "esc_status")
    esc_ch: list[tuple[np.ndarray, np.ndarray] | None] = [None] * k_rotors
    if esc is not None:
        t_esc_raw = np.asarray(esc.data["timestamp"], dtype=np.int64)
        esc_slots = _resolve_esc_channel_indices(esc, spec.rotor_channels)
        if esc_slots is not None:
            for j, slot in enumerate(esc_slots):
                key = f"esc[{slot}].esc_voltage"
                if key in esc.data:
                    t_j, v_j = _dedup_sort(t_esc_raw, np.asarray(esc.data[key], dtype=np.float64))
                    if t_j.size >= 2:
                        esc_ch[j] = (t_j, v_j)

    bat_by_id: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for bt in ulog.data_list:
        if bt.name != "battery_status" or "voltage_v" not in bt.data:
            continue
        tb_raw = np.asarray(bt.data.get("timestamp", ()), dtype=np.int64)
        vb_raw = np.asarray(bt.data["voltage_v"], dtype=np.float64)
        if tb_raw.size >= 2 and vb_raw.size == tb_raw.size and tb_raw[-1] > tb_raw[0]:
            tb, vb = _dedup_sort(tb_raw, vb_raw)
            if np.any(np.isfinite(vb) & (vb > min_valid_v)):
                bat_by_id[bt.multi_id] = (tb, vb)

    rotor_to_pack: dict[int, int] = {}
    for pack_idx, group in enumerate(spec.battery_rotor_groups):
        for ch in group:
            rotor_to_pack[ch] = pack_idx

    out = np.full((n_win, steps, k_rotors), np.nan, dtype=np.float64)
    for j in range(k_rotors):
        filled = np.zeros(n_win, dtype=bool)
        ch = esc_ch[j]
        if ch is not None:
            t_j, v_j = ch
            ok_j = np.isfinite(v_j) & (v_j > min_valid_v)
            valid_win = _windows_gap_free_us(
                starts_us, horizon_us, t_j, esc_gap_us
            ) & _windows_all_valid_interpolated_us(starts_us, horizon_us, t_j, ok_j)
            if np.any(valid_win):
                out[valid_win, :, j] = _interp_cols(t_grid_cmd_us[valid_win], t_j, v_j)
                filled |= valid_win

        if not np.all(filled) and bat_by_id:
            if spec.battery_rotor_groups:
                pack_id = rotor_to_pack.get(j)
            else:
                pack_id = 0 if len(bat_by_id) == 1 and 0 in bat_by_id else None
            if pack_id is not None and pack_id in bat_by_id:
                tb, vb = bat_by_id[pack_id]
                ok_b = np.isfinite(vb) & (vb > min_valid_v)
                valid_b = (
                    (~filled)
                    & _windows_gap_free_us(starts_us, horizon_us, tb, bat_gap_us)
                    & _windows_all_valid_interpolated_us(starts_us, horizon_us, tb, ok_b)
                )
                if np.any(valid_b):
                    out[valid_b, :, j] = _interp_cols(t_grid_cmd_us[valid_b], tb, vb)
                    filled |= valid_b

        if not np.all(filled):
            return None

    if not np.all(np.isfinite(out) & (out > min_valid_v)):
        return None
    return out.astype(np.float32)


def slice_flying_windows(
    ulog_or_path: Any,
    *,
    spec: VehicleSpec,
    config: FlightConfig | None = None,
    scorer: ScorerConfig = DEFAULT_SCORER_CONFIG,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> WindowBatch | None:
    """Slice deterministic gap-free airborne windows from a PX4 ULog onto an exact integer-microsecond grid."""
    horizon_pairs = _validate_horizons(scorer.horizons_s, scorer.dt_s)
    if scorer.max_topic_gap_s <= 0.0 or scorer.max_esc_gap_s <= 0.0 or scorer.max_battery_gap_s <= 0.0:
        raise ValueError("max_topic_gap_s, max_esc_gap_s, and max_battery_gap_s must be positive")
    _, steps = max(horizon_pairs, key=lambda pair: pair[1])
    dt_us = round(scorer.dt_s * 1e6)
    horizon_us = steps * dt_us
    max_gap_us = round(scorer.max_topic_gap_s * 1e6)
    esc_gap_us = round(scorer.max_esc_gap_s * 1e6)
    bat_gap_us = round(scorer.max_battery_gap_s * 1e6)

    ulog, path_label = _ensure_ulog(ulog_or_path)
    cfg = recover_flight_config(ulog, log_path=path_label, pwm_prefixes=pwm_prefixes) if config is None else config
    k_rotors = spec.rotor_count

    lp = _topic_by_name(ulog, "vehicle_local_position")
    att = _topic_by_name(ulog, "vehicle_attitude")
    av = _topic_by_name(ulog, "vehicle_angular_velocity")
    cmd_trace = extract_command_trace_us(ulog, cfg, channels=spec.rotor_channels)
    if lp is None or att is None or av is None or cmd_trace is None:
        return None
    if not all(f in lp.data for f in ("x", "y", "z", "vx", "vy", "vz")):
        return None
    if not all(f"q[{i}]" in att.data for i in range(4)) or not all(f"xyz[{i}]" in av.data for i in range(3)):
        return None
    if cmd_trace[1].shape[1] != k_rotors:
        return None

    va = _topic_by_name(ulog, "vehicle_acceleration")
    sc = _topic_by_name(ulog, "sensor_combined")
    sf_rel_valid: np.ndarray | None = None
    if va is not None and all(f"xyz[{i}]" in va.data for i in range(3)):
        t_sf_raw = _topic_timestamps_us(va)
        sf_raw = np.stack([np.asarray(va.data[f"xyz[{i}]"], dtype=np.float64) for i in range(3)], axis=-1)
        sf_source = "vehicle_acceleration"
    elif sc is not None and all(f"accelerometer_m_s2[{i}]" in sc.data for i in range(3)):
        t_sf_raw = _topic_timestamps_us(sc, relative_field="accelerometer_timestamp_relative")
        sf_raw = np.stack(
            [np.asarray(sc.data[f"accelerometer_m_s2[{i}]"], dtype=np.float64) for i in range(3)],
            axis=-1,
        )
        if "accelerometer_timestamp_relative" in sc.data:
            rel_arr = np.asarray(sc.data["accelerometer_timestamp_relative"], dtype=np.int64)
            sf_rel_valid = (rel_arr != 2_147_483_647) & (np.abs(rel_arr) < 10_000_000)
        sf_source = "sensor_combined"
    else:
        return None

    t_lp_raw = _topic_timestamps_us(lp)
    pos_ned_raw = np.stack([np.asarray(lp.data[f], dtype=np.float64) for f in ("x", "y", "z")], axis=-1)
    vel_ned_raw = np.stack([np.asarray(lp.data[f], dtype=np.float64) for f in ("vx", "vy", "vz")], axis=-1)
    t_lp_us, pos_ned = _dedup_sort(t_lp_raw, pos_ned_raw)
    _, vel_ned = _dedup_sort(t_lp_raw, vel_ned_raw)

    t_att_raw = _topic_timestamps_us(att)
    q_ned_raw = np.stack([np.asarray(att.data[f"q[{i}]"], dtype=np.float64) for i in range(4)], axis=-1)
    t_att_us, q_ned = _dedup_sort(t_att_raw, q_ned_raw)
    q_finite_ok = np.all(np.isfinite(q_ned), axis=-1) & (np.linalg.norm(q_ned, axis=-1) > 1e-6)
    q_ned_safe = np.where(q_finite_ok[:, None], q_ned, np.array([1.0, 0.0, 0.0, 0.0]))
    q_nwu = _unwrap_quaternions(quat_ned_wxyz_to_nwu_xyzw(q_ned_safe))

    t_av_raw = _topic_timestamps_us(av)
    w_frd_raw = np.stack([np.asarray(av.data[f"xyz[{i}]"], dtype=np.float64) for i in range(3)], axis=-1)
    t_av_us, w_frd = _dedup_sort(t_av_raw, w_frd_raw)

    t_sf_us, sf_frd = _dedup_sort(t_sf_raw, sf_raw)
    sf_ok = np.all(np.isfinite(sf_frd), axis=-1)
    if sf_rel_valid is not None:
        _, sf_rel_s = _dedup_sort(t_sf_raw, sf_rel_valid)
        sf_ok &= sf_rel_s
    t_cmd_us, u_cmd, cmd_source = cmd_trace

    esc = _topic_by_name(ulog, "esc_status")
    esc_slots = _resolve_esc_channel_indices(esc, spec.rotor_channels)
    t_esc_us: np.ndarray | None = None
    rpm_esc: np.ndarray | None = None
    if esc is not None and esc_slots is not None:
        t_esc_raw = np.asarray(esc.data["timestamp"], dtype=np.int64)
        rpm_raw = np.abs(
            np.stack([np.asarray(esc.data[f"esc[{slot}].esc_rpm"], dtype=np.float64) for slot in esc_slots], axis=-1)
        )
        t_esc_us, rpm_esc = _dedup_sort(t_esc_raw, rpm_raw)

    t_start_us = max(int(t_lp_us[0]), int(t_att_us[0]), int(t_av_us[0]), int(t_sf_us[0]), int(t_cmd_us[0]))
    t_end_us = min(int(t_lp_us[-1]), int(t_att_us[-1]), int(t_av_us[-1]), int(t_sf_us[-1]), int(t_cmd_us[-1]))
    if t_esc_us is not None:
        t_start_us = max(t_start_us, int(t_esc_us[0]))
        t_end_us = min(t_end_us, int(t_esc_us[-1]))
    if t_end_us - t_start_us < horizon_us:
        return None

    stride_us = max(round(float(scorer.stride_s) * 1e6), dt_us)
    cand_starts_us = np.arange(t_start_us, t_end_us - horizon_us + 1, stride_us, dtype=np.int64)
    if cand_starts_us.size == 0:
        return None

    ld = _topic_by_name(ulog, "vehicle_land_detected")
    z_ground = _compute_ground_z(lp, ld)
    lp_ok = (
        np.all(np.isfinite(pos_ned), axis=-1)
        & np.all(np.isfinite(vel_ned), axis=-1)
        & ((z_ground - pos_ned[:, 2]) >= scorer.min_altitude_m)
    )
    for flag_field in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"):
        if flag_field in lp.data:
            _, f_arr = _dedup_sort(t_lp_raw, np.asarray(lp.data[flag_field], dtype=np.int64))
            lp_ok &= f_arr > 0

    av_ok = np.all(np.isfinite(w_frd), axis=-1)
    cmd_ok = np.all(np.isfinite(u_cmd), axis=-1) & (np.mean(u_cmd, axis=-1) >= scorer.min_cmd_mean)

    win_ok = (
        _windows_gap_free_us(cand_starts_us, horizon_us, t_lp_us, max_gap_us)
        & _windows_gap_free_us(cand_starts_us, horizon_us, t_att_us, max_gap_us)
        & _windows_gap_free_us(cand_starts_us, horizon_us, t_av_us, max_gap_us)
        & _windows_gap_free_us(cand_starts_us, horizon_us, t_sf_us, max_gap_us)
        & _windows_gap_free_us(cand_starts_us, horizon_us, t_cmd_us, max_gap_us)
        & _windows_all_valid_interpolated_us(cand_starts_us, horizon_us, t_lp_us, lp_ok)
        & _windows_all_valid_interpolated_us(cand_starts_us, horizon_us, t_att_us, q_finite_ok)
        & _windows_all_valid_interpolated_us(cand_starts_us, horizon_us, t_av_us, av_ok)
        & _windows_all_valid_interpolated_us(cand_starts_us, horizon_us, t_sf_us, sf_ok)
        & _windows_all_valid_native_us(cand_starts_us, horizon_us, t_cmd_us, cmd_ok)
    )
    for reset_field in (
        "xy_reset_counter",
        "z_reset_counter",
        "vxy_reset_counter",
        "vz_reset_counter",
        "heading_reset_counter",
    ):
        if reset_field in lp.data:
            _, r_arr = _dedup_sort(t_lp_raw, np.asarray(lp.data[reset_field], dtype=np.int64))
            win_ok &= _windows_constant_counter_us(cand_starts_us, horizon_us, t_lp_us, r_arr)
    if "quat_reset_counter" in att.data:
        _, qr_arr = _dedup_sort(t_att_raw, np.asarray(att.data["quat_reset_counter"], dtype=np.int64))
        win_ok &= _windows_constant_counter_us(cand_starts_us, horizon_us, t_att_us, qr_arr)

    if ld is not None and "landed" in ld.data and len(ld.data["timestamp"]) >= 1:
        t_ld_raw = np.asarray(ld.data["timestamp"], dtype=np.int64)
        t_ld_us, landed_arr = _dedup_sort(t_ld_raw, np.asarray(ld.data["landed"], dtype=np.int64))
        ld_ok = landed_arr == 0
        if "ground_contact" in ld.data:
            _, gc_arr = _dedup_sort(t_ld_raw, np.asarray(ld.data["ground_contact"], dtype=np.int64))
            ld_ok &= gc_arr == 0
        win_ok &= _windows_all_valid_native_us(cand_starts_us, horizon_us, t_ld_us, ld_ok)

    vs = _topic_by_name(ulog, "vehicle_status")
    if vs is not None and "arming_state" in vs.data and len(vs.data["timestamp"]) >= 1:
        t_vs_us, arm_arr = _dedup_sort(
            np.asarray(vs.data["timestamp"], dtype=np.int64),
            np.asarray(vs.data["arming_state"], dtype=np.int64),
        )
        win_ok &= _windows_all_valid_native_us(cand_starts_us, horizon_us, t_vs_us, arm_arr == 2)

    if t_esc_us is not None and rpm_esc is not None:
        esc_ok = np.all(np.isfinite(rpm_esc), axis=-1) & (np.min(rpm_esc, axis=-1) >= scorer.min_rpm)
        win_ok &= _windows_gap_free_us(cand_starts_us, horizon_us, t_esc_us, esc_gap_us)
        win_ok &= _windows_all_valid_interpolated_us(cand_starts_us, horizon_us, t_esc_us, esc_ok)

    starts_us = cand_starts_us[win_ok]
    if starts_us.size == 0:
        return None
    if scorer.max_windows > 0 and starts_us.size > scorer.max_windows:
        pick = np.linspace(0, starts_us.size - 1, scorer.max_windows, dtype=int)
        starts_us = starts_us[pick]

    t_grid_us = starts_us[:, None] + np.arange(steps + 1, dtype=np.int64)[None, :] * dt_us
    pos_gt = ned_to_nwu_vec(_interp_cols(t_grid_us, t_lp_us, pos_ned)).astype(np.float32)
    vel_gt = ned_to_nwu_vec(_interp_cols(t_grid_us, t_lp_us, vel_ned)).astype(np.float32)
    q_gt = _interp_cols(t_grid_us, t_att_us, q_nwu)
    q_norms = np.linalg.norm(q_gt, axis=-1, keepdims=True)
    q_gt_f32 = (q_gt / np.maximum(q_norms, 1e-12)).astype(np.float32)
    w_body_gt = _interp_cols(t_grid_us, t_av_us, w_frd).astype(np.float32)
    w_world_gt = quat_rotate_xyzw(q_gt_f32, w_body_gt).astype(np.float32)
    sf_gt = _interp_cols(t_grid_us[:, 1:], t_sf_us, sf_frd).astype(np.float32)
    cmd_gt = np.clip(_sample_zoh(t_grid_us[:, :-1], t_cmd_us, u_cmd, fill_before=np.nan), 0.0, 1.0).astype(np.float32)

    rpm_gt: np.ndarray | None = None
    rotor_init_source = "steady_state"
    if t_esc_us is not None and rpm_esc is not None:
        rpm_gt = _interp_cols(t_grid_us, t_esc_us, rpm_esc).astype(np.float32)
        rotor_init_source = "esc_status"

    finite_win = (
        np.all(np.isfinite(pos_gt), axis=(1, 2))
        & np.all(np.isfinite(vel_gt), axis=(1, 2))
        & np.all(np.isfinite(q_gt_f32), axis=(1, 2))
        & np.all(q_norms[..., 0] > 1e-6, axis=1)
        & np.all(np.isfinite(w_body_gt), axis=(1, 2))
        & np.all(np.isfinite(sf_gt), axis=(1, 2))
        & np.all(np.isfinite(cmd_gt), axis=(1, 2))
    )
    if rpm_gt is not None:
        finite_win &= np.all(np.isfinite(rpm_gt), axis=(1, 2))
    if not np.any(finite_win):
        return None

    starts_us = starts_us[finite_win]
    t_grid_us = t_grid_us[finite_win]
    pos_gt = pos_gt[finite_win]
    vel_gt = vel_gt[finite_win]
    q_gt_f32 = q_gt_f32[finite_win]
    w_body_gt = w_body_gt[finite_win]
    w_world_gt = w_world_gt[finite_win]
    sf_gt = sf_gt[finite_win]
    cmd_gt = cmd_gt[finite_win]
    if rpm_gt is not None:
        rpm_gt = rpm_gt[finite_win]

    vbus_gt = _extract_per_channel_bus_voltage(
        ulog, spec, starts_us, horizon_us, t_grid_us[:, :-1], esc_gap_us, bat_gap_us
    )

    max_vxy_win = np.max(np.hypot(vel_gt[:, :, 0], vel_gt[:, :, 1]), axis=1)
    max_vz_win = np.max(np.abs(vel_gt[:, :, 2]), axis=1)
    max_w_win = np.max(np.linalg.norm(w_body_gt, axis=-1), axis=1)
    regime_hover = (max_vxy_win < 1.0) & (max_vz_win < 0.5) & (max_w_win < 0.5)

    return WindowBatch(
        window_starts_s=starts_us.astype(np.float64) * 1e-6,
        dt_s=scorer.dt_s,
        position_nwu=pos_gt,
        orientation_nwu_xyzw=q_gt_f32,
        linear_velocity_nwu=vel_gt,
        angular_velocity_nwu=w_world_gt,
        body_rate_frd=w_body_gt,
        specific_force_frd=sf_gt,
        commands=cmd_gt,
        rotor_rpm=rpm_gt,
        bus_voltage_v=vbus_gt,
        regime_hover=regime_hover,
        command_source=cmd_source,
        specific_force_source=sf_source,
        rotor_init_source=rotor_init_source,
    )


def _rmse_p95(values: np.ndarray) -> tuple[float, float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Non-finite values encountered while aggregating rollout errors")
    rmse = float(np.sqrt(np.mean(flat * flat)))
    p95 = float(np.percentile(flat, 95))
    return round(rmse, 6), round(p95, 6)


def _compute_horizon_metrics(
    windows: WindowBatch,
    result: RolloutResult,
    horizons_s: Sequence[float],
    mask: np.ndarray | None = None,
    *,
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None = None,
    imu_position_frd_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[HorizonMetrics, ...]:
    """Compute per-horizon RMSE and p95 error summaries over selected windows."""
    idx = np.arange(windows.count) if mask is None else np.flatnonzero(mask)
    if idx.size == 0:
        return ()

    horizon_pairs = _validate_horizons(horizons_s, windows.dt_s)
    vel_gt = velocity_at_com(
        windows.linear_velocity_nwu[idx],
        windows.orientation_nwu_xyzw[idx],
        windows.angular_velocity_nwu[idx],
        com_offset_frd_m,
    )
    sim_sf_imu = _specific_force_at_imu(
        result,
        windows.dt_s,
        imu_position_frd_m=imu_position_frd_m,
        com_offset_frd_m=com_offset_frd_m,
    )

    out: list[HorizonMetrics] = []
    for exact_h, step in horizon_pairs:
        if step < 1 or step > windows.steps:
            raise ValueError(f"horizon {exact_h}s falls outside window steps {windows.steps} at dt={windows.dt_s}s")
        pos_err = np.linalg.norm(result.position[idx, step] - windows.position_nwu[idx, step], axis=-1)
        vel_err = np.linalg.norm(result.linear_velocity[idx, step] - vel_gt[:, step], axis=-1)
        sf_err = np.linalg.norm(sim_sf_imu[idx, step - 1] - windows.specific_force_frd[idx, step - 1], axis=-1)
        att_err = quat_geodesic_deg(result.orientation[idx, step], windows.orientation_nwu_xyzw[idx, step])
        rate_err = np.linalg.norm(result.body_rate[idx, step] - windows.body_rate_frd[idx, step], axis=-1)

        pos_rmse, pos_p95 = _rmse_p95(pos_err)
        vel_rmse, vel_p95 = _rmse_p95(vel_err)
        sf_rmse, sf_p95 = _rmse_p95(sf_err)
        att_rmse, att_p95 = _rmse_p95(att_err)
        rate_rmse, rate_p95 = _rmse_p95(rate_err)

        rpm_rmse: float | None = None
        rpm_p95: float | None = None
        if windows.rotor_rpm is not None:
            sim_rpm = np.abs(result.rotor_speeds[idx, step]) * RPM_PER_RAD_S
            rpm_err = np.abs(sim_rpm - np.abs(windows.rotor_rpm[idx, step]))
            rpm_rmse, rpm_p95 = _rmse_p95(rpm_err)

        out.append(
            HorizonMetrics(
                horizon_s=exact_h,
                position_rmse_m=pos_rmse,
                position_p95_m=pos_p95,
                velocity_rmse_m_s=vel_rmse,
                velocity_p95_m_s=vel_p95,
                specific_force_rmse_m_s2=sf_rmse,
                specific_force_p95_m_s2=sf_p95,
                attitude_rmse_deg=att_rmse,
                attitude_p95_deg=att_p95,
                body_rate_rmse_rad_s=rate_rmse,
                body_rate_p95_rad_s=rate_p95,
                rotor_rpm_rmse=rpm_rmse,
                rotor_rpm_p95=rpm_p95,
            )
        )
    return tuple(out)


def _concat_rollout_results(chunks: Sequence[RolloutResult]) -> RolloutResult:
    """Concatenate chunked ``RolloutResult`` batches along the leading window axis."""
    if len(chunks) == 1:
        return chunks[0]
    return RolloutResult(
        time=chunks[0].time,
        position=np.concatenate([c.position for c in chunks], axis=0),
        orientation=np.concatenate([c.orientation for c in chunks], axis=0),
        linear_velocity=np.concatenate([c.linear_velocity for c in chunks], axis=0),
        angular_velocity=np.concatenate([c.angular_velocity for c in chunks], axis=0),
        body_rate=np.concatenate([c.body_rate for c in chunks], axis=0),
        specific_force=np.concatenate([c.specific_force for c in chunks], axis=0),
        rotor_speeds=np.concatenate([c.rotor_speeds for c in chunks], axis=0),
    )


def _map_commands_to_channels(commands: np.ndarray, rotor_channels: tuple[int, ...]) -> np.ndarray:
    """Scatter per-rotor commands ``(N, T, K)`` onto the vehicle's declared ESC channel indices."""
    k = len(rotor_channels)
    if rotor_channels == tuple(range(k)):
        return commands
    width = max(rotor_channels) + 1
    out = np.full((commands.shape[0], commands.shape[1], width), np.nan, dtype=commands.dtype)
    for idx, ch in enumerate(rotor_channels):
        out[:, :, ch] = commands[:, :, idx]
    return out


ComponentSpecOrFactory = Sequence[Any] | Callable[[], Sequence[Any] | None] | None


def _resolve_rollout_components(
    components: ComponentSpecOrFactory,
    *,
    multi_invocation: bool,
    caller: str,
) -> Callable[[], Sequence[Any] | None]:
    """Normalize ``components`` to a zero-arg factory, rejecting non-factory reuse across repeated rollouts."""
    if components is None:
        return lambda: None
    if isinstance(components, (str, bytes)):
        raise TypeError(
            f"{caller}(components=): expected a sequence of Component instances or zero-argument factory, "
            f"got {type(components).__name__}"
        )
    if callable(components) and not isinstance(components, Sequence):
        return cast(Callable[[], Sequence[Any] | None], components)
    if not isinstance(components, Sequence):
        raise TypeError(
            f"{caller}(components=): expected a sequence of Component instances or zero-argument factory, "
            f"got {type(components).__name__}"
        )
    items = tuple(components)
    if not items:
        return lambda: None
    if multi_invocation:
        raise ValueError(
            f"{caller}(components=): cannot reuse a Component sequence across multiple rollout_open_loop "
            "invocations because components may close or hold state; pass a zero-argument factory "
            "`components=lambda: [...]` instead"
        )
    used = [False]

    def _one_shot() -> Sequence[Any]:
        if used[0]:
            raise ValueError(
                f"{caller}(components=): Component sequence already consumed; pass a zero-argument factory "
                "`components=lambda: [...]` for multiple rollouts"
            )
        used[0] = True
        return items

    return _one_shot


def _same_path_or_name(a: str, b: str) -> bool:
    """Return True when two catalog names or local paths refer to the same target."""
    if a == b:
        return True
    pa, pb = Path(a), Path(b)
    return pa.exists() and pb.exists() and pa.resolve() == pb.resolve()


def _resolve_spec_composition(
    spec: VehicleSpec | None,
    *,
    vehicle: str | os.PathLike[str] | None = None,
    catalog: str | Any | None,
    base_layers: Sequence[str],
    layers_provided: bool = False,
    caller: str,
) -> tuple[str | None, Any | None, tuple[str, ...]]:
    """Inherit composition inputs stored on ``spec`` and reject any diverging vehicle, catalog, or layers."""
    req_vehicle = None if vehicle is None else os.fspath(vehicle)
    norm_cat = os.fspath(catalog) if isinstance(catalog, (str, os.PathLike)) else catalog
    req_layers = tuple(base_layers)
    if spec is None:
        return req_vehicle, norm_cat, req_layers

    if req_vehicle is not None and not _same_path_or_name(req_vehicle, spec.vehicle):
        raise ValueError(
            f"{caller}: conflicting vehicle {req_vehicle!r} passed alongside VehicleSpec loaded for "
            f"{spec.vehicle!r}; omit spec or reload it with load_vehicle_spec(...)"
        )
    if layers_provided or req_layers:
        same_layers = len(req_layers) == len(spec.layers) and all(
            _same_path_or_name(a, b) for a, b in zip(req_layers, spec.layers, strict=True)
        )
        if not same_layers:
            raise ValueError(
                f"{caller}: conflicting layers {req_layers!r} passed alongside VehicleSpec loaded with "
                f"layers {spec.layers!r}; omit spec or pass the layers to load_vehicle_spec(...)"
            )
    if norm_cat is not None:
        same_cat = (
            _same_path_or_name(norm_cat, spec.catalog)
            if isinstance(norm_cat, str) and isinstance(spec.catalog, str)
            else norm_cat == spec.catalog
        )
        if not same_cat:
            raise ValueError(
                f"{caller}: conflicting catalog passed alongside VehicleSpec; "
                "omit spec or pass the catalog to load_vehicle_spec(...)"
            )
    return spec.vehicle, spec.catalog, spec.layers


def _prepare_ephemeral_cache(
    vehicle_str: str,
    scene: str | os.PathLike[str],
    *,
    catalog: str | Any | None,
    cache_dir: str | os.PathLike[str] | None,
    base_layers: Sequence[str],
    ephemeral_cache: Path,
) -> None:
    """Populate ``ephemeral_cache`` with symlinks to materialized base blobs so overlay runs skip re-downloads."""
    from nexus_uav._src.assets.resolver import default_cache
    from nexus_uav._src.config.catalog import Catalog
    from nexus_uav._src.config.models import LaunchConfig
    from nexus_uav._src.config.resolve import resolve

    real_cache = Path(cache_dir or default_cache()).expanduser().resolve()
    launch = LaunchConfig()
    launch.set_vehicle(vehicle_str)
    launch.set_scene(os.fspath(scene))
    cat: Catalog | None = catalog if isinstance(catalog, Catalog) else None
    if catalog is not None and not isinstance(catalog, Catalog):
        launch.catalog = os.fspath(catalog)
    if base_layers:
        launch.layers = [os.fspath(item) for item in base_layers]
    resolve(launch, catalog=cat, fetch=True, cache_dir=str(real_cache))

    ephemeral_cache.mkdir(parents=True, exist_ok=True)
    if real_cache.is_dir():
        for entry in real_cache.iterdir():
            if entry.name == "layered":
                continue
            dst = ephemeral_cache / entry.name
            if not dst.exists():
                dst.symlink_to(entry)


def score_windows(
    windows: WindowBatch,
    *,
    vehicle: str | os.PathLike[str],
    spec: VehicleSpec | None = None,
    horizons_s: Sequence[float] = DEFAULT_HORIZONS_S,
    substeps: int = 2,
    batch_size: int = 64,
    device: str = "cpu",
    scene: str | os.PathLike[str] = "empty",
    catalog: str | Any | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    layers: Sequence[str | os.PathLike[str]] | None = None,
    layer_usda: str | None = None,
    bus_voltage_mode: str = "battery",
    label: str = "raw",
    nuisance_adjusted: bool = False,
    rho_kg_m3: float = RHO_STD_KG_M3,
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None = None,
    components: ComponentSpecOrFactory = None,
) -> tuple[RolloutEvaluation, RolloutResult]:
    """Run chunked batched ``rollout_open_loop`` over ``windows`` and return metrics plus trajectories.

    Supports multirotor Pure Plant Universal Scene Description (USD) vehicles declaring rotor propulsion
    (``NexusEscAPI``, ``NexusMotorAPI``, ``NexusPropellerAPI``), airframe drag (``NexusDragAPI``), and
    batteries (``NexusBatteryAPI``). ``rollout_open_loop`` rejects non-rotor actuators such as
    ``NexusTorqueMotorAPI`` gimbals unless an overlay layer deactivates them.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    horizon_pairs = _validate_horizons(horizons_s, windows.dt_s)
    num_chunks = (windows.count + batch_size - 1) // batch_size if windows.count > 0 else 0
    comp_factory = _resolve_rollout_components(components, multi_invocation=num_chunks > 1, caller="score_windows")
    base_layers = _normalize_layers(layer, layers)
    eff_vehicle, eff_catalog, eff_layers = _resolve_spec_composition(
        spec,
        vehicle=vehicle,
        catalog=catalog,
        base_layers=base_layers,
        layers_provided=layer is not None or layers is not None,
        caller="score_windows",
    )
    assert eff_vehicle is not None
    vehicle_str = eff_vehicle
    active_spec = (
        load_vehicle_spec(vehicle_str, catalog=eff_catalog, cache_dir=cache_dir, layers=eff_layers or None)
        if spec is None
        else spec
    )

    if com_offset_frd_m is None:
        effective_com: tuple[float, float, float] | None = (
            active_spec.base_com_frd_m if any(abs(v) > 0.0 for v in active_spec.base_com_frd_m) else None
        )
    else:
        effective_com = _normalize_com_3d(com_offset_frd_m, default_z=float(active_spec.base_com_frd_m[2]))

    per_rotor_nom_v = np.asarray([r.nominal_voltage_v for r in active_spec.rotors], dtype=np.float64)
    uniform_nom_v = bool(np.allclose(per_rotor_nom_v, per_rotor_nom_v[0], rtol=0.0, atol=1e-6))
    if bus_voltage_mode == "battery":
        bus_voltage: float | np.ndarray | None = None
        init_v: float | np.ndarray = per_rotor_nom_v[None, :]
    elif bus_voltage_mode == "nominal":
        bus_voltage = (
            float(per_rotor_nom_v[0])
            if uniform_nom_v
            else np.broadcast_to(
                per_rotor_nom_v.astype(np.float32)[None, None, :],
                (windows.count, windows.steps, active_spec.rotor_count),
            ).copy()
        )
        init_v = per_rotor_nom_v[None, :]
    elif bus_voltage_mode == "measured":
        if windows.bus_voltage_v is None:
            raise ValueError("bus_voltage_mode='measured' requested but windows carry no valid voltage trace")
        bus_voltage = windows.bus_voltage_v
        init_v = windows.bus_voltage_v[:, 0, :]
    else:
        raise ValueError(f"bus_voltage_mode must be 'battery', 'nominal', or 'measured', got {bus_voltage_mode!r}")

    if windows.rotor_rpm is not None:
        omega0 = (np.abs(windows.rotor_rpm[:, 0, :]) / RPM_PER_RAD_S).astype(np.float32)
    else:
        rpm0 = steady_state_rpm_from_command(windows.commands[:, 0, :], init_v, active_spec, rho_kg_m3)
        omega0 = (rpm0 / RPM_PER_RAD_S).astype(np.float32)

    vel_gt_com = velocity_at_com(
        windows.linear_velocity_nwu,
        windows.orientation_nwu_xyzw,
        windows.angular_velocity_nwu,
        effective_com,
    )
    vel0_f32 = vel_gt_com[:, 0, :].astype(np.float32)
    mapped_cmds = _map_commands_to_channels(windows.commands, active_spec.rotor_channels)

    chunks: list[RolloutResult] = []
    if layer_usda is not None:
        # Preserve catalog vehicle/scene names (and thus BuildContext metadata/scene_start) while isolating
        # ephemeral layered/ wrappers inside a TemporaryDirectory that symlinks materialized base blobs.
        overlay_digest = hashlib.sha256(layer_usda.encode("utf-8")).hexdigest()[:16]
        with tempfile.TemporaryDirectory(prefix="nexus_sim2real_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            overlay_path = tmp_root / f"overlay_{overlay_digest}.usda"
            overlay_path.write_text(layer_usda, encoding="utf-8")
            ephemeral_cache = tmp_root / "cache"
            _prepare_ephemeral_cache(
                vehicle_str,
                scene,
                catalog=eff_catalog,
                cache_dir=cache_dir,
                base_layers=eff_layers,
                ephemeral_cache=ephemeral_cache,
            )
            overlay_layers: list[str] = [str(overlay_path), *eff_layers]
            for start in range(0, windows.count, batch_size):
                end = min(start + batch_size, windows.count)
                s = slice(start, end)
                chunk_init = RolloutState(
                    position=windows.position_nwu[s, 0, :],
                    orientation=windows.orientation_nwu_xyzw[s, 0, :],
                    linear_velocity=vel0_f32[s],
                    angular_velocity=windows.angular_velocity_nwu[s, 0, :],
                    rotor_speeds=omega0[s],
                )
                chunk_bus = bus_voltage[s] if isinstance(bus_voltage, np.ndarray) else bus_voltage
                chunks.append(
                    rollout_open_loop(
                        vehicle_str,
                        chunk_init,
                        mapped_cmds[s],
                        dt=windows.dt_s,
                        substeps=substeps,
                        scene=scene,
                        catalog=eff_catalog,
                        cache_dir=ephemeral_cache,
                        layers=overlay_layers,
                        device=device,
                        bus_voltage=chunk_bus,
                        components=comp_factory(),
                    )
                )
    else:
        effective_layers: list[str] | None = list(eff_layers) if eff_layers else None
        for start in range(0, windows.count, batch_size):
            end = min(start + batch_size, windows.count)
            s = slice(start, end)
            chunk_init = RolloutState(
                position=windows.position_nwu[s, 0, :],
                orientation=windows.orientation_nwu_xyzw[s, 0, :],
                linear_velocity=vel0_f32[s],
                angular_velocity=windows.angular_velocity_nwu[s, 0, :],
                rotor_speeds=omega0[s],
            )
            chunk_bus = bus_voltage[s] if isinstance(bus_voltage, np.ndarray) else bus_voltage
            chunks.append(
                rollout_open_loop(
                    vehicle_str,
                    chunk_init,
                    mapped_cmds[s],
                    dt=windows.dt_s,
                    substeps=substeps,
                    scene=scene,
                    catalog=eff_catalog,
                    cache_dir=cache_dir,
                    layers=effective_layers,
                    device=device,
                    bus_voltage=chunk_bus,
                    components=comp_factory(),
                )
            )
    result = _concat_rollout_results(chunks)

    all_metrics = _compute_horizon_metrics(
        windows,
        result,
        horizons_s,
        com_offset_frd_m=effective_com,
        imu_position_frd_m=active_spec.imu_position_frd_m,
    )
    hover_metrics = _compute_horizon_metrics(
        windows,
        result,
        horizons_s,
        mask=windows.regime_hover,
        com_offset_frd_m=effective_com,
        imu_position_frd_m=active_spec.imu_position_frd_m,
    )
    maneuver_metrics = _compute_horizon_metrics(
        windows,
        result,
        horizons_s,
        mask=~windows.regime_hover,
        com_offset_frd_m=effective_com,
        imu_position_frd_m=active_spec.imu_position_frd_m,
    )

    mid_pair = next((p for p in horizon_pairs if abs(p[0] - 0.5) < 1e-6), horizon_pairs[len(horizon_pairs) // 2])
    rank_step = mid_pair[1]
    rank_score = np.linalg.norm(
        result.linear_velocity[:, rank_step] - vel_gt_com[:, rank_step], axis=-1
    ) + 0.1 * quat_geodesic_deg(result.orientation[:, rank_step], windows.orientation_nwu_xyzw[:, rank_step])
    worst_idx = int(np.argmax(rank_score)) if rank_score.size else None
    best_idx = int(np.argmin(rank_score)) if rank_score.size else None

    evaluation = RolloutEvaluation(
        label=label,
        vehicle=vehicle_str,
        bus_voltage_mode=bus_voltage_mode,
        nuisance_adjusted=nuisance_adjusted,
        num_windows=windows.count,
        num_hover_windows=int(np.count_nonzero(windows.regime_hover)),
        num_maneuver_windows=int(np.count_nonzero(~windows.regime_hover)),
        dt_s=windows.dt_s,
        substeps=substeps,
        horizons=all_metrics,
        hover_horizons=hover_metrics,
        maneuver_horizons=maneuver_metrics,
        worst_window_index=worst_idx,
        best_window_index=best_idx,
        com_offset_frd_m=effective_com,
    )
    return evaluation, result


def _raw_label_for(v_mode: str) -> str:
    return "raw" if v_mode == "battery" else f"raw_{v_mode}_vbus"


def _adjusted_label_for(v_mode: str) -> str:
    if v_mode == "nominal":
        return "nuisance_adjusted"
    if v_mode == "battery":
        return "nuisance_adjusted_battery"
    return f"nuisance_adjusted_{v_mode}_vbus"


def evaluate_flight(
    ulog_or_path: Any,
    *,
    vehicle: str | os.PathLike[str] | None = None,
    spec: VehicleSpec | None = None,
    scene: str | os.PathLike[str] = "empty",
    catalog: str | Any | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    layers: Sequence[str | os.PathLike[str]] | None = None,
    scorer: ScorerConfig = DEFAULT_SCORER_CONFIG,
    hover_gate: HoverGateConfig = DEFAULT_HOVER_GATE,
    split: str = "train",
    bus_voltage_modes: Sequence[str] = ("battery", "nominal", "measured"),
    include_nuisance_adjusted: bool = True,
    require_free_flight: bool = True,
    require_matching_rotor_count: bool = True,
    weighed_mass_kg: float | None = None,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
    components: ComponentSpecOrFactory = None,
) -> tuple[FlightEvaluation, WindowBatch | None, dict[str, RolloutResult]]:
    """Recover config, estimate hover nuisances, slice flying windows, and run open-loop rollouts."""
    if vehicle is None and spec is None:
        raise ValueError("evaluate_flight requires vehicle= (catalog name or USD path) or spec=")
    if scorer.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {scorer.batch_size!r}")
    base_layers = _normalize_layers(layer, layers)
    eff_vehicle, eff_catalog, eff_layers = _resolve_spec_composition(
        spec,
        vehicle=vehicle,
        catalog=catalog,
        base_layers=base_layers,
        layers_provided=layer is not None or layers is not None,
        caller="evaluate_flight",
    )
    assert eff_vehicle is not None
    target_vehicle = eff_vehicle
    active_spec = (
        load_vehicle_spec(target_vehicle, catalog=eff_catalog, cache_dir=cache_dir, layers=eff_layers or None)
        if spec is None
        else spec
    )
    _validate_total_mass_kg(active_spec, weighed_mass_kg, label="weighed_mass_kg")

    ulog, path_label = _ensure_ulog(ulog_or_path)
    fid = flight_identifier(path_label)
    log_name = Path(path_label).name
    cfg = recover_flight_config(ulog, log_path=path_label, pwm_prefixes=pwm_prefixes)

    # Check rotor count BEFORE spec-dependent hover estimation so mismatched flights never broadcast-crash.
    if require_matching_rotor_count and cfg.rotor_count != active_spec.rotor_count:
        hover_unchecked = estimate_hover(ulog, config=cfg, spec=None, gate=hover_gate)
        mass_source = "weighed" if weighed_mass_kg is not None else "none"
        return (
            FlightEvaluation(
                log_name,
                fid,
                split,
                target_vehicle,
                cfg,
                hover_unchecked,
                f"rotor_count_mismatch:{cfg.rotor_count}!={active_spec.rotor_count}",
                {},
                weighed_mass_kg=weighed_mass_kg,
                mass_source=mass_source,
            ),
            None,
            {},
        )

    hover = estimate_hover(ulog, config=cfg, spec=active_spec, gate=hover_gate)
    mass_source = (
        "weighed" if weighed_mass_kg is not None else ("hover_inferred" if hover.mass_kg is not None else "none")
    )

    if require_free_flight and not hover.is_free_flight:
        reasons = ",".join(hover.anomalies) or "not_free_flight"
        return (
            FlightEvaluation(
                log_name,
                fid,
                split,
                target_vehicle,
                cfg,
                hover,
                f"non_free_flight:{reasons}",
                {},
                weighed_mass_kg=weighed_mass_kg,
                mass_source=mass_source,
            ),
            None,
            {},
        )

    windows = slice_flying_windows(ulog, spec=active_spec, config=cfg, scorer=scorer, pwm_prefixes=pwm_prefixes)
    if windows is None or windows.count == 0:
        return (
            FlightEvaluation(
                log_name,
                fid,
                split,
                target_vehicle,
                cfg,
                hover,
                "no_valid_flying_windows",
                {},
                weighed_mass_kg=weighed_mass_kg,
                mass_source=mass_source,
            ),
            None,
            {},
        )

    active_v_modes = [m for m in bus_voltage_modes if not (m == "measured" and windows.bus_voltage_v is None)]
    nuisance_mass = weighed_mass_kg if weighed_mass_kg is not None else hover.mass_kg
    run_nuisance = bool(include_nuisance_adjusted and nuisance_mass is not None)
    num_chunks = (windows.count + scorer.batch_size - 1) // scorer.batch_size
    total_invocations = len(active_v_modes) * (2 if run_nuisance else 1) * num_chunks
    comp_factory = _resolve_rollout_components(
        components, multi_invocation=total_invocations > 1, caller="evaluate_flight"
    )

    rollouts: dict[str, RolloutEvaluation] = {}
    trajectories: dict[str, RolloutResult] = {}
    skipped_measured = False
    base_com_3d: tuple[float, float, float] | None = (
        active_spec.base_com_frd_m if any(abs(v) > 0.0 for v in active_spec.base_com_frd_m) else None
    )

    for v_mode in bus_voltage_modes:
        if v_mode == "measured" and windows.bus_voltage_v is None:
            skipped_measured = True
            continue
        raw_label = _raw_label_for(v_mode)
        ev_raw, res_raw = score_windows(
            windows,
            vehicle=target_vehicle,
            spec=active_spec,
            horizons_s=scorer.horizons_s,
            substeps=scorer.substeps,
            batch_size=scorer.batch_size,
            device=scorer.device,
            scene=scene,
            catalog=eff_catalog,
            cache_dir=cache_dir,
            layers=eff_layers or None,
            bus_voltage_mode=v_mode,
            label=raw_label,
            nuisance_adjusted=False,
            com_offset_frd_m=base_com_3d,
            components=comp_factory,
        )
        rollouts[raw_label] = ev_raw
        trajectories[raw_label] = res_raw

    if run_nuisance and nuisance_mass is not None:
        layer_usda = build_nuisance_layer_usda(
            active_spec,
            total_mass_kg=nuisance_mass,
            cg_offset_frd_m=hover.cg_offset_frd_m,
            rho_kg_m3=hover.rho_kg_m3,
        )
        eff_com_3d = _effective_body_com_frd(
            active_spec,
            total_mass_kg=nuisance_mass,
            cg_offset_frd_m=hover.cg_offset_frd_m,
        )
        for v_mode in bus_voltage_modes:
            if v_mode == "measured" and windows.bus_voltage_v is None:
                skipped_measured = True
                continue
            adj_label = _adjusted_label_for(v_mode)
            ev_adj, res_adj = score_windows(
                windows,
                vehicle=target_vehicle,
                spec=active_spec,
                horizons_s=scorer.horizons_s,
                substeps=scorer.substeps,
                batch_size=scorer.batch_size,
                device=scorer.device,
                scene=scene,
                catalog=eff_catalog,
                cache_dir=cache_dir,
                layers=eff_layers or None,
                layer_usda=layer_usda,
                bus_voltage_mode=v_mode,
                label=adj_label,
                nuisance_adjusted=True,
                rho_kg_m3=hover.rho_kg_m3,
                com_offset_frd_m=eff_com_3d,
                components=comp_factory,
            )
            rollouts[adj_label] = ev_adj
            trajectories[adj_label] = res_adj

    if not rollouts:
        reason = "no_rollout_modes_available:missing_bus_voltage" if skipped_measured else "no_rollout_modes_available"
        return (
            FlightEvaluation(
                log_name,
                fid,
                split,
                target_vehicle,
                cfg,
                hover,
                reason,
                {},
                weighed_mass_kg=weighed_mass_kg,
                mass_source=mass_source,
            ),
            windows,
            {},
        )

    return (
        FlightEvaluation(
            log_name,
            fid,
            split,
            target_vehicle,
            cfg,
            hover,
            None,
            rollouts,
            weighed_mass_kg=weighed_mass_kg,
            mass_source=mass_source,
        ),
        windows,
        trajectories,
    )
