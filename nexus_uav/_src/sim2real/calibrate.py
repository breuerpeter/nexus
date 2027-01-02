"""Vehicle-agnostic bounded analytical aerodynamic calibration over ``NexusDragAPI`` and ``NexusPropellerAPI``."""

from __future__ import annotations

import gc
import hashlib
import math
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.sim2real.config import (
    DEFAULT_PWM_PREFIXES,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    FlightConfig,
    VehicleSpec,
    _ensure_ulog,
    _normalize_layers,
    load_ulog,
    load_vehicle_spec,
    recover_flight_config,
)
from nexus_uav._src.sim2real.hover import (
    DEFAULT_HOVER_GATE,
    HoverEstimate,
    HoverGateConfig,
    _brackets_all_valid,
    _compute_ground_z,
    _dedup_sort,
    _interp_cols,
    _resolve_esc_channel_indices,
    _topic_by_name,
    _topic_timestamps_us,
    estimate_hover,
)
from nexus_uav._src.sim2real.scorer import (
    ComponentSpecOrFactory,
    RolloutEvaluation,
    ScorerConfig,
    WindowBatch,
    _effective_body_com_frd,
    _effective_body_mass,
    _resolve_rollout_components,
    _resolve_spec_composition,
    _sample_zoh,
    _unwrap_quaternions,
    _validate_horizons,
    body_com_offset_frd_m,
    build_nuisance_layer_usda,
    flight_identifier,
    ned_to_nwu_vec,
    quat_ned_wxyz_to_nwu_xyzw,
    quat_rotate_xyzw,
    score_windows,
    slice_flying_windows,
    velocity_at_com,
)
from nexus_uav._src.sim2real.usda import PrimOverride, render_usda_overrides

# Matches nexus_uav._src.vehicle.forces.propellers._VHOR_EPS for exact parity at rest.
_VHOR_EPS = 1.0e-12
_VHOR_SQRT_EPS = 1.0e-6


@dataclass(frozen=True)
class CalibrationParams:
    """Physical airframe drag and propeller airflow parameters calibrated over Pure Plant Universal Scene Description (USD) schemas.

    Maps directly onto ``NexusDragAPI`` (``nexus:linearDrag``, ``nexus:dragArea``) on the vehicle's
    base rigid body and ``NexusPropellerAPI`` (``nexus:aeroH``, ``nexus:aeroHforce``,
    ``nexus:translationalLift``, ``nexus:axialInflow``) on each rotor rigid body.

    Attributes:
        drag_area_xy: Effective horizontal quadratic drag area ``C_d * A`` in square meters at standard density.
        drag_area_z: Effective vertical quadratic drag area ``C_d * A`` in square meters at standard density.
        linear_drag_z: Body-frame vertical linear drag coefficient in N*s/m.
        aero_hforce: Per-rotor in-plane H-force drag coefficient in kg/rad at standard density.
        translational_lift: Per-rotor effective translational lift coefficient in kg/rad at standard density.
        axial_inflow: Per-rotor axial inflow thrust coefficient in kg/rad at standard density.
        aero_h: Per-rotor quadratic forward-flight thrust-loss coefficient in kg/m at standard density.
        linear_drag_xy: Optional body-frame horizontal linear drag in N*s/m (defaults to ``0.0`` because
            rotor ``aero_hforce`` carries speed-scaled horizontal linear drag).
    """

    drag_area_xy: float = 0.0
    drag_area_z: float = 0.0
    linear_drag_z: float = 0.0
    aero_hforce: float = 0.0
    translational_lift: float = 0.0
    axial_inflow: float = 0.0
    aero_h: float = 0.0
    linear_drag_xy: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "drag_area_xy",
            "drag_area_z",
            "linear_drag_z",
            "aero_hforce",
            "translational_lift",
            "axial_inflow",
            "aero_h",
            "linear_drag_xy",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and non-negative, got {val!r}")

    @classmethod
    def from_vehicle_spec(cls, spec: VehicleSpec) -> CalibrationParams:
        """Read the aerodynamic parameters authored on ``spec``."""
        return cls(
            drag_area_xy=0.5 * (float(spec.drag_area_m2[0]) + float(spec.drag_area_m2[1])),
            drag_area_z=float(spec.drag_area_m2[2]),
            linear_drag_z=float(spec.linear_drag_n_s_m[2]),
            aero_hforce=float(spec.aero_hforce_kg_rad),
            translational_lift=float(spec.translational_lift_kg_rad),
            axial_inflow=float(spec.axial_inflow_kg_rad),
            aero_h=float(spec.aero_h_kg_m),
            linear_drag_xy=0.5 * (float(spec.linear_drag_n_s_m[0]) + float(spec.linear_drag_n_s_m[1])),
        )

    @property
    def linear_drag(self) -> tuple[float, float, float]:
        """Body-frame linear drag vector ``(x, y, z)`` in N*s/m."""
        return (float(self.linear_drag_xy), float(self.linear_drag_xy), float(self.linear_drag_z))

    @property
    def drag_area(self) -> tuple[float, float, float]:
        """Body-frame effective quadratic drag area vector ``(x, y, z)`` in square meters."""
        return (float(self.drag_area_xy), float(self.drag_area_xy), float(self.drag_area_z))

    def to_dict(self) -> dict[str, float]:
        """Serialize parameters to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CalibrationBounds:
    """Physical box constraints for bounded analytical calibration optimization."""

    drag_area_xy: tuple[float, float] = (0.0, 0.50)
    drag_area_z: tuple[float, float] = (0.0, 0.50)
    linear_drag_z: tuple[float, float] = (0.0, 5.00)
    aero_hforce: tuple[float, float] = (0.0, 0.01)
    translational_lift: tuple[float, float] = (0.0, 0.01)
    axial_inflow: tuple[float, float] = (0.0, 0.01)
    aero_h: tuple[float, float] = (0.0, 0.05)

    def __post_init__(self) -> None:
        for name in (
            "drag_area_xy",
            "drag_area_z",
            "linear_drag_z",
            "aero_hforce",
            "translational_lift",
            "axial_inflow",
            "aero_h",
        ):
            lo, hi = getattr(self, name)
            lo_f, hi_f = float(lo), float(hi)
            if not (math.isfinite(lo_f) and math.isfinite(hi_f) and 0.0 <= lo_f <= hi_f):
                raise ValueError(f"{name} bounds must satisfy 0 <= lo <= hi, got {(lo, hi)!r}")


DEFAULT_CALIBRATION_BOUNDS = CalibrationBounds()


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration for bounded open-loop analytical calibration.

    Optimization normalizes search coordinates to ``[0, 1]`` over :class:`CalibrationBounds` before invoking
    ``Powell`` or ``Nelder-Mead``, so ``xtol`` acts uniformly across parameters spanning orders of scale.
    Inactive parameters always remain at the vehicle's authored Universal Scene Description (USD) values.
    """

    scorer: ScorerConfig = field(default_factory=lambda: ScorerConfig(max_windows=64, batch_size=64, device="cpu"))
    hover_gate: HoverGateConfig = DEFAULT_HOVER_GATE
    bounds: CalibrationBounds = field(default_factory=CalibrationBounds)
    initial: CalibrationParams | None = None
    optimize_translational_lift: bool = True
    optimize_axial_inflow: bool = True
    optimize_aero_h: bool = False
    warm_start: bool = True
    require_matching_rotor_count: bool = True
    require_free_flight: bool = True
    method: str = "Powell"
    bus_voltage_mode: str = "nominal"
    maxfev: int = 40
    xtol: float = 2e-2
    ftol: float = 2e-3
    weight_specific_force: float = 1.0
    weight_velocity: float = 4.0
    weight_attitude: float = 0.03
    horizon_weights: Mapping[float, float] | None = None

    def __post_init__(self) -> None:
        if self.method not in ("Powell", "Nelder-Mead"):
            raise ValueError(f"method must be 'Powell' or 'Nelder-Mead', got {self.method!r}")
        if self.maxfev < 0:
            raise ValueError(f"maxfev must be non-negative, got {self.maxfev!r}")
        if self.bus_voltage_mode not in ("nominal", "battery", "measured"):
            raise ValueError(f"unsupported bus_voltage_mode {self.bus_voltage_mode!r}")
        for w_name in ("weight_specific_force", "weight_velocity", "weight_attitude"):
            val = float(getattr(self, w_name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{w_name} must be finite and non-negative, got {val!r}")
        if self.weight_specific_force + self.weight_velocity + self.weight_attitude <= 0.0:
            raise ValueError("At least one of weight_specific_force, weight_velocity, weight_attitude must be positive")
        if self.horizon_weights is not None:
            if not self.horizon_weights:
                raise ValueError("horizon_weights must be non-empty when provided")
            seen_h: set[float] = set()
            total_w = 0.0
            for raw_h, raw_w in self.horizon_weights.items():
                h_f = float(raw_h)
                w_f = float(raw_w)
                if not (math.isfinite(h_f) and h_f > 0.0):
                    raise ValueError(f"horizon_weights keys must be finite positive horizons, got {raw_h!r}")
                if not (math.isfinite(w_f) and w_f >= 0.0):
                    raise ValueError(f"horizon_weights values must be finite and non-negative, got {raw_w!r}")
                key = round(h_f, 6)
                if key in seen_h:
                    raise ValueError(f"Duplicate horizon key {h_f}s in horizon_weights")
                seen_h.add(key)
                total_w += w_f
            if total_w <= 0.0:
                raise ValueError("horizon_weights must have positive total weight")


DEFAULT_CALIBRATION_CONFIG = CalibrationConfig()


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of analytical parameter fitting across training and optional held-out flights."""

    params: CalibrationParams
    baseline_train_loss: float
    fitted_train_loss: float
    eval_count: int
    train_before: dict[str, RolloutEvaluation]
    train_after: dict[str, RolloutEvaluation]
    held_out_before: dict[str, RolloutEvaluation]
    held_out_after: dict[str, RolloutEvaluation]
    active_params: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration results to a JSON-compatible dictionary."""
        return {
            "params": self.params.to_dict(),
            "active_params": list(self.active_params),
            "baseline_train_loss": round(float(self.baseline_train_loss), 6),
            "fitted_train_loss": round(float(self.fitted_train_loss), 6),
            "eval_count": int(self.eval_count),
            "train_before": {k: v.to_dict() for k, v in self.train_before.items()},
            "train_after": {k: v.to_dict() for k, v in self.train_after.items()},
            "held_out_before": {k: v.to_dict() for k, v in self.held_out_before.items()},
            "held_out_after": {k: v.to_dict() for k, v in self.held_out_after.items()},
        }


@dataclass(frozen=True)
class InstantaneousAeroDataset:
    """Airborne body-frame velocity, per-rotor hub kinematics/speeds, and measured CoM specific force samples."""

    log_name: str
    mass_kg: float
    rho_kg_m3: float
    v_body_frd: np.ndarray
    omega_sum_rad_s: np.ndarray
    specific_force_frd: np.ndarray
    static_thrust_n: np.ndarray
    rotor_count: int = 4
    weighted_omega_sum_rad_s: np.ndarray | None = None
    weighted_omega_c2_sum_rad_s: np.ndarray | None = None
    cant_cos_sum: float | None = None
    omega_body_frd: np.ndarray | None = None
    rotor_omega_rad_s: np.ndarray | None = None
    rotor_hub_rel_com_frd_m: np.ndarray | None = None
    rotor_thrust_dir_frd: np.ndarray | None = None
    per_rotor_static_thrust_n: np.ndarray | None = None
    authored_per_rotor_tl: np.ndarray | None = None
    authored_per_rotor_ax: np.ndarray | None = None
    authored_per_rotor_ah: np.ndarray | None = None
    authored_linear_drag_xy: tuple[float, float] | None = None

    @property
    def count(self) -> int:
        """Number of valid airborne aerodynamic samples."""
        return int(self.v_body_frd.shape[0])

    @property
    def has_per_rotor_kinematics(self) -> bool:
        """Whether the dataset holds per-rotor speeds, hub lever arms, thrust directions, and static thrusts."""
        return (
            self.rotor_omega_rad_s is not None
            and self.rotor_hub_rel_com_frd_m is not None
            and self.rotor_thrust_dir_frd is not None
            and self.per_rotor_static_thrust_n is not None
        )

    def _effective_weighted_omega(self) -> np.ndarray:
        return self.omega_sum_rad_s if self.weighted_omega_sum_rad_s is None else self.weighted_omega_sum_rad_s

    def _effective_weighted_omega_c2(self) -> np.ndarray:
        return self.omega_sum_rad_s if self.weighted_omega_c2_sum_rad_s is None else self.weighted_omega_c2_sum_rad_s

    def _effective_cant_sum(self) -> float:
        return float(self.rotor_count) if self.cant_cos_sum is None else float(self.cant_cos_sum)


def build_calibration_layer_usda(
    params: CalibrationParams,
    spec: VehicleSpec,
    *,
    total_mass_kg: float | None = None,
    cg_offset_frd_m: tuple[float, float] | None = None,
    rho_kg_m3: float | None = None,
    ct_scale: float = 1.0,
    active_params: Collection[str] | None = None,
) -> str:
    """Build a plain-text ``.usda`` override layer writing ``NexusDragAPI`` and ``NexusPropellerAPI`` parameters.

    Targets the vehicle's actual ``default_prim``, ``body_path``, and ``rotor_paths`` directly, so
    ``Sim(layer=...)``, ``rollout_open_loop(..., layer=...)``, ``nexus run --layer ... --preset ...``, or
    ``nexus.catalog.yaml`` ``layers:`` can load the emitted file straight away.

    When callers supply ``active_params``, only those parameter names take values from ``params``; inactive
    airframe and per-rotor parameters preserve each prim's authored USD value (scaled by air density
    when ``rho_kg_m3`` differs from standard density, and omitted at standard density so authored
    per-rotor values round-trip unchanged).
    """
    _eff_total, body_mass = _effective_body_mass(spec, total_mass_kg)
    density_ratio = 1.0 if rho_kg_m3 is None else float(rho_kg_m3) / RHO_STD_KG_M3
    active = None if active_params is None else frozenset(active_params)

    body_attrs: list[str] = []
    if total_mass_kg is not None:
        body_attrs.append(f"float physics:mass = {body_mass:.6f}")
    body_com = body_com_offset_frd_m(spec, total_mass_kg=total_mass_kg, cg_offset_frd_m=cg_offset_frd_m)
    if body_com is not None:
        cz = float(spec.base_com_frd_m[2])
        body_attrs.append(f"point3f physics:centerOfMass = ({body_com[0]:.6f}, {body_com[1]:.6f}, {cz:.6f})")

    if active is None:
        ld = params.linear_drag
        da_base = params.drag_area
    else:
        ld = (
            float(params.linear_drag_xy) if "linear_drag_xy" in active else float(spec.linear_drag_n_s_m[0]),
            float(params.linear_drag_xy) if "linear_drag_xy" in active else float(spec.linear_drag_n_s_m[1]),
            float(params.linear_drag_z) if "linear_drag_z" in active else float(spec.linear_drag_n_s_m[2]),
        )
        da_base = (
            float(params.drag_area_xy) if "drag_area_xy" in active else float(spec.drag_area_m2[0]),
            float(params.drag_area_xy) if "drag_area_xy" in active else float(spec.drag_area_m2[1]),
            float(params.drag_area_z) if "drag_area_z" in active else float(spec.drag_area_m2[2]),
        )
    da = tuple(float(v) * density_ratio for v in da_base)
    body_attrs.append(f"float3 nexus:linearDrag = ({ld[0]:.8g}, {ld[1]:.8g}, {ld[2]:.8g})")
    body_attrs.append(f"float3 nexus:dragArea = ({da[0]:.8g}, {da[1]:.8g}, {da[2]:.8g})")

    overrides: list[tuple[str, PrimOverride]] = [
        (spec.body_path, PrimOverride(api_schemas=("NexusDragAPI",), attrs=tuple(body_attrs)))
    ]

    emit_ct = rho_kg_m3 is not None or ct_scale != 1.0
    scale_inactive_density = rho_kg_m3 is not None and abs(density_ratio - 1.0) > 1e-12
    rotor_attr_specs = (
        ("aero_h", "nexus:aeroH", float(params.aero_h)),
        ("aero_hforce", "nexus:aeroHforce", float(params.aero_hforce)),
        ("translational_lift", "nexus:translationalLift", float(params.translational_lift)),
        ("axial_inflow", "nexus:axialInflow", float(params.axial_inflow)),
    )
    for rotor in spec.rotors:
        rattrs: list[str] = []
        if emit_ct:
            eff_ct = float(rotor.ct) * density_ratio * float(ct_scale)
            rattrs.append(f"float nexus:ct = {eff_ct:.10g}")
        for param_key, usd_attr, param_val in rotor_attr_specs:
            if active is None or param_key in active:
                rattrs.append(f"float {usd_attr} = {param_val * density_ratio:.10g}")
            elif scale_inactive_density:
                authored_val = float(getattr(rotor, param_key))
                if authored_val != 0.0:
                    rattrs.append(f"float {usd_attr} = {authored_val * density_ratio:.10g}")
        if rattrs:
            overrides.append((rotor.prim, PrimOverride(attrs=tuple(rattrs))))

    return render_usda_overrides(spec.default_prim, overrides)


def _quat_rotate_inv(q_xyzw: np.ndarray, vec: np.ndarray) -> np.ndarray:
    u = -q_xyzw[..., :3]
    w = q_xyzw[..., 3:4]
    t = 2.0 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _ulog_content_digest(ulog: Any) -> str:
    """Compute a fast deterministic content fingerprint for an in-memory ``ULog`` object."""
    h = hashlib.sha256()
    info = getattr(ulog, "msg_info_dict", {}) or {}
    for k in sorted(info):
        h.update(f"info:{k}={info[k]}\n".encode("utf-8", errors="replace"))
    params = getattr(ulog, "initial_parameters", {}) or {}
    for k in sorted(params):
        h.update(f"param:{k}={params[k]}\n".encode("utf-8", errors="replace"))
    for topic in sorted(getattr(ulog, "data_list", ()), key=lambda d: (d.name, getattr(d, "multi_id", 0))):
        h.update(f"topic:{topic.name}:{getattr(topic, 'multi_id', 0)}\n".encode())
        for field_name in sorted(topic.data):
            arr = np.ascontiguousarray(np.asarray(topic.data[field_name]))
            h.update(f"{field_name}:{arr.shape}:{arr.dtype.str}:".encode())
            h.update(arr.tobytes())
    return h.hexdigest()


def _flight_identity(ulog_or_path: Any, in_memory_index: int) -> tuple[str, set[tuple[str, Any]]]:
    """Return an unambiguous flight key and canonical identity tokens for duplicate and split-overlap checks."""
    if isinstance(ulog_or_path, (str, Path)):
        path_obj = Path(ulog_or_path)
        fid = flight_identifier(path_obj)
        tokens: set[tuple[str, Any]] = {("path", fid)}
        digest = _file_sha256(path_obj)
        if digest is not None:
            tokens.add(("sha256", digest))
            decoded = load_ulog(path_obj)
            try:
                tokens.add(("ulog_sha256", _ulog_content_digest(decoded)))
            finally:
                del decoded
                gc.collect()
        return fid, tokens
    tokens = {("obj", id(ulog_or_path)), ("ulog_sha256", _ulog_content_digest(ulog_or_path))}
    raw_name = getattr(ulog_or_path, "file_name", None)
    if isinstance(raw_name, (str, Path)) and str(raw_name) not in ("", "<in-memory>"):
        path_obj = Path(raw_name)
        fid = flight_identifier(path_obj)
        tokens.add(("path", fid))
        digest = _file_sha256(path_obj)
        if digest is not None:
            tokens.add(("sha256", digest))
        return fid, tokens
    return f"<in-memory:{in_memory_index}>", tokens


def _validate_disjoint_splits(
    train_ulogs: Sequence[Any],
    held_out_ulogs: Sequence[Any],
) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """Assign unambiguous flight keys and reject duplicate entries or train/held-out overlap."""
    train_pairs: list[tuple[str, Any]] = []
    held_pairs: list[tuple[str, Any]] = []
    train_tokens: set[tuple[str, Any]] = set()
    held_tokens: set[tuple[str, Any]] = set()
    mem_idx = 0

    for item in train_ulogs:
        key, tokens = _flight_identity(item, mem_idx)
        if key.startswith("<in-memory:"):
            mem_idx += 1
        if tokens & train_tokens:
            raise ValueError(f"Duplicate flight in train_ulogs: {key}")
        train_tokens |= tokens
        train_pairs.append((key, item))

    for item in held_out_ulogs:
        key, tokens = _flight_identity(item, mem_idx)
        if key.startswith("<in-memory:"):
            mem_idx += 1
        if tokens & train_tokens:
            raise ValueError(f"Flight appears in both train_ulogs and held_out_ulogs: {key}")
        if tokens & held_tokens:
            raise ValueError(f"Duplicate flight in held_out_ulogs: {key}")
        held_tokens |= tokens
        held_pairs.append((key, item))

    return train_pairs, held_pairs


def _validate_matching_rotor_count(cfg: FlightConfig, spec: VehicleSpec, path_label: str) -> None:
    """Reject flight logs whose rotor count doesn't match ``spec``."""
    if cfg.rotor_count != spec.rotor_count:
        raise ValueError(
            f"{path_label}: flight rotor count {cfg.rotor_count} does not match "
            f"{spec.vehicle!r} ({spec.rotor_count} rotors)"
        )


def _rollout_loss(ev: RolloutEvaluation, cfg: CalibrationConfig) -> float:
    """Compute order-independent weighted multi-horizon rollout error across all evaluated horizons."""
    if not ev.horizons:
        raise ValueError("RolloutEvaluation contains no horizons to score")
    dedup: dict[float, Any] = {}
    for hm in ev.horizons:
        h_s = float(hm.horizon_s)
        if not (math.isfinite(h_s) and h_s > 0.0):
            raise ValueError(f"RolloutEvaluation horizon must be finite and positive, got {hm.horizon_s!r}")
        dedup.setdefault(round(h_s, 6), hm)
    ordered = [dedup[k] for k in sorted(dedup)]

    weight_map = (
        {round(float(k), 6): float(v) for k, v in cfg.horizon_weights.items()}
        if cfg.horizon_weights is not None
        else None
    )
    raw_weights: list[float] = []
    for hm in ordered:
        h_key = round(float(hm.horizon_s), 6)
        if weight_map is not None:
            if h_key not in weight_map:
                raise ValueError(f"horizon_weights is missing a weight for requested horizon {hm.horizon_s}s")
            raw_weights.append(weight_map[h_key])
        else:
            raw_weights.append(float(hm.horizon_s) ** (-0.7))

    total_w = float(sum(raw_weights))
    if total_w <= 0.0:
        raise ValueError("Effective horizon weights for evaluated horizons must sum to a positive value")

    loss = 0.0
    for hm, raw_w in zip(ordered, raw_weights, strict=True):
        term = (
            float(cfg.weight_specific_force) * float(hm.specific_force_rmse_m_s2)
            + float(cfg.weight_velocity) * float(hm.velocity_rmse_m_s)
            + float(cfg.weight_attitude) * float(hm.attitude_rmse_deg)
        )
        loss += (raw_w / total_w) * term
    return float(loss)


def _import_scipy_optimize() -> tuple[Any, Any]:
    try:
        from scipy.optimize import lsq_linear, minimize
    except ImportError as exc:
        raise MissingExtraError("Calibration fitting requires scipy; install nexus-uav[sim2real]") from exc
    return lsq_linear, minimize


def _solve_bounded_lsq(
    design: np.ndarray,
    target: np.ndarray,
    lo: Sequence[float],
    hi: Sequence[float],
) -> np.ndarray:
    """Solve box-constrained least squares, eliminating pinned ``lo == hi`` columns before calling ``lsq_linear``."""
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    free_mask = hi_arr > lo_arr
    out = lo_arr.copy()
    if not np.any(free_mask):
        return out
    lsq_linear, _ = _import_scipy_optimize()
    fixed_mask = ~free_mask
    rhs = target - design[:, fixed_mask] @ lo_arr[fixed_mask] if np.any(fixed_mask) else target
    sol = lsq_linear(design[:, free_mask], rhs, bounds=(lo_arr[free_mask], hi_arr[free_mask]))
    out[free_mask] = sol.x
    return out


def _per_rotor_hub_kinematics(
    dataset: InstantaneousAeroDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-rotor ``(|omega|, t_hat, v_axial, v_inplane, vh2, v_hor)`` in body Forward Right Down (FRD)."""
    assert dataset.rotor_omega_rad_s is not None
    assert dataset.rotor_hub_rel_com_frd_m is not None
    assert dataset.rotor_thrust_dir_frd is not None
    v_com = np.asarray(dataset.v_body_frd, dtype=np.float64)
    m_samples = v_com.shape[0]
    omega_abs = np.abs(np.asarray(dataset.rotor_omega_rad_s, dtype=np.float64))
    r_hub = np.asarray(dataset.rotor_hub_rel_com_frd_m, dtype=np.float64)  # (K, 3)
    t_hat = np.asarray(dataset.rotor_thrust_dir_frd, dtype=np.float64)  # (K, 3)
    k_rotors = r_hub.shape[0]
    if dataset.omega_body_frd is not None:
        omega_body = np.asarray(dataset.omega_body_frd, dtype=np.float64)
        rot_vel = np.cross(
            np.broadcast_to(omega_body[:, None, :], (m_samples, k_rotors, 3)),
            np.broadcast_to(r_hub[None, :, :], (m_samples, k_rotors, 3)),
        )
        v_hub = v_com[:, None, :] + rot_vel
    else:
        v_hub = np.broadcast_to(v_com[:, None, :], (m_samples, k_rotors, 3))
    t_b = t_hat[None, :, :]
    v_axial = np.sum(v_hub * t_b, axis=-1)
    v_inplane = v_hub - v_axial[..., None] * t_b
    vh2 = np.sum(v_inplane * v_inplane, axis=-1)
    v_hor = np.sqrt(vh2 + _VHOR_EPS) - _VHOR_SQRT_EPS
    return omega_abs, t_hat, v_axial, v_inplane, vh2, v_hor


def analytical_body_force(
    dataset: InstantaneousAeroDataset,
    params: CalibrationParams,
) -> np.ndarray:
    """Compute the analytical body-frame Forward Right Down (FRD) force in newtons.

    Matches :class:`~nexus_uav._src.vehicle.forces.AirframeDrag` and
    :func:`~nexus_uav._src.vehicle.forces.propeller_force` including ``translational_lift``,
    ``axial_inflow``, ``aero_h``, and ``aero_hforce``. When ``dataset`` provides per-rotor kinematics,
    computes per-hub velocity ``v_hub = v_com + omega x r_hub`` and per-rotor clipped thrust matching
    the runtime propeller kernel.
    """
    rho = dataset.rho_kg_m3
    rho_ratio = rho / RHO_STD_KG_M3
    lx, ly, lz = params.linear_drag
    ax, ay, az = params.drag_area
    ahf = params.aero_hforce * rho_ratio
    tl = params.translational_lift * rho_ratio
    ax_in = params.axial_inflow * rho_ratio
    ah = params.aero_h * rho_ratio

    vx = dataset.v_body_frd[:, 0]
    vy = dataset.v_body_frd[:, 1]
    vz = dataset.v_body_frd[:, 2]
    drag_x = -lx * vx - 0.5 * rho * ax * np.abs(vx) * vx
    drag_y = -ly * vy - 0.5 * rho * ay * np.abs(vy) * vy
    drag_z = -lz * vz - 0.5 * rho * az * np.abs(vz) * vz

    if dataset.has_per_rotor_kinematics:
        assert dataset.per_rotor_static_thrust_n is not None
        omega_abs, t_hat, v_axial, v_inplane, vh2, v_hor = _per_rotor_hub_kinematics(dataset)
        static_j = np.asarray(dataset.per_rotor_static_thrust_n, dtype=np.float64)
        thrust_j = np.maximum(
            static_j + tl * omega_abs * v_hor - ax_in * omega_abs * v_axial - ah * vh2,
            0.0,
        )
        f_rot = np.sum(
            thrust_j[..., None] * t_hat[None, :, :] - ahf * omega_abs[..., None] * v_inplane,
            axis=1,
        )
        return np.column_stack([f_rot[:, 0] + drag_x, f_rot[:, 1] + drag_y, f_rot[:, 2] + drag_z])

    ws = dataset.omega_sum_rad_s
    ws_c = dataset._effective_weighted_omega()
    ws_c2 = dataset._effective_weighted_omega_c2()
    cant_sum = dataset._effective_cant_sum()
    vh2 = vx * vx + vy * vy
    v_hor = np.sqrt(vh2 + _VHOR_EPS) - _VHOR_SQRT_EPS

    fx = drag_x - ahf * ws * vx
    fy = drag_y - ahf * ws * vy
    # In FRD, climb has vz < 0 (v_axial = -cant_cos * vz > 0), so axial_inflow adds +ax_in * ws_c2 * vz to raw thrust.
    thrust_z = np.maximum(
        dataset.static_thrust_n + tl * ws_c * v_hor + ax_in * ws_c2 * vz - ah * cant_sum * vh2,
        0.0,
    )
    fz = -thrust_z + drag_z
    return np.column_stack([fx, fy, fz])


def _whole_vehicle_com_frd(
    spec: VehicleSpec,
    *,
    total_mass_kg: float | None,
    base_com_frd_m: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return whole-vehicle Center of Mass (CoM) in base body FRD including non-base articulated bodies."""
    eff_total, body_mass = _effective_body_mass(spec, total_mass_kg)
    mx, my = spec.non_base_mass_moment_xy_frd_kg_m
    mz = spec.non_base_mass_moment_z_frd_kg_m
    return (
        (body_mass * float(base_com_frd_m[0]) + float(mx)) / eff_total,
        (body_mass * float(base_com_frd_m[1]) + float(my)) / eff_total,
        (body_mass * float(base_com_frd_m[2]) + float(mz)) / eff_total,
    )


def warm_start_analytical_params(
    datasets: Sequence[InstantaneousAeroDataset],
    *,
    bounds: CalibrationBounds = DEFAULT_CALIBRATION_BOUNDS,
    optimize_translational_lift: bool = True,
    optimize_axial_inflow: bool = True,
    optimize_aero_h: bool = False,
    fixed_translational_lift: float | None = None,
    fixed_axial_inflow: float | None = None,
    fixed_aero_h: float | None = None,
    linear_drag_xy: float | tuple[float, float] | None = None,
) -> CalibrationParams:
    """Solve coupled 3-axis convex box-constrained instantaneous force least squares to warm-start optimization."""
    if not datasets:
        raise ValueError("datasets must contain at least one flight")

    a_rows: list[np.ndarray] = []
    b_rows: list[np.ndarray] = []
    for ds in datasets:
        rho = ds.rho_kg_m3
        rho_ratio = rho / RHO_STD_KG_M3
        m_samples = ds.count
        vx = ds.v_body_frd[:, 0]
        vy = ds.v_body_frd[:, 1]
        vz = ds.v_body_frd[:, 2]
        zeros = np.zeros(m_samples, dtype=np.float64)

        if linear_drag_xy is None:
            dx_fixed, dy_fixed = ds.authored_linear_drag_xy if ds.authored_linear_drag_xy is not None else (0.0, 0.0)
        elif isinstance(linear_drag_xy, tuple):
            dx_fixed, dy_fixed = float(linear_drag_xy[0]), float(linear_drag_xy[1])
        else:
            dx_fixed = dy_fixed = float(linear_drag_xy)

        if ds.has_per_rotor_kinematics:
            assert ds.per_rotor_static_thrust_n is not None
            omega_abs, t_hat, v_axial, v_inplane, vh2, v_hor = _per_rotor_hub_kinematics(ds)
            t_b = t_hat[None, :, :]  # (1, K, 3)
            fixed_j = np.asarray(ds.per_rotor_static_thrust_n, dtype=np.float64).copy()
            if not optimize_translational_lift:
                tl_fixed = (
                    np.full((1, ds.rotor_count), float(fixed_translational_lift), dtype=np.float64)
                    if fixed_translational_lift is not None
                    else (
                        np.asarray(ds.authored_per_rotor_tl, dtype=np.float64)[None, :]
                        if ds.authored_per_rotor_tl is not None
                        else np.zeros((1, ds.rotor_count), dtype=np.float64)
                    )
                )
                fixed_j = fixed_j + rho_ratio * tl_fixed * omega_abs * v_hor
            if not optimize_axial_inflow:
                ax_fixed = (
                    np.full((1, ds.rotor_count), float(fixed_axial_inflow), dtype=np.float64)
                    if fixed_axial_inflow is not None
                    else (
                        np.asarray(ds.authored_per_rotor_ax, dtype=np.float64)[None, :]
                        if ds.authored_per_rotor_ax is not None
                        else np.zeros((1, ds.rotor_count), dtype=np.float64)
                    )
                )
                fixed_j = fixed_j - rho_ratio * ax_fixed * omega_abs * v_axial
            if not optimize_aero_h:
                ah_fixed = (
                    np.full((1, ds.rotor_count), float(fixed_aero_h), dtype=np.float64)
                    if fixed_aero_h is not None
                    else (
                        np.asarray(ds.authored_per_rotor_ah, dtype=np.float64)[None, :]
                        if ds.authored_per_rotor_ah is not None
                        else np.zeros((1, ds.rotor_count), dtype=np.float64)
                    )
                )
                fixed_j = fixed_j - rho_ratio * ah_fixed * vh2
            if not (optimize_translational_lift or optimize_axial_inflow or optimize_aero_h):
                fixed_j = np.maximum(fixed_j, 0.0)

            f_fixed = np.sum(fixed_j[..., None] * t_b, axis=1)  # (M, 3)
            hforce_reg = -rho_ratio * np.sum(omega_abs[..., None] * v_inplane, axis=1)  # (M, 3)
            tl_reg = rho_ratio * np.sum((omega_abs * v_hor)[..., None] * t_b, axis=1)  # (M, 3)
            ax_reg = -rho_ratio * np.sum((omega_abs * v_axial)[..., None] * t_b, axis=1)  # (M, 3)
            ah_reg = -rho_ratio * np.sum(vh2[..., None] * t_b, axis=1)  # (M, 3)
        else:
            ws = ds.omega_sum_rad_s
            ws_c = ds._effective_weighted_omega()
            ws_c2 = ds._effective_weighted_omega_c2()
            cant_sum = ds._effective_cant_sum()
            vh2_agg = vx * vx + vy * vy
            v_hor_agg = np.sqrt(vh2_agg + _VHOR_EPS) - _VHOR_SQRT_EPS
            fixed_thrust = ds.static_thrust_n.copy()
            if not optimize_translational_lift:
                tl_val_f = 0.0 if fixed_translational_lift is None else float(fixed_translational_lift)
                fixed_thrust = fixed_thrust + rho_ratio * tl_val_f * ws_c * v_hor_agg
            if not optimize_axial_inflow:
                ax_val_f = 0.0 if fixed_axial_inflow is None else float(fixed_axial_inflow)
                fixed_thrust = fixed_thrust + rho_ratio * ax_val_f * ws_c2 * vz
            if not optimize_aero_h:
                ah_val_f = 0.0 if fixed_aero_h is None else float(fixed_aero_h)
                fixed_thrust = fixed_thrust - rho_ratio * ah_val_f * cant_sum * vh2_agg
            if not (optimize_translational_lift or optimize_axial_inflow or optimize_aero_h):
                fixed_thrust = np.maximum(fixed_thrust, 0.0)
            f_fixed = np.column_stack([zeros, zeros, -fixed_thrust])
            hforce_reg = np.column_stack([-rho_ratio * ws * vx, -rho_ratio * ws * vy, zeros])
            tl_reg = np.column_stack([zeros, zeros, -rho_ratio * ws_c * v_hor_agg])
            ax_reg = np.column_stack([zeros, zeros, -rho_ratio * ws_c2 * vz])
            ah_reg = np.column_stack([zeros, zeros, rho_ratio * cant_sum * vh2_agg])

        # Stack coupled X, Y, Z equations in column order:
        # [drag_area_xy, drag_area_z, linear_drag_z, aero_hforce, (tl), (ax), (ah)].
        drag_xy_col = np.concatenate([-0.5 * rho * np.abs(vx) * vx, -0.5 * rho * np.abs(vy) * vy, zeros])
        drag_z_col = np.concatenate([zeros, zeros, -0.5 * rho * np.abs(vz) * vz])
        lin_z_col = np.concatenate([zeros, zeros, -vz])
        ahf_col = np.concatenate([hforce_reg[:, 0], hforce_reg[:, 1], hforce_reg[:, 2]])
        cols = [drag_xy_col, drag_z_col, lin_z_col, ahf_col]
        if optimize_translational_lift:
            cols.append(np.concatenate([tl_reg[:, 0], tl_reg[:, 1], tl_reg[:, 2]]))
        if optimize_axial_inflow:
            cols.append(np.concatenate([ax_reg[:, 0], ax_reg[:, 1], ax_reg[:, 2]]))
        if optimize_aero_h:
            cols.append(np.concatenate([ah_reg[:, 0], ah_reg[:, 1], ah_reg[:, 2]]))
        a_rows.append(np.column_stack(cols))

        rhs = np.concatenate(
            [
                ds.mass_kg * ds.specific_force_frd[:, 0] + dx_fixed * vx - f_fixed[:, 0],
                ds.mass_kg * ds.specific_force_frd[:, 1] + dy_fixed * vy - f_fixed[:, 1],
                ds.mass_kg * ds.specific_force_frd[:, 2] - f_fixed[:, 2],
            ]
        )
        b_rows.append(rhs)

    lo_list = [
        bounds.drag_area_xy[0],
        bounds.drag_area_z[0],
        bounds.linear_drag_z[0],
        bounds.aero_hforce[0],
    ]
    hi_list = [
        bounds.drag_area_xy[1],
        bounds.drag_area_z[1],
        bounds.linear_drag_z[1],
        bounds.aero_hforce[1],
    ]
    if optimize_translational_lift:
        lo_list.append(bounds.translational_lift[0])
        hi_list.append(bounds.translational_lift[1])
    if optimize_axial_inflow:
        lo_list.append(bounds.axial_inflow[0])
        hi_list.append(bounds.axial_inflow[1])
    if optimize_aero_h:
        lo_list.append(bounds.aero_h[0])
        hi_list.append(bounds.aero_h[1])

    sol = _solve_bounded_lsq(np.vstack(a_rows), np.concatenate(b_rows), lo_list, hi_list)

    def _default_fixed(explicit: float | None, attr_name: str) -> float:
        if explicit is not None:
            return float(explicit)
        for ds in datasets:
            arr = getattr(ds, attr_name)
            if arr is not None:
                return float(np.mean(arr))
        return 0.0

    cursor = 4
    if optimize_translational_lift:
        tl_val = float(sol[cursor])
        cursor += 1
    else:
        tl_val = _default_fixed(fixed_translational_lift, "authored_per_rotor_tl")
    if optimize_axial_inflow:
        ax_val = float(sol[cursor])
        cursor += 1
    else:
        ax_val = _default_fixed(fixed_axial_inflow, "authored_per_rotor_ax")
    ah_val = float(sol[cursor]) if optimize_aero_h else _default_fixed(fixed_aero_h, "authored_per_rotor_ah")

    if linear_drag_xy is None:
        ld_xy_mean = 0.0
        for ds in datasets:
            if ds.authored_linear_drag_xy is not None:
                ld_xy_mean = 0.5 * (float(ds.authored_linear_drag_xy[0]) + float(ds.authored_linear_drag_xy[1]))
                break
    elif isinstance(linear_drag_xy, tuple):
        ld_xy_mean = 0.5 * (float(linear_drag_xy[0]) + float(linear_drag_xy[1]))
    else:
        ld_xy_mean = float(linear_drag_xy)

    return CalibrationParams(
        drag_area_xy=float(sol[0]),
        drag_area_z=float(sol[1]),
        linear_drag_z=float(sol[2]),
        aero_hforce=float(sol[3]),
        translational_lift=tl_val,
        axial_inflow=ax_val,
        aero_h=ah_val,
        linear_drag_xy=ld_xy_mean,
    )


def _brackets_constant_counter(t_query_us: np.ndarray, t_src_us: np.ndarray, counter: np.ndarray) -> np.ndarray:
    """Return True where both interpolation endpoints in ``t_src_us`` carry the same estimator reset counter."""
    n_src = t_src_us.size
    if n_src == 0:
        return np.zeros(t_query_us.shape, dtype=bool)
    idx_hi = np.clip(np.searchsorted(t_src_us, t_query_us, side="left"), 0, n_src - 1)
    idx_lo = np.clip(np.searchsorted(t_src_us, t_query_us, side="right") - 1, 0, n_src - 1)
    return counter[idx_lo] == counter[idx_hi]


def extract_instantaneous_samples(
    ulog_or_path: Any,
    *,
    spec: VehicleSpec,
    hover_gate: HoverGateConfig = DEFAULT_HOVER_GATE,
    min_rpm: float = 1200.0,
    min_altitude_m: float = 1.0,
    max_topic_gap_s: float = 1.0,
    config: FlightConfig | None = None,
    hover: HoverEstimate | None = None,
    require_matching_rotor_count: bool = True,
    require_free_flight: bool = True,
    log_key: str | None = None,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> InstantaneousAeroDataset:
    """Extract airborne body-frame center-of-mass velocity, rotor speed sums, and measured specific force."""
    ulog, path_label = _ensure_ulog(ulog_or_path)
    cfg = recover_flight_config(ulog, log_path=path_label, pwm_prefixes=pwm_prefixes) if config is None else config
    if require_matching_rotor_count:
        _validate_matching_rotor_count(cfg, spec, path_label)
    hov = estimate_hover(ulog, config=cfg, spec=spec, gate=hover_gate) if hover is None else hover
    if require_free_flight and not hov.is_free_flight:
        reasons = ",".join(hov.anomalies) or "not_free_flight"
        raise ValueError(f"{path_label}: non-free-flight log rejected ({reasons})")
    k = spec.rotor_count

    va = _topic_by_name(ulog, "vehicle_acceleration")
    lp = _topic_by_name(ulog, "vehicle_local_position")
    att = _topic_by_name(ulog, "vehicle_attitude")
    esc = _topic_by_name(ulog, "esc_status")
    ld = _topic_by_name(ulog, "vehicle_land_detected")
    vs = _topic_by_name(ulog, "vehicle_status")
    av = _topic_by_name(ulog, "vehicle_angular_velocity")
    sc = _topic_by_name(ulog, "sensor_combined")
    if va is None or lp is None or att is None or esc is None:
        raise ValueError(f"{path_label}: missing required topics for instantaneous aerodynamic extraction")
    esc_slots = _resolve_esc_channel_indices(esc, spec.rotor_channels)
    if (
        not all(f"xyz[{i}]" in va.data for i in range(3))
        or not all(f in lp.data for f in ("vx", "vy", "vz"))
        or not all(f"q[{i}]" in att.data for i in range(4))
        or esc_slots is None
    ):
        raise ValueError(f"{path_label}: missing required topic fields for instantaneous aerodynamic extraction")

    t_va_us, sf = _dedup_sort(
        _topic_timestamps_us(va),
        np.stack([np.asarray(va.data[f"xyz[{i}]"], dtype=np.float64) for i in range(3)], axis=-1),
    )
    t_lp_raw = _topic_timestamps_us(lp)
    t_lp_us, vel_ned = _dedup_sort(
        t_lp_raw,
        np.stack([np.asarray(lp.data[f], dtype=np.float64) for f in ("vx", "vy", "vz")], axis=-1),
    )
    lp_ok = np.all(np.isfinite(vel_ned), axis=-1)
    for flag in ("v_xy_valid", "v_z_valid"):
        if flag in lp.data:
            _, f_arr = _dedup_sort(t_lp_raw, np.asarray(lp.data[flag], dtype=np.float64))
            lp_ok &= f_arr > 0
    if "z" in lp.data:
        _, z_ned = _dedup_sort(t_lp_raw, np.asarray(lp.data["z"], dtype=np.float64))
        z_ground = _compute_ground_z(lp, ld)
        lp_ok &= np.isfinite(z_ned) & ((z_ground - z_ned) >= float(min_altitude_m))
        if "z_valid" in lp.data:
            _, zv_arr = _dedup_sort(t_lp_raw, np.asarray(lp.data["z_valid"], dtype=np.float64))
            lp_ok &= zv_arr > 0

    t_att_raw = _topic_timestamps_us(att)
    t_att_us, q_ned = _dedup_sort(
        t_att_raw,
        np.stack([np.asarray(att.data[f"q[{i}]"], dtype=np.float64) for i in range(4)], axis=-1),
    )
    q_ok = np.all(np.isfinite(q_ned), axis=-1) & (np.linalg.norm(q_ned, axis=-1) > 1e-6)
    q_ned_safe = np.where(q_ok[:, None], q_ned, np.array([1.0, 0.0, 0.0, 0.0]))
    q_nwu_src = _unwrap_quaternions(quat_ned_wxyz_to_nwu_xyzw(q_ned_safe))

    t_esc_us, rpm = _dedup_sort(
        _topic_timestamps_us(esc),
        np.abs(
            np.stack([np.asarray(esc.data[f"esc[{slot}].esc_rpm"], dtype=np.float64) for slot in esc_slots], axis=-1)
        ),
    )
    esc_ok = np.all(np.isfinite(rpm), axis=-1) & (np.min(rpm, axis=-1) >= float(min_rpm))

    max_gap_us = round(float(max_topic_gap_s) * 1e6)
    ok = (
        np.all(np.isfinite(sf), axis=-1)
        & _brackets_all_valid(t_va_us, t_lp_us, lp_ok, max_gap_us)
        & _brackets_all_valid(t_va_us, t_att_us, q_ok, max_gap_us)
        & _brackets_all_valid(t_va_us, t_esc_us, esc_ok, max_gap_us)
    )
    lp_reset_fields = ["vxy_reset_counter", "vz_reset_counter", "heading_reset_counter"]
    if "z" in lp.data:
        lp_reset_fields.append("z_reset_counter")
    for reset_field in lp_reset_fields:
        if reset_field in lp.data:
            _, r_arr = _dedup_sort(t_lp_raw, np.asarray(lp.data[reset_field], dtype=np.int64))
            ok &= _brackets_constant_counter(t_va_us, t_lp_us, r_arr)
    if "quat_reset_counter" in att.data:
        _, qr_arr = _dedup_sort(t_att_raw, np.asarray(att.data["quat_reset_counter"], dtype=np.int64))
        ok &= _brackets_constant_counter(t_va_us, t_att_us, qr_arr)

    if ld is not None and len(ld.data.get("timestamp", ())) >= 1:
        t_ld_raw = np.asarray(ld.data["timestamp"], dtype=np.int64)
        for ld_field in ("landed", "ground_contact"):
            if ld_field in ld.data:
                t_ld_us, flag_arr = _dedup_sort(t_ld_raw, np.asarray(ld.data[ld_field], dtype=np.float64))
                ok &= _sample_zoh(t_va_us, t_ld_us, flag_arr, fill_before=1.0) < 0.5
    if vs is not None and "arming_state" in vs.data and len(vs.data.get("timestamp", ())) >= 1:
        t_vs_us, arm_arr = _dedup_sort(
            np.asarray(vs.data["timestamp"], dtype=np.int64),
            np.asarray(vs.data["arming_state"], dtype=np.float64),
        )
        ok &= np.abs(_sample_zoh(t_va_us, t_vs_us, arm_arr, fill_before=0.0) - 2.0) < 0.5

    mass = spec.base_mass_kg if hov.mass_kg is None else hov.mass_kg
    link_com_frd = _effective_body_com_frd(spec, total_mass_kg=mass, cg_offset_frd_m=hov.cg_offset_frd_m)
    total_com_frd = _whole_vehicle_com_frd(spec, total_mass_kg=mass, base_com_frd_m=link_com_frd)
    needs_com_shift = any(abs(c) > 1e-12 for c in link_com_frd)
    # Use whole-vehicle CoM for total force balance m_total * a_total_com = F_ext.
    r_imu_lever = np.asarray(spec.imu_position_frd_m, dtype=np.float64) - np.asarray(total_com_frd, dtype=np.float64)
    needs_imu_lever = bool(np.any(np.abs(r_imu_lever) > 1e-12))

    t_av_us: np.ndarray | None = None
    w_frd: np.ndarray | None = None
    if av is not None and all(f"xyz[{i}]" in av.data for i in range(3)):
        t_av_us, w_frd = _dedup_sort(
            _topic_timestamps_us(av),
            np.stack([np.asarray(av.data[f"xyz[{i}]"], dtype=np.float64) for i in range(3)], axis=-1),
        )
    elif sc is not None and all(f"gyro_rad[{i}]" in sc.data for i in range(3)):
        t_av_us, w_frd = _dedup_sort(
            _topic_timestamps_us(sc),
            np.stack([np.asarray(sc.data[f"gyro_rad[{i}]"], dtype=np.float64) for i in range(3)], axis=-1),
        )
    if needs_com_shift or needs_imu_lever:
        if t_av_us is None or w_frd is None:
            raise ValueError(
                f"{path_label}: non-zero CoM offset {link_com_frd} or IMU offset {spec.imu_position_frd_m} "
                "requires vehicle_angular_velocity or sensor_combined gyro_rad"
            )
    if t_av_us is not None and w_frd is not None:
        av_ok = np.all(np.isfinite(w_frd), axis=-1)
        ok &= _brackets_all_valid(t_va_us, t_av_us, av_ok, max_gap_us)

    rpm_va = _interp_cols(t_va_us, t_esc_us, rpm)
    vel_nwu = ned_to_nwu_vec(_interp_cols(t_va_us, t_lp_us, vel_ned))
    q_interp = _interp_cols(t_va_us, t_att_us, q_nwu_src)
    q_norm = np.linalg.norm(q_interp, axis=-1, keepdims=True)
    ok &= (q_norm[:, 0] > 1e-6) & (np.min(rpm_va, axis=-1) >= float(min_rpm))
    q_unit = np.where(q_norm > 1e-6, q_interp / np.maximum(q_norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    if t_av_us is not None and w_frd is not None:
        w_body_va = _interp_cols(t_va_us, t_av_us, w_frd)
    else:
        w_body_va = np.zeros((t_va_us.size, 3), dtype=np.float64)
    if needs_com_shift:
        w_world_va = quat_rotate_xyzw(q_unit, w_body_va)
        vel_nwu = velocity_at_com(vel_nwu, q_unit, w_world_va, link_com_frd)
    sf_com = sf
    if needs_imu_lever and t_av_us is not None and w_frd is not None:
        if t_av_us.size >= 2:
            alpha_src = np.gradient(w_frd, t_av_us * 1e-6, axis=0)
            alpha_body_va = _interp_cols(t_va_us, t_av_us, alpha_src)
        else:
            alpha_body_va = np.zeros_like(w_body_va)
        r_b = np.broadcast_to(r_imu_lever, w_body_va.shape)
        sf_com = sf - np.cross(alpha_body_va, r_b) - np.cross(w_body_va, np.cross(w_body_va, r_b))
    v_body = _quat_rotate_inv(q_unit, vel_nwu)
    ok &= np.all(np.isfinite(v_body), axis=-1) & np.all(np.isfinite(sf_com), axis=-1)
    if not np.any(ok):
        raise ValueError(f"{path_label}: no valid airborne samples above {min_rpm:g} RPM")

    rho = hov.rho_kg_m3
    density_scale = rho / RHO_STD_KG_M3
    ct_arr = np.asarray(spec.per_rotor_ct0, dtype=np.float64)[None, :]
    cant_arr = np.asarray(spec.rotor_cant_cos, dtype=np.float64)[None, :]
    rpm_ok = rpm_va[ok]
    omega_abs = np.abs(rpm_ok) / RPM_PER_RAD_S
    per_rotor_static = density_scale * ct_arr * (rpm_ok**2)
    t_static = np.sum(per_rotor_static * cant_arr, axis=-1)
    omega_sum = np.sum(omega_abs, axis=-1)
    weighted_omega_sum = np.sum(omega_abs * cant_arr, axis=-1)
    weighted_omega_c2_sum = np.sum(omega_abs * (cant_arr**2), axis=-1)
    rotor_pos = np.asarray([r.position_frd_m for r in spec.rotors], dtype=np.float64)
    rotor_hub_rel_com = rotor_pos - np.asarray(link_com_frd, dtype=np.float64)[None, :]
    rotor_thrust_dir = np.asarray([r.thrust_dir_frd for r in spec.rotors], dtype=np.float64)
    authored_tl = np.asarray([r.translational_lift for r in spec.rotors], dtype=np.float64)
    authored_ax = np.asarray([r.axial_inflow for r in spec.rotors], dtype=np.float64)
    authored_ah = np.asarray([r.aero_h for r in spec.rotors], dtype=np.float64)
    del ulog
    gc.collect()
    return InstantaneousAeroDataset(
        log_name=flight_identifier(path_label) if log_key is None else log_key,
        mass_kg=float(mass),
        rho_kg_m3=float(rho),
        v_body_frd=v_body[ok],
        omega_sum_rad_s=omega_sum,
        specific_force_frd=sf_com[ok],
        static_thrust_n=t_static,
        rotor_count=k,
        weighted_omega_sum_rad_s=weighted_omega_sum,
        weighted_omega_c2_sum_rad_s=weighted_omega_c2_sum,
        cant_cos_sum=float(np.sum(spec.rotor_cant_cos)),
        omega_body_frd=w_body_va[ok],
        rotor_omega_rad_s=omega_abs,
        rotor_hub_rel_com_frd_m=rotor_hub_rel_com,
        rotor_thrust_dir_frd=rotor_thrust_dir,
        per_rotor_static_thrust_n=per_rotor_static,
        authored_per_rotor_tl=authored_tl,
        authored_per_rotor_ax=authored_ax,
        authored_per_rotor_ah=authored_ah,
        authored_linear_drag_xy=(float(spec.linear_drag_n_s_m[0]), float(spec.linear_drag_n_s_m[1])),
    )


def _load_flight_slice(
    flight_key: str,
    ulog_or_path: Any,
    spec: VehicleSpec,
    scorer: ScorerConfig,
    hover_gate: HoverGateConfig,
    *,
    require_matching_rotor_count: bool = True,
    require_free_flight: bool = True,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> tuple[str, HoverEstimate, WindowBatch, InstantaneousAeroDataset | None]:
    """Load one ULog, check rotor count, estimate hover nuisances, slice windows, and extract instantaneous samples."""
    ulog, path_label = _ensure_ulog(ulog_or_path)
    cfg = recover_flight_config(ulog, log_path=path_label, pwm_prefixes=pwm_prefixes)
    if require_matching_rotor_count:
        _validate_matching_rotor_count(cfg, spec, path_label)
    hov = estimate_hover(ulog, config=cfg, spec=spec, gate=hover_gate)
    if require_free_flight and not hov.is_free_flight:
        reasons = ",".join(hov.anomalies) or "not_free_flight"
        raise ValueError(f"{path_label}: non-free-flight log rejected ({reasons})")
    windows = slice_flying_windows(ulog, spec=spec, config=cfg, scorer=scorer, pwm_prefixes=pwm_prefixes)
    inst_ds: InstantaneousAeroDataset | None = None
    try:
        inst_ds = extract_instantaneous_samples(
            ulog,
            spec=spec,
            hover_gate=hover_gate,
            config=cfg,
            hover=hov,
            require_matching_rotor_count=require_matching_rotor_count,
            require_free_flight=require_free_flight,
            log_key=flight_key,
            pwm_prefixes=pwm_prefixes,
        )
    except ValueError:
        inst_ds = None
    del ulog
    gc.collect()
    if windows is None or windows.count == 0:
        raise ValueError(f"No valid flying windows found in {path_label}")
    return flight_key, hov, windows, inst_ds


def _evaluate_cached_flights(
    cached: Sequence[tuple[str, HoverEstimate, WindowBatch, InstantaneousAeroDataset | None]],
    params: CalibrationParams | None,
    *,
    vehicle: str,
    spec: VehicleSpec,
    scene: str | os.PathLike[str],
    catalog: str | Any | None,
    cache_dir: str | os.PathLike[str] | None,
    base_layers: Sequence[str],
    cfg: CalibrationConfig,
    label: str,
    active_params: Collection[str] | None = None,
    components: ComponentSpecOrFactory = None,
) -> dict[str, RolloutEvaluation]:
    out: dict[str, RolloutEvaluation] = {}
    for key, hov, windows, _ds in cached:
        mass = spec.base_mass_kg if hov.mass_kg is None else hov.mass_kg
        if params is None:
            layer = build_nuisance_layer_usda(
                spec,
                total_mass_kg=mass,
                cg_offset_frd_m=hov.cg_offset_frd_m,
                rho_kg_m3=hov.rho_kg_m3,
            )
        else:
            layer = build_calibration_layer_usda(
                params,
                spec,
                total_mass_kg=mass,
                cg_offset_frd_m=hov.cg_offset_frd_m,
                rho_kg_m3=hov.rho_kg_m3,
                active_params=active_params,
            )
        link_com_frd = _effective_body_com_frd(
            spec,
            total_mass_kg=mass,
            cg_offset_frd_m=hov.cg_offset_frd_m,
        )
        ev, _ = score_windows(
            windows,
            vehicle=vehicle,
            spec=spec,
            horizons_s=cfg.scorer.horizons_s,
            substeps=cfg.scorer.substeps,
            batch_size=cfg.scorer.batch_size,
            device=cfg.scorer.device,
            scene=scene,
            catalog=catalog,
            cache_dir=cache_dir,
            layers=base_layers or None,
            layer_usda=layer,
            bus_voltage_mode=cfg.bus_voltage_mode,
            label=label,
            nuisance_adjusted=True,
            rho_kg_m3=hov.rho_kg_m3,
            com_offset_frd_m=link_com_frd,
            components=components,
        )
        out[key] = ev
    return out


def fit_analytical_parameters(
    train_ulogs: Sequence[str | Path | Any],
    *,
    vehicle: str | os.PathLike[str],
    held_out_ulogs: Sequence[str | Path | Any] = (),
    spec: VehicleSpec | None = None,
    scene: str | os.PathLike[str] = "empty",
    catalog: str | Any | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    layers: Sequence[str | os.PathLike[str]] | None = None,
    config: CalibrationConfig = DEFAULT_CALIBRATION_CONFIG,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
    components: ComponentSpecOrFactory = None,
) -> CalibrationResult:
    """Fit bounded airframe drag and propeller airflow parameters on training flights over ``rollout_open_loop``.

    Processes ULog binaries one at a time and caps each rollout batch at ``config.scorer.batch_size``.
    Stage 1 optionally solves a convex box-constrained instantaneous force problem to warm-start Stage 2,
    which runs normalized ``[0, 1]`` bounded ``Powell`` or ``Nelder-Mead`` optimization directly through
    ``rollout_open_loop``. Held-fixed parameters remain at the vehicle's authored Universal Scene
    Description (USD) values.

    Args:
        train_ulogs: Training PX4 ULog paths or open ``ULog`` instances.
        vehicle: Catalog vehicle name or local vehicle USD path passed to ``rollout_open_loop``.
        held_out_ulogs: Optional held-out flights evaluated before and after calibration.
        spec: Optional :class:`VehicleSpec`; derived from ``vehicle`` when omitted.
        scene: Scene name or local scene USD path passed to ``rollout_open_loop``.
        catalog: Optional :class:`~nexus_uav.Catalog` instance or catalog YAML path.
        cache_dir: Optional asset cache directory.
        layer: Optional base override layer applied beneath calibration overrides.
        layers: Optional ordered list of base override layers applied beneath calibration overrides.
        config: Optimization bounds, scorer settings, and horizon loss weights.
        pwm_prefixes: Ordered PX4 parameter prefixes checked for Pulse Width Modulation (PWM) bounds.
        components: Optional zero-argument factory returning custom ``Component`` instances for each
            ``rollout_open_loop`` call (calibration rejects plain non-empty sequences because fitting runs
            more than one rollout).

    Returns:
        :class:`CalibrationResult` containing fitted :class:`CalibrationParams`, active parameter names,
        and before/after evaluations.
    """
    if not train_ulogs:
        raise ValueError("train_ulogs must contain at least one flight")
    if config.scorer.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {config.scorer.batch_size}")
    horizon_pairs = _validate_horizons(config.scorer.horizons_s, config.scorer.dt_s)
    if config.horizon_weights is not None:
        w_keys = {round(float(k), 6) for k in config.horizon_weights}
        for exact_h, _step in horizon_pairs:
            if round(exact_h, 6) not in w_keys:
                raise ValueError(f"horizon_weights is missing a weight for requested horizon {exact_h}s")
    comp_factory = _resolve_rollout_components(
        components,
        multi_invocation=True,
        caller="fit_analytical_parameters",
    )

    base_layers = _normalize_layers(layer, layers)
    eff_vehicle, eff_catalog, eff_layers = _resolve_spec_composition(
        spec,
        vehicle=vehicle,
        catalog=catalog,
        base_layers=base_layers,
        layers_provided=layer is not None or layers is not None,
        caller="fit_analytical_parameters",
    )
    assert eff_vehicle is not None
    vehicle_str = eff_vehicle
    train_pairs, held_pairs = _validate_disjoint_splits(train_ulogs, held_out_ulogs)

    active_spec = (
        load_vehicle_spec(vehicle_str, catalog=eff_catalog, cache_dir=cache_dir, layers=eff_layers or None)
        if spec is None
        else spec
    )

    train_cached = [
        _load_flight_slice(
            key,
            u,
            active_spec,
            config.scorer,
            config.hover_gate,
            require_matching_rotor_count=config.require_matching_rotor_count,
            require_free_flight=config.require_free_flight,
            pwm_prefixes=pwm_prefixes,
        )
        for key, u in train_pairs
    ]
    held_cached = [
        _load_flight_slice(
            key,
            u,
            active_spec,
            config.scorer,
            config.hover_gate,
            require_matching_rotor_count=config.require_matching_rotor_count,
            require_free_flight=config.require_free_flight,
            pwm_prefixes=pwm_prefixes,
        )
        for key, u in held_pairs
    ]

    b = config.bounds
    train_inst = [ds for *_head, ds in train_cached if ds is not None]
    missing_inst_keys = [key for key, _hov, _win, ds in train_cached if ds is None]
    used_warm_start = bool(config.warm_start and train_inst)
    if config.maxfev == 0 and (not config.warm_start or missing_inst_keys):
        raise ValueError(
            "Cannot fit parameters with maxfev == 0: every training flight must provide instantaneous ESC "
            f"telemetry for Stage-1 warm start (missing: {missing_inst_keys or 'warm_start disabled'})"
        )

    authored = CalibrationParams.from_vehicle_spec(active_spec)
    active_names = ["drag_area_xy", "drag_area_z", "linear_drag_z", "aero_hforce"]
    if config.optimize_translational_lift:
        active_names.append("translational_lift")
    if config.optimize_axial_inflow:
        active_names.append("axial_inflow")
    if config.optimize_aero_h:
        active_names.append("aero_h")
    active_tuple = tuple(active_names)

    train_before = _evaluate_cached_flights(
        train_cached,
        None,
        vehicle=vehicle_str,
        spec=active_spec,
        scene=scene,
        catalog=eff_catalog,
        cache_dir=cache_dir,
        base_layers=eff_layers,
        cfg=config,
        label="uncalibrated_aero",
        components=comp_factory,
    )
    baseline_loss = float(np.mean([_rollout_loss(ev, config) for ev in train_before.values()]))

    if used_warm_start:
        start_params = warm_start_analytical_params(
            train_inst,
            bounds=b,
            optimize_translational_lift=config.optimize_translational_lift,
            optimize_axial_inflow=config.optimize_axial_inflow,
            optimize_aero_h=config.optimize_aero_h,
            fixed_translational_lift=None,
            fixed_axial_inflow=None,
            fixed_aero_h=None,
            linear_drag_xy=None,
        )
    else:
        start_params = authored if config.initial is None else config.initial

    bounds = [getattr(b, name) for name in active_names]
    x0 = np.array([float(getattr(start_params, name)) for name in active_names], dtype=np.float64)

    lo_vec = np.array([lo for lo, _ in bounds], dtype=np.float64)
    hi_vec = np.array([hi for _, hi in bounds], dtype=np.float64)
    span_vec = hi_vec - lo_vec
    free_mask = span_vec > 0.0
    free_idx = np.flatnonzero(free_mask)
    safe_span = np.where(free_mask, span_vec, 1.0)
    u0_full = np.where(free_mask, np.clip((x0 - lo_vec) / safe_span, 0.0, 1.0), 0.0)
    u0_free = u0_full[free_idx]
    unit_bounds = [(0.0, 1.0)] * int(free_idx.size)

    def _free_unit_to_params(u_free: np.ndarray) -> CalibrationParams:
        vec = lo_vec.copy()
        if free_idx.size > 0:
            vec[free_idx] = lo_vec[free_idx] + np.clip(u_free, 0.0, 1.0) * span_vec[free_idx]
        values = authored.to_dict()
        for idx, name in enumerate(active_names):
            values[name] = float(vec[idx])
        return CalibrationParams(**values)

    bounded_start = _free_unit_to_params(u0_free)
    eval_count = [0]
    best_loss = [float("inf")]
    best_params = [bounded_start]

    def _objective(u_free: np.ndarray) -> float:
        arr = np.asarray(u_free, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
            return 1e6
        cand = _free_unit_to_params(arr)
        evals = _evaluate_cached_flights(
            train_cached,
            cand,
            vehicle=vehicle_str,
            spec=active_spec,
            scene=scene,
            catalog=eff_catalog,
            cache_dir=cache_dir,
            base_layers=eff_layers,
            cfg=config,
            label="candidate",
            active_params=active_tuple,
            components=comp_factory,
        )
        eval_count[0] += 1
        loss = float(np.mean([_rollout_loss(ev, config) for ev in evals.values()]))
        if loss < best_loss[0]:
            best_loss[0] = loss
            best_params[0] = cand
        return loss

    if config.maxfev > 0 and free_idx.size > 0:
        _, minimize = _import_scipy_optimize()
        opt_opts: dict[str, Any] = {"maxfev": int(config.maxfev)}
        if config.method == "Powell":
            opt_opts["xtol"] = float(config.xtol)
            opt_opts["ftol"] = float(config.ftol)
        elif config.method == "Nelder-Mead":
            opt_opts["xatol"] = float(config.xtol)
            opt_opts["fatol"] = float(config.ftol)
        opt = minimize(_objective, u0_free, method=config.method, bounds=unit_bounds, options=opt_opts)
        opt_cand = _free_unit_to_params(np.clip(opt.x, 0.0, 1.0))
        fitted = best_params[0] if best_loss[0] < float(opt.fun) else opt_cand
    else:
        fitted = bounded_start

    train_after = _evaluate_cached_flights(
        train_cached,
        fitted,
        vehicle=vehicle_str,
        spec=active_spec,
        scene=scene,
        catalog=eff_catalog,
        cache_dir=cache_dir,
        base_layers=eff_layers,
        cfg=config,
        label="calibrated",
        active_params=active_tuple,
        components=comp_factory,
    )
    fitted_loss = float(np.mean([_rollout_loss(ev, config) for ev in train_after.values()]))
    held_before = _evaluate_cached_flights(
        held_cached,
        None,
        vehicle=vehicle_str,
        spec=active_spec,
        scene=scene,
        catalog=eff_catalog,
        cache_dir=cache_dir,
        base_layers=eff_layers,
        cfg=config,
        label="uncalibrated_aero",
        components=comp_factory,
    )
    held_after = _evaluate_cached_flights(
        held_cached,
        fitted,
        vehicle=vehicle_str,
        spec=active_spec,
        scene=scene,
        catalog=eff_catalog,
        cache_dir=cache_dir,
        base_layers=eff_layers,
        cfg=config,
        label="calibrated",
        active_params=active_tuple,
        components=comp_factory,
    )

    return CalibrationResult(
        params=fitted,
        baseline_train_loss=baseline_loss,
        fitted_train_loss=fitted_loss,
        eval_count=eval_count[0],
        train_before=train_before,
        train_after=train_after,
        held_out_before=held_before,
        held_out_after=held_after,
        active_params=active_tuple,
    )
