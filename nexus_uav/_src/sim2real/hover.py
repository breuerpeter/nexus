"""Hover-gated mass, center-of-gravity, power-consistency, Pulse Width Modulation (PWM) command, and lag estimation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from nexus_uav._src.sim2real.config import (
    GRAVITY_M_S2,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    FlightConfig,
    VehicleSpec,
    _ensure_ulog,
    recover_flight_config,
)


@dataclass(frozen=True)
class HoverGateConfig:
    """Steady-hover gating thresholds for mass, Center of Gravity (CG), and power estimation."""

    max_vxy_m_s: float = 0.35
    max_vz_m_s: float = 0.25
    max_omega_rad_s: float = 0.5
    min_rpm: float = 1200.0
    min_hover_altitude_m: float = 0.5
    min_free_flight_altitude_m: float = 1.0
    max_kinematic_gap_s: float = 0.5
    min_power_ratio: float = 0.24
    max_power_imbalance: float = 0.35
    max_mass_iqr_kg: float = 0.50
    min_mass_fraction_of_base: float = 0.70


DEFAULT_HOVER_GATE = HoverGateConfig()


@dataclass(frozen=True)
class HoverEstimate:
    """Hover-gated nuisance and propulsion health estimates for one PX4 ULog."""

    sample_count: int
    rho_kg_m3: float
    rho_source: str
    mass_kg: float | None
    mass_iqr_kg: float | None
    mass_uncorrected_kg: float | None
    base_mass_kg: float | None
    payload_mass_kg: float | None
    hover_thrust_estimate_median: float | None
    hover_thrust_implied_mass_kg: float | None
    cg_offset_frd_m: tuple[float, float] | None
    per_rotor_rpm_median: tuple[float, ...] | None
    per_rotor_power_mech_w: tuple[float, ...] | None
    per_rotor_power_elec_w: tuple[float, ...] | None
    per_rotor_power_ratio: tuple[float, ...] | None
    per_rotor_duty_power_ratio: tuple[float, ...] | None
    battery_power_efficiency: float | None
    power_ratio_imbalance: float | None
    command_to_rpm_lag_s: float | None
    command_to_rpm_corr: float | None
    max_altitude_m: float
    max_speed_xy_m_s: float
    max_speed_z_m_s: float
    is_free_flight: bool
    anomalies: tuple[str, ...]
    bench_thrust_mass_equiv_kg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this hover estimate to a JSON-compatible dictionary."""
        return asdict(self)


def _topic_sample_count(topic: Any) -> int:
    return len(topic.data.get("timestamp", ()))


def _topic_by_name(ulog: Any, name: str) -> Any | None:
    matches: list[Any] = [d for d in ulog.data_list if d is not None and d.name == name]
    if not matches:
        return None
    return max(matches, key=_topic_sample_count)


def _dedup_sort(ts: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort samples by timestamp and drop duplicate timestamps before resampling."""
    order = np.argsort(ts, kind="mergesort")
    t_sorted = ts[order]
    v_sorted = values[order]
    keep = np.concatenate(([True], np.diff(t_sorted) > 0))
    return t_sorted[keep], v_sorted[keep]


def _interp_cols(t_query: np.ndarray, t_src: np.ndarray, arr: np.ndarray) -> np.ndarray:
    t_s, v_s = _dedup_sort(t_src, arr)
    if np.issubdtype(t_s.dtype, np.integer) and np.issubdtype(np.asarray(t_query).dtype, np.integer):
        origin = t_s[0]
        tq = (np.asarray(t_query, dtype=np.int64) - origin).astype(np.float64)
        ts = (t_s.astype(np.int64) - origin).astype(np.float64)
    else:
        tq = np.asarray(t_query, dtype=np.float64)
        ts = np.asarray(t_s, dtype=np.float64)
    if v_s.ndim == 1:
        return np.interp(tq, ts, v_s)
    return np.stack([np.interp(tq, ts, v_s[:, i]) for i in range(v_s.shape[1])], axis=-1)


def _topic_timestamps_us(topic: Any, *, relative_field: str | None = None) -> np.ndarray:
    """Return measurement timestamps in integer microseconds, preferring ``timestamp_sample`` when valid."""
    ts_pub = np.asarray(topic.data["timestamp"], dtype=np.int64)
    if relative_field is not None and relative_field in topic.data:
        rel = np.asarray(topic.data[relative_field], dtype=np.int64)
        # PX4 uses 2147483647 (signed 32-bit max) to mark missing relative sensor updates.
        valid_rel = (rel != 2_147_483_647) & (np.abs(rel) < 10_000_000)
        return np.where(valid_rel, ts_pub + rel, ts_pub)
    if "timestamp_sample" in topic.data:
        ts_sample = np.asarray(topic.data["timestamp_sample"], dtype=np.int64)
        valid_sample = (ts_sample > 0) & (np.abs(ts_pub - ts_sample) < 10_000_000)
        return np.where(valid_sample, ts_sample, ts_pub)
    return ts_pub


def _brackets_all_valid(
    t_query: np.ndarray, t_src: np.ndarray, ok_bool: np.ndarray, max_gap: float | int
) -> np.ndarray:
    """Return True for query timestamps whose bracketing native samples in ``t_src`` are valid and within ``max_gap``."""
    if t_src.size < 2 or t_query.size == 0:
        return np.zeros(t_query.shape, dtype=bool)
    inside = (t_query >= t_src[0]) & (t_query <= t_src[-1])
    i_lo = np.clip(np.searchsorted(t_src, t_query, side="right") - 1, 0, t_src.size - 1)
    i_hi = np.clip(np.searchsorted(t_src, t_query, side="left"), 0, t_src.size - 1)
    ok = np.asarray(ok_bool, dtype=bool)
    return inside & ((t_src[i_hi] - t_src[i_lo]) <= max_gap) & ok[i_lo] & ok[i_hi]


def _sample_zoh(
    t_query: np.ndarray,
    t_src: np.ndarray,
    arr: np.ndarray,
    *,
    fill_before: Any = None,
) -> np.ndarray:
    """Sample ``arr`` causally with zero-order hold at query timestamps ``t_query``."""
    t_s, v_s = _dedup_sort(t_src, arr)
    idx = np.searchsorted(t_s, t_query, side="right") - 1
    clamped = np.clip(idx, 0, t_s.size - 1)
    out = v_s[clamped].copy()
    if fill_before is not None:
        before = idx < 0
        if np.any(before):
            out[before] = fill_before
    return out


def thrust_to_normalized_pwm(thrust_cmd: np.ndarray, thr_mdl_fac: float) -> np.ndarray:
    """Invert PX4's ``THR_MDL_FAC`` curve from ``actuator_motors`` to normalized ESC input."""
    clipped = np.clip(np.asarray(thrust_cmd, dtype=np.float64), 0.0, 1.0)
    a = float(thr_mdl_fac)
    if a <= 1e-6:
        return clipped
    b = 1.0 - a
    return (-b + np.sqrt(np.maximum(b * b + 4.0 * a * clipped, 0.0))) / (2.0 * a)


def steady_state_rpm_from_command(
    u_norm: np.ndarray,
    bus_voltage_v: np.ndarray | float,
    spec: VehicleSpec,
    rho_kg_m3: float = RHO_STD_KG_M3,
) -> np.ndarray:
    """Solve per-rotor steady-state motor and propeller torque balance in Revolutions Per Minute (RPM).

    When ``u_norm`` has trailing axis length ``spec.rotor_count``, evaluates each rotor using its own
    authored :class:`~nexus_uav._src.sim2real.config.RotorSpec` motor, ESC, and propeller constants
    (matching :func:`~nexus_uav._src.vehicle.rotors.rotor_speeds`). Scalar or non-rotor-width inputs
    use the vehicle's mean propulsion parameters.
    """
    u_arr = np.clip(np.asarray(u_norm, dtype=np.float64), 0.0, 1.0)
    v_bus = np.maximum(np.asarray(bus_voltage_v, dtype=np.float64), 0.0)
    density_scale = float(rho_kg_m3) / RHO_STD_KG_M3
    k = spec.rotor_count
    per_rotor = u_arr.ndim >= 1 and u_arr.shape[-1] == k

    if per_rotor:
        if v_bus.ndim > 0 and v_bus.ndim == u_arr.ndim - 1 and v_bus.shape == u_arr.shape[:-1]:
            v_bus = v_bus[..., None]
        rotors = spec.rotors
        idle = np.asarray([r.idle_duty for r in rotors], dtype=np.float64)
        max_d = np.asarray([r.max_duty for r in rotors], dtype=np.float64)
        nom_v = np.asarray([r.nominal_voltage_v for r in rotors], dtype=np.float64)
        is_vc = np.asarray([r.throttle_mode == "voltage_compensated" for r in rotors], dtype=bool)
        kv = np.asarray([r.kv_rpm_per_v for r in rotors], dtype=np.float64)
        res = np.asarray([r.resistance_ohm for r in rotors], dtype=np.float64)
        ct_rho = np.asarray([r.ct for r in rotors], dtype=np.float64) * density_scale
        cd = np.asarray([r.cd for r in rotors], dtype=np.float64)
        i_lim = np.asarray([r.current_limit_a for r in rotors], dtype=np.float64)

        duty = idle + (max_d - idle) * u_arr
        v_term = np.where(is_vc, np.minimum(duty * nom_v, v_bus), duty * v_bus)
        ke = RPM_PER_RAD_S / kv
        quad_a = cd * ct_rho
        quad_b = (ke * ke / res) / RPM_PER_RAD_S
        quad_c = -(ke / res) * v_term
        no_load = (v_term / ke) * RPM_PER_RAD_S
        safe_a = np.where(quad_a > 0.0, quad_a, 1.0)
        disc = np.maximum(quad_b * quad_b - 4.0 * safe_a * quad_c, 0.0)
        rpm_loaded = (-quad_b + np.sqrt(disc)) / (2.0 * safe_a)
        rpm = np.where(quad_a > 0.0, rpm_loaded, no_load)
        has_lim = np.isfinite(i_lim) & (i_lim > 0.0) & (quad_a > 0.0)
        rpm_lim = np.where(has_lim, np.sqrt(np.maximum(ke * i_lim / safe_a, 0.0)), np.inf)
        return np.minimum(rpm, rpm_lim)

    duty = spec.idle_duty + (spec.max_duty - spec.idle_duty) * u_arr
    if spec.throttle_mode == "voltage_compensated":
        v_term = np.minimum(duty * spec.nominal_bus_voltage_v, v_bus)
    else:
        v_term = duty * v_bus
    ke = RPM_PER_RAD_S / spec.kv_rpm_per_v
    ct_rho = spec.ct0 * density_scale
    quad_a = spec.cd0 * ct_rho
    if quad_a <= 0.0:
        return (v_term / ke) * RPM_PER_RAD_S
    quad_b = (ke * ke / spec.resistance_ohm) / RPM_PER_RAD_S
    quad_c = -(ke / spec.resistance_ohm) * v_term
    disc = np.maximum(quad_b * quad_b - 4.0 * quad_a * quad_c, 0.0)
    rpm = (-quad_b + np.sqrt(disc)) / (2.0 * quad_a)
    if math.isfinite(spec.current_limit_a) and spec.current_limit_a > 0.0:
        rpm_lim = math.sqrt(ke * spec.current_limit_a / quad_a)
        rpm = np.minimum(rpm, rpm_lim)
    return rpm


_PWM_BANK_MULTI_ID: dict[str, int] = {"PWM_MAIN": 0, "PWM_AUX": 1}


def _resolve_esc_channel_indices(esc: Any, target_channels: Sequence[int]) -> tuple[int, ...] | None:
    """Resolve ``esc_status`` array slot indices for ``target_channels`` (0-based logical PX4 motors).

    Honors ``esc[i].actuator_function`` (values ``101..112`` map to logical motors ``0..11``) when
    logged on any slot, falling back to direct slot indexing when ``actuator_function`` is missing or
    unset. Returns ``None`` when any requested logical channel is missing or ambiguously mapped.
    """
    if esc is None or not target_channels:
        return None
    active_limit: int | None = None
    if "esc_count" in esc.data:
        counts = np.asarray(esc.data["esc_count"], dtype=np.float64)
        pos_counts = counts[np.isfinite(counts) & (counts > 0)]
        if pos_counts.size == 0:
            return None
        active_limit = round(float(np.max(pos_counts)))
    present: list[int] = []
    idx = 0
    while f"esc[{idx}].esc_rpm" in esc.data:
        present.append(idx)
        idx += 1
    if not present:
        return None

    motor_to_slots: dict[int, list[int]] = {}
    saw_motor_func = False
    for slot in present:
        fn_key = f"esc[{slot}].actuator_function"
        if fn_key not in esc.data:
            continue
        fns = np.asarray(esc.data[fn_key], dtype=np.int64)
        valid_fns = np.unique(fns[(fns >= 101) & (fns <= 112)])
        if valid_fns.size == 0:
            continue
        saw_motor_func = True
        if valid_fns.size > 1:
            return None
        motor_to_slots.setdefault(int(valid_fns[0]) - 101, []).append(slot)

    if saw_motor_func:
        out: list[int] = []
        for ch in target_channels:
            slots = motor_to_slots.get(int(ch), ())
            if len(slots) != 1:
                return None
            out.append(slots[0])
        return tuple(out)

    present_set = {s for s in present if active_limit is None or s < active_limit}
    if all(int(ch) in present_set for ch in target_channels):
        return tuple(int(ch) for ch in target_channels)
    return None


def _pwm_spec_for_channels(
    config: FlightConfig,
    target_channels: Sequence[int],
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]] | None:
    """Resolve physical PWM output indices and ``(min, max)`` bounds for ``target_channels``."""
    if not target_channels or config.pwm_mapping_ambiguous:
        return None
    if config.pwm_motor_map:
        by_motor = {m: (phys, mn, mx) for m, phys, mn, mx in config.pwm_motor_map}
        if not all(int(ch) in by_motor for ch in target_channels):
            return None
        indices = tuple(by_motor[int(ch)][0] for ch in target_channels)
        mins = tuple(by_motor[int(ch)][1] for ch in target_channels)
        maxs = tuple(by_motor[int(ch)][2] for ch in target_channels)
        return indices, mins, maxs
    if not config.pwm_output_indices:
        return None
    if all(0 <= int(ch) < len(config.pwm_output_indices) for ch in target_channels):
        indices = tuple(config.pwm_output_indices[int(ch)] for ch in target_channels)
        fb_min = config.pwm_min_us[0] if config.pwm_min_us else 1000.0
        fb_max = config.pwm_max_us[0] if config.pwm_max_us else 2000.0
        mins = tuple(
            config.pwm_min_us[int(ch)] if int(ch) < len(config.pwm_min_us) else fb_min for ch in target_channels
        )
        maxs = tuple(
            config.pwm_max_us[int(ch)] if int(ch) < len(config.pwm_max_us) else fb_max for ch in target_channels
        )
        return indices, mins, maxs
    return None


def select_actuator_outputs_topic(
    ulog: Any,
    rotor_count: int,
    *,
    pwm_min_us: tuple[float, ...] | None = None,
    pwm_max_us: tuple[float, ...] | None = None,
    output_indices: tuple[int, ...] | None = None,
    pwm_source: str | None = None,
    allow_static: bool = False,
    allow_ambiguous: bool = True,
) -> Any | None:
    """Select an active ``actuator_outputs`` instance matching the verified PWM bank.

    Enforces ``PWM_MAIN`` -> ``multi_id == 0`` and ``PWM_AUX`` -> ``multi_id == 1`` regardless of
    how many ``actuator_outputs`` instances exist so an auxiliary servo bank never shadows main
    motors. Returns ``None`` when the bank-to-instance mapping doesn't match or is ambiguous with
    ``allow_ambiguous`` set to ``False``.
    """
    if rotor_count <= 0:
        return None
    indices = tuple(range(rotor_count)) if output_indices is None else tuple(output_indices)
    if len(indices) < rotor_count:
        return None
    indices = indices[:rotor_count]
    max_idx = max(indices)

    lo_bound = (min(pwm_min_us) - 300.0) if pwm_min_us else 600.0
    hi_bound = (max(pwm_max_us) + 200.0) if pwm_max_us else 2200.0
    min_active = (min(pwm_min_us) + 5.0) if pwm_min_us else 1005.0

    candidates = [d for d in ulog.data_list if d.name == "actuator_outputs"]
    pwm_range_topics: list[tuple[Any, np.ndarray]] = []
    for topic in candidates:
        ts = np.asarray(topic.data.get("timestamp", ()), dtype=np.float64)
        if ts.size < 2 or not all(f"output[{idx}]" in topic.data for idx in indices):
            continue
        if "noutputs" in topic.data:
            nout = np.asarray(topic.data["noutputs"], dtype=np.float64)
            if np.all(np.isfinite(nout)) and float(np.max(nout)) <= max_idx:
                continue
        outs = np.stack(
            [np.asarray(topic.data[f"output[{idx}]"], dtype=np.float64) for idx in indices],
            axis=-1,
        )
        finite = np.all(np.isfinite(outs), axis=-1)
        if int(np.count_nonzero(finite)) < 2:
            continue
        valid_outs = outs[finite]
        in_range = np.all((valid_outs >= lo_bound) & (valid_outs <= hi_bound), axis=-1)
        if float(np.mean(in_range)) < 0.8:
            continue
        pwm_range_topics.append((topic, valid_outs[in_range]))

    if not pwm_range_topics:
        return None

    expected_id = _PWM_BANK_MULTI_ID.get(pwm_source or "")
    if expected_id is not None:
        matched_bank = [(t, r) for t, r in pwm_range_topics if getattr(t, "multi_id", 0) == expected_id]
        if not matched_bank:
            return None
        pwm_range_topics = matched_bank
    elif len(candidates) > 1 and not allow_ambiguous:
        return None

    best = None
    best_score = (-1, -1.0, -1)
    for topic, ranged in pwm_range_topics:
        per_ch_span = np.ptp(ranged, axis=0)
        active_channels = int(np.count_nonzero(per_ch_span > 5.0))
        above_idle = bool(np.all(np.max(ranged, axis=0) >= min_active))
        if not above_idle:
            continue
        if active_channels == 0:
            if not allow_static:
                continue
            in_motor_band = bool(
                pwm_min_us is not None
                and pwm_max_us is not None
                and np.all(ranged >= np.asarray(pwm_min_us[:rotor_count]) + 5.0)
                and np.all(ranged <= np.asarray(pwm_max_us[:rotor_count]) + 1.0)
            )
            if not in_motor_band:
                continue
        elif active_channels < rotor_count:
            continue
        score = (active_channels, float(np.median(per_ch_span)), ranged.shape[0])
        if score > best_score:
            best_score = score
            best = topic
    return best


def _extract_actuator_motors_us(
    ulog: Any,
    config: FlightConfig,
    *,
    channels: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Extract normalized commands from ``actuator_motors`` for ``channels`` with native microsecond timestamps."""
    target = tuple(range(config.rotor_count)) if channels is None else tuple(int(c) for c in channels)
    if not target:
        return None
    am = _topic_by_name(ulog, "actuator_motors")
    if am is None or "timestamp" not in am.data or not all(f"control[{ch}]" in am.data for ch in target):
        return None
    t_am_us = np.asarray(am.data["timestamp"], dtype=np.int64)
    if t_am_us.size < 2:
        return None
    raw = np.stack([np.asarray(am.data[f"control[{ch}]"], dtype=np.float64) for ch in target], axis=-1)
    finite = np.all(np.isfinite(raw), axis=-1)
    if int(np.count_nonzero(finite)) < 2:
        return None
    u_norm = np.where(np.isfinite(raw), thrust_to_normalized_pwm(np.nan_to_num(raw), config.thr_mdl_fac), np.nan)
    t_s, u_s = _dedup_sort(t_am_us, u_norm)
    valid_u = u_s[np.all(np.isfinite(u_s), axis=-1)]
    is_active = bool(valid_u.size > 0 and int(np.count_nonzero(np.ptp(valid_u, axis=0) > 1e-3)) == len(target))
    return t_s, u_s, is_active


def _extract_actuator_outputs_us(
    ao: Any,
    indices: Sequence[int],
    pwm_min_us: Sequence[float],
    pwm_max_us: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    t_ao_us = np.asarray(ao.data["timestamp"], dtype=np.int64)
    raw = np.stack([np.asarray(ao.data[f"output[{idx}]"], dtype=np.float64) for idx in indices], axis=-1)
    p_min = np.asarray(pwm_min_us, dtype=np.float64)
    p_max = np.asarray(pwm_max_us, dtype=np.float64)
    denom = np.maximum(p_max - p_min, 1.0)
    u_norm = np.where(np.isfinite(raw), np.clip((raw - p_min) / denom, 0.0, 1.0), np.nan)
    return _dedup_sort(t_ao_us, u_norm)


def extract_command_trace_us(
    ulog: Any,
    config: FlightConfig,
    *,
    channels: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Extract normalized ``[0, 1]`` logical-motor ESC commands with native ``int64`` microsecond timestamps.

    Gathers the exact logical motor indices in ``channels`` (defaulting to ``0..config.rotor_count - 1``).
    Uses ``actuator_outputs`` mapped through verified PX4 ``PWM_*_FUNC`` motor assignments when bound
    unambiguously to a PWM bank; otherwise prefers ``actuator_motors`` (always in logical motor order)
    before falling back to unmapped ``actuator_outputs`` when no conflicting function assignments exist.
    """
    target = tuple(range(config.rotor_count)) if channels is None else tuple(int(c) for c in channels)
    k = len(target)
    if k <= 0:
        return None
    am = _extract_actuator_motors_us(ulog, config, channels=target)
    pwm_spec = _pwm_spec_for_channels(config, target)
    has_am = am is not None

    if config.pwm_mapping_verified and pwm_spec is not None:
        indices, p_min, p_max = pwm_spec
        ao_active = select_actuator_outputs_topic(
            ulog,
            k,
            pwm_min_us=p_min,
            pwm_max_us=p_max,
            output_indices=indices,
            pwm_source=config.pwm_source,
            allow_static=False,
            allow_ambiguous=not has_am,
        )
        if ao_active is not None:
            t_s, u_s = _extract_actuator_outputs_us(ao_active, indices, p_min, p_max)
            return t_s, u_s, "actuator_outputs"

        if am is not None and am[2]:
            return am[0], am[1], "actuator_motors"

        ao_static = select_actuator_outputs_topic(
            ulog,
            k,
            pwm_min_us=p_min,
            pwm_max_us=p_max,
            output_indices=indices,
            pwm_source=config.pwm_source,
            allow_static=True,
            allow_ambiguous=not has_am,
        )
        if ao_static is not None:
            t_s, u_s = _extract_actuator_outputs_us(ao_static, indices, p_min, p_max)
            return t_s, u_s, "actuator_outputs"

        if am is not None:
            return am[0], am[1], "actuator_motors"
        return None

    # Without an unambiguous PWM_*_FUNC mapping, prefer logical-order actuator_motors over physical PWM channels.
    if am is not None and am[2]:
        return am[0], am[1], "actuator_motors"
    if am is not None:
        return am[0], am[1], "actuator_motors"

    if pwm_spec is not None:
        indices, p_min, p_max = pwm_spec
        ao_active = select_actuator_outputs_topic(
            ulog,
            k,
            pwm_min_us=p_min,
            pwm_max_us=p_max,
            output_indices=indices,
            pwm_source=config.pwm_source,
            allow_static=False,
            allow_ambiguous=True,
        )
        if ao_active is not None:
            t_s, u_s = _extract_actuator_outputs_us(ao_active, indices, p_min, p_max)
            return t_s, u_s, "actuator_outputs"
        ao_static = select_actuator_outputs_topic(
            ulog,
            k,
            pwm_min_us=p_min,
            pwm_max_us=p_max,
            output_indices=indices,
            pwm_source=config.pwm_source,
            allow_static=True,
            allow_ambiguous=True,
        )
        if ao_static is not None:
            t_s, u_s = _extract_actuator_outputs_us(ao_static, indices, p_min, p_max)
            return t_s, u_s, "actuator_outputs"
    return None


def extract_command_trace(
    ulog: Any,
    config: FlightConfig,
    *,
    channels: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Extract normalized ``[0, 1]`` per-rotor ESC commands and timestamps in seconds."""
    res = extract_command_trace_us(ulog, config, channels=channels)
    if res is None:
        return None
    return res[0].astype(np.float64) * 1e-6, res[1], res[2]


def _estimate_command_to_rpm_lag(
    t_cmd: np.ndarray,
    u_cmd: np.ndarray,
    t_esc: np.ndarray,
    rpm: np.ndarray,
    min_rpm: float,
    *,
    sample_mask: np.ndarray | None = None,
    grid_hz: float = 100.0,
    max_lag_s: float = 0.4,
) -> tuple[float | None, float | None]:
    """Estimate positive command-to-RPM lag via normalized cross-correlation over flying segments."""
    if t_cmd.size < 10 or t_esc.size < 10:
        return None, None
    rpm_abs = np.abs(rpm)
    rpm_mean_raw = np.mean(rpm_abs, axis=-1)
    flying_raw = (np.min(rpm_abs, axis=-1) > min_rpm) & np.isfinite(rpm_mean_raw)
    if sample_mask is not None:
        flying_raw &= np.asarray(sample_mask, dtype=bool)
    t_esc_s, packed = _dedup_sort(t_esc, np.column_stack([rpm_mean_raw, flying_raw.astype(np.float64)]))
    rpm_mean = packed[:, 0]
    flying = packed[:, 1] > 0.5
    if np.count_nonzero(flying) < 10:
        return None, None

    idx = np.flatnonzero(flying)
    breaks = np.flatnonzero((np.diff(idx) > 1) | (np.diff(t_esc_s[idx]) > 0.75)) + 1
    segments = np.split(idx, breaks)
    dt = 1.0 / grid_hz
    max_lag = round(max_lag_s * grid_hz)
    lags = np.arange(-max_lag, max_lag + 1)

    t_cmd_s, u_cmd_s = _dedup_sort(t_cmd, np.mean(u_cmd, axis=-1))
    cmd_ok = np.isfinite(u_cmd_s)
    if np.count_nonzero(cmd_ok) < 10:
        return None, None
    max_cmd_gap_s = 0.5

    num = np.zeros(len(lags), dtype=np.float64)
    den_u = np.zeros(len(lags), dtype=np.float64)
    den_r = np.zeros(len(lags), dtype=np.float64)
    for seg in segments:
        t0 = max(float(t_esc_s[seg[0]]), float(t_cmd_s[0]))
        t1 = min(float(t_esc_s[seg[-1]]), float(t_cmd_s[-1]))
        if t1 - t0 < 2.5:
            continue
        t_full = np.arange(t0, t1, dt)
        if t_full.size <= 2 * max_lag + 10:
            continue
        cov_cmd = _brackets_all_valid(t_full, t_cmd_s, cmd_ok, max_cmd_gap_s)
        valid_grid_idx = np.flatnonzero(cov_cmd)
        if valid_grid_idx.size <= 2 * max_lag + 10:
            continue
        sub_breaks = np.flatnonzero(np.diff(valid_grid_idx) > 1) + 1
        for sub_idx in np.split(valid_grid_idx, sub_breaks):
            if sub_idx.size <= 2 * max_lag + 10 or (sub_idx.size * dt) < 2.5:
                continue
            t_grid = t_full[sub_idx]
            u_safe = np.where(cmd_ok, u_cmd_s, 0.0)
            u_g = np.interp(t_grid, t_cmd_s, u_safe)
            r_g = np.interp(t_grid, t_esc_s[seg], rpm_mean[seg])
            n_overlap = t_grid.size - 2 * max_lag
            u_ref = u_g[max_lag : max_lag + n_overlap]
            u_ref_z = u_ref - float(np.mean(u_ref))
            if float(np.std(u_ref_z)) < 1e-4 or float(np.std(r_g)) < 5.0:
                continue
            u_energy = float(np.dot(u_ref_z, u_ref_z))
            for li, lag in enumerate(lags):
                r_shift = r_g[max_lag + lag : max_lag + lag + n_overlap]
                r_shift_z = r_shift - float(np.mean(r_shift))
                r_energy = float(np.dot(r_shift_z, r_shift_z))
                if r_energy <= 1e-9:
                    continue
                num[li] += float(np.dot(u_ref_z, r_shift_z))
                den_u[li] += u_energy
                den_r[li] += r_energy

    denom = np.sqrt(den_u * den_r)
    valid_corr = denom > 1e-9
    if not np.any(valid_corr):
        return None, None
    corr = np.full(len(lags), -np.inf, dtype=np.float64)
    corr[valid_corr] = np.clip(num[valid_corr] / denom[valid_corr], -1.0, 1.0)
    peak = int(np.argmax(corr))
    lag_steps = float(lags[peak])
    if 0 < peak < len(corr) - 1 and valid_corr[peak - 1] and valid_corr[peak + 1]:
        y0, y1, y2 = float(corr[peak - 1]), float(corr[peak]), float(corr[peak + 1])
        curv = y0 - 2.0 * y1 + y2
        if curv < -1e-12:
            lag_steps += 0.5 * (y0 - y2) / curv
    return round(lag_steps * dt, 4), round(float(corr[peak]), 4)


def _compute_ground_z(lp: Any, ld: Any | None) -> float:
    """Estimate local North East Down (NED) ground Z reference from landed samples or initial position."""
    z_ned = np.asarray(lp.data["z"], dtype=np.float64)
    finite_z = z_ned[np.isfinite(z_ned)]
    if finite_z.size == 0:
        return 0.0
    if ld is not None and "landed" in ld.data and len(ld.data["timestamp"]) >= 2:
        t_lp = _topic_timestamps_us(lp).astype(np.float64) * 1e-6
        t_ld = np.asarray(ld.data["timestamp"], dtype=np.float64) * 1e-6
        landed = _sample_zoh(t_lp, t_ld, np.asarray(ld.data["landed"], dtype=np.int64)) > 0
        on_ground = landed & np.isfinite(z_ned)
        if np.any(on_ground):
            return float(np.median(z_ned[on_ground]))
    return float(finite_z[0]) if float(finite_z[0]) > 0.0 else 0.0


def _airborne_valid_mask_at(
    t_query: np.ndarray,
    lp: Any,
    ld: Any | None,
    vs: Any | None,
    z_ground: float,
    min_alt_m: float,
    max_kinematic_gap_s: float,
) -> np.ndarray:
    """Build a causal discrete airborne and estimator-validity mask requiring continuous local-position coverage."""
    t_lp_raw = _topic_timestamps_us(lp).astype(np.float64) * 1e-6
    t_lp, z_s = _dedup_sort(t_lp_raw, np.asarray(lp.data["z"], dtype=np.float64))
    z_at_q = _interp_cols(t_query, t_lp, z_s)
    ok = (
        _brackets_all_valid(t_query, t_lp, np.isfinite(z_s), max_kinematic_gap_s)
        & np.isfinite(z_at_q)
        & ((z_ground - z_at_q) >= min_alt_m)
    )

    for flag in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"):
        if flag in lp.data:
            _, f_s = _dedup_sort(t_lp_raw, np.asarray(lp.data[flag], dtype=np.int64))
            ok &= _brackets_all_valid(t_query, t_lp, f_s > 0, max_kinematic_gap_s)

    if ld is not None and "landed" in ld.data and len(ld.data["timestamp"]) >= 1:
        t_ld = np.asarray(ld.data["timestamp"], dtype=np.float64) * 1e-6
        ok &= _sample_zoh(t_query, t_ld, np.asarray(ld.data["landed"], dtype=np.int64), fill_before=1) == 0
        if "ground_contact" in ld.data:
            ok &= _sample_zoh(t_query, t_ld, np.asarray(ld.data["ground_contact"], dtype=np.int64), fill_before=1) == 0

    if vs is not None and "arming_state" in vs.data and len(vs.data["timestamp"]) >= 1:
        t_vs = np.asarray(vs.data["timestamp"], dtype=np.float64) * 1e-6
        ok &= _sample_zoh(t_query, t_vs, np.asarray(vs.data["arming_state"], dtype=np.int64), fill_before=0) == 2

    return ok


def estimate_hover(
    ulog_or_path: Any,
    *,
    config: FlightConfig | None = None,
    spec: VehicleSpec | None = None,
    gate: HoverGateConfig = DEFAULT_HOVER_GATE,
) -> HoverEstimate:
    """Estimate air-density-corrected mass, CG offset, power consistency, and motor lag from hover."""
    ulog, path_label = _ensure_ulog(ulog_or_path)
    cfg = recover_flight_config(ulog, log_path=path_label) if config is None else config
    target_channels = spec.rotor_channels if spec is not None else tuple(range(cfg.rotor_count))
    k = len(target_channels)
    base_mass = None if spec is None else spec.base_mass_kg

    lp = _topic_by_name(ulog, "vehicle_local_position")
    av = _topic_by_name(ulog, "vehicle_angular_velocity")
    esc = _topic_by_name(ulog, "esc_status")
    ht = _topic_by_name(ulog, "hover_thrust_estimate")
    ld = _topic_by_name(ulog, "vehicle_land_detected")
    vs = _topic_by_name(ulog, "vehicle_status")

    max_alt = 0.0
    max_vxy = 0.0
    max_vz = 0.0
    z_ground = 0.0
    has_lp_vel = lp is not None and all(f in lp.data for f in ("z", "vx", "vy", "vz"))
    if lp is not None and "z" in lp.data:
        z_ned = np.asarray(lp.data["z"], dtype=np.float64)
        finite_z = z_ned[np.isfinite(z_ned)]
        if finite_z.size > 0:
            z_ground = _compute_ground_z(lp, ld)
            max_alt = float(np.max(z_ground - finite_z))
    if has_lp_vel:
        vx = np.asarray(lp.data["vx"], dtype=np.float64)
        vy = np.asarray(lp.data["vy"], dtype=np.float64)
        vz = np.asarray(lp.data["vz"], dtype=np.float64)
        vxy_all = np.hypot(vx, vy)
        finite_vxy = vxy_all[np.isfinite(vxy_all)]
        if finite_vxy.size > 0:
            max_vxy = float(np.max(finite_vxy))
        finite_vz = np.abs(vz[np.isfinite(vz)])
        if finite_vz.size > 0:
            max_vz = float(np.max(finite_vz))

    cmd_trace = extract_command_trace(ulog, cfg, channels=target_channels)
    esc_slots = _resolve_esc_channel_indices(esc, target_channels) if k > 0 else None
    has_esc = esc_slots is not None
    has_av = av is not None and all(f"xyz[{i}]" in av.data for i in range(3))
    if not has_esc or not has_lp_vel or not has_av:
        anomalies = []
        if not has_esc:
            anomalies.append("missing_esc_status")
        if not has_lp_vel or not has_av:
            anomalies.append("missing_kinematics")
        if max_alt < gate.min_free_flight_altitude_m:
            anomalies.append("low_max_altitude")
        is_free = has_lp_vel and has_av and max_alt >= gate.min_free_flight_altitude_m
        return HoverEstimate(
            sample_count=0,
            rho_kg_m3=cfg.rho_kg_m3,
            rho_source=cfg.rho_source,
            mass_kg=None,
            mass_iqr_kg=None,
            mass_uncorrected_kg=None,
            base_mass_kg=base_mass,
            payload_mass_kg=None,
            hover_thrust_estimate_median=None,
            hover_thrust_implied_mass_kg=None,
            cg_offset_frd_m=None,
            per_rotor_rpm_median=None,
            per_rotor_power_mech_w=None,
            per_rotor_power_elec_w=None,
            per_rotor_power_ratio=None,
            per_rotor_duty_power_ratio=None,
            battery_power_efficiency=None,
            power_ratio_imbalance=None,
            command_to_rpm_lag_s=None,
            command_to_rpm_corr=None,
            max_altitude_m=round(max_alt, 3),
            max_speed_xy_m_s=round(max_vxy, 3),
            max_speed_z_m_s=round(max_vz, 3),
            is_free_flight=is_free,
            anomalies=tuple(anomalies),
        )

    assert esc is not None and esc_slots is not None
    t_esc = np.asarray(esc.data["timestamp"], dtype=np.float64) * 1e-6
    rpm = np.abs(
        np.stack([np.asarray(esc.data[f"esc[{slot}].esc_rpm"], dtype=np.float64) for slot in esc_slots], axis=-1)
    )
    t_esc, rpm = _dedup_sort(t_esc, rpm)

    has_esc_vi = all(
        f"esc[{slot}].esc_voltage" in esc.data and f"esc[{slot}].esc_current" in esc.data for slot in esc_slots
    )
    if has_esc_vi:
        t_raw = np.asarray(esc.data["timestamp"], dtype=np.float64) * 1e-6
        volts = np.stack(
            [np.asarray(esc.data[f"esc[{slot}].esc_voltage"], dtype=np.float64) for slot in esc_slots], axis=-1
        )
        currs = np.stack(
            [np.asarray(esc.data[f"esc[{slot}].esc_current"], dtype=np.float64) for slot in esc_slots], axis=-1
        )
        _, volts = _dedup_sort(t_raw, volts)
        _, currs = _dedup_sort(t_raw, currs)
    else:
        volts = np.full_like(rpm, np.nan)
        currs = np.full_like(rpm, np.nan)

    t_lp_raw = _topic_timestamps_us(lp).astype(np.float64) * 1e-6
    vel_lp_raw = np.stack([np.asarray(lp.data[f], dtype=np.float64) for f in ("vx", "vy", "vz")], axis=-1)
    t_lp, vel_lp = _dedup_sort(t_lp_raw, vel_lp_raw)
    vel_at_esc = _interp_cols(t_esc, t_lp, vel_lp)
    vxy_e = np.hypot(vel_at_esc[:, 0], vel_at_esc[:, 1])
    vz_e = np.abs(vel_at_esc[:, 2])

    t_av_raw = _topic_timestamps_us(av).astype(np.float64) * 1e-6
    omega_av_raw = np.stack([np.asarray(av.data[f"xyz[{i}]"], dtype=np.float64) for i in range(3)], axis=-1)
    t_av, omega_av = _dedup_sort(t_av_raw, omega_av_raw)
    omega_at_esc = _interp_cols(t_esc, t_av, omega_av)
    omega_norm = np.linalg.norm(omega_at_esc, axis=-1)

    kin_covered = _brackets_all_valid(
        t_esc, t_lp, np.all(np.isfinite(vel_lp), axis=-1), gate.max_kinematic_gap_s
    ) & _brackets_all_valid(t_esc, t_av, np.all(np.isfinite(omega_av), axis=-1), gate.max_kinematic_gap_s)
    steady_mask = (
        kin_covered
        & np.all(np.isfinite(rpm), axis=-1)
        & np.isfinite(vxy_e)
        & np.isfinite(vz_e)
        & np.isfinite(omega_norm)
        & (vxy_e < gate.max_vxy_m_s)
        & (vz_e < gate.max_vz_m_s)
        & (omega_norm < gate.max_omega_rad_s)
        & (np.min(rpm, axis=-1) > gate.min_rpm)
    )
    airborne_mask = (
        _airborne_valid_mask_at(t_esc, lp, ld, vs, z_ground, gate.min_hover_altitude_m, gate.max_kinematic_gap_s)
        & kin_covered
    )
    hover_mask = steady_mask & airborne_mask

    lag_s, lag_corr = (None, None)
    if cmd_trace is not None:
        airborne_spinning = airborne_mask & (np.min(rpm, axis=-1) > gate.min_rpm)
        lag_mask = airborne_mask if int(np.count_nonzero(airborne_spinning)) >= 10 else None
        lag_s, lag_corr = _estimate_command_to_rpm_lag(
            cmd_trace[0],
            cmd_trace[1],
            t_esc,
            rpm,
            gate.min_rpm,
            sample_mask=lag_mask,
        )

    n_hover = int(np.count_nonzero(hover_mask))
    if n_hover == 0:
        has_airborne_flight = bool(
            max_alt >= gate.min_free_flight_altitude_m
            and np.any(airborne_mask & np.all(np.isfinite(rpm), axis=-1) & (np.min(rpm, axis=-1) > gate.min_rpm))
        )
        anomalies: list[str] = ["no_hover_samples"]
        if max_alt < gate.min_free_flight_altitude_m:
            anomalies.append("low_max_altitude")
        if has_airborne_flight:
            return HoverEstimate(
                sample_count=0,
                rho_kg_m3=cfg.rho_kg_m3,
                rho_source=cfg.rho_source,
                mass_kg=None,
                mass_iqr_kg=None,
                mass_uncorrected_kg=None,
                base_mass_kg=base_mass,
                payload_mass_kg=None,
                hover_thrust_estimate_median=None,
                hover_thrust_implied_mass_kg=None,
                cg_offset_frd_m=None,
                per_rotor_rpm_median=None,
                per_rotor_power_mech_w=None,
                per_rotor_power_elec_w=None,
                per_rotor_power_ratio=None,
                per_rotor_duty_power_ratio=None,
                battery_power_efficiency=None,
                power_ratio_imbalance=None,
                command_to_rpm_lag_s=lag_s,
                command_to_rpm_corr=lag_corr,
                max_altitude_m=round(max_alt, 3),
                max_speed_xy_m_s=round(max_vxy, 3),
                max_speed_z_m_s=round(max_vz, 3),
                is_free_flight=True,
                anomalies=tuple(anomalies),
                bench_thrust_mass_equiv_kg=None,
            )

        bench_mass_equiv: float | None = None
        p_elec_med_bench: tuple[float, ...] | None = None
        ratio_med_bench: tuple[float, ...] | None = None
        imbalance_bench: float | None = None
        rpm_med_bench: tuple[float, ...] | None = None
        if spec is not None and np.any(steady_mask):
            rpm_b = rpm[steady_mask]
            rpm_med_bench = tuple(round(float(x), 1) for x in np.median(rpm_b, axis=0))
            density_scale = cfg.rho_kg_m3 / RHO_STD_KG_M3
            ct_arr = np.asarray(spec.per_rotor_ct0, dtype=np.float64)[None, :]
            cd_arr = np.asarray(spec.per_rotor_cd0, dtype=np.float64)[None, :]
            cant_arr = np.asarray(spec.rotor_cant_cos, dtype=np.float64)[None, :]
            thrust_b = density_scale * ct_arr * (rpm_b * rpm_b)
            mass_b = np.sum(thrust_b * cant_arr, axis=-1) / GRAVITY_M_S2
            bench_mass_equiv = round(float(np.median(mass_b)), 4)
            mass_b_iqr = float(np.percentile(mass_b, 75) - np.percentile(mass_b, 25))
            if bench_mass_equiv < gate.min_mass_fraction_of_base * spec.base_mass_kg:
                anomalies.append("mass_below_base_airframe")
            if mass_b_iqr > gate.max_mass_iqr_kg:
                anomalies.append("high_hover_mass_spread")
            p_mech_b = cd_arr * thrust_b * (rpm_b / RPM_PER_RAD_S)
            min_p_elec = 0.1 if spec.nominal_bus_voltage_v < 8.0 else 1.0
            if has_esc_vi:
                p_elec_b = volts[steady_mask] * currs[steady_mask]
                valid_pe_b = np.all(np.isfinite(p_elec_b) & (p_elec_b > min_p_elec), axis=-1)
                if np.any(valid_pe_b):
                    p_elec_med_bench = tuple(round(float(x), 2) for x in np.median(p_elec_b[valid_pe_b], axis=0))
                    r_b = np.median(p_mech_b[valid_pe_b] / np.maximum(p_elec_b[valid_pe_b], 1e-3), axis=0)
                    ratio_med_bench = tuple(round(float(x), 4) for x in r_b)
                    if float(np.min(r_b)) < gate.min_power_ratio:
                        anomalies.append("low_power_consistency_ratio")
                    if float(np.min(r_b)) > 1e-6:
                        imbalance_bench = round(float(np.max(r_b) / np.min(r_b) - 1.0), 4)
                        if imbalance_bench > gate.max_power_imbalance:
                            anomalies.append("per_rotor_power_imbalance")
            bat_topics = [d for d in ulog.data_list if d.name == "battery_status"]
            if bat_topics:
                min_bat_v_bench = spec.min_valid_bus_voltage_v
                has_bat_pwr = any(
                    len(bt.data.get("timestamp", ())) >= 2
                    and bt.data["timestamp"][-1] > bt.data["timestamp"][0]
                    and np.any(
                        np.isfinite(bt.data.get("voltage_v", ()))
                        & (np.asarray(bt.data.get("voltage_v", ())) > min_bat_v_bench)
                    )
                    and np.any(
                        np.isfinite(bt.data.get("current_a", ())) & (np.asarray(bt.data.get("current_a", ())) > 0.1)
                    )
                    for bt in bat_topics
                )
                if not has_bat_pwr and float(np.median(np.sum(p_mech_b, axis=-1))) > 50.0:
                    anomalies.append("no_battery_power_telemetry")

        return HoverEstimate(
            sample_count=0,
            rho_kg_m3=cfg.rho_kg_m3,
            rho_source=cfg.rho_source,
            mass_kg=None,
            mass_iqr_kg=None,
            mass_uncorrected_kg=None,
            base_mass_kg=base_mass,
            payload_mass_kg=None,
            hover_thrust_estimate_median=None,
            hover_thrust_implied_mass_kg=None,
            cg_offset_frd_m=None,
            per_rotor_rpm_median=rpm_med_bench,
            per_rotor_power_mech_w=None,
            per_rotor_power_elec_w=p_elec_med_bench,
            per_rotor_power_ratio=ratio_med_bench,
            per_rotor_duty_power_ratio=None,
            battery_power_efficiency=None,
            power_ratio_imbalance=imbalance_bench,
            command_to_rpm_lag_s=lag_s,
            command_to_rpm_corr=lag_corr,
            max_altitude_m=round(max_alt, 3),
            max_speed_xy_m_s=round(max_vxy, 3),
            max_speed_z_m_s=round(max_vz, 3),
            is_free_flight=False,
            anomalies=tuple(anomalies),
            bench_thrust_mass_equiv_kg=bench_mass_equiv,
        )

    rpm_h = rpm[hover_mask]
    rpm_med = tuple(round(float(x), 1) for x in np.median(rpm_h, axis=0))
    ht_med: float | None = None
    if ht is not None and "hover_thrust" in ht.data and len(ht.data["timestamp"]) >= 2:
        t_ht_raw = _topic_timestamps_us(ht).astype(np.float64) * 1e-6
        ht_vals_raw = np.asarray(ht.data["hover_thrust"], dtype=np.float64)
        ht_ok_raw = np.isfinite(ht_vals_raw) & (ht_vals_raw > 0.05) & (ht_vals_raw < 0.95)
        if "valid" in ht.data:
            ht_ok_raw &= np.asarray(ht.data["valid"], dtype=np.int64) > 0
        t_ht, ht_packed = _dedup_sort(t_ht_raw, np.column_stack([ht_vals_raw, ht_ok_raw.astype(np.float64)]))
        ht_vals_s = ht_packed[:, 0]
        ht_ok_s = ht_packed[:, 1] > 0.5
        ht_cov = _brackets_all_valid(t_esc[hover_mask], t_ht, ht_ok_s, 1.5)
        if np.any(ht_cov):
            ht_at_h = _interp_cols(t_esc[hover_mask][ht_cov], t_ht, ht_vals_s)
            if np.all(np.isfinite(ht_at_h)):
                ht_med = float(np.median(ht_at_h))

    p_elec_med: tuple[float, ...] | None = None
    p_elec_valid_mask: np.ndarray | None = None
    p_elec: np.ndarray | None = None
    if has_esc_vi:
        p_elec_raw = volts[hover_mask] * currs[hover_mask]
        min_p_elec_h = 0.1 if (spec is not None and spec.nominal_bus_voltage_v < 8.0) else 1.0
        valid_pe = np.all(np.isfinite(p_elec_raw) & (p_elec_raw > min_p_elec_h), axis=-1)
        if np.any(valid_pe):
            p_elec = p_elec_raw
            p_elec_valid_mask = valid_pe
            p_elec_med = tuple(round(float(x), 2) for x in np.median(p_elec_raw[valid_pe], axis=0))

    if spec is None:
        anomalies = ["low_max_altitude"] if max_alt < gate.min_free_flight_altitude_m else []
        return HoverEstimate(
            sample_count=n_hover,
            rho_kg_m3=cfg.rho_kg_m3,
            rho_source=cfg.rho_source,
            mass_kg=None,
            mass_iqr_kg=None,
            mass_uncorrected_kg=None,
            base_mass_kg=None,
            payload_mass_kg=None,
            hover_thrust_estimate_median=None if ht_med is None else round(ht_med, 4),
            hover_thrust_implied_mass_kg=None,
            cg_offset_frd_m=None,
            per_rotor_rpm_median=rpm_med,
            per_rotor_power_mech_w=None,
            per_rotor_power_elec_w=p_elec_med,
            per_rotor_power_ratio=None,
            per_rotor_duty_power_ratio=None,
            battery_power_efficiency=None,
            power_ratio_imbalance=None,
            command_to_rpm_lag_s=lag_s,
            command_to_rpm_corr=lag_corr,
            max_altitude_m=round(max_alt, 3),
            max_speed_xy_m_s=round(max_vxy, 3),
            max_speed_z_m_s=round(max_vz, 3),
            is_free_flight=not anomalies,
            anomalies=tuple(anomalies),
        )

    density_scale = cfg.rho_kg_m3 / RHO_STD_KG_M3
    ct_arr = np.asarray(spec.per_rotor_ct0, dtype=np.float64)[None, :]
    cd_arr = np.asarray(spec.per_rotor_cd0, dtype=np.float64)[None, :]
    cant_arr = np.asarray(spec.rotor_cant_cos, dtype=np.float64)[None, :]
    thrust_uncorr = ct_arr * (rpm_h * rpm_h)
    thrust_corr = density_scale * thrust_uncorr
    vert_thrust_corr = thrust_corr * cant_arr
    total_thrust = np.sum(vert_thrust_corr, axis=-1)
    mass_series = total_thrust / GRAVITY_M_S2
    mass_uncorr_series = np.sum(thrust_uncorr * cant_arr, axis=-1) / GRAVITY_M_S2

    mass_med = float(np.median(mass_series))
    mass_iqr = float(np.percentile(mass_series, 75) - np.percentile(mass_series, 25))
    mass_uncorr_med = float(np.median(mass_uncorr_series))
    payload_med = mass_med - spec.base_mass_kg

    # Steady-hover CG offset from full 3D rotor moment balance sum((r_i - r_cg) x F_i) = 0 in body Forward Right Down (FRD).
    rotor_pos = np.asarray([r.position_frd_m for r in spec.rotors], dtype=np.float64)
    rotor_tdir = np.asarray([r.thrust_dir_frd for r in spec.rotors], dtype=np.float64)
    non_base_m = spec.non_base_mass_kg
    min_body_m = min(0.05, max(0.1 * spec.base_body_mass_kg, 1e-3))
    eff_body_m = max(mass_med - non_base_m, min_body_m)
    z_cg = (eff_body_m * float(spec.base_com_frd_m[2]) + float(spec.non_base_mass_moment_z_frd_kg_m)) / max(
        eff_body_m + non_base_m, 1e-6
    )
    fx_i = thrust_corr * rotor_tdir[None, :, 0]
    fy_i = thrust_corr * rotor_tdir[None, :, 1]
    fz_i = thrust_corr * rotor_tdir[None, :, 2]
    fz_tot = np.sum(fz_i, axis=-1)
    fz_denom = np.where(np.abs(fz_tot) > 1e-6, fz_tot, -1e-6)
    dz_hub = rotor_pos[:, 2] - z_cg
    cg_x = float(np.median(np.sum(fz_i * rotor_pos[None, :, 0] - fx_i * dz_hub[None, :], axis=-1) / fz_denom))
    cg_y = float(np.median(np.sum(fz_i * rotor_pos[None, :, 1] - fy_i * dz_hub[None, :], axis=-1) / fz_denom))

    ht_implied_mass: float | None = None
    if ht_med is not None:
        u_ht = float(thrust_to_normalized_pwm(np.array([ht_med]), cfg.thr_mdl_fac)[0])
        rpm_ht = steady_state_rpm_from_command(
            np.full((spec.rotor_count,), u_ht, dtype=np.float64),
            np.asarray([r.nominal_voltage_v for r in spec.rotors], dtype=np.float64),
            spec,
            cfg.rho_kg_m3,
        )
        ht_implied_mass = float(np.sum(density_scale * ct_arr[0] * cant_arr[0] * (rpm_ht * rpm_ht)) / GRAVITY_M_S2)

    has_cd_mask = cd_arr[0] > 0.0
    any_has_cd = bool(np.any(has_cd_mask))
    all_have_cd = bool(np.all(has_cd_mask))
    omega_h = rpm_h / RPM_PER_RAD_S
    p_mech = cd_arr * thrust_corr * omega_h
    p_mech_med: tuple[float, ...] | None = (
        tuple(round(float(x), 2) for x in np.median(p_mech, axis=0)) if any_has_cd else None
    )

    ratio_med: tuple[float, ...] | None = None
    duty_ratio_med: tuple[float, ...] | None = None
    imbalance: float | None = None
    low_power_ratio = False
    if any_has_cd and p_elec is not None and p_elec_valid_mask is not None:
        ratios = p_mech[p_elec_valid_mask] / np.maximum(p_elec[p_elec_valid_mask], 1e-3)
        r_med = np.median(ratios, axis=0)
        valid_r_med = r_med[has_cd_mask]
        if valid_r_med.size > 0 and np.all(np.isfinite(valid_r_med)):
            if float(np.min(valid_r_med)) < gate.min_power_ratio:
                low_power_ratio = True
            if valid_r_med.size >= 2 and float(np.min(valid_r_med)) > 1e-6:
                imbalance = round(float(np.max(valid_r_med) / np.min(valid_r_med) - 1.0), 4)
            if all_have_cd:
                ratio_med = tuple(round(float(x), 4) for x in r_med)
        if all_have_cd and cmd_trace is not None and cmd_trace[1].shape[1] >= k:
            u_at_h = _sample_zoh(t_esc[hover_mask], cmd_trace[0], cmd_trace[1][:, :k], fill_before=np.nan)
            valid_du = p_elec_valid_mask & np.all(np.isfinite(u_at_h), axis=-1)
            if np.any(valid_du):
                idle_arr = np.asarray([r.idle_duty for r in spec.rotors], dtype=np.float64)[None, :]
                max_arr = np.asarray([r.max_duty for r in spec.rotors], dtype=np.float64)[None, :]
                duty_h = idle_arr + (max_arr - idle_arr) * np.clip(u_at_h[valid_du], 0.0, 1.0)
                duty_ratios = p_mech[valid_du] / np.maximum(duty_h * p_elec[valid_du], 1e-3)
                dr_med = np.median(duty_ratios, axis=0)
                if np.all(np.isfinite(dr_med)):
                    duty_ratio_med = tuple(round(float(x), 4) for x in dr_med)

    bat_eff: float | None = None
    bat_topics = [d for d in ulog.data_list if d.name == "battery_status"]
    bat_by_id = {bt.multi_id: bt for bt in bat_topics}
    expected_packs = tuple(range(len(spec.battery_rotor_groups))) if spec.battery_rotor_groups else (0,)
    min_bat_v = spec.min_valid_bus_voltage_v
    active_pack_count = 0
    if all_have_cd and bat_topics:
        t_h = t_esc[hover_mask]
        p_bat_tot = np.zeros(n_hover, dtype=np.float64)
        pack_valid = np.ones(n_hover, dtype=bool)
        all_packs_present = True
        for pid in expected_packs:
            bt = bat_by_id.get(pid)
            if bt is None or "voltage_v" not in bt.data or "current_a" not in bt.data:
                all_packs_present = False
                continue
            t_b_raw = np.asarray(bt.data.get("timestamp", ()), dtype=np.float64) * 1e-6
            vb_raw = np.asarray(bt.data["voltage_v"], dtype=np.float64)
            ib_raw = np.asarray(bt.data["current_a"], dtype=np.float64)
            if (
                t_b_raw.size < 2
                or vb_raw.size != t_b_raw.size
                or ib_raw.size != t_b_raw.size
                or t_b_raw[-1] <= t_b_raw[0]
            ):
                all_packs_present = False
                continue
            t_b, vi_b = _dedup_sort(t_b_raw, np.column_stack([vb_raw, ib_raw]))
            vi_ok = np.isfinite(vi_b[:, 0]) & np.isfinite(vi_b[:, 1]) & (vi_b[:, 0] > min_bat_v) & (vi_b[:, 1] > 0.1)
            if not np.any(vi_ok):
                all_packs_present = False
                continue
            active_pack_count += 1
            p_ok = _brackets_all_valid(t_h, t_b, vi_ok, 1.0)
            vb_h = _interp_cols(t_h, t_b, vi_b[:, 0])
            ib_h = _interp_cols(t_h, t_b, vi_b[:, 1])
            p_ok &= np.isfinite(vb_h) & np.isfinite(ib_h) & (vb_h > min_bat_v) & (ib_h > 0.1)
            pack_valid &= p_ok
            p_bat_tot += np.where(p_ok, vb_h * ib_h, 0.0)
        if all_packs_present and np.any(pack_valid):
            p_bat_valid = p_bat_tot[pack_valid]
            min_p_bat = min(20.0, max(1.0, 0.2 * float(np.median(np.sum(p_mech[pack_valid], axis=-1)))))
            if float(np.median(p_bat_valid)) > min_p_bat:
                eff_val = float(np.median(np.sum(p_mech[pack_valid], axis=-1) / np.maximum(p_bat_valid, 1.0)))
                if np.isfinite(eff_val):
                    bat_eff = round(eff_val, 4)

    anomalies = []
    if max_alt < gate.min_free_flight_altitude_m:
        anomalies.append("low_max_altitude")
    if mass_med < gate.min_mass_fraction_of_base * spec.base_mass_kg:
        anomalies.append("mass_below_base_airframe")
    if mass_iqr > gate.max_mass_iqr_kg:
        anomalies.append("high_hover_mass_spread")
    if low_power_ratio:
        anomalies.append("low_power_consistency_ratio")
    if imbalance is not None and imbalance > gate.max_power_imbalance:
        anomalies.append("per_rotor_power_imbalance")
    if all_have_cd and bat_topics and bat_eff is None and float(np.median(np.sum(p_mech, axis=-1))) > 50.0:
        anomalies.append(
            "incomplete_battery_power_telemetry" if active_pack_count > 0 else "no_battery_power_telemetry"
        )

    blocking_flags = {"low_max_altitude", "mass_below_base_airframe", "low_power_consistency_ratio"}
    is_free_flight = not any(flag in blocking_flags for flag in anomalies)

    return HoverEstimate(
        sample_count=n_hover,
        rho_kg_m3=cfg.rho_kg_m3,
        rho_source=cfg.rho_source,
        mass_kg=round(mass_med, 4) if is_free_flight else None,
        mass_iqr_kg=round(mass_iqr, 4) if is_free_flight else None,
        mass_uncorrected_kg=round(mass_uncorr_med, 4) if is_free_flight else None,
        base_mass_kg=spec.base_mass_kg,
        payload_mass_kg=round(payload_med, 4) if is_free_flight else None,
        hover_thrust_estimate_median=None if ht_med is None else round(ht_med, 4),
        hover_thrust_implied_mass_kg=None
        if (ht_implied_mass is None or not is_free_flight)
        else round(ht_implied_mass, 4),
        cg_offset_frd_m=(round(cg_x, 5), round(cg_y, 5)) if is_free_flight else None,
        per_rotor_rpm_median=rpm_med,
        per_rotor_power_mech_w=p_mech_med,
        per_rotor_power_elec_w=p_elec_med,
        per_rotor_power_ratio=ratio_med,
        per_rotor_duty_power_ratio=duty_ratio_med,
        battery_power_efficiency=bat_eff,
        power_ratio_imbalance=imbalance,
        command_to_rpm_lag_s=lag_s,
        command_to_rpm_corr=lag_corr,
        max_altitude_m=round(max_alt, 3),
        max_speed_xy_m_s=round(max_vxy, 3),
        max_speed_z_m_s=round(max_vz, 3),
        is_free_flight=is_free_flight,
        anomalies=tuple(anomalies),
        bench_thrust_mass_equiv_kg=None if is_free_flight else round(mass_med, 4),
    )
