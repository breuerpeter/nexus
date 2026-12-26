"""Stream a Collective Thrust and Body Rates (CTBR) policy to PX4 Offboard mode.

Bridges a Reinforcement Learning (RL) policy trained on ``Nexus-Quad-GoTo-Direct-v0`` (or any
compatible 12-D / 16-D CTBR policy in TorchScript or Open Neural Network Exchange (ONNX) format)
onto PX4 Software In The Loop (SITL) through :meth:`nexus_uav.px4.OffboardClient.set_body_rates`.

Observations come from the single-source :func:`nexus_uav.examples._lib.observation.build_observation`
over an estimator's ``estimate`` signal in world Forward Left Up (FLU) Z-up coordinates, never from
physics ground truth. The action layout matches :func:`nexus_uav.examples._lib.mixer.ctbr_rate_loop`:

- ``action[0]`` in ``[-1, 1]`` maps linearly to ``[0, thrust_to_weight * weight]``, scaled by the
  vehicle's normalized hover thrust fraction into PX4's ``[0, 1]`` collective thrust setpoint.
- ``action[1:4]`` in ``[-1, 1]`` maps to Forward Right Down (FRD) body rates in radians per second
  via ``action[1:4] * omega_max``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav.examples._lib.observation import ACTION_DIM, OBS_DIM, POLICY_OBS_DIM, build_observation

_LOGGER = logging.getLogger("nexus")

DEFAULT_OMEGA_MAX = 6.0  # rad/s, matching QuadcopterNewtonEnvCfg.omega_max
DEFAULT_THRUST_TO_WEIGHT = 1.9  # matching QuadcopterNewtonEnvCfg.thrust_to_weight
DEFAULT_HOVER_THRUST = 0.5  # normalized PX4 hover collective (MPC_THR_HOVER)
_TIME_EPS = 1e-9  # float64 rounding tolerance for sim-time age and stall comparisons
# Friendly PX4 mode names matching OffboardClient's mode table.
_KNOWN_MODES = frozenset(
    {"Manual", "Altitude", "Position", "Stabilized", "Offboard", "Hold", "Takeoff", "Mission", "RTL", "Land"}
)
_EXIT_MODES = _KNOWN_MODES - {"Offboard"}


def _as_finite_float(name: str, raw: float) -> float:
    """Convert a real numeric scalar to a finite float, rejecting booleans."""
    if isinstance(raw, bool | np.bool_):
        raise ValueError(f"{name} must be a finite number, not bool: {raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


def _as_finite_vec(name: str, raw: Sequence[float] | np.ndarray, size: int) -> np.ndarray:
    """Convert a sequence or array to a finite 1-D ``float32`` vector of length ``size``, rejecting booleans."""
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"{name} must contain real numbers, not bool")
        if raw.dtype == object and any(isinstance(v, bool | np.bool_) for v in raw.reshape(-1)):
            raise ValueError(f"{name} must contain real numbers, not bool")
    else:
        flat = np.asarray(raw, dtype=object).reshape(-1)
        if any(isinstance(v, bool | np.bool_) for v in flat):
            raise ValueError(f"{name} must contain real numbers, not bool")
    vec = np.asarray(raw, dtype=np.float32).reshape(size)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} must be finite, got {vec.tolist()}")
    return vec


def _validate_rate_params(
    *,
    omega_max: float,
    thrust_to_weight: float,
    hover_thrust: float,
) -> tuple[float, float, float]:
    """Check finite bounds on CTBR scaling parameters."""
    omega = _as_finite_float("omega_max", omega_max)
    if omega <= 0.0:
        raise ValueError(f"omega_max must be finite and positive, got {omega_max!r}")
    ttw = _as_finite_float("thrust_to_weight", thrust_to_weight)
    if ttw <= 1.0:
        raise ValueError(f"thrust_to_weight must be finite and > 1, got {thrust_to_weight!r}")
    hover = _as_finite_float("hover_thrust", hover_thrust)
    if not (0.0 < hover < 1.0):
        raise ValueError(f"hover_thrust must be finite and strictly inside (0, 1), got {hover_thrust!r}")
    return (omega, ttw, hover)


def _validate_action_clip(action_clip: float) -> float:
    """Check that ``action_clip`` is a finite real scalar in ``(0, 1]``."""
    clip = _as_finite_float("action_clip", action_clip)
    if not (0.0 < clip <= 1.0):
        raise ValueError(f"action_clip must be finite and in (0, 1], got {action_clip!r}")
    return clip


def _advance_step(sim: Any, target_t: float) -> bool:
    """Step ``sim`` at least once and until ``sim.time`` reaches ``target_t``; return ``False`` on early stop."""
    prev_t = float(sim.time)
    if not sim.step():
        return False
    cur_t = float(sim.time)
    if cur_t <= prev_t:
        return True  # stalled clock: return control so callers and watchdogs can react instead of spinning
    while cur_t < target_t - 1e-9:
        prev_t = cur_t
        if not sim.step():
            return False
        cur_t = float(sim.time)
        if cur_t <= prev_t:
            return True
    return True


def _next_deadline(start_t: float, now_t: float, dt: float) -> float:
    """Return the next cumulative ``start_t + k * dt`` strictly after ``now_t``, skipping missed sub-tick slots."""
    steps_done = math.floor((now_t - start_t + 1e-9) / dt) + 1
    return start_t + steps_done * dt


def _cancel_mode(client: Any) -> None:
    """Cancel any still-pending mode request on ``client`` when a handoff budget expires."""
    cancel = getattr(client, "cancel_mode", None)
    if callable(cancel):
        cancel()


def _mode_settled(client: Any, target_mode: str) -> bool:
    """Return ``True`` once ``client`` reports ``target_mode`` with no mode request still pending."""
    if client.mode() != target_mode:
        return False
    return getattr(client, "_want_mode", None) is None


def _probe_torchscript_obs_dim(module: Any, torch_mod: Any, device: str) -> int:
    """Probe a TorchScript module for 16-D or 12-D CTBR input width and 4-D finite output."""
    jit_error = getattr(getattr(torch_mod, "jit", None), "Error", RuntimeError)
    errors: list[str] = []
    for obs_dim in (POLICY_OBS_DIM, OBS_DIM):
        try:
            with torch_mod.no_grad():
                out = module(torch_mod.zeros((1, obs_dim), dtype=torch_mod.float32, device=device))
        except (RuntimeError, ValueError, jit_error) as exc:
            errors.append(f"{obs_dim}-D: {exc}")
            continue
        if (
            isinstance(out, torch_mod.Tensor)
            and tuple(int(d) for d in out.shape) in ((1, ACTION_DIM), (ACTION_DIM,))
            and bool(torch_mod.isfinite(out).all().item())
        ):
            return obs_dim
        errors.append(f"{obs_dim}-D: expected finite tensor shape (1, {ACTION_DIM})")
    raise ValueError(f"TorchScript policy rejected {POLICY_OBS_DIM}-D and {OBS_DIM}-D inputs ({'; '.join(errors)})")


def _static_pos_int(dim: object) -> int | None:
    return dim if isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 else None


def _probe_onnx_session(session: Any, *, include_prev_action: bool | None) -> tuple[str, str, int, tuple[int, ...]]:
    """Inspect and probe an ONNX Runtime session for 16-D/12-D input and 4-D finite output."""
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError(f"ONNX policy must have 1 input and 1 output tensor, got {len(inputs)} and {len(outputs)}")
    in_name, in_shape = str(inputs[0].name), tuple(inputs[0].shape)
    out_name, out_shape = str(outputs[0].name), tuple(outputs[0].shape)
    for label, shape in ((f"input {in_name!r}", in_shape), (f"output {out_name!r}", out_shape)):
        if shape and (len(shape) not in (1, 2) or (len(shape) == 2 and _static_pos_int(shape[0]) not in (None, 1))):
            raise ValueError(f"ONNX policy {label} has unsupported shape {shape}")
    if not in_shape:
        raise ValueError(f"ONNX policy input {in_name!r} has empty shape")
    if out_shape and _static_pos_int(out_shape[-1]) not in (None, ACTION_DIM):
        raise ValueError(f"ONNX policy output {out_name!r} has unsupported shape {out_shape}")
    feat = _static_pos_int(in_shape[-1])
    want = None if include_prev_action is None else (POLICY_OBS_DIM if include_prev_action else OBS_DIM)
    if feat is not None:
        if feat not in (OBS_DIM, POLICY_OBS_DIM) or (want is not None and feat != want):
            raise ValueError(f"ONNX policy input {in_name!r} width {feat} incompatible (expected {want or '12 or 16'})")
        candidates: tuple[int, ...] = (feat,)
    else:
        candidates = (want,) if want is not None else (POLICY_OBS_DIM, OBS_DIM)
    errors: list[str] = []
    for obs_dim in candidates:
        feed_shape: tuple[int, ...] = (1, obs_dim) if len(in_shape) == 2 else (obs_dim,)
        try:
            res = session.run([out_name], {in_name: np.zeros(feed_shape, dtype=np.float32)})
        except Exception as exc:
            errors.append(f"{obs_dim}-D: {exc}")
            continue
        arr = np.asarray(res[0]) if len(res) == 1 else np.empty(0)
        if (
            len(res) == 1
            and arr.dtype != np.bool_
            and arr.shape in ((1, ACTION_DIM), (ACTION_DIM,))
            and np.all(np.isfinite(arr.astype(np.float32, copy=False)))
        ):
            return (in_name, out_name, obs_dim, feed_shape)
        errors.append(f"{obs_dim}-D: expected single finite output shape (1, {ACTION_DIM}), got {arr.shape}")
    raise ValueError(f"ONNX policy rejected candidate input widths {candidates} ({'; '.join(errors)})")


@dataclass(frozen=True, slots=True)
class SafetyGuardConfig:
    """Immutable safety bounds in world FLU (Z-up) meters and body FRD radians per second."""

    min_xyz: tuple[float, float, float] | None = None
    max_xyz: tuple[float, float, float] | None = None
    max_tilt_deg: float | None = 45.0
    max_speed_m_s: float | None = 10.0
    max_estimate_age_s: float | None = 0.25
    max_rate_slew_rad_s2: float | None = None
    max_thrust_slew_per_s: float | None = None

    def __post_init__(self) -> None:
        lo = None if self.min_xyz is None else tuple(float(v) for v in _as_finite_vec("min_xyz", self.min_xyz, 3))
        hi = None if self.max_xyz is None else tuple(float(v) for v in _as_finite_vec("max_xyz", self.max_xyz, 3))
        if lo is not None and hi is not None and any(a >= b for a, b in zip(lo, hi, strict=True)):
            raise ValueError(f"min_xyz {lo} must be strictly less than max_xyz {hi} on every axis")
        object.__setattr__(self, "min_xyz", lo)
        object.__setattr__(self, "max_xyz", hi)
        limits = (
            ("max_tilt_deg", 0.0, 180.0, False),
            ("max_speed_m_s", 0.0, math.inf, False),
            ("max_rate_slew_rad_s2", 0.0, math.inf, False),
            ("max_thrust_slew_per_s", 0.0, math.inf, False),
            ("max_estimate_age_s", 0.0, math.inf, True),
        )
        for name, lower, upper, allow_zero in limits:
            if (raw := getattr(self, name)) is not None:
                val = _as_finite_float(name, raw)
                if (val < lower if allow_zero else val <= lower) or val >= upper:
                    raise ValueError(f"{name} out of range: {raw!r}")
                object.__setattr__(self, name, val)


@dataclass(frozen=True, slots=True)
class SafetyBreach:
    """First safety violation tripped by :class:`PolicySafetyGuard`."""

    reason: str
    detail: str
    sim_time_s: float


class OffboardFlightResult(list[tuple[float, float, float, float]]):
    """Streamed CTBR command list carrying any :class:`SafetyBreach` that halted flight."""

    def __init__(
        self, commands: Sequence[tuple[float, float, float, float]] = (), *, safety_breach: SafetyBreach | None = None
    ) -> None:
        super().__init__(commands)
        self.safety_breach: SafetyBreach | None = safety_breach


class PolicySafetyGuard:
    """Deterministic pre-command safety envelope and slew limiter for PX4 Offboard CTBR flight."""

    def __init__(self, config: SafetyGuardConfig | None = None) -> None:
        self.config = SafetyGuardConfig() if config is None else config
        self.reset()

    def reset(self) -> None:
        """Clear any latched breach, slew history, and estimate watchdog state."""
        self.breach: SafetyBreach | None = None
        self.slew_clamps: int = 0
        self._last_cmd: tuple[float, float, float, float] | None = None
        self._last_cmd_t = self._last_sim_t = self._last_est_t = self._last_adv_t = None
        self._clock_stalled_dt: float = 0.0

    def record_breach(self, reason: str, detail: str, *, sim_time_s: float) -> SafetyBreach:
        """Latch and return the first breach on this guard."""
        if self.breach is None:
            ok_t = not isinstance(sim_time_s, bool | np.bool_) and math.isfinite(float(sim_time_s))
            safe_t = float(sim_time_s) if ok_t else (0.0 if self._last_sim_t is None else self._last_sim_t)
            self.breach = SafetyBreach(reason=reason, detail=detail, sim_time_s=safe_t)
        return self.breach

    def _check_freshness(
        self, estimate: Any, now_s: float, step_dt: float, estimate_time_s: float | None
    ) -> SafetyBreach | None:
        limit = self.config.max_estimate_age_s
        if limit is None:
            return None
        clock_stalled = self._last_sim_t is not None and now_s <= self._last_sim_t
        if clock_stalled:
            self._clock_stalled_dt += step_dt
            if self._clock_stalled_dt > limit + _TIME_EPS:
                return self.record_breach(
                    "stale_estimate", f"clock stalled {self._clock_stalled_dt:.3f}s", sim_time_s=now_s
                )
        else:
            self._clock_stalled_dt = 0.0
        raw_ts = (
            estimate_time_s
            if estimate_time_s is not None
            else getattr(estimate, "time", getattr(estimate, "timestamp", None))
        )
        if raw_ts is None:
            return None
        try:
            est_ts = _as_finite_float("estimate_time_s", raw_ts)
        except ValueError as exc:
            return self.record_breach("non_finite", str(exc), sim_time_s=now_s)
        if now_s - est_ts > limit + _TIME_EPS:
            return self.record_breach("stale_estimate", f"estimate age {now_s - est_ts:.3f}s", sim_time_s=now_s)
        if self._last_est_t is None or est_ts > self._last_est_t:
            self._last_est_t, self._last_adv_t = est_ts, now_s
            return None
        assert self._last_adv_t is not None
        stalled = max(0.0, now_s - self._last_adv_t) + self._clock_stalled_dt
        return (
            self.record_breach("stale_estimate", f"timestamp stalled {stalled:.3f}s", sim_time_s=now_s)
            if stalled > limit + _TIME_EPS
            else None
        )

    def check_state(
        self, estimate: Any, *, sim_time_s: float, dt_s: float | None = None, estimate_time_s: float | None = None
    ) -> SafetyBreach | None:
        """Check finiteness, freshness, world FLU geofence, FRD tilt, and speed bounds."""
        if self.breach is not None:
            return self.breach
        try:
            now_s = _as_finite_float("sim_time_s", sim_time_s)
        except ValueError as exc:
            return self.record_breach("non_finite", str(exc), sim_time_s=0.0)
        step_dt = 0.0 if dt_s is None else _as_finite_float("dt_s", dt_s)
        if step_dt < 0.0:
            raise ValueError(f"dt_s must be non-negative, got {dt_s!r}")
        try:
            pos = _as_finite_vec("position", estimate.position, 3).astype(np.float64)
            quat = _as_finite_vec("orientation", estimate.orientation, 4).astype(np.float64)
            vel = _as_finite_vec("linear_velocity", estimate.linear_velocity, 3).astype(np.float64)
            _as_finite_vec("angular_velocity", estimate.angular_velocity, 3)
        except (AttributeError, ValueError) as exc:
            return self.record_breach("non_finite", str(exc), sim_time_s=now_s)
        q_norm = float(np.linalg.norm(quat))
        if q_norm <= 1e-6:
            return self.record_breach("invalid_attitude", f"zero-norm quaternion {quat.tolist()}", sim_time_s=now_s)
        if (breach := self._check_freshness(estimate, now_s, step_dt, estimate_time_s)) is not None:
            return breach
        self._last_sim_t = now_s
        cfg = self.config
        for axis, val, lo, hi in zip(
            "xyz", pos, cfg.min_xyz or (-math.inf,) * 3, cfg.max_xyz or (math.inf,) * 3, strict=True
        ):
            if float(val) < lo or float(val) > hi:
                return self.record_breach(
                    "geofence", f"FLU {axis}={val:.3f}m outside [{lo:.3f}, {hi:.3f}]", sim_time_s=now_s
                )
        if cfg.max_tilt_deg is not None:
            qu = quat / q_norm
            # FRD body -Z (thrust up) dotted with world FLU +Z equals projected gravity Z in FRD.
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 2.0 * (float(qu[0]) ** 2 + float(qu[1]) ** 2) - 1.0))))
            if tilt > cfg.max_tilt_deg:
                return self.record_breach("max_tilt", f"tilt {tilt:.1f} deg > {cfg.max_tilt_deg:.1f}", sim_time_s=now_s)
        if cfg.max_speed_m_s is not None and (speed := float(np.linalg.norm(vel))) > cfg.max_speed_m_s:
            return self.record_breach("max_speed", f"speed {speed:.2f} m/s > {cfg.max_speed_m_s:.2f}", sim_time_s=now_s)
        return None

    def filter_command(
        self, command: Sequence[float] | np.ndarray, *, sim_time_s: float, dt_s: float | None = None
    ) -> tuple[tuple[float, float, float, float] | None, SafetyBreach | None]:
        """Check command finiteness and apply optional body-rate and thrust slew clamping."""
        if self.breach is not None:
            return (None, self.breach)
        try:
            now_s = _as_finite_float("sim_time_s", sim_time_s)
            raw_vals = tuple(command)
            if len(raw_vals) != ACTION_DIM:
                raise ValueError(f"command must have {ACTION_DIM} elements, got {len(raw_vals)}")
            vals = tuple(_as_finite_float("command", v) for v in raw_vals)
        except (TypeError, ValueError) as exc:
            return (None, self.record_breach("non_finite", str(exc), sim_time_s=sim_time_s))
        proposed = (vals[0], vals[1], vals[2], max(0.0, min(1.0, vals[3])))
        safe = proposed
        if self._last_cmd is not None:
            dt = (
                _as_finite_float("dt_s", dt_s)
                if dt_s is not None
                else (0.0 if self._last_cmd_t is None else max(0.0, now_s - self._last_cmd_t))
            )
            if dt < 0.0:
                raise ValueError(f"dt_s must be non-negative, got {dt_s!r}")
            lim_r = math.inf if self.config.max_rate_slew_rad_s2 is None else self.config.max_rate_slew_rad_s2 * dt
            lim_t = math.inf if self.config.max_thrust_slew_per_s is None else self.config.max_thrust_slew_per_s * dt
            p = self._last_cmd
            safe = (
                max(p[0] - lim_r, min(p[0] + lim_r, proposed[0])),
                max(p[1] - lim_r, min(p[1] + lim_r, proposed[1])),
                max(p[2] - lim_r, min(p[2] + lim_r, proposed[2])),
                max(0.0, min(1.0, max(p[3] - lim_t, min(p[3] + lim_t, proposed[3])))),
            )
            if safe != proposed:
                self.slew_clamps += 1
        self._last_cmd, self._last_cmd_t = safe, now_s
        return (safe, None)

    def check(
        self,
        estimate: Any,
        command: Sequence[float] | np.ndarray,
        *,
        sim_time_s: float,
        dt_s: float | None = None,
        estimate_time_s: float | None = None,
    ) -> tuple[tuple[float, float, float, float] | None, SafetyBreach | None]:
        """Check state safety and filter/slew-clamp ``command``; return ``(safe_cmd, breach)``."""
        breach = self.check_state(estimate, sim_time_s=sim_time_s, dt_s=dt_s, estimate_time_s=estimate_time_s)
        return (None, breach) if breach is not None else self.filter_command(command, sim_time_s=sim_time_s, dt_s=dt_s)


class _RateCapture:
    def __init__(self) -> None:
        self.rates: tuple[float, float, float, float] | None = None

    def set_body_rates(
        self, *, roll_rate: float = 0.0, pitch_rate: float = 0.0, yaw_rate: float = 0.0, thrust: float = 0.0
    ) -> None:
        self.rates = (roll_rate, pitch_rate, yaw_rate, thrust)


def _resolve_estimate_path(sim: Any, state_path: str | None) -> str:
    """Resolve and check the estimator ``estimate`` signal path against the run's registered estimators."""
    matches = [p for p in sim if p.startswith("vehicle/estimators/") and p.endswith("/estimate")]
    if state_path is not None:
        if state_path.startswith("vehicle/body/"):
            raise ValueError(f"state_path must name an estimator signal, not physics state: {state_path!r}")
        if not matches:
            raise KeyError(
                f"no estimator signal found under 'vehicle/estimators/*/estimate' for {state_path!r}; "
                "configure an estimator"
            )
        if state_path not in matches:
            raise ValueError(f"state_path {state_path!r} is not a registered estimator signal (available: {matches})")
        return state_path
    if not matches:
        raise KeyError("no estimator signal found under 'vehicle/estimators/*/estimate'; configure an estimator")
    if len(matches) > 1:
        raise ValueError(f"two or more estimator signals found ({matches}); pass state_path to choose one")
    return matches[0]


def build_ctbr_observation(
    pos_w: Sequence[float] | np.ndarray,
    quat_xyzw: Sequence[float] | np.ndarray,
    lin_vel_w: Sequence[float] | np.ndarray,
    ang_vel_w: Sequence[float] | np.ndarray,
    goal_w: Sequence[float] | np.ndarray,
    *,
    prev_action: Sequence[float] | np.ndarray | None = None,
    gravity_dir_w: Sequence[float] | np.ndarray = (0.0, 0.0, -1.0),
) -> np.ndarray:
    """Check inputs and delegate to :func:`nexus_uav.examples._lib.observation.build_observation`.

    Produces the 12-D or 16-D ``float32`` CTBR observation:
    ``[lin_vel_b, ang_vel_b, projected_gravity_b, goal_rel_b, (prev_action)]``.

    Args:
        pos_w: Estimated world position ``(x, y, z)`` in meters.
        quat_xyzw: Estimated body-to-world orientation quaternion in ``(x, y, z, w)`` order.
        lin_vel_w: Estimated world-frame linear velocity ``(vx, vy, vz)`` in meters per second.
        ang_vel_w: Estimated world-frame angular velocity ``(wx, wy, wz)`` in radians per second.
        goal_w: Target world position ``(x, y, z)`` in meters.
        prev_action: Earlier clamped length-4 CTBR action appended for 16-D policies, or ``None``
            for a 12-D kinematic observation.
        gravity_dir_w: Unit gravity direction vector in world coordinates.

    Returns:
        1-D ``float32`` observation array of length 12 (when ``prev_action`` is ``None``) or 16.

    Raises:
        ValueError: If any input has the wrong element count, has booleans, or has non-finite values.
    """
    pos = _as_finite_vec("pos_w", pos_w, 3)
    quat = _as_finite_vec("quat_xyzw", quat_xyzw, 4)
    lin = _as_finite_vec("lin_vel_w", lin_vel_w, 3)
    ang = _as_finite_vec("ang_vel_w", ang_vel_w, 3)
    goal = _as_finite_vec("goal_w", goal_w, 3)
    grav = _as_finite_vec("gravity_dir_w", gravity_dir_w, 3)
    prev = None if prev_action is None else _as_finite_vec("prev_action", prev_action, ACTION_DIM)
    return build_observation(pos, quat, lin, ang, goal, gravity_dir_w=grav, prev_action=prev)


def ctbr_to_px4_rates(
    action: Sequence[float] | np.ndarray,
    *,
    omega_max: float = DEFAULT_OMEGA_MAX,
    thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
    hover_thrust: float = DEFAULT_HOVER_THRUST,
) -> tuple[float, float, float, float]:
    """Convert a CTBR policy action ``[thrust, wx, wy, wz]`` to PX4 FRD body rates and thrust.

    Args:
        action: Length-4 CTBR action clamped to ``[-1, 1]``.
        omega_max: Peak commanded body rate in radians per second.
        thrust_to_weight: Collective thrust-to-weight ratio at ``action[0] == +1``.
        hover_thrust: Normalized PX4 collective thrust fraction required to hover.

    Returns:
        Tuple ``(roll_rate, pitch_rate, yaw_rate, thrust)`` in FRD radians per second and ``[0, 1]``.

    Raises:
        ValueError: If ``action`` has booleans or non-finite values, or any scaling parameter is invalid.
    """
    omega, ttw, hover = _validate_rate_params(
        omega_max=omega_max,
        thrust_to_weight=thrust_to_weight,
        hover_thrust=hover_thrust,
    )
    arr = _as_finite_vec("CTBR action", action, ACTION_DIM).astype(np.float64)
    clamped = np.clip(arr, -1.0, 1.0)
    thr_unit = (float(clamped[0]) + 1.0) * 0.5
    thrust = max(0.0, min(1.0, thr_unit * ttw * hover))
    roll_rate = float(clamped[1]) * omega
    pitch_rate = float(clamped[2]) * omega
    yaw_rate = float(clamped[3]) * omega
    return (roll_rate, pitch_rate, yaw_rate, thrust)


class CtbrPolicyOffboard:
    """Stateful 50 Hz driver mapping a CTBR policy onto :meth:`OffboardClient.set_body_rates`.

    Args:
        policy: Callable mapping a 1-D ``float32`` observation array to a length-4 CTBR action.
        omega_max: Peak commanded body rate in radians per second.
        thrust_to_weight: Collective thrust-to-weight ratio at ``action[0] == +1``.
        hover_thrust: Normalized PX4 collective thrust fraction required to hover.
        action_clip: Symmetric clamp in ``(0, 1]`` applied to policy outputs before updating ``prev_action``.
        include_prev_action: Append the earlier clamped action to form the 16-D observation.

    Raises:
        ValueError: If any scaling or clip parameter is a bool, non-finite, or out of bounds.
    """

    def __init__(
        self,
        policy: Callable[[np.ndarray], Sequence[float] | np.ndarray],
        *,
        omega_max: float = DEFAULT_OMEGA_MAX,
        thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
        hover_thrust: float = DEFAULT_HOVER_THRUST,
        action_clip: float = 1.0,
        include_prev_action: bool = True,
    ) -> None:
        omega, ttw, hover = _validate_rate_params(
            omega_max=omega_max,
            thrust_to_weight=thrust_to_weight,
            hover_thrust=hover_thrust,
        )
        clip = _validate_action_clip(action_clip)
        self._policy = policy
        self.omega_max = omega
        self.thrust_to_weight = ttw
        self.hover_thrust = hover
        self.action_clip = clip
        self.include_prev_action = bool(include_prev_action)
        self._prev_action = np.zeros(ACTION_DIM, dtype=np.float32)

    @classmethod
    def from_torchscript(
        cls,
        policy_path: str | Path,
        *,
        device: str = "cpu",
        omega_max: float = DEFAULT_OMEGA_MAX,
        thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
        hover_thrust: float = DEFAULT_HOVER_THRUST,
        action_clip: float = 1.0,
        include_prev_action: bool | None = True,
    ) -> CtbrPolicyOffboard:
        """Load an exported TorchScript policy and wrap it for PX4 Offboard streaming.

        Args:
            policy_path: Path to the exported TorchScript policy archive.
            device: Torch device string passed to ``torch.jit.load`` (for example ``"cpu"``).
            omega_max: Peak commanded body rate in radians per second.
            thrust_to_weight: Collective thrust-to-weight ratio at ``action[0] == +1``.
            hover_thrust: Normalized PX4 collective thrust fraction required to hover.
            action_clip: Symmetric clamp in ``(0, 1]`` applied to policy outputs.
            include_prev_action: Append the earlier clamped action for 16-D observations, or ``None`` to probe.

        Returns:
            A configured :class:`CtbrPolicyOffboard` wrapping the loaded TorchScript module.

        Raises:
            ValueError: If any scaling, clip, or observation-width parameter is invalid.
        """
        omega, ttw, hover = _validate_rate_params(
            omega_max=omega_max,
            thrust_to_weight=thrust_to_weight,
            hover_thrust=hover_thrust,
        )
        clip = _validate_action_clip(action_clip)
        if include_prev_action is not None and not isinstance(include_prev_action, bool):
            raise ValueError(f"include_prev_action must be bool or None, got {include_prev_action!r}")

        import torch

        module = torch.jit.load(str(policy_path), map_location=device)
        module.eval()
        use_prev = (
            _probe_torchscript_obs_dim(module, torch, device) == POLICY_OBS_DIM
            if include_prev_action is None
            else include_prev_action
        )

        def _infer(obs: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                tensor = torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(1, -1)).to(device)
                return module(tensor).cpu().numpy().reshape(ACTION_DIM)

        return cls(
            _infer,
            omega_max=omega,
            thrust_to_weight=ttw,
            hover_thrust=hover,
            action_clip=clip,
            include_prev_action=use_prev,
        )

    @classmethod
    def from_onnx(
        cls,
        policy_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        omega_max: float = DEFAULT_OMEGA_MAX,
        thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
        hover_thrust: float = DEFAULT_HOVER_THRUST,
        action_clip: float = 1.0,
        include_prev_action: bool | None = None,
    ) -> CtbrPolicyOffboard:
        """Load an exported ONNX policy through ``onnxruntime`` without importing ``torch``.

        Args:
            policy_path: Path to the exported ``.onnx`` policy model.
            providers: Optional ONNX Runtime execution providers (defaults to ``["CPUExecutionProvider"]``).
            omega_max: Peak commanded body rate in radians per second.
            thrust_to_weight: Collective thrust-to-weight ratio at ``action[0] == +1``.
            hover_thrust: Normalized PX4 collective thrust fraction required to hover.
            action_clip: Symmetric clamp in ``(0, 1]`` applied to policy outputs.
            include_prev_action: Override 16-D (``True``) or 12-D (``False``) input width, or ``None`` to auto-detect.

        Returns:
            A configured :class:`CtbrPolicyOffboard` wrapping the ONNX Runtime session.

        Raises:
            ImportError: If ``onnxruntime`` isn't installed.
            FileNotFoundError: If ``policy_path`` doesn't exist.
            ValueError: If any parameter or the ONNX model signature fails checks.
        """
        omega, ttw, hover = _validate_rate_params(
            omega_max=omega_max, thrust_to_weight=thrust_to_weight, hover_thrust=hover_thrust
        )
        clip = _validate_action_clip(action_clip)
        if include_prev_action is not None and not isinstance(include_prev_action, bool):
            raise ValueError(f"include_prev_action must be bool or None, got {include_prev_action!r}")
        if providers is None:
            ort_providers = ["CPUExecutionProvider"]
        elif isinstance(providers, str) or not providers or not all(isinstance(p, str) and p for p in providers):
            raise ValueError(f"providers must be a non-empty sequence of provider names, got {providers!r}")
        else:
            ort_providers = list(providers)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "ONNX policy loading requires 'onnxruntime'; install with `pip install onnxruntime` or `uv add onnxruntime`"
            ) from exc
        path = Path(policy_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX policy file not found: {path}")
        session = ort.InferenceSession(str(path), providers=ort_providers)
        in_name, out_name, obs_dim, feed_shape = _probe_onnx_session(session, include_prev_action=include_prev_action)

        def _infer(obs: np.ndarray) -> np.ndarray:
            out = np.asarray(
                session.run([out_name], {in_name: np.asarray(obs, dtype=np.float32).reshape(feed_shape)})[0]
            )
            if out.dtype == np.bool_ or out.shape not in ((1, ACTION_DIM), (ACTION_DIM,)):
                raise ValueError(f"ONNX output {out_name!r} returned shape {out.shape}, expected (1, {ACTION_DIM})")
            return out.astype(np.float32, copy=False).reshape(ACTION_DIM)

        return cls(
            _infer,
            omega_max=omega,
            thrust_to_weight=ttw,
            hover_thrust=hover,
            action_clip=clip,
            include_prev_action=(obs_dim == POLICY_OBS_DIM),
        )

    def reset(self) -> None:
        """Clear the held earlier action before starting a new rollout."""
        self._prev_action[:] = 0.0

    def sync_applied_rates(
        self,
        applied: tuple[float, float, float, float],
        proposed: tuple[float, float, float, float],
    ) -> None:
        """Update ``_prev_action`` for any rate or thrust axis modified by downstream slew clamping."""
        clip = self.action_clip
        if applied[3] != proposed[3]:
            a0 = 2.0 * applied[3] / (self.thrust_to_weight * self.hover_thrust) - 1.0
            self._prev_action[0] = np.float32(max(-clip, min(clip, a0)))
        for rate_idx, act_idx in ((0, 1), (1, 2), (2, 3)):
            if applied[rate_idx] != proposed[rate_idx]:
                self._prev_action[act_idx] = np.float32(max(-clip, min(clip, applied[rate_idx] / self.omega_max)))

    def step(
        self,
        estimate: Any,
        goal_w: Sequence[float] | np.ndarray,
        client: Any,
    ) -> tuple[float, float, float, float]:
        """Run the policy on ``estimate`` and push the resulting CTBR setpoint to ``client``.

        Args:
            estimate: Estimated state snapshot exposing ``position``, ``orientation``,
                ``linear_velocity``, and ``angular_velocity`` from an estimator ``estimate`` signal.
            goal_w: Target world position in meters.
            client: :class:`~nexus_uav.px4.OffboardClient` exposing ``set_body_rates``.

        Returns:
            Streamed tuple ``(roll_rate, pitch_rate, yaw_rate, thrust)``.

        Raises:
            ValueError: If the policy returns booleans or non-finite values; ``_prev_action`` stays intact.
        """
        obs = build_ctbr_observation(
            estimate.position,
            estimate.orientation,
            estimate.linear_velocity,
            estimate.angular_velocity,
            goal_w,
            prev_action=self._prev_action if self.include_prev_action else None,
        )
        raw = _as_finite_vec("policy action", self._policy(obs), ACTION_DIM)
        clamped = np.clip(raw, -self.action_clip, self.action_clip).astype(np.float32)
        roll_rate, pitch_rate, yaw_rate, thrust = ctbr_to_px4_rates(
            clamped,
            omega_max=self.omega_max,
            thrust_to_weight=self.thrust_to_weight,
            hover_thrust=self.hover_thrust,
        )
        client.set_body_rates(
            roll_rate=roll_rate,
            pitch_rate=pitch_rate,
            yaw_rate=yaw_rate,
            thrust=thrust,
        )
        self._prev_action[:] = clamped
        return (roll_rate, pitch_rate, yaw_rate, thrust)


GoalSpec = Sequence[float] | np.ndarray | Callable[[float | None, Any], Sequence[float] | np.ndarray]


def fly_policy_offboard(
    sim: Any,
    client: Any,
    driver: CtbrPolicyOffboard,
    goal_w: GoalSpec,
    *,
    duration_s: float,
    policy_dt: float = 0.02,
    prestream_s: float = 0.5,
    offboard_timeout_s: float = 5.0,
    exit_mode: str | None = "Hold",
    expected_initial_mode: str | None = None,
    state_path: str | None = None,
    on_active_end: Callable[[float, Any], None] | None = None,
    safety_guard: PolicySafetyGuard | None = None,
) -> OffboardFlightResult:
    """Pre-stream CTBR setpoints, confirm PX4 Offboard mode, and step ``driver`` for ``duration_s``.

    PX4 rejects switching into Offboard mode unless a live setpoint stream is already arriving. This
    helper reads state from an estimator ``estimate`` signal (never physics ground truth), checks
    timing arguments and ``exit_mode`` up front, resets ``driver``, streams ``prestream_s`` of
    policy outputs on cumulative sim-time deadlines, requests ``"Offboard"`` and streams until
    ``client.mode()`` confirms it, resets ``driver`` again so pre-stream outputs don't leak into
    active flight observations, then flies for ``duration_s``. Mid-flight loss of Offboard mode
    stops the rollout without overriding PX4's recovery mode. On exit it transitions PX4 to
    ``exit_mode`` and waits up to ``offboard_timeout_s`` for confirmation before stopping the
    body-rate stream.

    Args:
        sim: Running :class:`~nexus_uav.Sim` exposing ``__iter__``, ``read``, ``time``, and ``step``.
        client: :class:`~nexus_uav.px4.OffboardClient` exposing ``set_body_rates``, ``set_mode``,
            ``mode``, and ``stop_body_rates``.
        driver: Stateful :class:`CtbrPolicyOffboard` instance.
        goal_w: Fixed target world position in meters, or a callable ``(elapsed_s, estimate) -> goal``
            receiving ``elapsed_s=None`` during pre-stream and entry wait and active flight elapsed
            sim seconds (``>= 0``) during active flight. Exit waits hold the last active goal.
        duration_s: Active Offboard flight duration in sim seconds.
        policy_dt: Policy step interval in sim seconds.
        prestream_s: Sim seconds to pre-stream before requesting Offboard mode.
        offboard_timeout_s: Sim-time budget for PX4 to confirm Offboard entry and exit modes.
        exit_mode: Known non-Offboard PX4 flight mode requested before stopping the rate stream on exit, or
            ``None`` to stay in Offboard after flight.
        expected_initial_mode: Known PX4 flight mode required before and throughout pre-stream before
            requesting Offboard, or ``None`` to accept whatever mode PX4 reports at entry.
        state_path: Registered estimator ``estimate`` signal path; defaults to the run's single
            ``vehicle/estimators/*/estimate`` signal.
        on_active_end: Optional callback ``(elapsed_s, estimate) -> None`` invoked once after the
            final active flight step completes and before requesting ``exit_mode``.
        safety_guard: Optional :class:`PolicySafetyGuard` checked before every setpoint; on breach,
            streaming stops, PX4 receives ``Hold``, and the returned list carries ``safety_breach``.

    Returns:
        :class:`OffboardFlightResult` list of ``(roll_rate, pitch_rate, yaw_rate, thrust)`` tuples
        streamed during the call, with ``safety_breach`` set when ``safety_guard`` halts flight.

    Raises:
        KeyError: If no estimator ``estimate`` signal exists on ``sim``.
        TypeError: If ``on_active_end`` isn't callable or ``safety_guard`` isn't a :class:`PolicySafetyGuard`.
        ValueError: If any timing parameter is invalid, ``exit_mode`` isn't a known non-Offboard PX4 mode
            name, ``expected_initial_mode`` isn't a known PX4 mode name, two or more estimators match, or
            ``state_path`` isn't a registered estimator signal.
        RuntimeError: If PX4 leaves ``expected_initial_mode`` before Offboard entry, leaves Offboard mode
            during active flight or before exit handback, or enters an unexpected mode while waiting for
            Offboard entry or ``exit_mode``.
        TimeoutError: If PX4 doesn't confirm Offboard entry or ``exit_mode`` within
            ``offboard_timeout_s`` sim seconds.
    """
    dt = _as_finite_float("policy_dt", policy_dt)
    if dt <= 0.0:
        raise ValueError(f"policy_dt must be finite and positive, got {policy_dt!r}")
    dur = _as_finite_float("duration_s", duration_s)
    if dur < 0.0:
        raise ValueError(f"duration_s must be finite and non-negative, got {duration_s!r}")
    pre = _as_finite_float("prestream_s", prestream_s)
    if pre < 0.0:
        raise ValueError(f"prestream_s must be finite and non-negative, got {prestream_s!r}")
    timeout = _as_finite_float("offboard_timeout_s", offboard_timeout_s)
    if timeout <= 0.0:
        raise ValueError(f"offboard_timeout_s must be finite and positive, got {offboard_timeout_s!r}")
    if exit_mode is not None and (not isinstance(exit_mode, str) or exit_mode not in _EXIT_MODES):
        raise ValueError(f"invalid exit_mode {exit_mode!r}; known non-Offboard modes: {sorted(_EXIT_MODES)}")
    if expected_initial_mode is not None and (
        not isinstance(expected_initial_mode, str) or expected_initial_mode not in _KNOWN_MODES
    ):
        raise ValueError(
            f"invalid expected_initial_mode {expected_initial_mode!r}; known modes: {sorted(_KNOWN_MODES)}"
        )
    if on_active_end is not None and not callable(on_active_end):
        raise TypeError(f"on_active_end must be callable or None, got {type(on_active_end).__name__}")
    if safety_guard is not None and not isinstance(safety_guard, PolicySafetyGuard):
        raise TypeError(f"safety_guard must be a PolicySafetyGuard or None, got {type(safety_guard).__name__}")

    path = _resolve_estimate_path(sim, state_path)
    time_path = f"{path.rsplit('/', 1)[0]}/estimate_time"
    try:
        sim.read(time_path)
        has_est_time = True
    except KeyError:
        has_est_time = False
    commands: list[tuple[float, float, float, float]] = []
    initial_mode = expected_initial_mode if expected_initial_mode is not None else client.mode()
    offboard_requested = False
    offboard_entered = False
    exit_requested = False
    exit_confirmed = False
    mode_lost = False
    sim_ended = False
    rates_stopped = False
    safety_breach: SafetyBreach | None = None
    clock_stalled_s = 0.0
    goal_fn = goal_w if callable(goal_w) else None
    last_goal: Sequence[float] | np.ndarray | None = None if goal_fn is not None else goal_w

    def _step_clock(target_t: float) -> bool:
        nonlocal clock_stalled_s
        before_t = float(sim.time)
        if not _advance_step(sim, target_t):
            return False
        if float(sim.time) <= before_t:
            clock_stalled_s += dt
            if clock_stalled_s >= timeout - _TIME_EPS:
                raise RuntimeError(f"simulation clock stalled at t={before_t:.3f}s for {clock_stalled_s:.3f}s")
        else:
            clock_stalled_s = 0.0
        return True

    def _read_estimate_time() -> Any:
        if not has_est_time:
            return None
        raw = sim.read(time_path)
        return raw.item() if isinstance(raw, np.ndarray) and raw.size == 1 else raw

    def _goal_for(elapsed_s: float | None, estimate: Any) -> Sequence[float] | np.ndarray:
        nonlocal last_goal
        if goal_fn is None:
            assert last_goal is not None
            return last_goal
        resolved = goal_fn(elapsed_s, estimate)
        last_goal = resolved
        return resolved

    def _trigger_breach(breach: SafetyBreach) -> None:
        nonlocal safety_breach, rates_stopped
        safety_breach, rates_stopped = breach, True
        _LOGGER.warning(
            f"[policy_safety_guard] breach={breach.reason} at t={breach.sim_time_s:.3f}s ({breach.detail}); "
            "stopping Offboard stream and commanding Hold"
        )
        client.stop_body_rates()
        if client.mode() in ("RTL", "Land"):
            _cancel_mode(client)
            return
        client.set_mode("Hold")
        if not sim_ended and not _mode_settled(client, "Hold"):
            hold_start = float(sim.time)
            hold_deadline = hold_start + dt
            stalled_s = 0.0
            while not _mode_settled(client, "Hold"):
                elapsed_hold = max(0.0, float(sim.time) - hold_start) + stalled_s
                if client.mode() not in ("Offboard", initial_mode, "Hold") or elapsed_hold >= timeout - 1e-9:
                    _cancel_mode(client)
                    break
                before_t = float(sim.time)
                if not _advance_step(sim, min(hold_deadline, hold_start + timeout)):
                    break
                if float(sim.time) <= before_t:
                    stalled_s += dt
                hold_deadline = _next_deadline(hold_start, float(sim.time), dt)

    def _step_guarded(est: Any, elapsed_s: float | None = None, *, hold_last: bool = False) -> bool:
        def _resolve_goal() -> Sequence[float] | np.ndarray:
            return last_goal if hold_last and last_goal is not None else _goal_for(elapsed_s, est)

        if safety_guard is None:
            commands.append(driver.step(est, _resolve_goal(), client))
            return True
        now_t = float(sim.time)
        est_t = _read_estimate_time()
        if (breach := safety_guard.check_state(est, sim_time_s=now_t, dt_s=dt, estimate_time_s=est_t)) is not None:
            _trigger_breach(breach)
            return False
        goal = _resolve_goal()
        _as_finite_vec("goal_w", goal, 3)
        capture = _RateCapture()
        try:
            proposed = driver.step(est, goal, capture)
        except ValueError as exc:
            if "policy action" in str(exc) or "CTBR action" in str(exc):
                _trigger_breach(safety_guard.record_breach("non_finite", str(exc), sim_time_s=now_t))
                return False
            raise
        raw_cmd = capture.rates if capture.rates is not None else proposed
        clamps_before = safety_guard.slew_clamps
        safe_cmd, breach = safety_guard.filter_command(raw_cmd, sim_time_s=now_t)
        if breach is not None or safe_cmd is None:
            assert breach is not None
            _trigger_breach(breach)
            return False
        if safety_guard.slew_clamps > clamps_before:
            sync = getattr(driver, "sync_applied_rates", None)
            if callable(sync):
                sync(safe_cmd, raw_cmd)
        client.set_body_rates(roll_rate=safe_cmd[0], pitch_rate=safe_cmd[1], yaw_rate=safe_cmd[2], thrust=safe_cmd[3])
        commands.append(safe_cmd)
        return True

    driver.reset()
    if safety_guard is not None:
        safety_guard.reset()
    try:
        if expected_initial_mode is not None and client.mode() != expected_initial_mode:
            mode_lost = True
            raise RuntimeError(
                f"PX4 entered unexpected mode {client.mode()!r} before pre-stream (expected {expected_initial_mode!r})"
            )
        pre_start = float(sim.time)
        pre_end = pre_start + pre
        deadline = pre_start + dt
        while float(sim.time) < pre_end - 1e-9:
            if expected_initial_mode is not None and client.mode() != expected_initial_mode:
                mode_lost = True
                raise RuntimeError(
                    f"PX4 entered unexpected mode {client.mode()!r} during pre-stream "
                    f"(expected {expected_initial_mode!r})"
                )
            est = sim.read(path)
            if not _step_guarded(est):
                return OffboardFlightResult(commands, safety_breach=safety_breach)
            if not _step_clock(min(deadline, pre_end)):
                sim_ended = True
                if expected_initial_mode is not None and client.mode() != expected_initial_mode:
                    mode_lost = True
                    raise RuntimeError(
                        f"PX4 entered unexpected mode {client.mode()!r} during pre-stream "
                        f"(expected {expected_initial_mode!r})"
                    )
                return OffboardFlightResult(commands, safety_breach=safety_breach)
            deadline = _next_deadline(pre_start, float(sim.time), dt)
        if expected_initial_mode is not None:
            live_mode = client.mode()
            if live_mode != expected_initial_mode:
                mode_lost = True
                raise RuntimeError(
                    f"PX4 entered unexpected mode {live_mode!r} during pre-stream (expected {expected_initial_mode!r})"
                )
            initial_mode = expected_initial_mode
        else:
            initial_mode = client.mode()
        client.set_mode("Offboard")
        offboard_requested = True
        if not _mode_settled(client, "Offboard"):
            wait_start = float(sim.time)
            deadline = wait_start + dt
            while not _mode_settled(client, "Offboard"):
                live_mode = client.mode()
                if live_mode not in (initial_mode, "Offboard"):
                    mode_lost = True
                    _cancel_mode(client)
                    raise RuntimeError(f"PX4 entered unexpected mode {live_mode!r} while waiting for Offboard mode")
                if float(sim.time) - wait_start >= timeout - 1e-9:
                    raise TimeoutError(
                        f"PX4 didn't confirm Offboard mode within {timeout}s of sim time (mode={live_mode!r})"
                    )
                est = sim.read(path)
                if not _step_guarded(est):
                    return OffboardFlightResult(commands, safety_breach=safety_breach)
                target_t = min(deadline, wait_start + timeout)
                if not _step_clock(target_t):
                    sim_ended = True
                    live_mode = client.mode()
                    if live_mode not in (initial_mode, "Offboard"):
                        mode_lost = True
                        _cancel_mode(client)
                        raise RuntimeError(f"PX4 entered unexpected mode {live_mode!r} while waiting for Offboard mode")
                    return OffboardFlightResult(commands, safety_breach=safety_breach)
                deadline = _next_deadline(wait_start, float(sim.time), dt)
        offboard_entered = True
        # Clear pre-stream actions so flight step 0 starts from a clean zero prev_action.
        driver.reset()
        flight_start = float(sim.time)
        flight_end = flight_start + dur
        deadline = flight_start + dt
        while float(sim.time) < flight_end - 1e-9:
            if client.mode() != "Offboard":
                mode_lost = True
                raise RuntimeError(f"PX4 left Offboard mode during active flight (mode={client.mode()!r})")
            est = sim.read(path)
            elapsed = max(0.0, float(sim.time) - flight_start)
            if not _step_guarded(est, elapsed):
                return OffboardFlightResult(commands, safety_breach=safety_breach)
            if not _step_clock(min(deadline, flight_end)):
                sim_ended = True
                break
            deadline = _next_deadline(flight_start, float(sim.time), dt)
        if client.mode() != "Offboard":
            mode_lost = True
            raise RuntimeError(f"PX4 left Offboard mode during active flight (mode={client.mode()!r})")
        if on_active_end is not None:
            on_active_end(max(0.0, float(sim.time) - flight_start), sim.read(path))
            if client.mode() != "Offboard":
                mode_lost = True
                raise RuntimeError(f"PX4 left Offboard mode before exit handback (mode={client.mode()!r})")
        if exit_mode is not None and not sim_ended:
            client.set_mode(exit_mode)
            exit_requested = True
            if not _mode_settled(client, exit_mode):
                exit_start = float(sim.time)
                deadline = exit_start + dt
                while not _mode_settled(client, exit_mode):
                    live_mode = client.mode()
                    if live_mode not in ("Offboard", exit_mode):
                        mode_lost = True
                        _cancel_mode(client)
                        raise RuntimeError(
                            f"PX4 entered unexpected mode {live_mode!r} while waiting for exit mode {exit_mode!r}"
                        )
                    if float(sim.time) - exit_start >= timeout - 1e-9:
                        _cancel_mode(client)
                        exit_confirmed = True  # timed out already; finally only stops rates
                        raise TimeoutError(
                            f"PX4 didn't confirm exit mode {exit_mode!r} within {timeout}s of sim time "
                            f"(mode={live_mode!r})"
                        )
                    est = sim.read(path)
                    if not _step_guarded(est, hold_last=True):
                        return OffboardFlightResult(commands, safety_breach=safety_breach)
                    target_t = min(deadline, exit_start + timeout)
                    if not _step_clock(target_t):
                        sim_ended = True
                        live_mode = client.mode()
                        if live_mode not in ("Offboard", exit_mode):
                            mode_lost = True
                            _cancel_mode(client)
                            raise RuntimeError(
                                f"PX4 entered unexpected mode {live_mode!r} while waiting for exit mode {exit_mode!r}"
                            )
                        break
                    deadline = _next_deadline(exit_start, float(sim.time), dt)
            if not sim_ended:
                exit_confirmed = True
    finally:
        try:
            # Recheck live mode across entry, active flight, and exit waits so recovery never gets overwritten.
            if safety_breach is not None:
                pass  # breach already stopped streaming and commanded Hold
            elif offboard_entered and not exit_requested and client.mode() != "Offboard":
                mode_lost = True
            elif offboard_requested and not offboard_entered and client.mode() not in (initial_mode, "Offboard"):
                mode_lost = True
                _cancel_mode(client)
            elif exit_requested and exit_mode is not None and client.mode() not in ("Offboard", exit_mode):
                mode_lost = True
                _cancel_mode(client)
            if safety_breach is None and offboard_requested and not mode_lost and not exit_confirmed:
                if exit_mode is not None:
                    handoff_mode: str | None = exit_mode
                elif not offboard_entered:
                    # Cancel an unconfirmed Offboard entry request so the client won't switch later.
                    handoff_mode = initial_mode if initial_mode in _EXIT_MODES else "Hold"
                else:
                    handoff_mode = None
                if handoff_mode is not None:
                    if not exit_requested:
                        client.set_mode(handoff_mode)
                    if not sim_ended:
                        # Keep the last valid setpoint live while stepping a bounded handoff until settled.
                        cleanup_start = float(sim.time)
                        deadline = cleanup_start + dt
                        cleanup_stalled = 0.0
                        cleanup_stepped = False
                        try:
                            while not _mode_settled(client, handoff_mode):
                                if client.mode() not in ("Offboard", initial_mode, handoff_mode):
                                    _cancel_mode(client)
                                    break
                                if max(0.0, float(sim.time) - cleanup_start) + cleanup_stalled >= timeout - _TIME_EPS:
                                    _cancel_mode(client)
                                    break
                                if safety_guard is not None:
                                    c_est = sim.read(path)
                                    c_br = safety_guard.check_state(
                                        c_est,
                                        sim_time_s=float(sim.time),
                                        dt_s=dt if cleanup_stepped else 0.0,
                                        estimate_time_s=_read_estimate_time(),
                                    )
                                    if c_br is not None:
                                        _trigger_breach(c_br)
                                        break
                                if commands:
                                    rr, pr, yr, thr = commands[-1]
                                    client.set_body_rates(roll_rate=rr, pitch_rate=pr, yaw_rate=yr, thrust=thr)
                                before_t = float(sim.time)
                                target_t = min(deadline, cleanup_start + timeout)
                                if not _advance_step(sim, target_t):
                                    break
                                cleanup_stepped = True
                                if float(sim.time) <= before_t:
                                    cleanup_stalled += dt
                                deadline = _next_deadline(cleanup_start, float(sim.time), dt)
                        except Exception:
                            pass
        finally:
            if not rates_stopped:
                client.stop_body_rates()
    return OffboardFlightResult(commands, safety_breach=safety_breach)


__all__ = [
    "DEFAULT_HOVER_THRUST",
    "DEFAULT_OMEGA_MAX",
    "DEFAULT_THRUST_TO_WEIGHT",
    "CtbrPolicyOffboard",
    "OffboardFlightResult",
    "PolicySafetyGuard",
    "SafetyBreach",
    "SafetyGuardConfig",
    "build_ctbr_observation",
    "ctbr_to_px4_rates",
    "fly_policy_offboard",
]
