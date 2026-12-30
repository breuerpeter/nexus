"""Selectable multirotor action adapters mapping policy commands to per-rotor Electronic Speed Controller (ESC) inputs.

Supports four action interfaces on the shared ``RotorPropulsion`` plant without Isaac Lab dependencies so
Central Processing Unit (CPU) unit tests run standalone:

* ``ctbr``: Collective Thrust and Body Rates (CTBR) through the shared :func:`ctbr_to_cmd_batched` mixer.
* ``srt``: Single-Rotor Thrust (SRT) mapping each rotor's normalized command linearly to ``[0, f_max_i]``.
* ``force_torque``: Collective thrust plus direct body-frame torques through :func:`wrench_to_cmd`.
* ``velocity``: World-frame linear velocity plus body yaw-rate setpoint through a geometric tilt-attitude cascade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from nexus_uav.examples._lib import CtbrParams, ctbr_to_cmd_batched, wrench_to_cmd
from nexus_uav.examples._lib.mixer import command_of_speed

ACTION_MODES = ("ctbr", "srt", "force_torque", "velocity")


def _check_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class _FrozenActionModeCfg:
    """Immutable runtime snapshot of :class:`ActionModeCfg` captured at construction."""

    mode: str
    max_torque_xy: float | None
    max_torque_z: float | None
    max_vel_xy: float
    max_vel_z: float
    max_yaw_rate: float
    vel_kp: float
    att_kp: float
    max_tilt_rad: float


@dataclass
class ActionModeCfg:
    """Configuration for the policy-to-rotor action adapter."""

    mode: str = "ctbr"
    max_torque_xy: float | None = None
    max_torque_z: float | None = None
    max_vel_xy: float = 5.0
    max_vel_z: float = 3.0
    max_yaw_rate: float = 3.0
    vel_kp: float = 2.0
    att_kp: float = 6.0
    max_tilt_rad: float = 0.6

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        """Check action mode name and physical gain or limit fields."""
        if self.mode not in ACTION_MODES:
            raise ValueError(f"action_mode.mode must be one of {ACTION_MODES}, got {self.mode!r}")
        if self.max_torque_xy is not None:
            _check_positive("max_torque_xy", self.max_torque_xy)
        if self.max_torque_z is not None:
            _check_positive("max_torque_z", self.max_torque_z)
        for name in ("max_vel_xy", "max_vel_z", "max_yaw_rate", "vel_kp", "att_kp"):
            _check_positive(name, getattr(self, name))
        tilt = _check_positive("max_tilt_rad", self.max_tilt_rad)
        if tilt >= 0.5 * math.pi:
            raise ValueError(f"max_tilt_rad must be < pi/2, got {self.max_tilt_rad!r}")

    def freeze(self) -> _FrozenActionModeCfg:
        """Check bounds and return an immutable snapshot for runtime use."""
        self.check()
        return _FrozenActionModeCfg(
            mode=str(self.mode),
            max_torque_xy=float(self.max_torque_xy) if self.max_torque_xy is not None else None,
            max_torque_z=float(self.max_torque_z) if self.max_torque_z is not None else None,
            max_vel_xy=float(self.max_vel_xy),
            max_vel_z=float(self.max_vel_z),
            max_yaw_rate=float(self.max_yaw_rate),
            vel_kp=float(self.vel_kp),
            att_kp=float(self.att_kp),
            max_tilt_rad=float(self.max_tilt_rad),
        )


@wp.struct
class _VelocityParams:
    gravity: float
    max_vel_xy: float
    max_vel_z: float
    max_yaw_rate: float
    vel_kp: float
    att_kp: float
    tan_max_tilt: float


@wp.kernel
def _srt_to_cmd_batched(
    action: wp.array2d(dtype=float),
    kf: wp.array(dtype=float),
    lines: wp.array(dtype=wp.vec3),
    max_thrust: wp.array(dtype=float),
    out_cmd: wp.array2d(dtype=float),
):
    """Map per-rotor normalized commands in ``[-1, 1]`` linearly to thrust ``[0, max_thrust]``."""
    n, i = wp.tid()
    thr = (wp.clamp(action[n, i], -1.0, 1.0) + 1.0) * 0.5
    f = wp.max(thr * max_thrust[i], 0.0)
    if f <= 0.0:
        out_cmd[n, i] = wp.nan
    else:
        out_cmd[n, i] = command_of_speed(wp.sqrt(f / kf[i]), lines[i])


@wp.kernel
def _force_torque_to_cmd_batched(
    action: wp.array2d(dtype=float),
    thrust_to_weight: float,
    weight: float,
    max_torque_xy: float,
    max_torque_z: float,
    B_inv: wp.array2d(dtype=float),
    kf: wp.array(dtype=float),
    lines: wp.array(dtype=wp.vec3),
    nr: int,
    out_cmd: wp.array2d(dtype=float),
):
    """Map ``[collective, tau_x, tau_y, tau_z]`` directly through ``B_inv`` with no inner rate loop."""
    n = wp.tid()
    thr = (wp.clamp(action[n, 0], -1.0, 1.0) + 1.0) * 0.5
    wrench = wp.vec4(
        thrust_to_weight * weight * thr,
        wp.clamp(action[n, 1], -1.0, 1.0) * max_torque_xy,
        wp.clamp(action[n, 2], -1.0, 1.0) * max_torque_xy,
        wp.clamp(action[n, 3], -1.0, 1.0) * max_torque_z,
    )
    wrench_to_cmd(wrench, B_inv, kf, lines, nr, n, out_cmd)


@wp.kernel
def _velocity_to_cmd_batched(
    action: wp.array2d(dtype=float),
    p: CtbrParams,
    vp: _VelocityParams,
    quat: wp.array(dtype=wp.quat),
    lin_vel_w: wp.array(dtype=wp.vec3),
    omega_w: wp.array(dtype=wp.vec3),
    B_inv: wp.array2d(dtype=float),
    kf: wp.array(dtype=float),
    lines: wp.array(dtype=wp.vec3),
    nr: int,
    out_cmd: wp.array2d(dtype=float),
):
    """Track world-frame velocity and body yaw-rate setpoints through a geometric attitude and rate cascade."""
    n = wp.tid()
    v_des = wp.vec3(
        wp.clamp(action[n, 0], -1.0, 1.0) * vp.max_vel_xy,
        wp.clamp(action[n, 1], -1.0, 1.0) * vp.max_vel_xy,
        wp.clamp(action[n, 2], -1.0, 1.0) * vp.max_vel_z,
    )
    a_des = vp.vel_kp * (v_des - lin_vel_w[n])
    mass = p.weight / vp.gravity
    f_des = mass * (a_des + wp.vec3(0.0, 0.0, vp.gravity))
    fz = wp.max(f_des[2], 0.1 * p.weight)
    fx, fy = f_des[0], f_des[1]
    f_xy = wp.sqrt(fx * fx + fy * fy)
    max_xy = fz * vp.tan_max_tilt
    if f_xy > max_xy and f_xy > 1e-6:
        scale = max_xy / f_xy
        fx = fx * scale
        fy = fy * scale
    f_clamped = wp.vec3(fx, fy, fz)
    z_des = wp.normalize(f_clamped)
    q = quat[n]
    z_cur = wp.quat_rotate(q, wp.vec3(0.0, 0.0, p.thrust_sign))
    thrust = wp.clamp(wp.dot(f_clamped, z_cur), 0.0, p.thrust_to_weight * p.weight)
    e_w = wp.cross(z_cur, z_des)
    if wp.dot(z_cur, z_des) < 0.0:
        en = wp.length(e_w)
        e_w = e_w / en if en > 1e-6 else wp.quat_rotate(q, wp.vec3(1.0, 0.0, 0.0))
    e_b = wp.quat_rotate_inv(q, e_w)
    omega_des = wp.vec3(
        wp.clamp(vp.att_kp * e_b[0], -p.omega_max, p.omega_max),
        wp.clamp(vp.att_kp * e_b[1], -p.omega_max, p.omega_max),
        wp.clamp(action[n, 3], -1.0, 1.0) * vp.max_yaw_rate,
    )
    omega_b = wp.quat_rotate_inv(q, omega_w[n])
    d = omega_des - omega_b
    g = p.rate_gain
    tau = wp.vec3(p.inertia[0] * g * d[0], p.inertia[1] * g * d[1], p.inertia[2] * g * d[2])
    tau = tau + p.gyro_ff * wp.cross(omega_b, wp.cw_mul(p.inertia, omega_b))
    wrench_to_cmd(wp.vec4(thrust, tau[0], tau[1], tau[2]), B_inv, kf, lines, nr, n, out_cmd)


def _max_rotor_thrust(kf: np.ndarray, rpm_max: np.ndarray) -> np.ndarray:
    """Compute each rotor's achievable thrust from ``kf`` and ``RotorPropulsion.rpm_max``."""
    omega_max = rpm_max * (2.0 * math.pi / 60.0)
    return (kf * np.square(omega_max)).astype(np.float32)


def _default_torque_limits(B_inv: np.ndarray, max_thrust: np.ndarray, weight: float) -> tuple[float, float]:
    """Derive symmetric hover torque authority ``(max_torque_xy, max_torque_z)`` from ``B_inv`` and rotor ceilings."""
    if np.linalg.matrix_rank(B_inv) < 4:
        return 0.0, 0.0
    f_hover = B_inv[:, 0] * weight
    margin = np.maximum(np.minimum(f_hover, max_thrust - f_hover), 0.0)

    def _axis_limit(col: int) -> float:
        sens = np.abs(B_inv[:, col])
        active = sens > 1e-12
        if not np.any(active):
            return 0.0
        return 0.5 * float(np.min(margin[active] / sens[active]))

    return min(_axis_limit(1), _axis_limit(2)), _axis_limit(3)


def _check_wp_shape(name: str, arr: wp.array, expected: tuple[int, ...]) -> None:
    if tuple(arr.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(arr.shape)}")


class ActionAdapter:
    """Device-native action adapter translating policy commands into per-rotor ESC inputs."""

    def __init__(
        self,
        cfg: ActionModeCfg | _FrozenActionModeCfg,
        *,
        num_envs: int,
        num_rotors: int,
        B_inv: wp.array,
        B_inv_host: np.ndarray,
        kf: wp.array,
        lines: wp.array,
        kf_host: np.ndarray,
        rpm_max_host: np.ndarray,
        ctbr_params: CtbrParams,
        gravity: float = 9.81,
        device: str = "cuda:0",
    ) -> None:
        self._cfg = cfg if isinstance(cfg, _FrozenActionModeCfg) else cfg.freeze()
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
        if isinstance(num_rotors, bool) or not isinstance(num_rotors, int) or num_rotors < 1:
            raise ValueError(f"num_rotors must be an integer >= 1, got {num_rotors!r}")
        kf_arr = np.asarray(kf_host, dtype=np.float64)
        rpm_arr = np.asarray(rpm_max_host, dtype=np.float64)
        B_inv_arr = np.asarray(B_inv_host, dtype=np.float64)
        if kf_arr.shape != (num_rotors,) or not (np.all(np.isfinite(kf_arr)) and np.all(kf_arr > 0.0)):
            raise ValueError(f"kf_host must have shape ({num_rotors},) with finite positive entries")
        if rpm_arr.shape != (num_rotors,) or not (np.all(np.isfinite(rpm_arr)) and np.all(rpm_arr > 0.0)):
            raise ValueError(f"rpm_max_host must have shape ({num_rotors},) with finite positive entries")
        if B_inv_arr.shape != (num_rotors, 4) or not np.all(np.isfinite(B_inv_arr)):
            raise ValueError(f"B_inv_host must have shape ({num_rotors}, 4) with finite entries")
        _check_wp_shape("B_inv", B_inv, (num_rotors, 4))
        _check_wp_shape("kf", kf, (num_rotors,))
        _check_wp_shape("lines", lines, (num_rotors,))
        self.mode = self._cfg.mode
        if self.mode != "srt":
            _check_positive("ctbr_params.weight", float(ctbr_params.weight))
            _check_positive("ctbr_params.thrust_to_weight", float(ctbr_params.thrust_to_weight))
        if self.mode in ("ctbr", "velocity"):
            _check_positive("ctbr_params.rate_gain", float(ctbr_params.rate_gain))
            _check_positive("ctbr_params.omega_max", float(ctbr_params.omega_max))
            for axis, val in zip(
                ("x", "y", "z"),
                (ctbr_params.inertia[0], ctbr_params.inertia[1], ctbr_params.inertia[2]),
                strict=True,
            ):
                _check_positive(f"ctbr_params.inertia.{axis}", float(val))
        if self.mode == "velocity" and abs(float(ctbr_params.thrust_sign)) != 1.0:
            raise ValueError(f"ctbr_params.thrust_sign must be -1.0 or +1.0, got {ctbr_params.thrust_sign!r}")
        self.num_envs = num_envs
        self.num_rotors = num_rotors
        self.action_dim = self.num_rotors if self.mode == "srt" else 4
        self.device = device
        self._B_inv = B_inv
        self._kf = kf
        self._lines = lines
        self._ctbr_params = ctbr_params
        max_thrust_np = _max_rotor_thrust(kf_arr, rpm_arr)
        self.max_rotor_thrust_host = max_thrust_np
        self._max_rotor_thrust = wp.array(max_thrust_np, dtype=float, device=device)
        auto_xy, auto_z = _default_torque_limits(B_inv_arr, max_thrust_np, float(ctbr_params.weight))
        self.max_torque_xy = self._cfg.max_torque_xy if self._cfg.max_torque_xy is not None else auto_xy
        self.max_torque_z = self._cfg.max_torque_z if self._cfg.max_torque_z is not None else auto_z
        if self.mode == "force_torque" and (self.max_torque_xy <= 0.0 or self.max_torque_z <= 0.0):
            raise ValueError(
                "force_torque mode needs positive symmetric hover torque authority along roll, pitch, and yaw; "
                f"derived ({self.max_torque_xy!r}, {self.max_torque_z!r}) from B_inv and rotor ceilings"
            )
        self._vel_params = _VelocityParams()
        self._vel_params.gravity = _check_positive("gravity", gravity)
        self._vel_params.max_vel_xy = self._cfg.max_vel_xy
        self._vel_params.max_vel_z = self._cfg.max_vel_z
        self._vel_params.max_yaw_rate = self._cfg.max_yaw_rate
        self._vel_params.vel_kp = self._cfg.vel_kp
        self._vel_params.att_kp = self._cfg.att_kp
        self._vel_params.tan_max_tilt = float(math.tan(self._cfg.max_tilt_rad))

    @property
    def cfg(self) -> _FrozenActionModeCfg:
        return self._cfg

    def to_rotor_commands(
        self,
        action_2d: wp.array,
        action_vec4: wp.array | None,
        quat: wp.array,
        lin_vel_w: wp.array,
        omega_w: wp.array,
        out_cmd: wp.array,
    ) -> None:
        """Launch the configured mode's Warp kernel to populate ``out_cmd`` of shape ``(num_envs, num_rotors)``."""
        _check_wp_shape("out_cmd", out_cmd, (self.num_envs, self.num_rotors))
        if self.mode == "ctbr":
            if action_vec4 is None:
                raise ValueError("ctbr mode requires action_vec4 of shape (num_envs,)")
            _check_wp_shape("action_vec4", action_vec4, (self.num_envs,))
            _check_wp_shape("quat", quat, (self.num_envs,))
            _check_wp_shape("omega_w", omega_w, (self.num_envs,))
            wp.launch(
                ctbr_to_cmd_batched,
                dim=self.num_envs,
                inputs=(
                    action_vec4,
                    self._ctbr_params,
                    quat,
                    omega_w,
                    self._B_inv,
                    self._kf,
                    self._lines,
                    self.num_rotors,
                ),
                outputs=(out_cmd,),
                device=self.device,
            )
        elif self.mode == "srt":
            _check_wp_shape("action_2d", action_2d, (self.num_envs, self.action_dim))
            wp.launch(
                _srt_to_cmd_batched,
                dim=(self.num_envs, self.num_rotors),
                inputs=(action_2d, self._kf, self._lines, self._max_rotor_thrust),
                outputs=(out_cmd,),
                device=self.device,
            )
        elif self.mode == "force_torque":
            _check_wp_shape("action_2d", action_2d, (self.num_envs, self.action_dim))
            wp.launch(
                _force_torque_to_cmd_batched,
                dim=self.num_envs,
                inputs=(
                    action_2d,
                    self._ctbr_params.thrust_to_weight,
                    self._ctbr_params.weight,
                    self.max_torque_xy,
                    self.max_torque_z,
                    self._B_inv,
                    self._kf,
                    self._lines,
                    self.num_rotors,
                ),
                outputs=(out_cmd,),
                device=self.device,
            )
        else:
            _check_wp_shape("action_2d", action_2d, (self.num_envs, self.action_dim))
            _check_wp_shape("quat", quat, (self.num_envs,))
            _check_wp_shape("lin_vel_w", lin_vel_w, (self.num_envs,))
            _check_wp_shape("omega_w", omega_w, (self.num_envs,))
            wp.launch(
                _velocity_to_cmd_batched,
                dim=self.num_envs,
                inputs=(
                    action_2d,
                    self._ctbr_params,
                    self._vel_params,
                    quat,
                    lin_vel_w,
                    omega_w,
                    self._B_inv,
                    self._kf,
                    self._lines,
                    self.num_rotors,
                ),
                outputs=(out_cmd,),
                device=self.device,
            )


__all__ = ["ACTION_MODES", "ActionAdapter", "ActionModeCfg"]
