"""Stream a Collective Thrust and Body Rates (CTBR) policy to PX4 Offboard mode.

Bridges a Reinforcement Learning (RL) policy trained on ``Nexus-Quad-GoTo-Direct-v0`` (or any
compatible 16-D CTBR policy) onto PX4 Software In The Loop (SITL) through
:meth:`nexus_uav.px4.OffboardClient.set_body_rates`.

The action layout matches :func:`nexus_uav.examples._lib.mixer.ctbr_rate_loop`:

- ``action[0]`` in ``[-1, 1]`` maps linearly to ``[0, thrust_to_weight * weight]``, scaled by the
  vehicle's normalized hover thrust fraction into PX4's ``[0, 1]`` collective thrust setpoint.
- ``action[1:4]`` in ``[-1, 1]`` maps to Forward Right Down (FRD) body rates in radians per second
  via ``action[1:4] * omega_max``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav.examples._lib.observation import ACTION_DIM

DEFAULT_OMEGA_MAX = 6.0  # rad/s, matching QuadcopterNewtonEnvCfg.omega_max
DEFAULT_THRUST_TO_WEIGHT = 1.9  # matching QuadcopterNewtonEnvCfg.thrust_to_weight
DEFAULT_HOVER_THRUST = 0.5  # normalized PX4 hover collective (MPC_THR_HOVER)


def _as_finite_float(name: str, raw: float) -> float:
    """Convert a real numeric scalar to a finite float, rejecting booleans."""
    if isinstance(raw, bool | np.bool_):
        raise ValueError(f"{name} must be a finite number, not bool: {raw!r}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


def _as_finite_vec(name: str, raw: Sequence[float] | np.ndarray, size: int) -> np.ndarray:
    """Convert a sequence or array to a finite 1-D ``float64`` vector of length ``size``."""
    arr = np.asarray(raw, dtype=np.float64).reshape(size)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite, got {arr.tolist()}")
    return arr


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


def _advance_sim(sim: Any, dt_s: float) -> bool:
    """Step ``sim`` forward by ``dt_s`` sim seconds; return ``False`` if the run stops early."""
    t0 = float(sim.time)
    while float(sim.time) - t0 < dt_s - 1e-9:
        if not sim.step():
            return False
    return True


def _quat_xyzw_to_matrix_np(quat_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Rotation matrix ``R`` (body to world) from an ``xyzw`` quaternion."""
    q = _as_finite_vec("quat_xyzw", quat_xyzw, 4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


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
    """Build the 12-D or 16-D CTBR policy observation in NumPy without importing torch.

    Matches :func:`nexus_uav.examples._lib.observation.observation_from_state`:
    ``[lin_vel_b, ang_vel_b, projected_gravity_b, goal_rel_b, (prev_action)]``.

    Args:
        pos_w: Vehicle world position ``(x, y, z)`` in meters.
        quat_xyzw: Body-to-world orientation quaternion in ``(x, y, z, w)`` order; a zero-norm
            quaternion falls back to the identity rotation.
        lin_vel_w: Vehicle world-frame linear velocity ``(vx, vy, vz)`` in meters per second.
        ang_vel_w: Vehicle world-frame angular velocity ``(wx, wy, wz)`` in radians per second.
        goal_w: Target world position ``(x, y, z)`` in meters.
        prev_action: Earlier clamped length-4 CTBR action appended for 16-D policies, or ``None``
            for a 12-D kinematic observation.
        gravity_dir_w: Unit gravity direction vector in world coordinates.

    Returns:
        1-D ``float32`` observation array of length 12 (when ``prev_action`` is ``None``) or 16.

    Raises:
        ValueError: If any input has the wrong element count or has non-finite values.
    """
    rot_t = _quat_xyzw_to_matrix_np(quat_xyzw).T
    pos = _as_finite_vec("pos_w", pos_w, 3)
    lin_b = rot_t @ _as_finite_vec("lin_vel_w", lin_vel_w, 3)
    ang_b = rot_t @ _as_finite_vec("ang_vel_w", ang_vel_w, 3)
    grav_b = rot_t @ _as_finite_vec("gravity_dir_w", gravity_dir_w, 3)
    goal_b = rot_t @ (_as_finite_vec("goal_w", goal_w, 3) - pos)
    parts = [lin_b, ang_b, grav_b, goal_b]
    if prev_action is not None:
        parts.append(_as_finite_vec("prev_action", prev_action, ACTION_DIM))
    return np.concatenate(parts).astype(np.float32)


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
        ValueError: If ``action`` has non-finite values or any scaling parameter is invalid.
    """
    omega, ttw, hover = _validate_rate_params(
        omega_max=omega_max,
        thrust_to_weight=thrust_to_weight,
        hover_thrust=hover_thrust,
    )
    arr = _as_finite_vec("CTBR action", action, ACTION_DIM)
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
        include_prev_action: bool = True,
    ) -> CtbrPolicyOffboard:
        """Load an exported TorchScript policy and wrap it for PX4 Offboard streaming.

        Args:
            policy_path: Path to the exported TorchScript policy archive.
            device: Torch device string passed to ``torch.jit.load`` (for example ``"cpu"``).
            omega_max: Peak commanded body rate in radians per second.
            thrust_to_weight: Collective thrust-to-weight ratio at ``action[0] == +1``.
            hover_thrust: Normalized PX4 collective thrust fraction required to hover.
            action_clip: Symmetric clamp in ``(0, 1]`` applied to policy outputs.
            include_prev_action: Append the earlier clamped action to form the 16-D observation.

        Returns:
            A configured :class:`CtbrPolicyOffboard` wrapping the loaded TorchScript module.

        Raises:
            ValueError: If any scaling or clip parameter is a bool, non-finite, or out of bounds.
        """
        omega, ttw, hover = _validate_rate_params(
            omega_max=omega_max,
            thrust_to_weight=thrust_to_weight,
            hover_thrust=hover_thrust,
        )
        clip = _validate_action_clip(action_clip)

        import torch

        module = torch.jit.load(str(policy_path), map_location=device)
        module.eval()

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
            include_prev_action=include_prev_action,
        )

    def reset(self) -> None:
        """Clear the held earlier action before starting a new rollout."""
        self._prev_action[:] = 0.0

    def step(
        self,
        pose: Any,
        goal_w: Sequence[float] | np.ndarray,
        client: Any,
    ) -> tuple[float, float, float, float]:
        """Run the policy on ``pose`` and push the resulting CTBR setpoint to ``client``.

        Args:
            pose: State snapshot exposing ``position``, ``orientation``, ``linear_velocity``, and
                ``angular_velocity`` (for example, ``sim.read(f"vehicle/body/{sim.base_body}")``).
            goal_w: Target world position in meters.
            client: :class:`~nexus_uav.px4.OffboardClient` exposing ``set_body_rates``.

        Returns:
            Streamed tuple ``(roll_rate, pitch_rate, yaw_rate, thrust)``.

        Raises:
            ValueError: If the policy produces a non-finite action; ``_prev_action`` stays intact.
        """
        obs = build_ctbr_observation(
            pose.position,
            pose.orientation,
            pose.linear_velocity,
            pose.angular_velocity,
            goal_w,
            prev_action=self._prev_action if self.include_prev_action else None,
        )
        raw = np.asarray(self._policy(obs), dtype=np.float32).reshape(ACTION_DIM)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"policy returned non-finite action {raw.tolist()}")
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


def fly_policy_offboard(
    sim: Any,
    client: Any,
    driver: CtbrPolicyOffboard,
    goal_w: Sequence[float] | np.ndarray,
    *,
    duration_s: float,
    policy_dt: float = 0.02,
    prestream_s: float = 0.5,
    offboard_timeout_s: float = 5.0,
    exit_mode: str | None = "Hold",
    state_path: str | None = None,
) -> list[tuple[float, float, float, float]]:
    """Pre-stream CTBR setpoints, confirm PX4 Offboard mode, and step ``driver`` for ``duration_s``.

    PX4 rejects switching into Offboard mode unless a live setpoint stream is already arriving. This
    helper resets ``driver``, streams ``prestream_s`` of policy outputs, requests ``"Offboard"`` and
    keeps streaming until ``client.mode()`` confirms it, resets ``driver`` again so pre-stream outputs
    don't leak into active flight observations, then flies for ``duration_s``. On exit it transitions
    PX4 to ``exit_mode`` before stopping the body-rate stream, and stops early if ``sim.step()`` ends.

    Args:
        sim: Running :class:`~nexus_uav.Sim` exposing ``base_body``, ``read``, ``time``, and ``step``.
        client: :class:`~nexus_uav.px4.OffboardClient` exposing ``set_body_rates``, ``set_mode``,
            ``mode``, and ``stop_body_rates``.
        driver: Stateful :class:`CtbrPolicyOffboard` instance.
        goal_w: Target world position in meters.
        duration_s: Active Offboard flight duration in sim seconds.
        policy_dt: Policy step interval in sim seconds.
        prestream_s: Sim seconds to pre-stream before requesting Offboard mode.
        offboard_timeout_s: Sim-time budget for PX4 to confirm Offboard mode.
        exit_mode: Flight mode requested before stopping the rate stream on exit, or ``None`` to skip.
        state_path: Signal path override; defaults to ``f"vehicle/body/{sim.base_body}"``.

    Returns:
        List of ``(roll_rate, pitch_rate, yaw_rate, thrust)`` tuples streamed during the call.

    Raises:
        ValueError: If any timing parameter is non-finite or out of range.
        TimeoutError: If PX4 doesn't confirm Offboard mode within ``offboard_timeout_s`` sim seconds.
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

    path = state_path or f"vehicle/body/{sim.base_body}"
    commands: list[tuple[float, float, float, float]] = []
    prestream_steps = 0 if pre == 0.0 else max(1, round(pre / dt))
    flight_steps = 0 if dur == 0.0 else max(1, round(dur / dt))
    offboard_requested = False
    exit_requested = False
    sim_ended = False

    driver.reset()
    try:
        for _ in range(prestream_steps):
            commands.append(driver.step(sim.read(path), goal_w, client))
            if not _advance_sim(sim, dt):
                sim_ended = True
                return commands
        client.set_mode("Offboard")
        offboard_requested = True
        if client.mode() != "Offboard":
            wait_start = float(sim.time)
            while client.mode() != "Offboard":
                elapsed = float(sim.time) - wait_start
                remaining = timeout - elapsed
                if remaining <= 1e-9:
                    raise TimeoutError(
                        f"PX4 did not confirm Offboard mode within {timeout}s of sim time (mode={client.mode()!r})"
                    )
                commands.append(driver.step(sim.read(path), goal_w, client))
                if not _advance_sim(sim, min(dt, remaining)):
                    sim_ended = True
                    return commands
        # Clear pre-stream actions so flight step 0 starts from a clean zero prev_action.
        driver.reset()
        for _ in range(flight_steps):
            commands.append(driver.step(sim.read(path), goal_w, client))
            if not _advance_sim(sim, dt):
                sim_ended = True
                break
        if offboard_requested and exit_mode is not None and not sim_ended:
            client.set_mode(exit_mode)
            exit_requested = True
            if client.mode() != exit_mode:
                exit_start = float(sim.time)
                while client.mode() != exit_mode:
                    elapsed = float(sim.time) - exit_start
                    remaining = timeout - elapsed
                    if remaining <= 1e-9:
                        break
                    commands.append(driver.step(sim.read(path), goal_w, client))
                    if not _advance_sim(sim, min(dt, remaining)):
                        sim_ended = True
                        break
    finally:
        try:
            if offboard_requested and exit_mode is not None and not exit_requested:
                client.set_mode(exit_mode)
        finally:
            client.stop_body_rates()
    return commands


__all__ = [
    "DEFAULT_HOVER_THRUST",
    "DEFAULT_OMEGA_MAX",
    "DEFAULT_THRUST_TO_WEIGHT",
    "CtbrPolicyOffboard",
    "build_ctbr_observation",
    "ctbr_to_px4_rates",
    "fly_policy_offboard",
]
