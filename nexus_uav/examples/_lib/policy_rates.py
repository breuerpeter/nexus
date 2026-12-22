"""Stream a Collective Thrust and Body Rates (CTBR) policy to PX4 Offboard mode.

Bridges a Reinforcement Learning (RL) policy trained on ``Nexus-Quad-GoTo-Direct-v0`` (or any
compatible 12-D / 16-D CTBR policy) onto PX4 Software In The Loop (SITL) through
:meth:`nexus_uav.px4.OffboardClient.set_body_rates`.

Observations come from the single-source :func:`nexus_uav.examples._lib.observation.build_observation`
over an estimator's ``estimate`` signal, never from physics ground truth. The action layout matches
:func:`nexus_uav.examples._lib.mixer.ctbr_rate_loop`:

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

from nexus_uav.examples._lib.observation import ACTION_DIM, build_observation

DEFAULT_OMEGA_MAX = 6.0  # rad/s, matching QuadcopterNewtonEnvCfg.omega_max
DEFAULT_THRUST_TO_WEIGHT = 1.9  # matching QuadcopterNewtonEnvCfg.thrust_to_weight
DEFAULT_HOVER_THRUST = 0.5  # normalized PX4 hover collective (MPC_THR_HOVER)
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
    if not sim.step():
        return False
    while float(sim.time) < target_t - 1e-9:
        if not sim.step():
            return False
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

    Produces the bit-exact 12-D or 16-D ``float32`` CTBR observation:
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
) -> list[tuple[float, float, float, float]]:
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

    Returns:
        List of ``(roll_rate, pitch_rate, yaw_rate, thrust)`` tuples streamed during the call.

    Raises:
        KeyError: If no estimator ``estimate`` signal exists on ``sim``.
        TypeError: If ``on_active_end`` isn't ``None`` and isn't callable.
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

    path = _resolve_estimate_path(sim, state_path)
    commands: list[tuple[float, float, float, float]] = []
    initial_mode = expected_initial_mode if expected_initial_mode is not None else client.mode()
    offboard_requested = False
    offboard_entered = False
    exit_requested = False
    exit_confirmed = False
    mode_lost = False
    sim_ended = False
    goal_fn = goal_w if callable(goal_w) else None
    last_goal: Sequence[float] | np.ndarray | None = None if goal_fn is not None else goal_w

    def _goal_for(elapsed_s: float | None, estimate: Any) -> Sequence[float] | np.ndarray:
        nonlocal last_goal
        if goal_fn is None:
            assert last_goal is not None
            return last_goal
        resolved = goal_fn(elapsed_s, estimate)
        last_goal = resolved
        return resolved

    driver.reset()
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
            commands.append(driver.step(est, _goal_for(None, est), client))
            if not _advance_step(sim, min(deadline, pre_end)):
                sim_ended = True
                if expected_initial_mode is not None and client.mode() != expected_initial_mode:
                    mode_lost = True
                    raise RuntimeError(
                        f"PX4 entered unexpected mode {client.mode()!r} during pre-stream "
                        f"(expected {expected_initial_mode!r})"
                    )
                return commands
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
                commands.append(driver.step(est, _goal_for(None, est), client))
                target_t = min(deadline, wait_start + timeout)
                if not _advance_step(sim, target_t):
                    sim_ended = True
                    live_mode = client.mode()
                    if live_mode not in (initial_mode, "Offboard"):
                        mode_lost = True
                        _cancel_mode(client)
                        raise RuntimeError(f"PX4 entered unexpected mode {live_mode!r} while waiting for Offboard mode")
                    return commands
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
            commands.append(driver.step(est, _goal_for(elapsed, est), client))
            if not _advance_step(sim, min(deadline, flight_end)):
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
                    exit_goal = last_goal if last_goal is not None else _goal_for(None, est)
                    commands.append(driver.step(est, exit_goal, client))
                    target_t = min(deadline, exit_start + timeout)
                    if not _advance_step(sim, target_t):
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
            if offboard_entered and not exit_requested and client.mode() != "Offboard":
                mode_lost = True
            elif offboard_requested and not offboard_entered and client.mode() not in (initial_mode, "Offboard"):
                mode_lost = True
                _cancel_mode(client)
            elif exit_requested and exit_mode is not None and client.mode() not in ("Offboard", exit_mode):
                mode_lost = True
                _cancel_mode(client)
            if offboard_requested and not mode_lost and not exit_confirmed:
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
                        try:
                            while not _mode_settled(client, handoff_mode):
                                if client.mode() not in ("Offboard", initial_mode, handoff_mode):
                                    _cancel_mode(client)
                                    break
                                if float(sim.time) - cleanup_start >= timeout - 1e-9:
                                    _cancel_mode(client)
                                    break
                                if commands:
                                    rr, pr, yr, thr = commands[-1]
                                    client.set_body_rates(roll_rate=rr, pitch_rate=pr, yaw_rate=yr, thrust=thr)
                                target_t = min(deadline, cleanup_start + timeout)
                                if not _advance_step(sim, target_t):
                                    break
                                deadline = _next_deadline(cleanup_start, float(sim.time), dt)
                        except Exception:
                            pass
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
