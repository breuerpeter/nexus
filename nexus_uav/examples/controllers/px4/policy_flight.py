#!/usr/bin/env python3
# Acronyms: Collective Thrust and Body Rates (CTBR), Forward Right Down (FRD), Forward Left Up (FLU), Software In The Loop (SITL), Reinforcement Learning (RL), Central Processing Unit (CPU), Real Time Factor (RTF), Multi-Layer Perceptron (MLP), Open Neural Network Exchange (ONNX), Return To Launch (RTL).
"""Stream a CTBR policy to stock PX4 SITL over Offboard body-rate setpoints.

Flies the openly licensed ``quad`` vehicle (or another PX4-declared catalog vehicle such as
``astro_max_base``) through stock PX4 SITL via :func:`nexus_uav.examples._lib.policy_rates.fly_policy_offboard`:
takeoff under PX4, switch to Offboard CTBR control to track a short waypoint tour, hand back to Hold,
and land. Pass ``--policy <path-to>/exported/policy.pt`` to deploy a TorchScript export from
``Nexus-Quad-GoTo-Direct-v0`` (16-D with earlier action or 12-D kinematic observation -> 4-D CTBR
action ``[thrust, wx, wy, wz]``); with no ``--policy``, :class:`AnalyticCtbrPolicy` runs offline.

    uv run --extra px4 --extra policy -m nexus_uav.examples px4_policy
    uv run --extra px4 --extra policy -m nexus_uav.examples px4_policy --policy exported/policy.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

import nexus_uav as nx
from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
from nexus_uav.examples._lib import dump_run
from nexus_uav.examples._lib.observation import OBS_DIM
from nexus_uav.examples._lib.policy_rates import (
    DEFAULT_HOVER_THRUST,
    DEFAULT_OMEGA_MAX,
    DEFAULT_THRUST_TO_WEIGHT,
    CtbrPolicyOffboard,
    PolicySafetyGuard,
    SafetyGuardConfig,
    build_ctbr_observation,
    fly_policy_offboard,
)
from nexus_uav.examples.controllers.px4.log_warnings import px4_warnings
from nexus_uav.px4 import OffboardClient

VEHICLE, SCENE, DEFAULT_DEVICE = "quad", "empty", "cpu"
TAKEOFF_ALT = 2.5  # initial PX4 takeoff altitude in meters
# Short goal-relative waypoint tour matching Nexus-Quad-GoTo-Direct-v0 step scales (~1.5 m legs).
WAYPOINT_OFFSETS: tuple[tuple[float, float, float], ...] = ((1.5, 0.0, 2.5), (1.5, 1.5, 3.0), (0.0, 0.0, 2.5))
LEG_DURATION_S, POLICY_DT, PRESTREAM_S, OFFBOARD_TIMEOUT_S = 6.0, 0.02, 0.5, 5.0
WAYPOINT_TOL_M, DEFAULT_TIMEOUT_S, HOLD_TIMEOUT_S, LAND_TIMEOUT_S = 0.75, 180.0, 15.0, 60.0
# Steady hover collective fractions for shipped PX4 vehicles under linear PX4 allocation.
HOVER_THRUST_BY_VEHICLE: dict[str, float] = {"quad": 0.586, "astro_max_base": 0.57}
_GRAVITY = 9.81


@dataclass(frozen=True)
class AnalyticCtbrPolicy:
    """Deterministic cascaded position, velocity, and attitude CTBR policy for FRD quadrotors.

    Consumes the 12-D kinematic prefix of :func:`build_ctbr_observation` (accepting 12-D and 16-D
    observations) and emits a bounded 4-D ``float32`` CTBR action ``[thrust, wx, wy, wz]`` in ``[-1, 1]``.
    """

    thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT
    omega_max: float = DEFAULT_OMEGA_MAX
    kp_xy: float = 1.0
    kv_xy: float = 2.0
    kp_z: float = 1.2
    kv_z: float = 2.5
    kp_att: float = 4.0
    max_speed_xy: float = 1.5
    max_speed_z: float = 1.0
    tilt_limit: float = 0.35

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Map a 12-D or 16-D CTBR observation to a bounded 4-D ``float32`` CTBR action."""
        vec = np.asarray(obs, dtype=np.float64).reshape(-1)
        if vec.size < OBS_DIM:
            raise ValueError(f"expected at least {OBS_DIM} observation values, got {vec.size}")
        lin_b, grav_b, goal_b = vec[0:3], vec[6:9], vec[9:12]

        # Recover FRD roll and pitch from projected gravity and rotate errors into a level heading frame.
        roll = math.atan2(float(grav_b[1]), float(grav_b[2]))
        pitch = math.atan2(-float(grav_b[0]), math.hypot(float(grav_b[1]), float(grav_b[2])))
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        r_level = np.array([[cp, sp * sr, sp * cr], [0.0, cr, -sr], [-sp, cp * sr, cp * cr]], dtype=np.float64)
        goal_h, vel_h = r_level @ goal_b, r_level @ lin_b

        # Horizontal velocity-clamped position control mapped to FRD roll and pitch tilt targets.
        v_des_xy = self.kp_xy * goal_h[:2]
        speed_xy = float(np.linalg.norm(v_des_xy))
        if speed_xy > self.max_speed_xy:
            v_des_xy = v_des_xy * (self.max_speed_xy / speed_xy)
        a_des_xy = self.kv_xy * (v_des_xy - vel_h[:2])
        roll_des = float(np.clip(math.atan2(float(a_des_xy[1]), _GRAVITY), -self.tilt_limit, self.tilt_limit))
        pitch_des = float(np.clip(-math.atan2(float(a_des_xy[0]), _GRAVITY), -self.tilt_limit, self.tilt_limit))

        # Vertical control along level FRD +Z (down) with tilt-compensated collective thrust.
        v_des_z = float(np.clip(self.kp_z * float(goal_h[2]), -self.max_speed_z, self.max_speed_z))
        a_des_z = self.kv_z * (v_des_z - float(vel_h[2]))
        thrust_ratio = (1.0 - a_des_z / _GRAVITY) / max(float(grav_b[2]), 0.5)
        a_thrust = float(np.clip(2.0 * thrust_ratio / self.thrust_to_weight - 1.0, -1.0, 1.0))

        # Outer attitude loop emits target FRD body rates for PX4's inner rate controller.
        return np.array(
            [
                a_thrust,
                float(np.clip(self.kp_att * (roll_des - roll) / self.omega_max, -1.0, 1.0)),
                float(np.clip(self.kp_att * (pitch_des - pitch) / self.omega_max, -1.0, 1.0)),
                0.0,
            ],
            dtype=np.float32,
        )


def default_hover_thrust(vehicle: str) -> float:
    """Return the calibrated PX4 hover collective fraction for ``vehicle``."""
    return HOVER_THRUST_BY_VEHICLE.get(vehicle, DEFAULT_HOVER_THRUST)


def default_safety_guard(waypoints: Sequence[Sequence[float]]) -> PolicySafetyGuard:
    """Build a :class:`PolicySafetyGuard` enclosing ``waypoints`` in world FLU (Z-up) meters."""
    xs, ys, zs = ([float(w[i]) for w in waypoints] for i in range(3))
    return PolicySafetyGuard(
        SafetyGuardConfig(
            min_xyz=(min(xs) - 5.0, min(ys) - 5.0, max(0.3, min(zs) - 2.0)),
            max_xyz=(max(xs) + 5.0, max(ys) + 5.0, max(zs) + 5.0),
            max_tilt_deg=60.0,
            max_speed_m_s=8.0,
            max_estimate_age_s=0.5,
            max_rate_slew_rad_s2=40.0,
            max_thrust_slew_per_s=4.0,
        )
    )


def load_policy_driver(
    policy_path: str | Path | None,
    *,
    device: str = "cpu",
    providers: Sequence[str] | None = None,
    omega_max: float = DEFAULT_OMEGA_MAX,
    thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
    hover_thrust: float = DEFAULT_HOVER_THRUST,
    action_clip: float = 1.0,
) -> CtbrPolicyOffboard:
    """Build a :class:`CtbrPolicyOffboard` from an ONNX, TorchScript, or analytic fallback policy."""
    if policy_path is None:
        build_ctbr_observation((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        return CtbrPolicyOffboard(
            AnalyticCtbrPolicy(omega_max=omega_max, thrust_to_weight=thrust_to_weight),
            omega_max=omega_max,
            thrust_to_weight=thrust_to_weight,
            hover_thrust=hover_thrust,
            action_clip=action_clip,
            include_prev_action=True,
        )
    path = Path(policy_path)
    if not path.is_file():
        raise FileNotFoundError(f"policy file not found: {path}")
    if path.suffix.lower() == ".onnx":
        return CtbrPolicyOffboard.from_onnx(
            path,
            providers=providers,
            omega_max=omega_max,
            thrust_to_weight=thrust_to_weight,
            hover_thrust=hover_thrust,
            action_clip=action_clip,
        )
    torch_device = "cpu"
    if device == "cuda":
        import torch

        torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    return CtbrPolicyOffboard.from_torchscript(
        path,
        device=torch_device,
        omega_max=omega_max,
        thrust_to_weight=thrust_to_weight,
        hover_thrust=hover_thrust,
        action_clip=action_clip,
        include_prev_action=None,
    )


@wp.kernel
def _stamp_estimate_time(src_time: wp.array(dtype=wp.float64), dst_time: wp.array(dtype=wp.float64)):
    dst_time[wp.tid()] = src_time[0]


@wp.kernel
def _stamp_estimate_time_rows(
    env_ids: wp.array(dtype=wp.int32), src_time: wp.array(dtype=wp.float64), dst_time: wp.array(dtype=wp.float64)
):
    dst_time[env_ids[wp.tid()]] = src_time[0]


class TimedGroundTruthEstimator(GroundTruthEstimator):
    """Passthrough estimator publishing a paired ``estimate_time`` freshness signal for fault watchdogs."""

    def __init__(self, *, num_envs: int = 1):
        super().__init__(num_envs=num_envs)
        self.time = nx.Signal("time", wp.float64, shape=(1,))
        self.estimate_time = nx.Signal("estimate_time", wp.float64, shape=(self.num_envs,), record=False)
        self.estimate = nx.Signal("estimate", nx.PoseTwist, shape=(self.num_envs,), time_signal=self.estimate_time)

    def on_reset(self, env_ids=None) -> None:
        super().on_reset(env_ids)
        if self.time.buffer is None or self.estimate_time.buffer is None:
            return
        dev = self.estimate_time.buffer.device
        if env_ids is None:
            wp.launch(
                _stamp_estimate_time,
                dim=self.num_envs,
                inputs=(self.time.buffer,),
                outputs=(self.estimate_time.buffer,),
                device=dev,
            )
            return
        if isinstance(env_ids, wp.array):
            ids = (
                env_ids
                if env_ids.dtype == wp.int32 and env_ids.device == dev
                else wp.array(env_ids.numpy().astype(np.int32), dtype=wp.int32, device=dev)
            )
        else:
            raw = env_ids.detach().cpu().numpy() if hasattr(env_ids, "detach") else env_ids
            ids = wp.array(np.atleast_1d(np.asarray(raw, dtype=np.int32)), dtype=wp.int32, device=dev)
        if len(ids) > 0:
            wp.launch(
                _stamp_estimate_time_rows,
                dim=len(ids),
                inputs=(ids, self.time.buffer),
                outputs=(self.estimate_time.buffer,),
                device=dev,
            )

    def stages(self) -> list[nx.Stage]:
        return [
            nx.Stage(
                "estimate",
                "device",
                self._run,
                reads=(self.pose, self.time),
                writes=(self.estimate, self.estimate_time),
            )
        ]

    def _run(self, tick) -> None:
        super()._run(tick)
        wp.launch(
            _stamp_estimate_time,
            dim=self.num_envs,
            inputs=(self.time.buffer,),
            outputs=(self.estimate_time.buffer,),
            device=self.estimate_time.buffer.device,
        )


def attach_default_estimator(sim: nx.Sim) -> None:
    """Attach :class:`TimedGroundTruthEstimator` before ``sim.start()`` when the vehicle declares none."""
    orch = getattr(sim, "_orch", None)
    if orch is not None and not orch.estimators:
        orch.estimators.append(TimedGroundTruthEstimator())


def _find_estimate_path(sim: Any, state_path: str | None) -> str:
    """Return ``state_path`` or the run's single registered estimator ``estimate`` signal path."""
    if state_path is not None:
        return state_path
    matches = [p for p in sim if p.startswith("vehicle/estimators/") and p.endswith("/estimate")]
    if len(matches) != 1:
        raise KeyError(f"expected one estimator signal under 'vehicle/estimators/*/estimate', found {matches}")
    return matches[0]


class _CountingDriver:
    """Thin proxy counting successful ``driver.step`` calls so partial progress survives failure."""

    def __init__(self, inner: CtbrPolicyOffboard) -> None:
        self._inner = inner
        self.count = 0

    def reset(self) -> None:
        self._inner.reset()

    def sync_applied_rates(
        self, applied: tuple[float, float, float, float], proposed: tuple[float, float, float, float]
    ) -> None:
        self._inner.sync_applied_rates(applied, proposed)

    def step(self, estimate: Any, goal_w: Any, client: Any) -> tuple[float, float, float, float]:
        cmd = self._inner.step(estimate, goal_w, client)
        self.count += 1
        return cmd


def fly_waypoint_tour(
    sim: Any,
    client: Any,
    driver: CtbrPolicyOffboard,
    waypoints: Sequence[Sequence[float]],
    *,
    leg_duration_s: float = LEG_DURATION_S,
    policy_dt: float = POLICY_DT,
    prestream_s: float = PRESTREAM_S,
    offboard_timeout_s: float = OFFBOARD_TIMEOUT_S,
    arrival_tol_m: float = WAYPOINT_TOL_M,
    exit_mode: str | None = "Hold",
    expected_initial_mode: str | None = "Hold",
    state_path: str | None = None,
    safety_guard: PolicySafetyGuard | None = None,
    progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fly world-frame waypoints in one continuous :func:`fly_policy_offboard` rollout.

    Pass a mutable ``progress`` mapping to capture partial or final tour metrics in ``finally``
    even when :func:`fly_policy_offboard` raises mid-rollout.
    """
    goals = [tuple(float(c) for c in wp) for wp in waypoints]
    if not goals:
        raise ValueError("waypoints must contain at least one target position")
    for idx, goal in enumerate(goals):
        if len(goal) != 3 or not all(math.isfinite(c) for c in goal):
            raise ValueError(f"waypoint {idx} must be three finite coordinates, got {goal!r}")
    if isinstance(leg_duration_s, bool) or not math.isfinite(float(leg_duration_s)) or float(leg_duration_s) <= 0.0:
        raise ValueError(f"leg_duration_s must be finite and positive, got {leg_duration_s!r}")
    if isinstance(arrival_tol_m, bool) or not math.isfinite(float(arrival_tol_m)) or float(arrival_tol_m) < 0.0:
        raise ValueError(f"arrival_tol_m must be finite and non-negative, got {arrival_tol_m!r}")
    leg_dur = float(leg_duration_s)
    tol = float(arrival_tol_m)
    _find_estimate_path(sim, state_path)

    first_arrival: list[float | None] = [None] * len(goals)
    leg_end_errors: list[float | None] = [None] * len(goals)
    active_leg: int | None = None
    last_active_pos: np.ndarray | None = None
    last_active_t: float | None = None
    counter = _CountingDriver(driver)

    def _finite_pos(estimate: Any) -> np.ndarray | None:
        pos = np.asarray(estimate.position, dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            return None
        return pos

    def _record_leg_end(idx: int, pos: np.ndarray, timestamp: float) -> None:
        if pos.shape != (3,) or not np.all(np.isfinite(pos)) or not math.isfinite(timestamp):
            return
        end_err = float(np.linalg.norm(pos - np.asarray(goals[idx], dtype=float)))
        if not math.isfinite(end_err):
            return
        leg_end_errors[idx] = round(end_err, 4)
        if first_arrival[idx] is None and end_err <= tol:
            first_arrival[idx] = round(timestamp, 3)
        nx.logger.info(
            f"[px4_policy] waypoint {idx + 1}/{len(goals)} {goals[idx]}: pos={np.round(pos, 3)} err={end_err:.3f} m"
        )

    def _select_goal(elapsed_s: float | None, estimate: Any) -> tuple[float, float, float]:
        nonlocal active_leg, last_active_pos, last_active_t
        if elapsed_s is None:
            return goals[0]
        idx = min(math.floor((elapsed_s + 1e-9) / leg_dur), len(goals) - 1)
        pos = _finite_pos(estimate)
        now = float(sim.time)
        if pos is None or not math.isfinite(now):
            return goals[idx]
        if active_leg is not None and idx > active_leg:
            for finished in range(active_leg, idx):
                _record_leg_end(finished, pos, now)
        err = float(np.linalg.norm(pos - np.asarray(goals[idx], dtype=float)))
        if first_arrival[idx] is None and err <= tol:
            first_arrival[idx] = round(now, 3)
        active_leg = idx
        last_active_pos = pos.copy()
        last_active_t = now
        return goals[idx]

    def _on_active_end(_elapsed_s: float, estimate: Any) -> None:
        nonlocal last_active_pos, last_active_t
        pos = _finite_pos(estimate)
        now = float(sim.time)
        if pos is not None and math.isfinite(now):
            last_active_pos = pos.copy()
            last_active_t = now
        if (
            active_leg is not None
            and leg_end_errors[active_leg] is None
            and last_active_pos is not None
            and last_active_t is not None
        ):
            _record_leg_end(active_leg, last_active_pos, last_active_t)

    summary: dict[str, Any] = {}
    flight_result: Any = None
    try:
        flight_result = fly_policy_offboard(
            sim,
            client,
            counter,  # type: ignore[arg-type]
            _select_goal,
            duration_s=leg_dur * len(goals),
            policy_dt=policy_dt,
            prestream_s=prestream_s,
            offboard_timeout_s=offboard_timeout_s,
            exit_mode=exit_mode,
            expected_initial_mode=expected_initial_mode,
            state_path=state_path,
            on_active_end=_on_active_end,
            safety_guard=safety_guard,
        )
    finally:
        # Score any unclosed active leg from the last finite active pose, never crediting post-flight Hold motion.
        if (
            active_leg is not None
            and leg_end_errors[active_leg] is None
            and last_active_pos is not None
            and last_active_t is not None
        ):
            _record_leg_end(active_leg, last_active_pos, last_active_t)
        recorded_errors = [err for err in leg_end_errors if err is not None]
        # Keep arrival_times as the contiguous prefix of first arrivals independent of end-of-leg drift.
        arrival_times: list[float] = []
        for t_arr in first_arrival:
            if t_arr is None:
                break
            arrival_times.append(t_arr)
        breach = getattr(flight_result, "safety_breach", None) or (
            None if safety_guard is None else safety_guard.breach
        )
        summary = {
            "waypoints": goals,
            "reached": len(arrival_times),
            "waypoint_errors_m": recorded_errors,
            "max_waypoint_error_m": round(max(recorded_errors), 4) if recorded_errors else None,
            "final_tracking_error_m": recorded_errors[-1] if recorded_errors else None,
            "arrival_times": arrival_times,
            "commands_sent": len(flight_result) if flight_result is not None else counter.count,
            "safety_breach": None
            if breach is None
            else {"reason": breach.reason, "detail": breach.detail, "sim_time_s": round(breach.sim_time_s, 4)},
            "slew_clamps": 0 if safety_guard is None else safety_guard.slew_clamps,
        }
        if progress is not None:
            progress.clear()
            progress.update(summary)
    return summary


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fly a CTBR policy through stock PX4 SITL Offboard body rates.")
    ap.add_argument("--policy", default=None, metavar="PATH", help="exported .pt/.jit or .onnx policy")
    ap.add_argument("--vehicle", default=VEHICLE, help=f"catalog vehicle or USD path (default: {VEHICLE})")
    ap.add_argument("--scene", default=SCENE, help=f"catalog scene or USD path (default: {SCENE})")
    ap.add_argument("--device", default=DEFAULT_DEVICE, choices=("auto", "cpu", "cuda"), help="compute device")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="PX4 boot and takeoff budget in seconds")
    ap.add_argument("--hover-thrust", type=float, default=None, help="normalized PX4 hover thrust override in (0, 1)")
    return ap


def _land_after_tour(sim: Any, op: Any, tour_progress: dict[str, Any], *, timeout_s: float = LAND_TIMEOUT_S) -> bool:
    """Land from Hold after a tour while preserving external PX4 recovery modes and bounding clock stalls."""
    if op.mode() not in ("RTL", "Land"):
        op.land()
    last_t: float | None = None
    stalled_polls = 0
    max_stalled_polls = max(1, int(timeout_s / POLICY_DT))
    stalled = False

    def _landed_or_stalled() -> bool:
        nonlocal last_t, stalled_polls, stalled
        if op.landed_state() == "ON_GROUND":
            return True
        cur_t = getattr(sim, "time", None)
        if cur_t is not None:
            t_val = float(cur_t)
            if last_t is not None and t_val <= last_t:
                stalled_polls += 1
                if stalled_polls >= max_stalled_polls:
                    stalled = True
                    return True
            else:
                last_t, stalled_polls = t_val, 0
        return False

    sim.wait_until(_landed_or_stalled, sim_timeout=timeout_s)
    if stalled:
        raise RuntimeError(f"simulation clock stalled while waiting to land (mode={op.mode()!r})")
    return tour_progress.get("safety_breach") is None


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PX4 Offboard CTBR policy demo and write evaluation artifacts."""
    args, _ = _build_argparser().parse_known_args(argv)
    hover = default_hover_thrust(args.vehicle) if args.hover_thrust is None else args.hover_thrust
    driver = load_policy_driver(args.policy, device=args.device, hover_thrust=hover)
    policy_label = str(args.policy) if args.policy is not None else "analytic_ctbr"
    stats: dict[str, Any] = {
        "vehicle": args.vehicle,
        "policy": policy_label,
        "waypoints": len(WAYPOINT_OFFSETS),
        "reached": 0,
        "max_waypoint_error_m": None,
        "final_tracking_error_m": None,
        "commands_sent": 0,
        "safety_breach": None,
        "slew_clamps": 0,
        "landed": False,
        "px4_warnings": 0,
        "rtf": 0.0,
    }
    tour_waypoints: list[tuple[float, float, float]] = []
    arrival_times: list[float] = []
    tour_progress: dict[str, Any] = {}
    flight_ok, sim = False, None

    try:
        nx.logger.info(
            f"[px4_policy] vehicle={args.vehicle} scene={args.scene} device={args.device} "
            f"policy={policy_label} hover_thrust={hover:.3f}"
        )
        with nx.Sim(
            args.vehicle,
            scene=args.scene,
            preset="sitl",
            device=args.device,
            components=[TimedGroundTruthEstimator()],
            clean=True,
            log=True,
        ) as sim:
            sim.start(timeout=args.timeout)
            est_path = _find_estimate_path(sim, None)
            with OffboardClient.connect(sim, args.timeout) as op:
                op.takeoff(TAKEOFF_ALT)
                sim.wait_until(op.at_target, sim_timeout=args.timeout)
                sim.wait_until(lambda: op.mode() == "Hold", sim_timeout=HOLD_TIMEOUT_S)
                sim.sleep(0.5)
                anchor = np.asarray(sim.read(est_path).position, dtype=float)
                if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
                    raise RuntimeError(f"estimator returned non-finite takeoff anchor {anchor.tolist()!r}")
                tour_waypoints = [(anchor[0] + dx, anchor[1] + dy, z) for dx, dy, z in WAYPOINT_OFFSETS]
                fly_waypoint_tour(
                    sim,
                    op,
                    driver,
                    tour_waypoints,
                    expected_initial_mode="Hold",
                    state_path=est_path,
                    safety_guard=default_safety_guard(tour_waypoints),
                    progress=tour_progress,
                )
                flight_ok = _land_after_tour(sim, op, tour_progress)
                stats["landed"] = True
    except (TimeoutError, RuntimeError) as exc:
        nx.logger.info(f"[px4_policy] flight FAIL: {exc}")
    finally:
        if tour_progress:
            arrival_times = list(tour_progress["arrival_times"])
            for key in (
                "reached",
                "max_waypoint_error_m",
                "final_tracking_error_m",
                "commands_sent",
                "safety_breach",
                "slew_clamps",
            ):
                stats[key] = tour_progress[key]
        if sim is not None:
            warn_lines = px4_warnings(sim.artifacts()["px4_log"])
            stats["px4_warnings"] = len(warn_lines)
            for line in sorted(set(warn_lines))[:10]:
                nx.logger.info(f"[px4_policy] PX4 warning: {line}")
            stats["rtf"] = round(float(sim.results().get("rtf", 0.0)), 2)
            dump_run(
                sim, "px4_policy", stats=stats, waypoints=tour_waypoints or None, arrival_times=arrival_times or None
            )

    ok = (
        flight_ok
        and stats["px4_warnings"] == 0
        and stats["safety_breach"] is None
        and stats["reached"] == len(WAYPOINT_OFFSETS)
        and stats["max_waypoint_error_m"] is not None
        and stats["max_waypoint_error_m"] <= WAYPOINT_TOL_M
        and stats["landed"]
    )
    nx.logger.info(f"[px4_policy] {json.dumps(stats, allow_nan=False)} -> {'FLIGHT OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
