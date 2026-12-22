#!/usr/bin/env python3
# Acronyms: Collective Thrust and Body Rates (CTBR), Forward Right Down (FRD), Software In The Loop (SITL), Reinforcement Learning (RL), Central Processing Unit (CPU), Real Time Factor (RTF), Multi-Layer Perceptron (MLP).
"""Stream a CTBR policy to stock PX4 SITL over Offboard body-rate setpoints.

Flies the openly licensed ``quad`` vehicle (or another PX4-declared catalog vehicle such as
``astro_max_base``) through stock PX4 SITL via :func:`nexus_uav.examples._lib.policy_rates.fly_policy_offboard`:
takeoff under PX4, switch to Offboard CTBR control to track a short waypoint tour, hand back to Hold,
and land. Pass ``--policy <path-to>/exported/policy.pt`` to deploy a TorchScript export from
``Nexus-Quad-GoTo-Direct-v0`` (16-D with prior action or 12-D kinematic observation -> 4-D CTBR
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

import nexus_uav as nx
from nexus_uav._src.vehicle.estimators import GroundTruthEstimator
from nexus_uav.examples._lib import dump_run
from nexus_uav.examples._lib.observation import ACTION_DIM, OBS_DIM, POLICY_OBS_DIM
from nexus_uav.examples._lib.policy_rates import (
    DEFAULT_HOVER_THRUST,
    DEFAULT_OMEGA_MAX,
    DEFAULT_THRUST_TO_WEIGHT,
    CtbrPolicyOffboard,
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


def _probe_torchscript_obs_dim(module: Any, torch_mod: Any, device: str) -> int:
    """Probe an exported TorchScript module for 16-D or 12-D CTBR observation width and 4-D output."""
    errors: list[str] = []
    for obs_dim in (POLICY_OBS_DIM, OBS_DIM):
        sample = torch_mod.zeros((1, obs_dim), dtype=torch_mod.float32, device=device)
        try:
            with torch_mod.no_grad():
                out = module(sample)
        except RuntimeError as exc:
            errors.append(f"{obs_dim}-D: {exc}")
            continue
        if not isinstance(out, torch_mod.Tensor):
            raise ValueError(f"TorchScript policy must return a tensor, got {type(out).__name__}")
        shape = tuple(int(dim) for dim in out.shape)
        if shape not in ((1, ACTION_DIM), (ACTION_DIM,)):
            raise ValueError(
                f"TorchScript policy returned shape {shape} for (1, {obs_dim}) input; expected (1, {ACTION_DIM})"
            )
        if not bool(torch_mod.isfinite(out).all().item()):
            raise ValueError("TorchScript policy produced non-finite values during shape check")
        return obs_dim
    raise ValueError(
        f"TorchScript policy rejected both {POLICY_OBS_DIM}-D and {OBS_DIM}-D inputs ({'; '.join(errors)})"
    )


def load_policy_driver(
    policy_path: str | Path | None,
    *,
    device: str = "cpu",
    omega_max: float = DEFAULT_OMEGA_MAX,
    thrust_to_weight: float = DEFAULT_THRUST_TO_WEIGHT,
    hover_thrust: float = DEFAULT_HOVER_THRUST,
    action_clip: float = 1.0,
) -> CtbrPolicyOffboard:
    """Build a :class:`CtbrPolicyOffboard` from an exported TorchScript file or the analytic fallback."""
    kwargs = dict(
        omega_max=omega_max, thrust_to_weight=thrust_to_weight, hover_thrust=hover_thrust, action_clip=action_clip
    )
    if policy_path is None:
        return CtbrPolicyOffboard(
            AnalyticCtbrPolicy(omega_max=omega_max, thrust_to_weight=thrust_to_weight),
            include_prev_action=True,
            **kwargs,
        )
    path = Path(policy_path)
    if not path.is_file():
        raise FileNotFoundError(f"policy file not found: {path}")

    import torch

    torch_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    module = torch.jit.load(str(path), map_location=torch_device)
    module.eval()
    obs_dim = _probe_torchscript_obs_dim(module, torch, torch_device)

    def _infer(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(1, obs_dim)).to(torch_device)
            return module(tensor).cpu().numpy().reshape(ACTION_DIM)

    return CtbrPolicyOffboard(_infer, include_prev_action=(obs_dim == POLICY_OBS_DIM), **kwargs)


def attach_default_estimator(sim: nx.Sim) -> None:
    """Attach :class:`GroundTruthEstimator` before ``sim.start()`` when the vehicle declares none."""
    orch = getattr(sim, "_orch", None)
    if orch is not None and not orch.estimators:
        orch.estimators.append(GroundTruthEstimator())


def _find_estimate_path(sim: Any, state_path: str | None) -> str:
    """Return ``state_path`` or the run's single registered estimator ``estimate`` signal path."""
    if state_path is not None:
        return state_path
    matches = [p for p in sim if p.startswith("vehicle/estimators/") and p.endswith("/estimate")]
    if len(matches) != 1:
        raise KeyError(f"expected one estimator signal under 'vehicle/estimators/*/estimate', found {matches}")
    return matches[0]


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
    state_path: str | None = None,
) -> dict[str, Any]:
    """Fly world-frame waypoints through :func:`fly_policy_offboard`, keeping Offboard across legs."""
    goals = [tuple(float(c) for c in wp) for wp in waypoints]
    if not goals:
        raise ValueError("waypoints must contain at least one target position")
    est_path = _find_estimate_path(sim, state_path)

    errors, arrival_times, reached, commands_sent = [], [], 0, 0
    for idx, goal in enumerate(goals):
        cmds = fly_policy_offboard(
            sim,
            client,
            driver,
            goal,
            duration_s=leg_duration_s,
            policy_dt=policy_dt,
            prestream_s=prestream_s if idx == 0 else 0.0,
            offboard_timeout_s=offboard_timeout_s,
            exit_mode=exit_mode if idx == len(goals) - 1 else None,
            state_path=state_path,
        )
        commands_sent += len(cmds)
        pos = np.asarray(sim.read(est_path).position, dtype=float)
        err = float(np.linalg.norm(pos - np.asarray(goal, dtype=float)))
        errors.append(round(err, 4))
        if err <= arrival_tol_m:
            reached += 1
            arrival_times.append(round(float(sim.time), 3))
        nx.logger.info(f"[px4_policy] waypoint {idx + 1}/{len(goals)} {goal}: pos={np.round(pos, 3)} err={err:.3f} m")

    return {
        "waypoints": goals,
        "reached": reached,
        "waypoint_errors_m": errors,
        "max_waypoint_error_m": round(max(errors), 4),
        "final_tracking_error_m": errors[-1],
        "arrival_times": arrival_times,
        "commands_sent": commands_sent,
    }


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fly a CTBR policy through stock PX4 SITL Offboard body rates.")
    ap.add_argument("--policy", default=None, metavar="PT", help="exported TorchScript policy.pt (default: analytic)")
    ap.add_argument("--vehicle", default=VEHICLE, help=f"catalog vehicle or USD path (default: {VEHICLE})")
    ap.add_argument("--scene", default=SCENE, help=f"catalog scene or USD path (default: {SCENE})")
    ap.add_argument("--device", default=DEFAULT_DEVICE, choices=("auto", "cpu", "cuda"), help="compute device")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="PX4 boot and takeoff budget in seconds")
    ap.add_argument("--hover-thrust", type=float, default=None, help="normalized PX4 hover thrust override in (0, 1)")
    return ap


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
        "max_waypoint_error_m": float("nan"),
        "final_tracking_error_m": float("nan"),
        "commands_sent": 0,
        "landed": False,
        "px4_warnings": 0,
        "rtf": 0.0,
    }
    tour_waypoints: list[tuple[float, float, float]] = []
    arrival_times: list[float] = []
    flight_ok, sim = False, None

    try:
        nx.logger.info(
            f"[px4_policy] vehicle={args.vehicle} scene={args.scene} device={args.device} "
            f"policy={policy_label} hover_thrust={hover:.3f}"
        )
        with nx.Sim(args.vehicle, scene=args.scene, device=args.device, clean=True, log=True) as sim:
            attach_default_estimator(sim)
            sim.start(timeout=args.timeout)
            est_path = _find_estimate_path(sim, None)
            with OffboardClient.connect(sim, args.timeout) as op:
                op.takeoff(TAKEOFF_ALT)
                sim.wait_until(op.at_target, sim_timeout=args.timeout)
                sim.wait_until(lambda: op.mode() == "Hold", sim_timeout=HOLD_TIMEOUT_S)
                sim.sleep(0.5)
                anchor = np.asarray(sim.read(est_path).position, dtype=float)
                tour_waypoints = [(anchor[0] + dx, anchor[1] + dy, z) for dx, dy, z in WAYPOINT_OFFSETS]
                tour = fly_waypoint_tour(sim, op, driver, tour_waypoints, state_path=est_path)
                arrival_times = tour["arrival_times"]
                stats.update(
                    reached=tour["reached"],
                    max_waypoint_error_m=tour["max_waypoint_error_m"],
                    final_tracking_error_m=tour["final_tracking_error_m"],
                    commands_sent=tour["commands_sent"],
                )
                op.land()
                sim.wait_until(lambda: op.landed_state() == "ON_GROUND", sim_timeout=LAND_TIMEOUT_S)
                stats["landed"], flight_ok = True, True
    except (TimeoutError, RuntimeError) as exc:
        nx.logger.info(f"[px4_policy] flight FAIL: {exc}")
    finally:
        if sim is not None:
            stats["px4_warnings"] = len(px4_warnings(sim.artifacts()["px4_log"]))
            stats["rtf"] = round(float(sim.results().get("rtf", 0.0)), 2)
            dump_run(sim, "px4_policy", stats=stats, waypoints=tour_waypoints or None, arrival_times=arrival_times or None)

    ok = flight_ok and stats["px4_warnings"] == 0 and stats["reached"] == len(WAYPOINT_OFFSETS) and stats["landed"]
    nx.logger.info(f"[px4_policy] {json.dumps(stats)} -> {'FLIGHT OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
