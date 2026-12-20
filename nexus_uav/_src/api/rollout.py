"""Batched open-loop rollout from arbitrary initial states under recorded actuator traces.

:func:`rollout_open_loop` rolls ``N >= 1`` initial vehicle states forward in parallel through
:class:`~nexus_uav._src.physics.NewtonPhysics`, :class:`~nexus_uav.RotorPropulsion`, and
:class:`~nexus_uav._src.core.TickEngine` with no feedback controller in the loop. One shared
batched execution serves short-horizon open-loop physics replay, model calibration, and batched
trajectory evaluation with zero duplicate propulsion or solver code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import newton
import numpy as np
import warp as wp

from nexus_uav._src.build.launch import resolve_scenario
from nexus_uav._src.config import Catalog, LaunchConfig
from nexus_uav._src.core import Clock, TickEngine
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.recording import Recorder
from nexus_uav._src.usd.reader import read_stage, roles
from nexus_uav._src.vehicle.propulsion import RotorPropulsion
from nexus_uav._src.vehicle.rotors import base_body_index

_ROTOR_SCHEMAS = frozenset({"NexusEscAPI", "NexusMotorAPI", "NexusPropellerAPI"})


@dataclass(frozen=True)
class RolloutState:
    """Initial states for ``N >= 1`` parallel open-loop rollouts.

    All positions and velocities live in the world frame (X north, Y west, Z up) and orientations
    are unit quaternions ``[x, y, z, w]`` mapping body Forward Right Down (FRD) axes to the world.

    Attributes:
        position: World positions of the base body frame origin ``(N, 3)`` in metres.
        orientation: Unit quaternions ``(N, 4)`` in ``[x, y, z, w]`` order.
        linear_velocity: World linear velocities of the base body's center of mass ``(N, 3)`` in metres per second.
        angular_velocity: World angular velocities ``(N, 3)`` in radians per second.
        rotor_speeds: Optional initial rotor joint angular speeds ``(N, K)`` in radians per second
            ordered by declared rotor channel; ``None`` starts every rotor from rest.
    """

    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    rotor_speeds: np.ndarray | None = None


@dataclass(frozen=True)
class RolloutResult:
    """Open-loop trajectories returned by :func:`rollout_open_loop`, batch-first over ``N`` copies.

    Attributes:
        time: Simulation timestamps ``(T + 1,)`` in seconds, starting at ``0.0``.
        position: World positions of the base body frame origin ``(N, T + 1, 3)`` in metres.
        orientation: World orientations ``(N, T + 1, 4)`` as ``[x, y, z, w]`` quaternions.
        linear_velocity: World linear velocities of the base body's center of mass ``(N, T + 1, 3)`` in m/s.
        angular_velocity: World angular velocities ``(N, T + 1, 3)`` in rad/s.
        body_rate: Body-frame angular velocities ``(N, T + 1, 3)`` in rad/s.
        specific_force: Body-frame specific force at the base body's center of mass ``(N, T, 3)`` in m/s^2
            over each control interval, computed from finite-differenced center-of-mass linear velocity
            minus gravity in the post-step body frame.
        rotor_speeds: Rotor joint angular velocities ``(N, T + 1, K)`` in rad/s in channel order.
    """

    time: np.ndarray
    position: np.ndarray
    orientation: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    body_rate: np.ndarray
    specific_force: np.ndarray
    rotor_speeds: np.ndarray


class _TraceController(Component):
    """Host controller replaying a pre-recorded ``(N, T, C)`` actuator command trace tick by tick."""

    name = "trace"

    def __init__(self, commands: np.ndarray) -> None:
        self._commands = np.ascontiguousarray(commands, dtype=np.float32)
        self.num_envs = int(self._commands.shape[0])
        self._steps = int(self._commands.shape[1])
        self._cursor = 0
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, int(self._commands.shape[2])))

    def _write_next(self, tick: Any) -> None:
        if self._cursor < self._steps:
            self.controls.write(self._commands[:, self._cursor, :])
            self._cursor += 1

    def stages(self) -> list[Stage]:
        return [Stage("trace", "host", self._write_next, writes=(self.controls,))]


def _validate_state(initial: RolloutState) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Check shapes, finiteness, and quaternion norms of ``initial`` and return float32 copies."""
    pos = np.asarray(initial.position, dtype=np.float32)
    quat = np.asarray(initial.orientation, dtype=np.float32)
    lin = np.asarray(initial.linear_velocity, dtype=np.float32)
    ang = np.asarray(initial.angular_velocity, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
        raise ValueError(f"initial.position must have shape (N, 3) with N >= 1, got {pos.shape}")
    n = pos.shape[0]
    if quat.shape != (n, 4):
        raise ValueError(f"initial.orientation must have shape ({n}, 4), got {quat.shape}")
    if lin.shape != (n, 3):
        raise ValueError(f"initial.linear_velocity must have shape ({n}, 3), got {lin.shape}")
    if ang.shape != (n, 3):
        raise ValueError(f"initial.angular_velocity must have shape ({n}, 3), got {ang.shape}")
    for name, arr in (("position", pos), ("orientation", quat), ("linear_velocity", lin), ("angular_velocity", ang)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"initial.{name} must hold finite values")
    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("initial.orientation quaternions must have positive norm")
    quat = quat / norms
    omega = None
    if initial.rotor_speeds is not None:
        omega = np.asarray(initial.rotor_speeds, dtype=np.float32)
        if omega.ndim != 2 or omega.shape[0] != n or not np.all(np.isfinite(omega)):
            raise ValueError(f"initial.rotor_speeds must be finite with shape ({n}, K), got {omega.shape}")
    return pos, quat, lin, ang, omega


def _normalize_commands(commands: np.ndarray, num_envs: int) -> np.ndarray:
    """Normalize ``(T, C)`` or ``(N, T, C)`` commands into a contiguous ``(N, T, C)`` float32 array.

    ``NaN`` entries remain valid and represent disarmed or uncommanded channels (zero terminal voltage);
    infinite entries raise :class:`ValueError`.
    """
    arr = np.asarray(commands, dtype=np.float32)
    if np.any(np.isinf(arr)):
        raise ValueError("commands must not contain infinite values")
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"commands must have positive steps and channels, got {arr.shape}")
        return np.broadcast_to(arr[None, :, :], (num_envs, arr.shape[0], arr.shape[1])).copy()
    if arr.ndim == 3:
        if arr.shape[0] != num_envs or arr.shape[1] < 1 or arr.shape[2] < 1:
            raise ValueError(f"commands must have shape ({num_envs}, T, C) with T >= 1 and C >= 1, got {arr.shape}")
        return np.ascontiguousarray(arr)
    raise ValueError(f"commands must be 2-D (T, C) or 3-D (N, T, C), got shape {arr.shape}")


def _quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vectors ``v`` into body frames defined by ``[x, y, z, w]`` quaternions ``q``."""
    # Inverse rotation by conjugate q* = (-xyz, w): v' = v + 2*w*(u x v) + 2*(u x (u x v)), u = -q_xyz.
    u = -q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _batch_first(arr: np.ndarray, num_envs: int) -> np.ndarray:
    """Convert a Recorder history array ``(T, ...)`` or ``(T, N, ...)`` into ``(N, T, ...)``."""
    if num_envs == 1:
        return arr[None, ...]
    return np.swapaxes(arr, 0, 1)


def rollout_open_loop(
    vehicle: str | os.PathLike[str],
    initial: RolloutState,
    commands: np.ndarray,
    *,
    dt: float = 0.004,
    substeps: int = 1,
    scene: str | os.PathLike[str] = "empty",
    catalog: str | Catalog | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    device: str = "auto",
    solver: str = "mujoco",
    contacts: bool = False,
    use_mujoco_cpu: bool = False,
) -> RolloutResult:
    """Roll ``N >= 1`` initial vehicle states forward under recorded actuator commands with no controller.

    Args:
        vehicle: Vehicle name from ``catalog`` or path to a local vehicle Universal Scene Description (USD) file.
        initial: Batch of ``N >= 1`` initial states (:class:`RolloutState`).
        commands: Normalized actuator commands of shape ``(N, T, C)`` or ``(T, C)`` (broadcast across ``N``).
        dt: Control tick duration in seconds.
        substeps: Physics substeps per control tick.
        scene: Scene name from ``catalog`` or local scene USD path, defaulting to ``"empty"``.
        catalog: Optional :class:`~nexus_uav.Catalog` or catalog YAML path.
        cache_dir: Optional asset cache directory.
        layer: Optional local USD override layer path.
        device: Warp device selector: ``"auto"``, ``"cpu"``, or ``"cuda"``.
        solver: Newton solver name; ``rollout_open_loop`` accepts only ``"mujoco"`` because it integrates
            articulated rotor joint velocities directly.
        contacts: Enable ground and scene contacts during rollout. Batched ``N > 1`` rollouts
            require scenes with static geometry only because ``SolverMuJoCo`` forbids dynamic bodies
            in the global world.
        use_mujoco_cpu: Use MuJoCo's float64 CPU backend on single-world CPU runs; defaults to ``False``
            so ``N = 1`` and ``N > 1`` rollouts share the exact same float32 ``mujoco-warp`` backend.

    Returns:
        :class:`RolloutResult` holding batch-first ``(N, T + 1, ...)`` trajectories and
        ``(N, T, 3)`` body-frame specific force.

    Raises:
        ValueError: Invalid shapes, non-positive ``dt`` or ``substeps``, unsupported ``solver``,
            non-finite initial state, channel count below declared rotor channels, rotor count mismatch,
            or dynamic scene bodies in a batched contact-enabled rollout.
    """
    if isinstance(dt, bool) or not np.isfinite(dt) or float(dt) <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
    if solver != "mujoco":
        raise ValueError(f"rollout_open_loop supports only solver='mujoco', got {solver!r}")
    pos, quat, lin, ang, omega = _validate_state(initial)
    num_envs = pos.shape[0]
    cmd = _normalize_commands(commands, num_envs)
    steps = cmd.shape[1]

    cat: Catalog | None = catalog if isinstance(catalog, Catalog) else None
    launch = LaunchConfig()
    launch.set_vehicle(os.fspath(vehicle))
    launch.set_scene(os.fspath(scene))
    if catalog is not None and not isinstance(catalog, Catalog):
        launch.catalog = os.fspath(catalog)
    launch.layer = None if layer is None else os.fspath(layer)
    launch.runtime.device = device
    launch.runtime.dt = float(dt)
    launch.runtime.solver = solver
    resolved_cache = None if cache_dir is None else os.fspath(cache_dir)
    vehicle_usd, resolved, cfg = resolve_scenario(launch, catalog=cat, cache_dir=resolved_cache)
    cfg["physics"]["contacts"] = bool(contacts)
    cfg["physics"]["spawn"] = {"pos": [0.0, 0.0, 1.0]}
    target_device = "cpu" if resolved.tested_config.runtime.device == "cpu" else "cuda:0"
    stage_data = read_stage(vehicle_usd.stage_source())
    unsupported = [
        f"{prim} ({schema})"
        for prim, schema, _ in stage_data.declarations
        if schema not in _ROTOR_SCHEMAS and any(r in ("command", "actuator", "force") for r in roles(schema))
    ]
    if unsupported:
        raise ValueError(
            "rollout_open_loop supports rotor propulsion only; unsupported declarations: " + ", ".join(unsupported)
        )

    with wp.ScopedDevice(target_device):
        physics = NewtonPhysics(
            vehicle_usd=vehicle_usd,
            cfg=cfg,
            use_mujoco_cpu=use_mujoco_cpu,
            deterministic=True,
            num_envs=num_envs,
            env_spacing=(0.0, 0.0, 0.0),
        )
        physics.set_base_index(base_body_index(physics.model, stage_data))
        propulsion = RotorPropulsion(physics.model, stage_data)
        max_channel = max(r.channel for r in propulsion.rotors)
        if cmd.shape[2] <= max_channel:
            raise ValueError(f"commands need > {max_channel} channels for declared rotors, got {cmd.shape[2]}")
        if omega is not None and omega.shape[1] != propulsion.num_rotors:
            raise ValueError(
                f"initial.rotor_speeds has {omega.shape[1]} columns, expected {propulsion.num_rotors} declared rotors"
            )

        controller = _TraceController(cmd)
        recorder = Recorder(staging=min(steps + 1, 1024))
        engine = TickEngine(
            clock=Clock(float(dt)),
            physics=physics,
            actuators=[propulsion],
            controllers=[controller],
            recorder=recorder,
            physics_substeps=substeps,
            num_envs=num_envs,
        )
        try:
            engine.build()
            base_indices = physics._base_indices()
            free_roots = physics._base_free_joints()
            joint_children = physics.model.joint_child.numpy()
            if len(free_roots) != num_envs or any(
                int(joint_children[r]) != base_indices[e] for e, r in enumerate(free_roots)
            ):
                raise ValueError(
                    f"expected {num_envs} free base joints directly driving base body, found {len(free_roots)}"
                )
            q_starts = physics.model.joint_q_start.numpy()
            qd_starts = physics.model.joint_qd_start.numpy()
            jq = physics.state0.joint_q.numpy().copy()
            jqd = physics.state0.joint_qd.numpy().copy()
            for e, root in enumerate(free_roots):
                q0, qd0 = int(q_starts[root]), int(qd_starts[root])
                jq[q0 : q0 + 3] = pos[e]
                jq[q0 + 3 : q0 + 7] = quat[e]
                jqd[qd0 : qd0 + 3] = lin[e]
                jqd[qd0 + 3 : qd0 + 6] = ang[e]
                jqd[propulsion.rotor_dofs[e]] = 0.0 if omega is None else omega[e]
            physics.state0.joint_q.assign(jq)
            physics.state0.joint_qd.assign(jqd)
            newton.eval_fk(physics.model, physics.state0.joint_q, physics.state0.joint_qd, physics.state0)
            physics._snapshot_initial_state()

            engine.run_start()
            engine.capture()
            for _ in range(steps):
                engine.step_once()

            body_arr = recorder.histories[f"vehicle/body/{physics.base_body}"].arrays()
            times = body_arr["t"].astype(np.float64, copy=True)
            rec_pos = _batch_first(body_arr["position"], num_envs).astype(np.float32)
            rec_quat = _batch_first(body_arr["orientation"], num_envs).astype(np.float32)
            rec_lin = _batch_first(body_arr["linear_velocity"], num_envs).astype(np.float32)
            rec_ang = _batch_first(body_arr["angular_velocity"], num_envs).astype(np.float32)

            body_rate = _quat_rotate_inv(rec_quat, rec_ang).astype(np.float32)
            body_world = physics.model.body_world.numpy()
            world_gravity = physics.model.gravity.numpy().astype(np.float32)
            gravity = np.stack(
                [world_gravity[min(max(int(body_world[b]), 0), len(world_gravity) - 1)] for b in base_indices], axis=0
            )
            acc_world = (rec_lin[:, 1:, :] - rec_lin[:, :-1, :]) / np.float32(dt)
            specific_force = _quat_rotate_inv(rec_quat[:, 1:, :], acc_world - gravity[:, None, :]).astype(np.float32)

            joint_by_qd = {int(qds.numpy()[0]): sig for sig, _, _, qds, _ in physics.outputs._joints}
            rotor_series = []
            for k in range(propulsion.num_rotors):
                sig = joint_by_qd[int(propulsion.rotor_dofs[0, k])]
                qd_hist = recorder.histories[f"vehicle/{sig.name}"].arrays()["qd"]
                rotor_series.append(_batch_first(qd_hist, num_envs)[..., 0])
            rec_rotors = np.stack(rotor_series, axis=-1).astype(np.float32)
        finally:
            engine.release()

    return RolloutResult(
        time=times,
        position=rec_pos,
        orientation=rec_quat,
        linear_velocity=rec_lin,
        angular_velocity=rec_ang,
        body_rate=body_rate,
        specific_force=specific_force,
        rotor_speeds=rec_rotors,
    )


__all__ = ["RolloutResult", "RolloutState", "rollout_open_loop"]
