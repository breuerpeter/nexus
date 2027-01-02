"""Batched open-loop rollout from arbitrary initial states under recorded actuator traces.

:func:`rollout_open_loop` rolls ``N >= 1`` initial vehicle states forward in parallel through
:class:`~nexus_uav._src.physics.NewtonPhysics`, :class:`~nexus_uav.RotorPropulsion` (or the vehicle's
declared rotor and battery elements), any declared :class:`~nexus_uav._src.vehicle.forces.AirframeDrag`
elements, and :class:`~nexus_uav._src.core.TickEngine` with no feedback controller in the loop. One
shared batched execution serves short-horizon open-loop physics replay, model calibration, and batched
trajectory evaluation with zero duplicate propulsion, drag, battery, or solver code.
"""

from __future__ import annotations

import math
import numbers
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import newton
import numpy as np
import warp as wp

from nexus_uav._src.build import assembly
from nexus_uav._src.build.launch import _check_extra_name_collisions, _resolve_component_inputs, resolve_scenario
from nexus_uav._src.config import Catalog, LaunchConfig
from nexus_uav._src.core import BuildContext, Clock, SeedTree, TickEngine
from nexus_uav._src.core.components import ComponentSpec, is_peer, resolve_components
from nexus_uav._src.core.interfaces import TICK_ROLES, Component, Stage, component_role
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.recording import Recorder
from nexus_uav._src.usd.reader import StageData, read_stage
from nexus_uav._src.vehicle.actuators.motor import Motor
from nexus_uav._src.vehicle.commands.esc import Esc, check_esc_throttle_mode
from nexus_uav._src.vehicle.forces.propellers import Propeller, check_propeller_coeffs
from nexus_uav._src.vehicle.propulsion import RotorPropulsion
from nexus_uav._src.vehicle.rotors import Rotor, base_body_index, single_controller_rotors, vehicle_rotors

_SUPPORTED_SCHEMAS = frozenset({"NexusEscAPI", "NexusMotorAPI", "NexusPropellerAPI", "NexusDragAPI", "NexusBatteryAPI"})
_DEFAULT_ROTOR_CLASSES: dict[str, type[Component]] = {
    "NexusEscAPI": Esc,
    "NexusMotorAPI": Motor,
    "NexusPropellerAPI": Propeller,
}
_ROTOR_SIGNALS = frozenset({"voltage", "bus_current", "esc", "torque", "current", "thrust", "rpm", "omega"})


def _needs_modular_rotors(
    extra_components: Sequence[tuple[Component, str, str]],
    declared: Sequence[Rotor],
    *,
    drag_items: Sequence[tuple[ComponentSpec, Component]] = (),
    connections: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
) -> bool:
    """Return whether any attached Python or registered drag component reads or targets per-rotor signals."""
    if not extra_components and not drag_items:
        return False
    rotor_prims = {r.body for r in declared}
    rotor_leaves = {r.body.rsplit("/", 1)[-1].lower() for r in declared}
    candidates = [*(comp for comp, _, _ in extra_components), *(comp for _, comp in drag_items)]
    for comp in candidates:
        for sig in _ROTOR_SIGNALS:
            if assembly._reads(comp, sig):
                return True
        fn = getattr(comp, "component_inputs", None)
        if callable(fn) and (reqs := fn()):
            for sig, targets in reqs.items():
                if str(sig) in _ROTOR_SIGNALS:
                    return True
                for tgt in targets:
                    target = str(tgt)
                    if target in rotor_prims or target.rsplit("/", 1)[-1].lower() in rotor_leaves:
                        return True
    if connections:
        for spec, _ in drag_items:
            for sig, targets in connections.get(spec.prim, {}).items():
                if sig in _ROTOR_SIGNALS:
                    return True
                for target in targets:
                    if target in rotor_prims or target.rsplit("/", 1)[-1].lower() in rotor_leaves:
                        return True
    return False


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
    """Host controller replaying ``(N, T, C)`` actuator commands and optional ``(N, T, K)`` bus voltages."""

    role = "controller"
    name = "trace"

    def __init__(
        self,
        commands: np.ndarray,
        bus_voltage: np.ndarray | None = None,
        *,
        per_rotor_bus: bool = False,
    ) -> None:
        self._commands = np.ascontiguousarray(commands, dtype=np.float32)
        self._bus_voltage = None if bus_voltage is None else np.ascontiguousarray(bus_voltage, dtype=np.float32)
        self.num_envs = int(self._commands.shape[0])
        self._steps = int(self._commands.shape[1])
        self._cursor = 0
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, int(self._commands.shape[2])))
        if self._bus_voltage is None:
            self.bus_voltage: Signal | None = None
            self._rotor_bus_voltages: tuple[Signal, ...] = ()
        else:
            self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(self.num_envs, int(self._bus_voltage.shape[2])))
            self._rotor_bus_voltages = (
                tuple(
                    Signal(f"bus_voltage_{k}", wp.float32, shape=(self.num_envs,))
                    for k in range(int(self._bus_voltage.shape[2]))
                )
                if per_rotor_bus
                else ()
            )

    def _write_next(self, tick: Any) -> None:
        if self._cursor < self._steps:
            self.controls.write(self._commands[:, self._cursor, :])
            if self._bus_voltage is not None:
                if self.bus_voltage is not None:
                    self.bus_voltage.write(self._bus_voltage[:, self._cursor, :])
                for k, sig in enumerate(self._rotor_bus_voltages):
                    sig.write(self._bus_voltage[:, self._cursor, k])
            self._cursor += 1

    def stages(self) -> list[Stage]:
        writes: list[Signal] = [self.controls]
        if self.bus_voltage is not None:
            writes.append(self.bus_voltage)
        writes.extend(self._rotor_bus_voltages)
        return [Stage("trace", "host", self._write_next, writes=tuple(writes))]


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


def _has_bool(obj: Any) -> bool:
    return (
        isinstance(obj, (bool, np.bool_))
        or (isinstance(obj, np.ndarray) and obj.dtype == np.bool_)
        or (isinstance(obj, (list, tuple)) and any(_has_bool(x) for x in obj))
    )


def _normalize_bus_voltage(bus_voltage: Any, num_envs: int, steps: int, num_rotors: int) -> np.ndarray:
    """Normalize a scalar, ``(T,)``, ``(N, T)``, or ``(N, T, K)`` bus-voltage trace to ``(N, T, K)`` float32."""
    raw = None if isinstance(bus_voltage, (str, bytes)) or _has_bool(bus_voltage) else np.asarray(bus_voltage)
    if raw is None or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"bus_voltage must contain finite non-negative numbers, got {bus_voltage!r}")
    arr = np.asarray(raw, dtype=np.float32)
    if raw.size == 0 or not bool(np.all(np.isfinite(raw) & (raw >= 0.0))) or not bool(np.all(np.isfinite(arr))):
        raise ValueError("bus_voltage must contain finite non-negative values")
    target = (num_envs, steps, num_rotors)
    if arr.ndim == 0:
        return np.full(target, float(arr), dtype=np.float32)
    views = {1: ((steps,), (1, steps, 1)), 2: ((num_envs, steps), (num_envs, steps, 1)), 3: (target, target)}
    if arr.ndim not in views or arr.shape != views[arr.ndim][0]:
        raise ValueError(f"bus_voltage must be scalar, ({steps},), ({num_envs}, {steps}), or {target}, got {arr.shape}")
    return np.ascontiguousarray(np.broadcast_to(arr.reshape(views[arr.ndim][1]), target))


def _check_soc(name: str, value: Any) -> float:
    """Check one state-of-charge value in ``[0, 1]``."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number in [0, 1], got {value!r}")
    soc = float(value)
    if not (math.isfinite(soc) and 0.0 <= soc <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {soc:g}")
    return soc


def _resolve_initial_soc(
    initial_soc: float | Mapping[str, float] | None,
    battery_prims: list[str],
    *,
    has_bus_voltage: bool,
) -> dict[str, float]:
    """Resolve an optional ``initial_soc`` override into a ``{battery_prim: charge}`` mapping."""
    if initial_soc is None:
        return {}
    if has_bus_voltage:
        raise ValueError("initial_soc and bus_voltage are mutually exclusive: bus_voltage bypasses battery packs")
    if not battery_prims:
        raise ValueError("initial_soc requires a vehicle declaring NexusBatteryAPI")
    if not isinstance(initial_soc, Mapping):
        return dict.fromkeys(battery_prims, _check_soc("initial_soc", initial_soc))
    by_leaf: dict[str, list[str]] = {}
    for prim in battery_prims:
        by_leaf.setdefault(prim.rsplit("/", 1)[-1].lower(), []).append(prim)
    exact, overrides = set(battery_prims), {}
    for key, raw_val in initial_soc.items():
        if not isinstance(key, str):
            raise ValueError(f"initial_soc keys must be strings, got {key!r}")
        matches = [key] if key in exact else by_leaf.get(key.lower(), [])
        if len(matches) != 1:
            why = f"multiple packs ({matches}); pass full path" if matches else f"no pack (available: {battery_prims})"
            raise ValueError(f"initial_soc key {key!r} matches {why}")
        if matches[0] in overrides:
            raise ValueError(f"initial_soc specifies battery pack {matches[0]!r} more than once")
        overrides[matches[0]] = _check_soc(f"initial_soc[{key!r}]", raw_val)
    return overrides


def _build_rollout_elements(
    physics: NewtonPhysics,
    stage_data: StageData,
    declared: list[Rotor],
    *,
    specs: list[ComponentSpec],
    use_battery: bool,
    commands: np.ndarray,
    bus_voltage: np.ndarray | None,
    soc_overrides: dict[str, float],
    extra_components: Sequence[tuple[Component, str, str]] = (),
    rollout_ctx: BuildContext | None = None,
    seedtree: SeedTree | None = None,
) -> tuple[
    _TraceController,
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    dict[str, list[Any]],
    list[tuple],
    np.ndarray,
    bool,
]:
    """Build rollout controller, command, actuator, force, and added Python components before link resolution."""
    has_bus_override = bus_voltage is not None
    extra_sensors: list[Component] = []
    extra_estimators: list[Component] = []
    extra_guidances: list[Component] = []

    # Bind Python components once up front so components creating signals in bind(ctx) (such as a Python
    # battery supplying bus_voltage on a battery-free vehicle) enter the modular propulsion check cleanly.
    bound_extra_prims: dict[int, str] = {}
    if extra_components and rollout_ctx is not None:
        for comp, role, key_name in extra_components:
            comp_name = comp.name or key_name
            effective_prim = f"/Python/{role}/{comp_name}"
            comp_seed = seedtree.seed_for(effective_prim) if seedtree is not None else None
            comp.bind(
                rollout_ctx.for_prim(
                    None,
                    instance_name=comp_name,
                    seed=comp_seed,
                    inputs={},
                )
            )
            bound_extra_prims[id(comp)] = effective_prim

    bypassed_extra_ids = {
        id(comp)
        for comp, role, _ in extra_components
        if has_bus_override and role == "command" and assembly._output(comp, "bus_voltage") is not None
    }
    active_extra = [item for item in extra_components if id(item[0]) not in bypassed_extra_ids]
    # Build NexusDragAPI components once up front so custom registry drag implementations that read per-rotor
    # signals or supply bus_voltage select modular propulsion without double-constructing on either branch.
    drag_specs = [s for s in specs if s.schema == "NexusDragAPI"]
    built_drags = (
        assembly.declared_elements(
            physics,
            stage_data,
            None,
            0,
            specs=drag_specs,
            build_ctx=rollout_ctx,
            seedtree=seedtree,
        )
        if drag_specs
        else []
    )
    pre_built_comps = [*(comp for comp, _, _ in active_extra), *(comp for _, comp in built_drags)]
    component_supplies_bus_voltage = not has_bus_override and any(
        assembly._output(comp, "bus_voltage") is not None for comp in pre_built_comps
    )
    requests_rotor_signal = _needs_modular_rotors(
        active_extra,
        declared,
        drag_items=built_drags,
        connections=stage_data.connections,
    )
    custom_rotor_class = any(
        s.schema in _DEFAULT_ROTOR_CLASSES and s.cls is not _DEFAULT_ROTOR_CLASSES[s.schema] for s in specs
    )
    use_modular = use_battery or component_supplies_bus_voltage or requests_rotor_signal or custom_rotor_class

    for r in declared:
        v_targets = stage_data.connections.get(r.body, {}).get("voltage", ())
        if any(t != r.body for t in v_targets):
            raise ValueError(f"{r.body}: rollout_open_loop rejects cross-wired nexus:inputs:voltage ({v_targets})")

    controller = _TraceController(commands, bus_voltage, per_rotor_bus=bool(has_bus_override and use_modular))

    def _add_extra(
        cmd_els: list[Component],
        act_els: list[Component],
        force_els: list[Component],
        by_prim: dict[str, list[Any]],
    ) -> None:
        if not active_extra or rollout_ctx is None:
            return
        buckets: dict[str, list[Component]] = {
            "sensor": extra_sensors,
            "estimator": extra_estimators,
            "guidance": extra_guidances,
            "command": cmd_els,
            "actuator": act_els,
            "force": force_els,
        }
        for comp, role, key_name in active_extra:
            comp_name = comp.name or key_name
            want = comp_name.lower()
            bucket = buckets[role]
            for existing in bucket:
                if (getattr(existing, "name", None) or "").lower() == want:
                    raise ValueError(
                        f"duplicate {role!r} component name {comp_name!r}; "
                        "components=[...] adds new components: pass registry=Registry(...) to swap a USD schema "
                        "or an OpenUSD layer to override a USD prim"
                    )
            effective_prim = bound_extra_prims.get(id(comp), f"/Python/{role}/{comp_name}")
            bucket.append(comp)
            by_prim.setdefault(effective_prim, []).append(comp)

    if use_modular:
        mod_specs = [
            ComponentSpec(s.prim, s.schema, s.cls, {**s.kwargs, "initial_charge": soc_overrides[s.prim]}, s.role)
            if s.schema == "NexusBatteryAPI" and s.prim in soc_overrides
            else s
            for s in specs
            if not (has_bus_override and s.schema == "NexusBatteryAPI")
        ]
        non_drag_specs = [s for s in mod_specs if s.schema != "NexusDragAPI"]
        built_non_drag = (
            assembly.declared_elements(
                physics,
                stage_data,
                None,
                0,
                specs=non_drag_specs,
                build_ctx=rollout_ctx,
                seedtree=seedtree,
            )
            if non_drag_specs
            else []
        )
        drag_iter = iter(built_drags)
        non_drag_iter = iter(built_non_drag)
        built = [next(drag_iter) if s.schema == "NexusDragAPI" else next(non_drag_iter) for s in mod_specs]
        for role in assembly.ELEMENT_ROLES:
            items = [(s, c) for s, c in built if s.role == role]
            counts: dict[str, int] = {}
            for _, c in items:
                counts[c.name] = counts.get(c.name, 0) + 1
            used = {c.name for _, c in items if counts[c.name] == 1}
            for s, c in items:
                if counts[c.name] > 1:
                    base = s.prim.strip("/").replace("/", "_").lower() or c.name
                    cand, i = base, 1
                    while cand in used:
                        cand, i = f"{base}_{i}", i + 1
                    c.name = cand
                    used.add(cand)
        cmd_els, act_els, force_els = ([c for s, c in built if s.role == role] for role in assembly.ELEMENT_ROLES)
        by_prim = assembly._by_prim((s.prim, c) for s, c in built)
        _add_extra(cmd_els, act_els, force_els, by_prim)
        by_prim.setdefault("/Python/controller/trace", []).append(controller)
        conns = {
            p: {
                sig: targets
                for sig, targets in ins.items()
                if sig != "controls" and not (has_bus_override and sig in ("bus_voltage", "bus_current"))
            }
            for p, ins in stage_data.connections.items()
            if p in by_prim
        }
        conns = {p: ins for p, ins in conns.items() if ins}
        comp_conns = _resolve_component_inputs(by_prim)
        connected_readers = {(id(comp), sig) for _, comp, sig, _ in comp_conns}
        links = (
            assembly.same_prim_links(by_prim, conns, connected_readers=connected_readers)
            + assembly._resolve_authored_links(by_prim, conns, physics, skip_readers=connected_readers)
            + assembly._resolve_component_links(by_prim, comp_conns, physics)
        )
        return (
            controller,
            cmd_els,
            act_els,
            force_els,
            extra_sensors,
            extra_estimators,
            extra_guidances,
            by_prim,
            links,
            vehicle_rotors(physics.model, [r.joint for r in declared])[0],
            True,
        )

    for r in declared:
        if not has_bus_override and (bv := stage_data.connections.get(r.body, {}).get("bus_voltage", ())):
            raise ValueError(f"{r.body}: nexus:inputs:bus_voltage targets {bv}, which declares no battery")
    prop = RotorPropulsion(physics.model, declared)
    cmd_els = []
    act_els = []
    force_els = [prop, *(c for _, c in built_drags)]
    by_prim = assembly._by_prim([(s.prim, c) for s, c in built_drags])
    _add_extra(cmd_els, act_els, force_els, by_prim)
    by_prim.setdefault("/Python/controller/trace", []).append(controller)
    comp_conns = _resolve_component_inputs(by_prim)
    connected_readers = {(id(comp), sig) for _, comp, sig, _ in comp_conns}
    links = assembly.same_prim_links(
        by_prim, None, connected_readers=connected_readers
    ) + assembly._resolve_component_links(by_prim, comp_conns, physics)
    return (
        controller,
        cmd_els,
        act_els,
        force_els,
        extra_sensors,
        extra_estimators,
        extra_guidances,
        by_prim,
        links,
        prop.rotor_dofs,
        False,
    )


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
    layers: Sequence[str | os.PathLike[str]] | None = None,
    device: str = "auto",
    solver: str = "mujoco",
    contacts: bool = False,
    use_mujoco_cpu: bool = False,
    bus_voltage: float | np.ndarray | None = None,
    initial_soc: float | Mapping[str, float] | None = None,
    components: Sequence[Component] | None = None,
    registry: Registry | None = None,
) -> RolloutResult:
    """Roll ``N >= 1`` initial vehicle states forward under recorded actuator commands with no controller or peers.

    Supports rotor propulsion (``NexusEscAPI``, ``NexusMotorAPI``, ``NexusPropellerAPI``), airframe
    aerodynamic drag (``NexusDragAPI``), and simulated single-pack or multi-pack batteries
    (``NexusBatteryAPI``). Passing ``bus_voltage`` overrides the ESC bus voltage directly (bypassing
    any declared ``NexusBatteryAPI`` packs) for open-loop replay with measured voltage traces. Unlike
    :class:`~nexus_uav.Sim`, an open-loop rollout starts no peers.

    Args:
        vehicle: Vehicle name from ``catalog`` or path to a local vehicle Universal Scene Description (USD) file.
        initial: Batch of ``N >= 1`` initial states (:class:`RolloutState`).
        commands: Normalized actuator commands of shape ``(N, T, C)`` or ``(T, C)`` (broadcast across ``N``).
        dt: Control tick duration in seconds.
        substeps: Physics substeps per control tick.
        scene: Scene name from ``catalog`` or local scene USD path, defaulting to ``"empty"``.
        catalog: Optional :class:`~nexus_uav.Catalog` or catalog YAML path.
        cache_dir: Optional asset cache directory.
        layer: Optional override layer: a named layer from the catalog or a local USD path.
        layers: Optional ordered list of override layers or mountable payloads, strongest first.
        device: Warp device selector: ``"auto"``, ``"cpu"``, or ``"cuda"``.
        solver: Newton solver name; ``rollout_open_loop`` accepts only ``"mujoco"`` because it integrates
            articulated rotor joint velocities directly.
        contacts: Enable ground and scene contacts during rollout. Batched ``N > 1`` rollouts
            require scenes with static geometry only because ``SolverMuJoCo`` forbids dynamic bodies
            in the global world.
        use_mujoco_cpu: Use MuJoCo's float64 CPU backend on single-world CPU runs; defaults to ``False``
            so ``N = 1`` and ``N > 1`` rollouts share the exact same float32 ``mujoco-warp`` backend.
        bus_voltage: Optional measured bus voltage override in volts: a non-negative scalar, ``(T,)``,
            ``(N, T)``, or ``(N, T, K)`` array (with ``K`` rotors in ascending channel order). When
            supplied, bypasses any declared ``NexusBatteryAPI`` packs and drives every ESC from this
            trace. Mutually exclusive with ``initial_soc``.
        initial_soc: Optional initial battery state-of-charge override in ``[0, 1]`` for vehicles
            declaring ``NexusBatteryAPI``: a single float applied to every pack, or a mapping keyed by
            battery prim path or case-insensitive leaf name. Defaults to each pack's authored
            ``nexus:initialCharge``. Mutually exclusive with ``bus_voltage``.
        components: Optional sequence of peer-free Python :class:`~nexus_uav.Component` instances in the
            ``"sensor"``, ``"estimator"``, ``"command"``, ``"actuator"``, or ``"force"`` role (such as a
            custom aerodynamic force model or a custom battery on a battery-free vehicle) bound via
            :meth:`Component.bind` and added alongside the vehicle's USD plant. Duplicate ``(role, name)``
            entries raise :class:`ValueError`. Rollouts reject ``"controller"`` and ``"guidance"``
            components, plus components declaring ``requires``; use :class:`~nexus_uav.Sim` for
            closed-loop or peer-backed runs.
        registry: Optional :class:`~nexus_uav.Registry` overriding USD schema bindings (such as a custom
            ``NexusMotorAPI`` or ``NexusEscAPI`` implementation) for this rollout.

    Returns:
        :class:`RolloutResult` holding batch-first ``(N, T + 1, ...)`` trajectories and
        ``(N, T, 3)`` body-frame specific force.

    Raises:
        ValueError: Invalid shapes, non-positive ``dt`` or ``substeps``, unsupported ``solver`` or
            element declarations, non-finite initial state, invalid ``bus_voltage`` or ``initial_soc``,
            controller, guidance, or peer-requiring ``components``, channel count below declared rotor
            channels, rotor count mismatch, or dynamic scene bodies in a batched contact-enabled rollout.
    """
    if isinstance(dt, bool) or not np.isfinite(dt) or float(dt) <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
    if solver != "mujoco":
        raise ValueError(f"rollout_open_loop supports only solver='mujoco', got {solver!r}")
    if registry is not None and not isinstance(registry, Registry):
        raise TypeError(f"rollout_open_loop(registry=): expected a Registry instance, got {type(registry).__name__}")
    extra_components: list[tuple[Component, str, str]] = []
    if components is not None:
        if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
            raise TypeError(
                f"rollout_open_loop(components=): expected a sequence of Component instances, got {type(components).__name__}"
            )
        seen_extra: set[tuple[str, str]] = set()
        for comp in components:
            if isinstance(comp, type) or is_peer(type(comp)) or not isinstance(comp, Component):
                raise TypeError(
                    f"rollout_open_loop(components=): expected a Component instance, got {type(comp).__name__}"
                )
            role = component_role(comp)
            if role in ("controller", "guidance"):
                raise ValueError(
                    "rollout_open_loop is open-loop and rejects controller and guidance components; "
                    "use Sim(...) for closed-loop runs"
                )
            if role not in TICK_ROLES:
                raise ValueError(f"rollout_open_loop(components=): unsupported role {role!r} on {type(comp).__name__}")
            req = tuple(getattr(comp, "requires", ()) or ())
            if req:
                names = ", ".join(repr(str(r)) for r in req)
                raise ValueError(
                    f"rollout_open_loop starts no peers, but {type(comp).__name__} requires {names}; "
                    "use Sim(..., components=[...], peers=[...]) for runs that need peers"
                )
            key_name = (comp.name or type(comp).__name__).lower()
            if (role, key_name) in seen_extra:
                raise ValueError(
                    f"rollout_open_loop(components=): duplicate component for role {role!r} and name {key_name!r}"
                )
            seen_extra.add((role, key_name))
            extra_components.append((comp, role, key_name))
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
    if layers is not None and (isinstance(layers, (str, bytes, os.PathLike)) or not isinstance(layers, Sequence)):
        raise TypeError(
            f"rollout_open_loop(layers=): expected an ordered sequence of layer names or paths, "
            f"got {type(layers).__name__}; use layer= for one layer"
        )
    if layer is not None and layers:
        raise ValueError("rollout_open_loop: pass `layer` or `layers`, not both")
    if layer is not None:
        launch.layer = (
            os.path.abspath(os.path.expanduser(os.fspath(layer))) if isinstance(layer, os.PathLike) else layer
        )
    elif layers is not None:
        launch.layers = [
            os.path.abspath(os.path.expanduser(os.fspath(item))) if isinstance(item, os.PathLike) else item
            for item in layers
        ]
    launch.runtime.device = device
    launch.runtime.dt = float(dt)
    launch.runtime.solver = solver
    resolved_cache = None if cache_dir is None else os.fspath(cache_dir)
    vehicle_usd, resolved, cfg = resolve_scenario(launch, catalog=cat, cache_dir=resolved_cache)
    cfg["physics"]["contacts"] = bool(contacts)
    cfg["physics"]["spawn"] = {"pos": [0.0, 0.0, 1.0]}
    ctx_device = "cpu" if resolved.tested_config.runtime.device == "cpu" else "cuda"
    warp_device = "cpu" if ctx_device == "cpu" else "cuda:0"
    stage_data = read_stage(vehicle_usd.stage_source(), cache_dir=resolved_cache)
    vehicle_usd.stage = stage_data.stage
    vehicle_usd.stage_data = stage_data
    all_usd_specs = resolve_components(
        stage_data,
        registry,
        only_roles=frozenset((*assembly.ELEMENT_ROLES, "sensor", "estimator")),
    )
    elem_specs = [spec for spec in all_usd_specs if spec.role in assembly.ELEMENT_ROLES]
    unsupported = [f"{spec.prim} ({spec.schema})" for spec in elem_specs if spec.schema not in _SUPPORTED_SCHEMAS]
    if unsupported:
        raise ValueError(
            "rollout_open_loop supports rotor propulsion, airframe drag, and batteries only; "
            "unsupported declarations: " + ", ".join(unsupported)
        )
    _check_extra_name_collisions(all_usd_specs, extra_components)

    declared = single_controller_rotors(
        stage_data, consumer="rollout_open_loop", remedy="fly the vehicle through Sim with its declared controllers"
    )
    for r in declared:
        if not (math.isfinite(float(r.esc["bus_voltage"])) and float(r.esc["bus_voltage"]) > 0.0):
            raise ValueError(f"{r.body}: bus_voltage must be finite and positive, got {r.esc['bus_voltage']}")
        check_esc_throttle_mode(
            r.body,
            r.esc["throttle_mode"],
            r.esc["nominal_voltage"],
        )
        check_propeller_coeffs(
            r.body,
            ct=r.propeller["ct"],
            cd=r.propeller["cd"],
            aero_h=r.propeller["aero_h"],
            aero_hforce=r.propeller["aero_hforce"],
            translational_lift=r.propeller["translational_lift"],
            axial_inflow=r.propeller["axial_inflow"],
        )
    num_rotors = len(declared)
    max_channel = max(r.channel for r in declared)
    if cmd.shape[2] <= max_channel:
        raise ValueError(f"commands need > {max_channel} channels for declared rotors, got {cmd.shape[2]}")
    if omega is not None and omega.shape[1] != num_rotors:
        raise ValueError(f"initial.rotor_speeds has {omega.shape[1]} columns, expected {num_rotors} declared rotors")

    battery_prims = [s.prim for s in elem_specs if s.schema == "NexusBatteryAPI"]
    bus_v = None if bus_voltage is None else _normalize_bus_voltage(bus_voltage, num_envs, steps, num_rotors)
    soc_overrides = _resolve_initial_soc(
        initial_soc,
        battery_prims,
        has_bus_voltage=bus_v is not None,
    )
    use_battery = bool(battery_prims) and bus_v is None
    connected_components: list[Component] = []
    engine: TickEngine | None = None

    try:
        with wp.ScopedDevice(warp_device):
            physics = NewtonPhysics(
                vehicle_usd=vehicle_usd,
                cfg=cfg,
                use_mujoco_cpu=use_mujoco_cpu,
                deterministic=True,
                num_envs=num_envs,
                env_spacing=(0.0, 0.0, 0.0),
            )
            physics.set_base_index(base_body_index(physics.model, stage_data))
            rollout_ctx = BuildContext(
                stage=stage_data.stage,
                model=physics.model,
                physics=physics,
                run_instance=0,
                num_envs=num_envs,
                dt=float(dt),
                cache_dir=Path(resolved_cache) if resolved_cache is not None else None,
                vehicle_file=resolved.vehicle_usd_path,
                scene_file=resolved.scene_usd_path,
                scene_start=resolved.tested_config.scene_start,
                device=ctx_device,
                vehicle_metadata=resolved.raw_vehicle_metadata or resolved.tested_config.vehicle_metadata,
                rotors=tuple(declared),
            )
            seedtree = SeedTree(cfg.get("seed", 42))
            (
                controller,
                cmd_els,
                act_els,
                force_els,
                extra_sensors,
                extra_estimators,
                extra_guidances,
                by_prim,
                links,
                rotor_dofs,
                used_modular,
            ) = _build_rollout_elements(
                physics,
                stage_data,
                declared,
                specs=elem_specs,
                use_battery=use_battery,
                commands=cmd,
                bus_voltage=bus_v,
                soc_overrides=soc_overrides,
                extra_components=extra_components,
                rollout_ctx=rollout_ctx,
                seedtree=seedtree,
            )

            all_rollout_comps = [
                *cmd_els,
                *act_els,
                *force_els,
                *extra_sensors,
                *extra_estimators,
                *extra_guidances,
            ]
            for comp in all_rollout_comps:
                req = tuple(getattr(comp, "requires", ()) or ())
                if req:
                    names = ", ".join(repr(str(r)) for r in req)
                    raise ValueError(
                        f"rollout_open_loop starts no peers, but {type(comp).__name__} requires {names}; "
                        "use Sim(..., components=[...], peers=[...]) for runs that need peers"
                    )

            wired_bus_readers = {id(link[0]) for link in links if len(link) >= 2 and link[1] == "bus_voltage"}
            use_per_rotor_bus = bus_v is not None and used_modular
            if use_per_rotor_bus:
                channel_to_idx = {r.channel: idx for idx, r in enumerate(declared)}
                prim_to_idx = {r.body: idx for idx, r in enumerate(declared)}
                comp_to_prim = {id(c): p for p, comps in by_prim.items() for c in comps}
                bus_links = []
                for comp in cmd_els:
                    if id(comp) in wired_bus_readers or not assembly._reads(comp, "bus_voltage"):
                        continue
                    prim = comp_to_prim.get(id(comp))
                    idx = prim_to_idx.get(prim) if prim is not None else None
                    if idx is None and hasattr(comp, "channel"):
                        idx = channel_to_idx.get(int(comp.channel))
                    if idx is not None:
                        bus_links.append((comp, "bus_voltage", controller, f"bus_voltage_{idx}"))
                links = [*links, *bus_links]
            elif bus_v is not None:
                fused_links = [
                    (comp, "bus_voltage", controller, "bus_voltage")
                    for comp in (*act_els, *force_els)
                    if id(comp) not in wired_bus_readers and assembly._reads(comp, "bus_voltage")
                ]
                links = [*links, *fused_links]
            recorder = Recorder(staging=min(steps + 1, 1024))
            engine = TickEngine(
                clock=Clock(float(dt)),
                physics=physics,
                commands=cmd_els,
                actuators=act_els,
                forces=force_els,
                sensors=extra_sensors,
                estimators=extra_estimators,
                guidances=extra_guidances,
                controllers=[controller],
                connections=links,
                recorder=recorder,
                physics_substeps=substeps,
                num_envs=num_envs,
            )
            engine.build()
            for comp in all_rollout_comps:
                comp.connect({})
                connected_components.append(comp)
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
                jqd[rotor_dofs[e]] = 0.0 if omega is None else omega[e]
            physics.state0.joint_q.assign(jq)
            physics.state0.joint_qd.assign(jqd)
            newton.eval_fk(physics.model, physics.state0.joint_q, physics.state0.joint_qd, physics.state0)
            physics._snapshot_initial_state()

            engine.run_start()
            if engine.tick is not None and engine.tick.done:
                raise RuntimeError("rollout_open_loop terminated at start before step 1: a component set tick.done")
            engine.capture()

            for step_idx in range(steps):
                outcome = engine.step_once()
                if not outcome.answered:
                    owner_obj = outcome.unanswered_owner
                    owner = (
                        str(getattr(owner_obj, "name", None) or type(owner_obj).__name__)
                        if owner_obj is not None
                        else "host stage"
                    )
                    stage_name = outcome.unanswered_stage.name if outcome.unanswered_stage is not None else "unknown"
                    raise RuntimeError(
                        f"rollout_open_loop step {step_idx} did not commit: {owner} ({stage_name}) returned False"
                    )
                if engine.tick is not None and engine.tick.done:
                    if step_idx + 1 < steps:
                        raise RuntimeError(
                            f"rollout_open_loop terminated early at step {step_idx + 1} of {steps}: "
                            "a component set tick.done = True"
                        )
                    break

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
            for k in range(num_rotors):
                sig = joint_by_qd[int(rotor_dofs[0, k])]
                qd_hist = recorder.histories[f"vehicle/{sig.name}"].arrays()["qd"]
                rotor_series.append(_batch_first(qd_hist, num_envs)[..., 0])
            rec_rotors = np.stack(rotor_series, axis=-1).astype(np.float32)
    finally:
        for comp in reversed(connected_components):
            try:
                comp.close()
            except Exception:
                pass
        if engine is not None:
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
