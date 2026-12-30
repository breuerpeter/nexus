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
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import newton
import numpy as np
import warp as wp

from nexus_uav._src.assets.resolver import default_cache
from nexus_uav._src.build import assembly
from nexus_uav._src.build.launch import (
    _apply_launch_peer_entries,
    _apply_peer_overrides,
    _apply_vehicle_metadata,
    _check_catalog_pins,
    _check_clocks,
    _check_deferred_hooks,
    _check_peer_ports,
    _check_unique_peers,
    _constructor_pin,
    _freeze_sibling_ports,
    _instance_probe,
    _make_or_bind_peer,
    _merge_checked_pins,
    _plan_extra_replacements,
    _required,
    _resolve_component_inputs,
    _resolve_peer_pin,
    _resolve_peer_sensor_inputs,
    _serial_links,
    _start,
    _stop_all,
    _validate_peer_instances,
    resolve_scenario,
)
from nexus_uav._src.config import Catalog, LaunchConfig
from nexus_uav._src.core import BuildContext, Clock, SeedTree, TickEngine
from nexus_uav._src.core.components import ComponentSpec, PeerSpec, is_peer, resolve_components
from nexus_uav._src.core.interfaces import TICK_ROLES, Component, Stage, component_role
from nexus_uav._src.core.plugins import canonical_peer_name
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.run_folder import run_folder
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers import instance as peer_instance
from nexus_uav._src.peers.files import run_files
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.recording import Recorder
from nexus_uav._src.usd.reader import StageData, read_stage
from nexus_uav._src.vehicle.commands.esc import check_esc_throttle_mode
from nexus_uav._src.vehicle.forces.propellers import check_propeller_coeffs
from nexus_uav._src.vehicle.propulsion import RotorPropulsion
from nexus_uav._src.vehicle.rotors import Rotor, base_body_index, single_controller_rotors, vehicle_rotors

_SUPPORTED_SCHEMAS = frozenset({"NexusEscAPI", "NexusMotorAPI", "NexusPropellerAPI", "NexusDragAPI", "NexusBatteryAPI"})
_PROPULSION_SCHEMAS = frozenset({"NexusEscAPI", "NexusMotorAPI", "NexusPropellerAPI"})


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
        elif per_rotor_bus:
            self.bus_voltage = None
            self._rotor_bus_voltages = tuple(
                Signal(f"bus_voltage_{k}", wp.float32, shape=(self.num_envs,))
                for k in range(int(self._bus_voltage.shape[2]))
            )
        else:
            self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(self.num_envs, int(self._bus_voltage.shape[2])))
            self._rotor_bus_voltages = ()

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
    initial_soc: float | Mapping[str, float] | None, battery_prims: list[str], *, has_bus_voltage: bool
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
    propulsion_replaced: bool = False,
    has_bus_override: bool,
    soc_overrides: dict[str, float],
    extra_components: Sequence[tuple[Component, str, str]] = (),
    replaced_prims: Mapping[int, str] | None = None,
    rollout_ctx: BuildContext | None = None,
    seedtree: SeedTree | None = None,
) -> tuple[
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    list[Component],
    dict[str, list[Any]],
    list[tuple],
    np.ndarray,
]:
    """Build rollout command, actuator, force, and Python extra elements, merging replacements before link resolution."""
    extra_sensors: list[Component] = []
    extra_estimators: list[Component] = []
    extra_guidances: list[Component] = []

    def _merge_extra(
        cmd_els: list[Component],
        act_els: list[Component],
        force_els: list[Component],
        by_prim: dict[str, list[Any]],
    ) -> set[str]:
        replaced_prim_set: set[str] = set()
        if not extra_components or rollout_ctx is None:
            return replaced_prim_set
        buckets: dict[str, list[Component]] = {
            "sensor": extra_sensors,
            "estimator": extra_estimators,
            "guidance": extra_guidances,
            "command": cmd_els,
            "actuator": act_els,
            "force": force_els,
        }
        for comp, role, key_name in extra_components:
            planned_prim = (replaced_prims or {}).get(id(comp))
            explicit_prim = planned_prim or getattr(comp, "prim_path", None) or getattr(comp, "path", None)
            bucket = buckets[role]
            replaced_idx: int | None = None
            matched_prim: str | None = None
            if planned_prim is None:
                if isinstance(explicit_prim, str) and explicit_prim in by_prim:
                    for idx, existing in enumerate(bucket):
                        if existing in by_prim[explicit_prim]:
                            replaced_idx = idx
                            matched_prim = explicit_prim
                            break
                if replaced_idx is None and comp.name is not None:
                    want = comp.name.lower()
                    for idx, existing in enumerate(bucket):
                        if (getattr(existing, "name", None) or "").lower() == want:
                            replaced_idx = idx
                            for prim, comps in by_prim.items():
                                if existing in comps:
                                    matched_prim = prim
                                    break
                            break
            effective_prim = (
                planned_prim
                or matched_prim
                or (explicit_prim if isinstance(explicit_prim, str) and explicit_prim else f"/Python/{role}/{key_name}")
            )
            ctx_prim = (
                planned_prim
                or matched_prim
                or (explicit_prim if isinstance(explicit_prim, str) and explicit_prim else None)
            )
            comp_seed = seedtree.seed_for(effective_prim) if seedtree is not None else None
            comp_inputs = stage_data.connections.get(effective_prim, {})
            comp.bind(
                rollout_ctx.for_prim(
                    ctx_prim,
                    instance_name=comp.name or key_name,
                    seed=comp_seed,
                    inputs=comp_inputs,
                )
            )
            if planned_prim is not None:
                bucket.append(comp)
                by_prim.setdefault(planned_prim, []).append(comp)
                replaced_prim_set.add(planned_prim)
            elif replaced_idx is not None:
                existing = bucket[replaced_idx]
                bucket[replaced_idx] = comp
                if matched_prim is not None:
                    by_prim[matched_prim] = [comp if c is existing else c for c in by_prim[matched_prim]]
                    replaced_prim_set.add(matched_prim)
            else:
                bucket.append(comp)
                by_prim.setdefault(effective_prim, []).append(comp)
        return replaced_prim_set

    if use_battery or propulsion_replaced:
        mod_specs = [
            ComponentSpec(s.prim, s.schema, s.cls, {**s.kwargs, "initial_charge": soc_overrides[s.prim]}, s.role)
            if s.schema == "NexusBatteryAPI" and s.prim in soc_overrides
            else s
            for s in specs
            if not (has_bus_override and s.schema == "NexusBatteryAPI")
        ]
        built = assembly.declared_elements(physics, stage_data, None, 0, specs=mod_specs)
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
        replaced_prim_set = _merge_extra(cmd_els, act_els, force_els, by_prim)
        conns: dict[str, dict[str, list[str]]] = {}
        for p, ins in stage_data.connections.items():
            if p not in by_prim:
                continue
            kept: dict[str, list[str]] = {}
            for sig, targets in ins.items():
                if sig == "controls":
                    continue
                if has_bus_override and sig in ("bus_voltage", "bus_current"):
                    continue
                # Skip authored inputs on a replaced prim when the replacement component doesn't read them.
                if p in replaced_prim_set and not any(assembly._reads(c, sig) for c in by_prim[p]):
                    continue
                kept[sig] = targets
            if kept:
                conns[p] = kept
        comp_conns = _resolve_component_inputs(by_prim)
        for p, sigs in comp_conns.items():
            conns.setdefault(p, {}).update(sigs)
        links = assembly.same_prim_links(by_prim, conns) + assembly._resolve_authored_links(by_prim, conns, physics)
        return (
            cmd_els,
            act_els,
            force_els,
            extra_sensors,
            extra_estimators,
            extra_guidances,
            by_prim,
            links,
            vehicle_rotors(physics.model, [r.joint for r in declared])[0],
        )

    for r in declared:
        v_targets = stage_data.connections.get(r.body, {}).get("voltage", ())
        if any(t != r.body for t in v_targets):
            raise ValueError(f"{r.body}: rollout_open_loop rejects cross-wired nexus:inputs:voltage ({v_targets})")
        if not has_bus_override and (bv := stage_data.connections.get(r.body, {}).get("bus_voltage", ())):
            raise ValueError(f"{r.body}: nexus:inputs:bus_voltage targets {bv}, which declares no battery")
    prop = RotorPropulsion(physics.model, declared)
    drag_specs = [s for s in specs if s.schema == "NexusDragAPI"]
    built_drags = assembly.declared_elements(physics, stage_data, None, 0, specs=drag_specs) if drag_specs else []
    cmd_els: list[Component] = []
    act_els: list[Component] = [prop]
    force_els = [c for _, c in built_drags]
    by_prim = assembly._by_prim([(s.prim, c) for s, c in built_drags])
    _merge_extra(cmd_els, act_els, force_els, by_prim)
    comp_conns = _resolve_component_inputs(by_prim)
    links = assembly._resolve_authored_links(by_prim, comp_conns, physics) if comp_conns else []
    return (
        cmd_els,
        act_els,
        force_els,
        extra_sensors,
        extra_estimators,
        extra_guidances,
        by_prim,
        links,
        prop.rotor_dofs,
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
    peers: Sequence[Any] | Mapping[str, str | bool | None] | None = None,
) -> RolloutResult:
    """Roll ``N >= 1`` initial vehicle states forward under recorded actuator commands with no controller.

    Supports rotor propulsion (``NexusEscAPI``, ``NexusMotorAPI``, ``NexusPropellerAPI``), airframe
    aerodynamic drag (``NexusDragAPI``), and simulated single-pack or multi-pack batteries
    (``NexusBatteryAPI``). Passing ``bus_voltage`` overrides the ESC bus voltage directly (bypassing
    any declared ``NexusBatteryAPI`` packs) for open-loop replay with measured voltage traces.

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
        components: Optional sequence of Python :class:`~nexus_uav.Component` instances (such as a
            custom aerodynamic force model in the ``"force"`` role or a custom battery pack in the
            ``"command"`` role) bound via :meth:`Component.bind` and attached to the rollout tick
            engine. Replacements matching a declared USD component by prim path or name take effect
            before signal link resolution. Rollouts reject controller components because
            ``rollout_open_loop`` replays open-loop command traces.
        peers: Optional explicit sequence of :class:`~nexus_uav.Peer` instances or mapping of
            ``{peer_name: True | ref | None}`` overrides bound via ``bind_run`` / ``from_usd``,
            started before stepping, delivered to components via :meth:`Component.connect`, and
            stopped on exit or error.

    Returns:
        :class:`RolloutResult` holding batch-first ``(N, T + 1, ...)`` trajectories and
        ``(N, T, 3)`` body-frame specific force.

    Raises:
        ValueError: Invalid shapes, non-positive ``dt`` or ``substeps``, unsupported ``solver`` or
            element declarations, non-finite initial state, invalid ``bus_voltage`` or ``initial_soc``,
            channel count below declared rotor channels, rotor count mismatch, or dynamic scene bodies
            in a batched contact-enabled rollout.
    """
    if isinstance(dt, bool) or not np.isfinite(dt) or float(dt) <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError(f"substeps must be an integer >= 1, got {substeps!r}")
    if solver != "mujoco":
        raise ValueError(f"rollout_open_loop supports only solver='mujoco', got {solver!r}")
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
            if role == "controller":
                raise ValueError(
                    "rollout_open_loop is open-loop and rejects controller components; use Sim(...) for closed-loop runs"
                )
            if role not in TICK_ROLES:
                raise ValueError(f"rollout_open_loop(components=): unsupported role {role!r} on {type(comp).__name__}")
            key_name = (comp.name or type(comp).__name__).lower()
            if (role, key_name) in seen_extra:
                raise ValueError(
                    f"rollout_open_loop(components=): duplicate component for role {role!r} and name {key_name!r}"
                )
            seen_extra.add((role, key_name))
            extra_components.append((comp, role, key_name))
    explicit_peer_specs: list[PeerSpec] = []
    launch_peer_overrides: dict[str, str | bool | None] = {}
    if peers is not None:
        if isinstance(peers, Mapping):
            launch_peer_overrides = LaunchConfig._check_peers(dict(peers))
        elif isinstance(peers, Sequence) and not isinstance(peers, (str, bytes)):
            explicit_peer_specs = _validate_peer_instances(peers)
        else:
            raise TypeError(
                f"rollout_open_loop(peers=): expected a sequence of Peer instances or a mapping, got {type(peers).__name__}"
            )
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
    if layers is not None and isinstance(layers, (str, bytes, os.PathLike)):
        raise TypeError(
            "rollout_open_loop(layers=): expected a sequence of layer names or paths, not a single string or path; "
            "use layer= for one layer"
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
    target_device = "cpu" if resolved.tested_config.runtime.device == "cpu" else "cuda:0"
    stage_data = read_stage(vehicle_usd.stage_source(), cache_dir=resolved_cache)
    vehicle_usd.stage = stage_data.stage
    vehicle_usd.stage_data = stage_data
    unsupported = [
        f"{spec.prim} ({spec.schema})"
        for spec in resolve_components(stage_data, only_roles=frozenset(assembly.ELEMENT_ROLES))
        if spec.schema not in _SUPPORTED_SCHEMAS
    ]
    if unsupported:
        raise ValueError(
            "rollout_open_loop supports rotor propulsion, airframe drag, and batteries only; "
            "unsupported declarations: " + ", ".join(unsupported)
        )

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

    battery_prims = [prim for prim, schema, _ in stage_data.declarations if schema == "NexusBatteryAPI"]
    bus_v = None if bus_voltage is None else _normalize_bus_voltage(bus_voltage, num_envs, steps, num_rotors)
    soc_overrides = _resolve_initial_soc(initial_soc, battery_prims, has_bus_voltage=bus_v is not None)
    use_battery = bool(battery_prims) and bus_v is None

    elem_specs = resolve_components(stage_data, only_roles=frozenset(assembly.ELEMENT_ROLES))
    effective_elem_specs, replaced_extra_prims = _plan_extra_replacements(elem_specs, extra_components)
    propulsion_replaced = sum(1 for s in effective_elem_specs if s.schema in _PROPULSION_SCHEMAS) < sum(
        1 for s in elem_specs if s.schema in _PROPULSION_SCHEMAS
    )
    registry = Registry()
    explicit_peer_names = {spec.name for spec in explicit_peer_specs}
    configured_peers = _apply_launch_peer_entries([], launch_peer_overrides, registry, explicit_peer_names)
    configured_peers = [spec for spec in configured_peers if spec.name not in explicit_peer_names]
    configured_peers.extend(explicit_peer_specs)
    configured_peers, _ = _apply_vehicle_metadata(configured_peers, resolved.tested_config.vehicle_metadata)
    required_peers = _required(
        effective_elem_specs,
        [comp for comp, _, _ in extra_components],
        registry,
        explicit_peers=explicit_peer_specs,
    )
    active_peers, _, _ = _apply_peer_overrides(configured_peers, required_peers, launch_peer_overrides)
    required_declared: dict[str, PeerSpec] = {}
    standalone_peers: list[PeerSpec] = []
    for spec in active_peers:
        matched_req_keys = [
            req_key
            for req_key, req_cls in required_peers.items()
            if spec.cls is req_cls
            or (
                spec.instance is not None
                and spec.name in (req_key, req_cls.name, canonical_peer_name(req_key))
                and (not getattr(req_cls, "internal_service", False) or getattr(spec.cls, "internal_service", False))
            )
        ]
        if matched_req_keys:
            for req_key in matched_req_keys:
                if req_key in required_declared:
                    raise ValueError(
                        f"{spec.prim}: duplicate {req_key!r} peer declaration, "
                        f"already declared by {required_declared[req_key].prim}"
                    )
                required_declared[req_key] = spec
        else:
            standalone_peers.append(spec)
    for req_name, req_cls in required_peers.items():
        if req_name in required_declared:
            continue
        if not getattr(req_cls, "internal_service", False):
            raise ValueError(
                f"component requires external peer {req_cls.name!r}, which is not attached to this rollout; "
                f"pass it in rollout_open_loop(..., peers=[...]) or peers={{{req_cls.name!r}: True}}"
            )

    pure_required_specs: list[tuple[str, PeerSpec]] = []
    seen_pure_cls: dict[type, PeerSpec] = {}
    for req_name, req_cls in required_peers.items():
        if req_name in required_declared:
            continue
        if req_cls not in seen_pure_cls:
            raw_spec = PeerSpec(f"required:{req_name}", req_cls.name, req_cls, {})
            (enriched_spec,), _ = _apply_vehicle_metadata([raw_spec], resolved.tested_config.vehicle_metadata)
            seen_pure_cls[req_cls] = enriched_spec
            pure_required_specs.append((req_name, enriched_spec))

    all_peer_classes: list[type] = []
    seen_peer_classes: set[type] = set()
    instance_by_name: dict[str, Any] = {}
    for spec in (*active_peers, *(req_spec for _, req_spec in pure_required_specs)):
        if spec.cls not in seen_peer_classes:
            seen_peer_classes.add(spec.cls)
            all_peer_classes.append(spec.cls)
        if spec.instance is not None:
            instance_by_name.setdefault(spec.name, spec.instance)
    peer_pins: dict[str, Any] = {}
    peer_pins_by_cls: dict[type, Any] = {}
    if all_peer_classes:
        pin_layers = resolved.pin_sources or resolved.tested_config.catalogs
        classes_by_name: dict[str, list[type]] = {}
        for cls in all_peer_classes:
            classes_by_name.setdefault(cls.name, []).append(cls)
        _check_catalog_pins(pin_layers, extra_known=tuple(classes_by_name))
        for name, clss in classes_by_name.items():
            inst_pin = _constructor_pin(instance_by_name.get(name))
            if inst_pin is not None:
                checked_inst_list = []
                for cls in clss:
                    checked_inst = cls.check_pin(inst_pin) if callable(getattr(cls, "check_pin", None)) else inst_pin
                    if (
                        getattr(inst_pin, "from_project", False)
                        and hasattr(checked_inst, "with_project_origin")
                        and not checked_inst.from_project
                    ):
                        checked_inst = checked_inst.with_project_origin(True)
                    peer_pins_by_cls[cls] = checked_inst
                    checked_inst_list.append(checked_inst)
                peer_pins[name] = _merge_checked_pins(name, checked_inst_list)
                continue
            pin = _resolve_peer_pin(name, pin_layers, launch_peer_overrides)
            if pin is None:
                for cls in clss:
                    peer_pins_by_cls[cls] = None
                peer_pins[name] = None
            else:
                checked_list = []
                for cls in clss:
                    if not callable(getattr(cls, "check_pin", None)):
                        raise ValueError(
                            f"peer {name!r} does not accept pin overrides (got {pin.ref!r} from {pin.source})"
                        )
                    checked = cls.check_pin(pin)
                    if pin.from_project and hasattr(checked, "with_project_origin") and not checked.from_project:
                        checked = checked.with_project_origin(True)
                    peer_pins_by_cls[cls] = checked
                    checked_list.append(checked)
                peer_pins[name] = _merge_checked_pins(name, checked_list)
        _check_clocks(all_peer_classes, 0.0)
        for spec in (*active_peers, *(req_spec for _, req_spec in pure_required_specs)):
            if callable(check_trust := getattr(spec.cls, "check_launch_trust", None)):
                trust_attrs = dict(spec.kwargs)
                if spec.instance is not None and "backend" not in trust_attrs:
                    inst_backend = getattr(spec.instance, "_raw_backend", None)
                    if inst_backend is not None:
                        trust_attrs["backend"] = inst_backend
                check_trust(peer_pins_by_cls.get(spec.cls), trust_attrs)

    probes = [
        _instance_probe(spec)
        for spec in (*active_peers, *(req_spec for _, req_spec in pure_required_specs))
        if getattr(spec.cls, "uses_instance", True)
    ]
    claim = peer_instance.claim_instance(probes) if probes else None
    run_instance = claim.instance if claim is not None else 0
    peer_run_dir = run_folder() if all_peer_classes else None
    effective_cache = pathlib.Path(resolved_cache) if resolved_cache is not None else default_cache()
    started_peers: list[Any] = []
    serial_links: list[Any] = []
    connected_components: list[Component] = []
    engine: TickEngine | None = None

    try:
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
            rollout_ctx = BuildContext(
                stage=stage_data.stage,
                model=physics.model,
                physics=physics,
                run_instance=run_instance,
                run_dir=peer_run_dir,
                cache_dir=effective_cache,
                pins=dict(peer_pins),
                files=tuple(run_files(resolved.vehicle_usd_path, resolved.scene_usd_path)) if all_peer_classes else (),
                num_envs=num_envs,
                dt=float(dt),
                vehicle_file=resolved.vehicle_usd_path,
                scene_file=resolved.scene_usd_path,
                scene_start=resolved.tested_config.scene_start,
                device=target_device,
                vehicle_metadata=resolved.tested_config.vehicle_metadata,
                peers=tuple(sorted({spec.name for spec in (*active_peers, *(r for _, r in pure_required_specs))})),
                rotors=tuple(declared),
            )
            seedtree = SeedTree(cfg.get("seed", 42))
            (
                cmd_els,
                act_els,
                force_els,
                extra_sensors,
                extra_estimators,
                extra_guidances,
                by_prim,
                links,
                rotor_dofs,
            ) = _build_rollout_elements(
                physics,
                stage_data,
                declared,
                specs=effective_elem_specs,
                use_battery=use_battery,
                propulsion_replaced=propulsion_replaced,
                has_bus_override=bus_v is not None,
                soc_overrides=soc_overrides,
                extra_components=extra_components,
                replaced_prims=replaced_extra_prims,
                rollout_ctx=rollout_ctx,
                seedtree=seedtree,
            )

            peer_input_components: list[Component] = []
            needed_links: dict[str, Any] = {}
            pass2_peers: list[Any] = []
            all_peer_objs: list[Any] = []
            if all_peer_classes:
                serial_links, serial_ends = _serial_links(active_peers)
                peer_connections = _resolve_peer_sensor_inputs(active_peers, by_prim)
                peers_by_key: dict[str, Any] = {}
                for spec in standalone_peers:
                    peer_ctx = rollout_ctx.for_prim(
                        spec.prim,
                        instance_name=spec.name,
                        seed=seedtree.seed_for(spec.prim),
                        inputs=peer_connections.get(spec.prim, {}),
                        serial=serial_ends.get(spec.prim, {}),
                        pin=peer_pins_by_cls[spec.cls],
                    )
                    peers_by_key[spec.prim] = _make_or_bind_peer(spec, peer_ctx)
                pure_required_entries: list[tuple[str, Any]] = []
                pure_required_by_cls: dict[type, Any] = {}
                for req_name, req_cls in required_peers.items():
                    if req_name in required_declared:
                        spec = required_declared[req_name]
                        if spec.prim not in peers_by_key:
                            peer_ctx = rollout_ctx.for_prim(
                                spec.prim,
                                instance_name=spec.name,
                                seed=seedtree.seed_for(spec.prim),
                                inputs=peer_connections.get(spec.prim, {}),
                                serial=serial_ends.get(spec.prim, {}),
                                pin=peer_pins_by_cls[spec.cls],
                            )
                            peers_by_key[spec.prim] = _make_or_bind_peer(spec, peer_ctx)
                        needed_links[req_name] = peers_by_key[spec.prim]
                    else:
                        if req_cls not in pure_required_by_cls:
                            req_spec = seen_pure_cls[req_cls]
                            req_ctx = rollout_ctx.for_prim(
                                None,
                                instance_name=req_spec.name,
                                pin=peer_pins_by_cls[req_spec.cls],
                            )
                            peer_obj = _make_or_bind_peer(req_spec, req_ctx)
                            pure_required_by_cls[req_cls] = peer_obj
                            pure_required_entries.append((req_spec.prim, peer_obj))
                        needed_links[req_name] = pure_required_by_cls[req_cls]

                peer_entries = [
                    *((spec.prim, peers_by_key[spec.prim]) for spec in active_peers),
                    *pure_required_entries,
                ]
                all_peer_specs = [*active_peers, *(req_spec for _, req_spec in pure_required_specs)]
                all_peer_objs = [peer_obj for _, peer_obj in peer_entries]
                _check_unique_peers(all_peer_specs, all_peer_objs)
                _check_deferred_hooks(peer_entries)
                comp_entries = [(prim, comp) for prim, comps in by_prim.items() for comp in comps]
                _check_peer_ports(peer_entries, components=comp_entries)
                if peer_connections:
                    peer_ends = assembly._link_ends(peers_by_key, peer_connections, by_prim)
                    peer_input_components = list(peer_ends.values())
                    by_prim_with_peers = {**by_prim, **{prim: [end] for prim, end in peer_ends.items()}}
                    links = [*links, *assembly._resolve_authored_links(by_prim_with_peers, peer_connections, physics)]

                started_ids: set[int] = set()
                for peer_obj in needed_links.values():
                    if not callable(getattr(peer_obj, "set_peer_ports", None)) and id(peer_obj) not in started_ids:
                        started_ids.add(id(peer_obj))
                        _start(peer_obj, started_peers)
                for spec in standalone_peers:
                    peer_obj = peers_by_key[spec.prim]
                    if not callable(getattr(peer_obj, "set_peer_ports", None)) and id(peer_obj) not in started_ids:
                        started_ids.add(id(peer_obj))
                        _start(peer_obj, started_peers)
                pass2_ids: set[int] = set()
                for _, peer_obj in peer_entries:
                    if callable(getattr(peer_obj, "set_peer_ports", None)) and id(peer_obj) not in pass2_ids:
                        pass2_ids.add(id(peer_obj))
                        pass2_peers.append(peer_obj)

            all_rollout_comps = [
                *cmd_els,
                *act_els,
                *force_els,
                *extra_sensors,
                *extra_estimators,
                *extra_guidances,
            ]
            for comp in all_rollout_comps:
                comp_links = {
                    name: needed_links[name] for name in getattr(comp, "requires", ()) if name in needed_links
                }
                comp.connect(comp_links)
                connected_components.append(comp)

            for peer_obj in pass2_peers:
                snapshot = _freeze_sibling_ports(started_peers, components=all_rollout_comps)
                peer_obj.set_peer_ports(snapshot)
                _start(peer_obj, started_peers)

            use_per_rotor_bus = bus_v is not None and propulsion_replaced
            controller = _TraceController(cmd, bus_v, per_rotor_bus=use_per_rotor_bus)
            if use_per_rotor_bus:
                channel_to_idx = {r.channel: idx for idx, r in enumerate(declared)}
                bus_links = [
                    (comp, "bus_voltage", controller, f"bus_voltage_{channel_to_idx[int(comp.channel)]}")
                    for comp in cmd_els
                    if assembly._reads(comp, "bus_voltage")
                    and hasattr(comp, "channel")
                    and int(comp.channel) in channel_to_idx
                ]
                links = [*links, *bus_links]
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
                peer_inputs=peer_input_components,
                connections=links,
                recorder=recorder,
                physics_substeps=substeps,
                num_envs=num_envs,
            )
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
                jqd[rotor_dofs[e]] = 0.0 if omega is None else omega[e]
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
        _stop_all([*reversed(started_peers), *serial_links, *([claim] if claim is not None else [])])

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
