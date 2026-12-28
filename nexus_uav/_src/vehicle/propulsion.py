"""Unified batched multirotor propulsion over ``(num_envs, num_rotors)`` tensors.

:class:`RotorPropulsion` composes the core Electronic Speed Controller (ESC), motor, propeller, and
optional airframe drag Warp kernels (:class:`~nexus_uav._src.vehicle.commands.Escs`,
:class:`~nexus_uav._src.vehicle.actuators.Motors`,
:class:`~nexus_uav._src.vehicle.forces.Propellers`, and
:class:`~nexus_uav._src.vehicle.forces.AirframeDrag`) into one batched component for arbitrary batch
sizes ``num_envs >= 1``. Single-vehicle runs and parallel reinforcement learning environments run
the same Warp kernels over ``(N, K)`` arrays with no duplicate propulsion or aerodynamic math.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.usd.reader import read_stage
from nexus_uav._src.vehicle.actuators import Motors
from nexus_uav._src.vehicle.actuators.motor import check_constants
from nexus_uav._src.vehicle.commands import Escs
from nexus_uav._src.vehicle.commands.esc import check_esc_throttle_mode
from nexus_uav._src.vehicle.forces import STANDARD_AIR_DENSITY, AirframeDrag, Propellers
from nexus_uav._src.vehicle.forces.drag import _check_air_density
from nexus_uav._src.vehicle.forces.propellers import check_propeller_coeffs
from nexus_uav._src.vehicle.rotors import (
    RPM_PER_RADS,
    Rotor,
    command_lines,
    rotor_speeds,
    single_controller_rotors,
    vehicle_rotors,
)

_TORCH_NUM = frozenset(("float16", "bfloat16", "float32", "float64", "int8", "uint8", "int16", "int32", "int64"))


@wp.kernel
def _zero_rows_2d(env_ids: wp.array(dtype=wp.int32), buf: wp.array2d(dtype=float)):
    """Zero indexed environment rows in a 2-D ``(num_envs, num_rotors)`` device array."""
    idx, j = wp.tid()
    buf[env_ids[idx], j] = 0.0


@wp.kernel
def _check_pos_fin(vals: wp.array2d(dtype=float), bad: wp.array(dtype=wp.int32)):
    i, j = wp.tid()
    if not (wp.isfinite(vals[i, j]) and vals[i, j] > 0.0):
        wp.atomic_add(bad, 0, 1)


@wp.kernel
def _set_scale_rows(env_ids: wp.array(dtype=wp.int32), vals: wp.array2d(dtype=float), buf: wp.array2d(dtype=float)):
    idx, j = wp.tid()
    buf[env_ids[idx], j] = vals[idx, j % vals.shape[1]]


@wp.kernel
def _reset_scales_2d(env_ids: wp.array(dtype=wp.int32), t_s: wp.array2d(dtype=float), d_s: wp.array2d(dtype=float), m_s: wp.array2d(dtype=float)):  # fmt: skip
    idx, j = wp.tid()
    e = env_ids[idx]
    t_s[e, j] = 1.0
    d_s[e, j] = 1.0
    m_s[e, j] = 1.0


@wp.kernel
def _mark_dup_ids(env_ids: wp.array(dtype=wp.int32), seen: wp.array(dtype=wp.int32), bad: wp.array(dtype=wp.int32)):
    if wp.atomic_add(seen, env_ids[wp.tid()], 1) != 0:
        wp.atomic_add(bad, 0, 1)


def _has_bool(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, wp.array):
        return obj.dtype == wp.bool
    if hasattr(obj, "dtype") and str(obj.dtype).removeprefix("torch.") == "bool":
        return True
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and any(_has_bool(x) for x in obj)


def _check_scale_wp(name: str, arr2d: wp.array, bad: wp.array, device: Any) -> None:
    bad.zero_()
    wp.launch(_check_pos_fin, dim=arr2d.shape, inputs=(arr2d,), outputs=(bad,), device=device)
    if int(bad.numpy()[0]) != 0:
        raise ValueError(f"{name} values must be finite and positive")


def _as_scale_2d(name: str, value: Any, n: int, nr: int, device: Any, bad: wp.array) -> tuple[wp.array, Any]:
    """Check and normalize a 1-D ``(n,)`` or 2-D ``(n, nr)`` positive finite scale input onto ``device``."""
    target = wp.get_device(device)
    if isinstance(value, wp.array):
        if not (wp.types.type_is_float(value.dtype) or wp.types.type_is_int(value.dtype)):
            raise TypeError(f"{name} must contain numeric values, got Warp dtype {value.dtype}")
        if value.shape in ((n,), (n, nr)) and n > 0 and value.dtype == wp.float32 and value.device == target:
            cont = value if value.is_contiguous else wp.clone(value)
            arr2d = cont.reshape((n, 1)) if cont.ndim == 1 else cont
            _check_scale_wp(name, arr2d, bad, target)
            return arr2d, cont
        host = value.numpy()
    elif hasattr(value, "detach") and hasattr(value, "dtype") and hasattr(value, "ndim"):
        if str(value.dtype).removeprefix("torch.") not in _TORCH_NUM:
            raise TypeError(f"{name} must contain numeric values, got {value.dtype}")
        shape, t = tuple(int(d) for d in value.shape), value.detach()
        same_gpu = target.is_cuda and getattr(t, "is_cuda", False) and (t.device.index or 0) == target.ordinal
        if shape in ((n,), (n, nr)) and n > 0 and same_gpu:
            f32 = t.float().contiguous().reshape((n, 1 if t.ndim == 1 else nr))
            wp_arr, tm = wp.from_torch(f32, dtype=wp.float32), sys.modules.get("torch")
            if tm is not None:
                ws, ts = wp.get_stream(target), wp.stream_from_torch(tm.cuda.current_stream(f32.device))
                if ws.cuda_stream != ts.cuda_stream:
                    ws.wait_stream(ts)
                    out = wp.empty(tuple(f32.shape), dtype=float, device=target)
                    wp.copy(out, wp_arr, stream=ws)
                    ts.wait_stream(ws)
                    wp_arr, f32 = out, out
            _check_scale_wp(name, wp_arr, bad, target)
            return wp_arr, f32
        host = t.float().cpu().numpy()
    else:
        if isinstance(value, (bool, str, bytes)) or _has_bool(value):
            raise TypeError(f"{name} must contain numeric values, not booleans or text")
        host = np.asarray(value)
        if not np.issubdtype(host.dtype, np.number) or np.issubdtype(host.dtype, np.complexfloating):
            raise TypeError(f"{name} must contain numeric values, got dtype {host.dtype}")
    if host.shape not in ((n,), (n, nr)):
        raise ValueError(f"{name} expects shape ({n},) or ({n}, {nr}); got {host.shape}")
    f32_host = np.ascontiguousarray(host, dtype=np.float32)
    if f32_host.size > 0 and not bool(np.all(np.isfinite(f32_host) & (f32_host > 0.0))):
        raise ValueError(f"{name} values must be finite and positive")
    return wp.array(f32_host[:, None] if f32_host.ndim == 1 else f32_host, dtype=float, device=target), None


def _articulation_neighbors(model: Any) -> dict[int, list[int]]:
    """Build an undirected body adjacency map from ``model`` joints for articulation scoping."""
    j_parent_arr = getattr(model, "joint_parent", None)
    j_child_arr = getattr(model, "joint_child", None)
    if j_parent_arr is None or j_child_arr is None:
        return {}
    neighbors: dict[int, list[int]] = {}
    for p, c in zip(j_parent_arr.numpy().tolist(), j_child_arr.numpy().tolist(), strict=True):
        if p >= 0 and c >= 0:
            neighbors.setdefault(p, []).append(c)
            neighbors.setdefault(c, []).append(p)
    return neighbors


def _articulation_bodies(base_idx: int, neighbors: dict[int, list[int]]) -> set[int]:
    """Return every rigid body index connected to ``base_idx`` in the joint graph."""
    seen = {base_idx}
    stack = [base_idx]
    while stack:
        node = stack.pop()
        for nxt in neighbors.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _resolve_drag_bodies(
    model: Any,
    prim: str,
    base_path: str,
    base_indices: np.ndarray,
) -> np.ndarray | None:
    """Resolve a ``NexusDragAPI`` prim against the vehicle copies already identified by ``vehicle_rotors``.

    Returns per-environment rigid body indices for any declaring prim under the same vehicle root
    as ``base_path`` (supporting exact paths, repeated exact labels in one builder, prefixed clones
    such as ``/World/astro_max_0``, and root-replaced mounts such as ``/World/envs/env_0/Robot``
    while never binding unrelated scene bodies). Matches sibling bodies within each copy's
    articulation first, falling back to a unique world-scoped label match only for detached bodies.
    Returns ``None`` to fall back to label matching when ``prim`` sits outside that root.
    """
    if prim == base_path:
        return np.asarray(base_indices, dtype=np.int32)
    base_parts = tuple(p for p in base_path.split("/") if p)
    prim_parts = tuple(p for p in prim.split("/") if p)
    if not base_parts or not prim_parts or prim_parts[0] != base_parts[0]:
        return None
    base_tail, prim_tail = base_parts[1:], prim_parts[1:]
    labels = [str(label) for label in model.body_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    use_worlds = body_worlds is not None and world_count > 1
    neighbors = _articulation_neighbors(model)

    by_key: dict[tuple[int, str], list[int]] = {}
    for idx, label in enumerate(labels):
        world = int(body_worlds[idx]) if use_worlds else 0
        if use_worlds and world < 0:
            continue
        by_key.setdefault((world, label), []).append(idx)

    resolved: list[int] = []
    for base_idx in (int(b) for b in base_indices):
        b_parts = tuple(p for p in labels[base_idx].split("/") if p)
        if base_tail and (len(b_parts) <= len(base_tail) or b_parts[-len(base_tail) :] != base_tail):
            return None
        copy_root = b_parts[: -len(base_tail)] if base_tail else b_parts
        expected = "/" + "/".join((*copy_root, *prim_tail))
        art_hits = [idx for idx in _articulation_bodies(base_idx, neighbors) if labels[idx] == expected]
        if len(art_hits) == 1:
            resolved.append(art_hits[0])
            continue
        if len(art_hits) > 1:
            raise ValueError(
                f"{prim}: expected 1 matching rigid body at {expected!r} in articulation of "
                f"{labels[base_idx]!r}, found {len(art_hits)}"
            )
        world = int(body_worlds[base_idx]) if use_worlds else 0
        hits = by_key.get((world, expected), [])
        if len(hits) != 1:
            raise ValueError(
                f"{prim}: expected 1 matching rigid body at {expected!r} for vehicle copy "
                f"{labels[base_idx]!r}, found {len(hits)}"
            )
        resolved.append(hits[0])
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{prim}: resolved duplicate rigid body indices {resolved}")
    return np.asarray(resolved, dtype=np.int32)


class RotorPropulsion(Component):
    """Batched rotor propulsion executing ESC, motor, propeller, and declared airframe drag Warp kernels.

    Reads the vehicle's declared rotors from a Universal Scene Description (USD) file, open stage,
    parsed stage data, or :class:`~nexus_uav._src.vehicle.rotors.Rotor` sequence, matches all ``N``
    environment copies in ``model``, and drives every copy's ``K`` rotors through the core
    ``Escs``, ``Motors``, and ``Propellers`` kernels. When ``source`` is a USD file, open stage, or
    parsed stage data, any declared ``NexusDragAPI`` elements also build into ``self.drags`` and
    run through ``AirframeDrag``; a ``Rotor`` sequence carries rotor data only and builds no
    airframe drag.

    Supports both:

    * Direct batched stepping via :meth:`step` (such as from an external training loop's
      post-actuator hook) with :meth:`on_reset` for partial-environment resets.
    * Ring execution inside :class:`~nexus_uav._src.core.engine.TickEngine` via :meth:`stages`.

    Args:
        model: Finalized Newton model containing ``N >= 1`` copies of the vehicle.
        source: Vehicle USD path, open ``pxr.Usd.Stage``, parsed stage data (builds declared
            ``NexusDragAPI`` airframe drag alongside rotors), or sequence of declared
            :class:`~nexus_uav._src.vehicle.rotors.Rotor` objects for one controller (rotors only,
            no automatic drag).
        requires_grad: Enable gradient buffers on the underlying Newton motor actuators and
            propulsion scratch arrays. Each instance owns single-step buffers, so multi-step
            ``wp.Tape`` differentiation allocates one ``RotorPropulsion`` per recorded step.
        air_density: Ambient air density in kg/m³ shared by propellers and airframe drag.
            Defaults to :data:`STANDARD_AIR_DENSITY`.

    Raises:
        ValueError: The model doesn't hold every declared rotor joint or drag body the same
            positive number of times, rotors of one copy don't share an airframe parent, rotors
            read controls from two or more controllers, channels duplicate, constants aren't
            valid, a ``NexusDragAPI`` prim isn't an enabled rigid body, or ``source`` declares
            no rotors.
    """

    name = "propulsion"

    def __init__(
        self,
        model: Any,
        source: str | Path | Sequence[Rotor] | Any,
        *,
        requires_grad: bool = False,
        air_density: float = STANDARD_AIR_DENSITY,
    ) -> None:
        self.air_density = _check_air_density("RotorPropulsion", air_density)
        stage_data = None
        drag_decls: list[tuple[str, dict[str, Any]]] = []
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            if not source or not all(isinstance(r, Rotor) for r in source):
                raise ValueError("RotorPropulsion requires a non-empty sequence of Rotor objects")
            declared = tuple(
                single_controller_rotors(
                    source, consumer="RotorPropulsion", remedy="use per-rotor Esc and Motor components"
                )
            )
        else:
            stage_src = source.stage_source() if callable(getattr(source, "stage_source", None)) else source
            stage_data = read_stage(stage_src)
            batteries = [prim for prim, schema, _ in stage_data.declarations if schema == "NexusBatteryAPI"]
            if batteries:
                raise ValueError(
                    f"{batteries[0]}: RotorPropulsion does not support NexusBatteryAPI ({batteries}); "
                    "use per-rotor Esc and Battery components"
                )
            drag_decls = [
                (prim, kwargs) for prim, schema, kwargs in stage_data.declarations if schema == "NexusDragAPI"
            ]
            declared = tuple(
                single_controller_rotors(
                    stage_data, consumer="RotorPropulsion", remedy="use per-rotor Esc and Motor components"
                )
            )
            for r in declared:
                voltage_targets = stage_data.connections.get(r.body, {}).get("voltage", ())
                if any(target != r.body for target in voltage_targets):
                    raise ValueError(
                        f"{r.body}: RotorPropulsion does not support cross-wired nexus:inputs:voltage "
                        f"({voltage_targets}); use per-rotor Esc and Motor components"
                    )

        channels = [int(r.channel) for r in declared]
        throttle_modes: list[str] = []
        nominal_voltages: list[float] = []
        prop_coeffs: list[tuple[float, float, float, float, float, float]] = []
        for r in declared:
            if int(r.channel) < 0:
                raise ValueError(f"{r.body}: ESC channel must be >= 0, got {r.channel}")
            check_constants(
                r.body,
                kv=float(r.motor["kv"]),
                resistance=float(r.motor["resistance"]),
                current_limit=float(r.motor["current_limit"]),
            )
            idle = float(r.esc["idle_duty"])
            hi = float(r.esc["max_duty"])
            bus_v = float(r.esc["bus_voltage"])
            if not (math.isfinite(idle) and math.isfinite(hi) and 0.0 <= idle < hi <= 1.0):
                raise ValueError(
                    f"{r.body}: ESC duty map must satisfy 0 <= idle_duty < max_duty <= 1, got ({idle:g}, {hi:g})"
                )
            if not (math.isfinite(bus_v) and bus_v > 0.0):
                raise ValueError(f"{r.body}: bus_voltage must be positive, got {r.esc['bus_voltage']}")
            mode, nom_v = check_esc_throttle_mode(
                r.body,
                r.esc.get("throttle_mode", "open_loop"),
                r.esc.get("nominal_voltage", 0.0),
            )
            throttle_modes.append(mode)
            nominal_voltages.append(nom_v)
            prop_coeffs.append(
                check_propeller_coeffs(
                    r.body,
                    ct=r.propeller["ct"],
                    cd=r.propeller["cd"],
                    aero_h=r.propeller["aero_h"],
                    aero_hforce=r.propeller["aero_hforce"],
                    translational_lift=r.propeller.get("translational_lift", 0.0),
                    axial_inflow=r.propeller.get("axial_inflow", 0.0),
                )
            )

        dofs, bodies, bases = vehicle_rotors(model, [rotor.joint for rotor in declared])
        if len(set(dofs.ravel().tolist())) != dofs.size or len(set(bodies.ravel().tolist())) != bodies.size:
            raise ValueError("RotorPropulsion rotor declarations must resolve to distinct joints and rigid bodies")
        if not np.all(bases == bases[:, :1]):
            raise ValueError("rotors of each vehicle copy must share one parent airframe body")
        device = model.device
        self.rotors: tuple[Rotor, ...] = declared
        self.num_envs, self.num_rotors = int(dofs.shape[0]), int(dofs.shape[1])
        self.rotor_dofs: np.ndarray = dofs
        self.rotor_bodies: np.ndarray = bodies
        self.rotor_bases: np.ndarray = bases
        self.bases: wp.array = wp.array(bases[:, 0], dtype=wp.int32, device=device)

        sigma = self.air_density / STANDARD_AIR_DENSITY
        self.kf: np.ndarray = (
            np.array([r.propeller["ct"] for r in declared], dtype=np.float64) * RPM_PER_RADS**2 * sigma
        )
        self.cd: np.ndarray = np.array([r.propeller["cd"] for r in declared], dtype=np.float64)
        self.rpm_max: np.ndarray = rotor_speeds(declared, air_density=self.air_density)
        self.command_lines: np.ndarray = command_lines(declared, air_density=self.air_density)

        shape = (self.num_envs, self.num_rotors)
        self.thrust_scale, self.drag_scale, self.torque_scale = (
            wp.ones(shape, dtype=float, device=device) for _ in range(3)
        )
        self._scale_bad = wp.zeros(1, dtype=wp.int32, device=device)
        self._seen_ids = wp.zeros(self.num_envs, dtype=wp.int32, device=device)
        self._all_env_ids = wp.array(np.arange(self.num_envs, dtype=np.int32), dtype=wp.int32, device=device)

        self.escs = Escs(
            channels=channels,
            idle_duty=[r.esc["idle_duty"] for r in declared],
            max_duty=[r.esc["max_duty"] for r in declared],
            throttle_mode=throttle_modes,
            nominal_voltage=nominal_voltages,
            device=device,
        )
        self.motors = Motors(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=device),
            kv=[r.motor["kv"] for r in declared],
            resistance=[r.motor["resistance"] for r in declared],
            current_limit=[r.motor["current_limit"] for r in declared],
            requires_grad=requires_grad,
            torque_scale=self.torque_scale,
        )
        self.propellers = Propellers(
            rotor_vel_dofs=wp.array(dofs, dtype=wp.int32, device=device),
            rotor_bodies=wp.array(bodies, dtype=wp.int32, device=device),
            rotor_bases=wp.array(bases, dtype=wp.int32, device=device),
            ct=[row[0] for row in prop_coeffs],
            cd=[row[1] for row in prop_coeffs],
            aero_h=[row[2] for row in prop_coeffs],
            aero_hforce=[row[3] for row in prop_coeffs],
            translational_lift=[row[4] for row in prop_coeffs],
            axial_inflow=[row[5] for row in prop_coeffs],
            air_density=self.air_density,
            thrust_scale=self.thrust_scale,
            drag_scale=self.drag_scale,
        )
        drags: list[AirframeDrag] = []
        if drag_decls:
            assert stage_data is not None
            base_ctx = BuildContext(stage=stage_data.stage, model=model, num_envs=self.num_envs)
            for prim, kwargs in drag_decls:
                ctx = base_ctx.for_prim(prim)
                drag = AirframeDrag.from_usd(
                    ctx,
                    {**kwargs, "air_density": self.air_density},
                    resolve_bodies=lambda p=prim: _resolve_drag_bodies(model, p, declared[0].parent, bases[:, 0]),
                )
                drag.name = ctx.instance_name
                drags.append(drag)
        self.drags: tuple[AirframeDrag, ...] = tuple(drags)

        bus_host = np.tile(np.array([r.esc["bus_voltage"] for r in declared], dtype=np.float32), (self.num_envs, 1))
        self._bus = wp.array(bus_host, dtype=float, device=device, requires_grad=requires_grad)
        self._voltage = wp.zeros(
            (self.num_envs, self.num_rotors), dtype=float, device=device, requires_grad=requires_grad
        )
        self._current = wp.zeros(
            (self.num_envs, self.num_rotors), dtype=float, device=device, requires_grad=requires_grad
        )

        max_channel = max(channels)
        self.controls = Signal("controls", wp.float32, shape=(self.num_envs, max_channel + 1))
        self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(self.num_envs, self.num_rotors), default=bus_host)
        self.voltage_signal = Signal("voltage", wp.float32, shape=(self.num_envs, self.num_rotors))
        self.current_signal = Signal("current", wp.float32, shape=(self.num_envs, self.num_rotors))

    @property
    def bus(self) -> wp.array:
        """Per-rotor bus voltage device array of shape ``(num_envs, num_rotors)`` in volts."""
        buf = self.bus_voltage.buffer
        if buf is None:
            return self._bus
        return buf[:, : self.num_rotors] if buf.shape[1] > self.num_rotors else buf

    @property
    def voltage(self) -> wp.array:
        """Per-rotor terminal voltage device array of shape ``(num_envs, num_rotors)`` in volts."""
        return self.voltage_signal.buffer if self.voltage_signal.buffer is not None else self._voltage

    @property
    def current(self) -> wp.array:
        """Per-rotor motor current device array of shape ``(num_envs, num_rotors)`` in amperes."""
        return self.current_signal.buffer if self.current_signal.buffer is not None else self._current

    def _unique_env_ids(self, env_ids: Any) -> wp.array | None:
        device = self.thrust_scale.device
        ids = as_env_ids(env_ids, device=device, num_envs=self.num_envs)
        if ids is not None and len(ids) > 1:
            self._seen_ids.zero_()
            self._scale_bad.zero_()
            wp.launch(_mark_dup_ids, dim=len(ids), inputs=(ids,), outputs=(self._seen_ids, self._scale_bad), device=device)  # fmt: skip
            if int(self._scale_bad.numpy()[0]) != 0:
                raise ValueError("env_ids must not contain duplicate indices")
        return ids

    def set_env_scales(
        self, env_ids: Any, *, thrust_scale: Any = None, drag_scale: Any = None, torque_scale: Any = None
    ) -> None:
        """Update per-environment propulsion scales in place (1-D ``(M,)`` or 2-D ``(M, num_rotors)``)."""
        device = self.thrust_scale.device
        ids = self._unique_env_ids(env_ids)
        target_ids = self._all_env_ids if ids is None else ids
        n = len(target_ids)
        scales = (("thrust_scale", thrust_scale, self.thrust_scale), ("drag_scale", drag_scale, self.drag_scale), ("torque_scale", torque_scale, self.torque_scale))  # fmt: skip
        prep = [(b, *_as_scale_2d(k, v, n, self.num_rotors, device, self._scale_bad)) for k, v, b in scales if v is not None]  # fmt: skip
        if n == 0 or not prep:
            return
        dst_spans = [(b.ptr, b.ptr + b.size * 4) for b, _, _ in prep]
        for i, (buf, arr2d, _owner) in enumerate(prep):
            lo, hi = arr2d.ptr, arr2d.ptr + arr2d.size * 4
            if any(lo < d_hi and d_lo < hi for d_lo, d_hi in dst_spans):
                snap = wp.clone(arr2d)
                prep[i] = (buf, snap, snap)
        for buf, arr2d, _owner in prep:
            wp.launch(_set_scale_rows, dim=(n, self.num_rotors), inputs=(target_ids, arr2d), outputs=(buf,), device=device)  # fmt: skip

    def reset_env_scales(self, env_ids: Any = None) -> None:
        """Reset thrust, drag, and motor torque scales to ``1.0`` in place for ``env_ids`` (or all)."""
        device = self.thrust_scale.device
        if env_ids is None:
            for buf in (self.thrust_scale, self.drag_scale, self.torque_scale):
                buf.fill_(1.0)
            return
        ids = self._unique_env_ids(env_ids)
        if ids is None or len(ids) == 0:
            return
        out = (self.thrust_scale, self.drag_scale, self.torque_scale)
        wp.launch(_reset_scales_2d, dim=(len(ids), self.num_rotors), inputs=(ids,), outputs=out, device=device)

    def step(
        self,
        state: Any,
        control: Any,
        commands: wp.array,
        dt: float,
        *,
        zero_joint_f: bool = True,
    ) -> None:
        """Run one batched propulsion substep over ``(num_envs, num_rotors)`` on the device.

        Computes each rotor's terminal voltage from ``commands``, accumulates motor torque into
        ``control.joint_f``, records motor current, adds propeller thrust, H-force, and reaction
        drag to ``state.body_f``, and applies any declared :class:`AirframeDrag` wrenches.

        Args:
            state: Live ``newton.State`` holding generalized velocities and body poses.
            control: Live ``newton.Control`` whose ``joint_f`` receives motor torques.
            commands: Device array of normalized rotor commands with shape ``(num_envs, channels)``.
            dt: Physics substep duration in seconds.
            zero_joint_f: Zero ``control.joint_f`` before stepping motors. Pass ``True`` when
                invoked outside a loop whose ``clear`` stage already zeroed ``control.joint_f``.
        """
        if zero_joint_f:
            control.joint_f.zero_()
        self.escs.write(commands, self.bus, self.voltage)
        self.motors.step(self.voltage, state, control, dt, self.current)
        self.propellers.add(state)
        for drag in self.drags:
            drag.add(state)

    def on_reset(self, env_ids: Any = None) -> None:
        """Zero cached terminal voltage and motor current for the indexed environments.

        Args:
            env_ids: Optional 1-D integer sequence, NumPy array, PyTorch tensor, or Warp ``int32``
                array of environment indices to reset. ``None`` resets every environment.
        """
        buffers = [self._voltage, self._current]
        if self.voltage_signal.buffer is not None:
            buffers.append(self.voltage_signal.buffer)
        if self.current_signal.buffer is not None:
            buffers.append(self.current_signal.buffer)
        if env_ids is None:
            for buf in buffers:
                buf.zero_()
            return
        ids = as_env_ids(env_ids, device=self._voltage.device, num_envs=self.num_envs)
        if ids is None or len(ids) == 0:
            return
        for buf in buffers:
            buf_ids = ids if buf.device == ids.device else as_env_ids(ids, device=buf.device)
            wp.launch(
                _zero_rows_2d, dim=(len(buf_ids), self.num_rotors), inputs=(buf_ids,), outputs=(buf,), device=buf.device
            )

    def stages(self) -> list[Stage]:
        """Return ``esc``, ``motor``, ``propeller``, and optional ``airframe_drag`` device stages for ring execution."""
        stages = [
            Stage(
                "esc",
                "device",
                lambda tick: self.escs.write(self.controls.buffer, self.bus, self.voltage_signal.buffer),
                reads=(self.controls, self.bus_voltage),
                writes=(self.voltage_signal,),
            ),
            Stage(
                "motor",
                "device",
                lambda tick: self.motors.step(
                    self.voltage_signal.buffer, tick.state, tick.control, tick.dt, self.current_signal.buffer
                ),
                writes=(self.current_signal,),
            ),
            Stage(
                "propeller",
                "device",
                lambda tick: self.propellers.add(tick.state),
            ),
        ]
        for drag in self.drags:
            stages.append(Stage("airframe_drag", "device", lambda tick, d=drag: d.add(tick.state)))
        return stages


__all__ = ["RotorPropulsion"]
