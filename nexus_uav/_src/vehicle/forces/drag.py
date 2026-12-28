"""Airframe aerodynamic drag: linear and quadratic body-frame drag on a rigid body.

A rigid body applies the ``NexusDragAPI`` schema in the vehicle's Universal Scene Description (USD)
file, and the registry builds it as :class:`AirframeDrag`. Each physics substep, its device stage
rotates the body's world linear velocity into body axes, computes the opposing linear and quadratic
drag force via :func:`airframe_drag_force`, rotates that force back to the world frame, and adds it
into ``state.body_f`` at the body's center of mass across all ``num_envs`` copies.

The drag law in body axes is component-wise along each axis ``i`` in ``{x, y, z}``:

    F_i = -linear_drag_i * v_i - 0.5 * air_density * drag_area_i * |v_i| * v_i

where ``linear_drag`` is in N·s/m, ``drag_area`` is the effective drag area ``C_d * A`` in m²,
and ``air_density`` defaults to standard sea-level air density, ``1.225`` kg/m³.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.vehicle.rotors import _order_by_world

STANDARD_AIR_DENSITY = 1.225  # kg/m^3 at standard sea level

__all__ = ["STANDARD_AIR_DENSITY", "AirframeDrag", "airframe_drag_force"]


@wp.func
def airframe_drag_force(
    v_body: wp.vec3,
    linear_drag: wp.vec3,
    drag_area: wp.vec3,
    air_density: float,
) -> wp.vec3:
    """Body-frame aerodynamic drag force opposing ``v_body`` along each body axis.

    Args:
        v_body: Body-frame linear velocity at the body's center of mass in meters per second.
        linear_drag: Body-frame linear drag coefficients in N·s/m.
        drag_area: Body-frame effective quadratic drag areas ``C_d * A`` in m².
        air_density: Ambient air density in kg/m³.

    Returns:
        Body-frame drag force vector in newtons.
    """
    half_rho = 0.5 * air_density
    return wp.vec3(
        -linear_drag[0] * v_body[0] - half_rho * drag_area[0] * wp.abs(v_body[0]) * v_body[0],
        -linear_drag[1] * v_body[1] - half_rho * drag_area[1] * wp.abs(v_body[1]) * v_body[1],
        -linear_drag[2] * v_body[2] - half_rho * drag_area[2] * wp.abs(v_body[2]) * v_body[2],
    )


@wp.kernel
def _airframe_drag_wrench(
    bodies: wp.array(dtype=wp.int32),  # (N,) each environment's rigid body index
    linear_drag: wp.vec3,  # body-frame linear drag coefficients [N·s/m]
    drag_area: wp.vec3,  # body-frame effective quadratic drag areas [m^2]
    air_density: float,  # ambient air density [kg/m^3]
    body_q: wp.array(dtype=wp.transform),  # per-body world poses
    body_qd: wp.array(dtype=wp.spatial_vector),  # per-body world twists (linear top, angular bottom)
    body_f: wp.array(dtype=wp.spatial_vector),  # world per-body wrench: force top, torque bottom
):
    """Add each environment's world-frame airframe drag force to ``body_f`` at the body's center of mass."""
    bi = bodies[wp.tid()]
    q = wp.transform_get_rotation(body_q[bi])
    v_body = wp.quat_rotate_inv(q, wp.spatial_top(body_qd[bi]))
    f_body = airframe_drag_force(v_body, linear_drag, drag_area, air_density)
    force_world = wp.quat_rotate(q, f_body)
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=wp.vec3(0.0, 0.0, 0.0)))


def _check_vec3_non_negative(path: str, attr: str, value: Any) -> tuple[float, float, float]:
    """Check that a 3-element drag parameter vector is finite and non-negative on every axis."""
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{path}: {attr} must be a 3-element numeric vector, got {value!r}")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{path}: {attr} must be a 3-element numeric vector, got {value!r}") from exc
    if len(items) != 3:
        raise ValueError(f"{path}: {attr} must have 3 elements, got {len(items)}")
    out: list[float] = []
    for axis, raw in zip(("x", "y", "z"), items, strict=True):
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"{path}: {attr}.{axis} must be a number, got {raw!r}")
        val = float(raw)
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"{path}: {attr}.{axis} must be finite and non-negative, got {val:g}")
        out.append(val)
    return (out[0], out[1], out[2])


def _check_air_density(path: str, air_density: Any) -> float:
    """Check that ambient air density is finite and non-negative."""
    if isinstance(air_density, (bool, np.bool_)) or not isinstance(air_density, (int, float, np.integer, np.floating)):
        raise ValueError(f"{path}: air_density must be a number, got {air_density!r}")
    rho = float(air_density)
    if not (math.isfinite(rho) and rho >= 0.0):
        raise ValueError(f"{path}: air_density must be finite and non-negative, got {rho:g}")
    return rho


_ENV_SEG = re.compile(r"^env_?\d+$")


def _match_vehicle_bodies(candidates: Sequence[tuple[int, str]], target: str) -> list[int]:
    """Match ``target`` and identifiable vehicle clones, never arbitrary scene-body prefixes.

    Pass 1 collects every exact path (``/Vehicle/body``), top-level numeric clone
    (``/Vehicle_1/body``), and environment-prefixed vehicle clone (``/env_0/Vehicle/body`` or
    ``/World/envs/env_0/Vehicle/body``) together, so mixed layouts preserve every copy while
    refusing unrelated scene prefixes such as ``/World/Vehicle/body`` or ``/World/Crate/body``.
    When Pass 1 finds no match and ``target`` has segments below its root prim, Pass 2 falls back
    to a single unambiguous environment-mounted renamed root such as
    ``/World/envs/env_0/Robot/body``.
    """
    target_parts = tuple(p for p in target.split("/") if p)
    if not target_parts:
        return [i for i, label in candidates if label == target]
    depth = len(target_parts)
    root, rest = target_parts[0], target_parts[1:]
    clone_root = re.compile(rf"^{re.escape(root)}(?:_?\d+)?$")
    matched: list[int] = []
    for i, label in candidates:
        parts = tuple(p for p in label.split("/") if p)
        root_pos = len(parts) - depth
        if root_pos < 0 or parts[root_pos + 1 :] != rest or not clone_root.match(parts[root_pos]):
            continue
        if root_pos == 0 or _ENV_SEG.match(parts[root_pos - 1]):
            matched.append(i)
    if matched or not rest:
        return matched
    tail_len = len(rest)
    groups: dict[tuple[int, str], list[int]] = {}
    for i, label in candidates:
        parts = tuple(p for p in label.split("/") if p)
        if len(parts) < tail_len + 2 or parts[-tail_len:] != rest:
            continue
        if not _ENV_SEG.match(parts[-tail_len - 2]):
            continue
        groups.setdefault((len(parts), parts[-tail_len - 1]), []).append(i)
    return next(iter(groups.values())) if len(groups) == 1 else []


def _body_indices(model: Any, path: str, *, num_envs: int | None = None) -> np.ndarray:
    """Find every environment copy of the rigid body at ``path`` in ``model``."""
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
    labels = [str(label) for label in model.body_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    if body_worlds is not None and world_count > 1:
        candidates = [(i, label) for i, label in enumerate(labels) if int(body_worlds[i]) >= 0]
    else:
        candidates = list(enumerate(labels))
    matched = _match_vehicle_bodies(candidates, path)
    if not matched:
        raise ValueError(f"{path}: the model has no rigid body of that path; NexusDragAPI applies to a rigid body prim")
    matched = _order_by_world(matched, body_worlds, world_count, path, "body")
    if num_envs is not None and len(matched) != num_envs:
        raise ValueError(f"{path}: found {len(matched)} matching rigid bodies for num_envs={num_envs}")
    return np.asarray(matched, dtype=np.int32)


class AirframeDrag(Component):
    """Aerodynamic drag force element on a rigid body, declared with ``NexusDragAPI``.

    Adds body-frame linear and quadratic drag opposing the body's center-of-mass velocity to
    ``state.body_f`` across all ``num_envs`` environment copies in one device stage,
    ``airframe_drag``.

    Args:
        model: Finalized Newton model holding the rigid body across all environments.
        path: Rigid body prim path applying ``NexusDragAPI``.
        linear_drag: Body-frame linear drag coefficients ``(x, y, z)`` in N·s/m,
            ``nexus:linearDrag``. Each entry must be finite and non-negative.
        drag_area: Body-frame effective quadratic drag areas ``(x, y, z)`` in m²,
            ``nexus:dragArea``. Each entry must be finite and non-negative.
        air_density: Ambient air density in kg/m³. Defaults to :data:`STANDARD_AIR_DENSITY`.
        num_envs: Expected number of environment copies, or ``None`` to infer from ``model``.
        body_indices: Optional explicit per-environment rigid body indices in ``model``, bypassing
            label matching when the caller has already identified each vehicle copy.

    Raises:
        ValueError: A drag parameter or air density is negative, non-finite, or malformed,
            ``body_indices`` is invalid, or ``path`` matches no rigid body in ``model``.
    """

    @staticmethod
    def _check_usd_prim(ctx) -> None:
        """Check that the declaring USD prim path exists and applies an enabled rigid body API."""
        if not ctx.prim_path:
            raise ValueError("NexusDragAPI requires a declaring prim path")
        if ctx.stage is not None:
            from pxr import UsdPhysics

            prim = ctx.stage.GetPrimAtPath(ctx.prim_path)
            if not prim or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError(
                    f"{ctx.prim_path}: NexusDragAPI applies to a rigid body prim (missing UsdPhysics.RigidBodyAPI)"
                )
            if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False:
                raise ValueError(
                    f"{ctx.prim_path}: NexusDragAPI applies to an enabled rigid body prim "
                    "(physics:rigidBodyEnabled is false)"
                )

    @classmethod
    def from_usd(
        cls,
        ctx,
        attrs,
        *,
        body_indices: Sequence[int] | np.ndarray | None = None,
        resolve_bodies: Callable[[], Sequence[int] | np.ndarray | None] | None = None,
    ):
        """Construct the airframe drag force element from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        if body_indices is not None and resolve_bodies is not None:
            raise ValueError("pass at most one of body_indices and resolve_bodies")
        cls._check_usd_prim(ctx)
        if resolve_bodies is not None:
            body_indices = resolve_bodies()
        return cls(ctx.model, ctx.prim_path, num_envs=ctx.num_envs, body_indices=body_indices, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        linear_drag: Sequence[float] = (0.0, 0.0, 0.0),
        drag_area: Sequence[float] = (0.0, 0.0, 0.0),
        air_density: float = STANDARD_AIR_DENSITY,
        num_envs: int | None = None,
        body_indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.path = str(path)
        lin = _check_vec3_non_negative(self.path, "nexus:linearDrag", linear_drag)
        area = _check_vec3_non_negative(self.path, "nexus:dragArea", drag_area)
        rho = _check_air_density(self.path, air_density)
        if body_indices is None:
            bodies = _body_indices(model, self.path, num_envs=num_envs)
        else:
            if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
                raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
            if isinstance(body_indices, np.ndarray):
                raw = body_indices
            else:
                if isinstance(body_indices, (str, bytes)):
                    raise ValueError(f"{self.path}: body_indices must be a non-empty 1-D integer sequence")
                try:
                    items = list(body_indices)
                except TypeError as exc:
                    raise ValueError(f"{self.path}: body_indices must be a non-empty 1-D integer sequence") from exc
                if any(isinstance(x, (bool, np.bool_)) for x in items):
                    raise ValueError(f"{self.path}: body_indices must contain integers, not booleans")
                raw = np.asarray(items)
            if raw.ndim != 1 or raw.size == 0 or not np.issubdtype(raw.dtype, np.integer):
                raise ValueError(f"{self.path}: body_indices must be a non-empty 1-D integer sequence")
            body_count = len(model.body_label)
            if int(raw.min()) < 0 or int(raw.max()) >= body_count:
                raise ValueError(f"{self.path}: body_indices out of range for model with {body_count} bodies")
            bodies = raw.astype(np.int32, copy=True)
            if len(set(bodies.tolist())) != len(bodies):
                raise ValueError(f"{self.path}: body_indices must not contain duplicates")
            if num_envs is not None and len(bodies) != num_envs:
                raise ValueError(f"{self.path}: got {len(bodies)} body_indices for num_envs={num_envs}")
        self.num_envs = len(bodies)
        self.linear_drag = lin
        self.drag_area = area
        self.air_density = rho
        device = getattr(model, "device", None)
        self._bodies = wp.array(bodies, dtype=wp.int32, device=device)
        self._linear_drag = wp.vec3(*lin)
        self._drag_area = wp.vec3(*area)

    def add(self, state: Any) -> None:
        """Add each environment's airframe drag force to its rigid body wrench in ``state.body_f``."""
        wp.launch(
            _airframe_drag_wrench,
            dim=self.num_envs,
            inputs=(
                self._bodies,
                self._linear_drag,
                self._drag_area,
                self.air_density,
                state.body_q,
                state.body_qd,
            ),
            outputs=(state.body_f,),
            device=self._bodies.device,
        )

    def stages(self) -> list[Stage]:
        """One device stage, ``airframe_drag``, over the live state."""
        return [Stage("airframe_drag", "device", lambda tick: self.add(tick.state))]
