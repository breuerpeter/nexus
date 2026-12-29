"""Shared rotor-layout discovery + small geometry helpers: the one home for these, imported by the rotors'
ESCs, the propellers, the examples' mixer and coupling, ``VehicleUsd`` and the RL task, so there is no
per-consumer copy.

* :data:`RPM_PER_RADS`: the rad/s → rpm factor. The authored unit of ``ct`` is N/min², so ``thrust = ct·rpm²``.
* :func:`rotor_of`: find one rotor in a finalized model by its rigid body's prim path: the Degrees Of
  Freedom (DOF) and coord index of its revolute joint, its body and the joint's parent body, so a declared
  ESC or propeller finds its rotor from its own prim, with no list of joints.
* :func:`rotor_speeds`: each declared rotor's loaded speed at full command, where its motor's current-limited
  torque at the voltage its ESC switches at command 1 meets its propeller's drag, and :func:`command_lines`,
  each rotor's steady map from its speed to the command that holds it, ``u = a·Ω + b·Ω² − c``: the declaration
  is the one source of both, and a model-based controller inverts the plant through them.
* :func:`find_rotor_joints`: find the joints the vehicle declares its rotors on in a finalized model,
  returning the DOF and coord indices, the rotor child bodies and the shared airframe
  parent, so the rotor indexing comes from the declaration and the model rather than an assumption, and
  stays correct regardless of what the ground plane, the scene or another joint added.
* :func:`quat_to_R`: rotation matrix from a Newton quaternion in ``x, y, z, w`` order, the host twin of
  ``wp.quat`` → matrix.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.usd.reader import StageData, read_declarations, read_stage, roles

STANDARD_AIR_DENSITY = 1.225  # kg/m^3 at standard sea level
RPM_PER_RADS = 60.0 / (2.0 * math.pi)  # rad/s → rpm; ct is N/min², so thrust = ct·rpm²
PROPELLER_SCHEMA = "NexusPropellerAPI"  # the schema a rotor's rigid body applies to declare its propeller
ESC_SCHEMA = "NexusEscAPI"  # the schema a rotor's rigid body applies to declare its ESC, beside its propeller
MOTOR_SCHEMA = "NexusMotorAPI"  # the schema a rotor's rigid body applies to declare its motor, beside the two
ROTOR_SCHEMAS = (ESC_SCHEMA, MOTOR_SCHEMA, PROPELLER_SCHEMA)  # the three parts of a rotor, each on its body


class NoRotor(ValueError):
    """The vehicle declares no rotor: no body applies the ESC's, the motor's or the propeller's schema."""


_ESC_DEFAULTS: dict[str, Any] = {"throttle_mode": "open_loop", "nominal_voltage": 0.0}
_PROPELLER_DEFAULTS: dict[str, Any] = {"translational_lift": 0.0, "axial_inflow": 0.0}


@dataclass(frozen=True)
class Rotor:
    """One rotor the vehicle declares: an Electronic Speed Controller (ESC), a motor and a propeller on one rigid
    body, each from its own schema's attributes.

    Attributes:
        body: The rigid body's prim path.
        joint: The path of the revolute joint that has the body as its child.
        parent: The joint's parent body, the airframe.
        channel: The entry of the controls the ESC reads.
        esc: The ESC's values: ``idle_duty``, ``max_duty``, ``bus_voltage``, ``efficiency``,
            ``throttle_mode``, and ``nominal_voltage`` (``throttle_mode`` defaults to ``"open_loop"``
            and ``nominal_voltage`` defaults to ``0.0`` when omitted on hand-built instances).
        motor: The motor's values: ``kv``, ``resistance`` and ``current_limit``.
        propeller: The propeller's values: ``ct``, ``cd``, ``aero_h``, ``aero_hforce``,
            ``translational_lift``, and ``axial_inflow`` (``translational_lift`` and ``axial_inflow``
            default to ``0.0`` when omitted on hand-built instances).
        controller: Prim path of the controller supplying this ESC's controls via ``nexus:inputs:controls``,
            the vehicle's sole declared controller when unauthored, or ``None`` when no single controller resolves.
    """

    body: str
    joint: str
    parent: str
    channel: int
    esc: dict
    motor: dict
    propeller: dict
    controller: str | None = None

    def __post_init__(self) -> None:
        # Copy and populate optional schema defaults so hand-built pre-extension dicts stay valid without mutating them.
        object.__setattr__(self, "esc", {**_ESC_DEFAULTS, **self.esc})
        object.__setattr__(self, "propeller", {**_PROPELLER_DEFAULTS, **self.propeller})


def rotors(source: str | Path | StageData | Any) -> list[Rotor]:
    """Read the rotors the vehicle's Universal Scene Description (USD) stage declares, in controller and channel order.

    A rotor is a rigid body that applies ``NexusEscAPI``, ``NexusMotorAPI`` and ``NexusPropellerAPI``. Its joint
    is the revolute joint that has it as child body, which its motor drives. A nexus actuator is the one way to
    drive a joint, so the file holds no ``NewtonActuator`` prim. Each rotor flies its own values. ESC channels
    must be unique per controller: each ESC resolves its controller from ``nexus:inputs:controls``, or from the
    vehicle's sole declared controller when unauthored.

    Returns:
        One :class:`Rotor` per rotor, ordered by controller prim path and then ascending channel.

    Raises:
        NoRotor: The vehicle declares no rotor; the message names the vehicle's root prim.
        ValueError: The file holds a ``NewtonActuator`` prim; a rotor's schema sits on a prim that isn't the child
            body of a revolute joint; a body applies one or two of the three schemas without the rest; an ESC
            targets two or more controllers; two ESCs of one controller declare one channel; the rotors don't
            share one parent body; or a prim still authors a ``propeller:*`` attribute, which the schema replaces.
            The message names the prim.
    """
    from pxr import Usd

    if callable(stage_source := getattr(source, "stage_source", None)):
        source = stage_source()
    data = read_stage(source)
    stage = data.stage
    joint_of = {}  # a child body's revolute joint
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if legacy := [prop.GetName() for prop in prim.GetAuthoredPropertiesInNamespace("propeller")]:
            raise ValueError(
                f"{prim.GetPath()}: {', '.join(legacy)} is no longer read; declare the propeller with "
                f"{PROPELLER_SCHEMA} on the rotor's rigid body"
            )
        if prim.GetTypeName() == "PhysicsRevoluteJoint":
            for body in prim.GetRelationship("physics:body1").GetTargets():
                joint_of[str(body)] = prim
        if prim.GetTypeName() == "NewtonActuator":
            raise ValueError(
                f"{prim.GetPath()}: a NewtonActuator prim drives no joint here; declare the actuator as a component, "
                f"as {MOTOR_SCHEMA} declares a rotor's motor"
            )

    declared_controllers = list(
        dict.fromkeys(prim for prim, schema, _ in data.declarations if "controller" in roles(schema))
    )
    sole_controller = declared_controllers[0] if len(declared_controllers) == 1 else None
    declared: dict[str, dict[str, dict]] = {}  # each body's declarations, by schema
    for body, schema, kwargs in read_declarations(data):
        if schema in ROTOR_SCHEMAS:
            declared.setdefault(body, {})[schema] = kwargs
    found = []
    for body, schemas in declared.items():
        if missing := [schema for schema in ROTOR_SCHEMAS if schema not in schemas]:
            applied = " and ".join(schema for schema in ROTOR_SCHEMAS if schema in schemas)
            raise ValueError(
                f"{body}: {applied} declares a rotor's part, and the body applies no {' and no '.join(missing)} "
                "beside it; a rotor's body applies all three"
            )
        joint = joint_of.get(body)
        if joint is None:
            raise ValueError(
                f"{body}: {', '.join(ROTOR_SCHEMAS)} sit on a prim that isn't the child body of a revolute joint; "
                "apply them to a rotor's rigid body"
            )
        targets = data.connections.get(body, {}).get("controls") or []
        if len(targets) > 1:
            raise ValueError(
                f"{body}: nexus:inputs:controls targets {' and '.join(targets)}; "
                "an ESC reads controls from one controller"
            )
        controller = targets[0] if targets else sole_controller
        parent = next(iter(joint.GetRelationship("physics:body0").GetTargets()), None)
        found.append(
            Rotor(
                body=body,
                joint=str(joint.GetPath()),
                parent=str(parent),
                channel=int(schemas[ESC_SCHEMA]["channel"]),
                esc={
                    k: v if isinstance(v, str) else float(v) for k, v in schemas[ESC_SCHEMA].items() if k != "channel"
                },
                motor={k: float(v) for k, v in schemas[MOTOR_SCHEMA].items()},
                propeller={k: float(v) for k, v in schemas[PROPELLER_SCHEMA].items()},
                controller=controller,
            )
        )

    if not found:
        root = stage.GetDefaultPrim().GetPath() if stage.GetDefaultPrim() else stage.GetRootLayer().identifier or source
        raise NoRotor(
            f"{root}: the vehicle declares no rotor; apply {', '.join(ROTOR_SCHEMAS)} to each rotor's rigid body"
        )
    if len({rotor.parent for rotor in found}) > 1:
        placed = ", ".join(f"{rotor.body} on {rotor.parent}" for rotor in found)
        raise ValueError(f"the rotors don't share one parent body: {placed}")
    _check_unique_channels(found)
    return sorted(found, key=lambda r: (r.controller is None, r.controller or "", r.channel))


def _check_unique_channels(found: Sequence[Rotor]) -> None:
    """Reject duplicate channels on one controller or colliding with an unresolved controller."""
    by_channel: dict[tuple[str | None, int], Rotor] = {}
    any_by_channel: dict[int, Rotor] = {}
    for rotor in found:
        key = (rotor.controller, rotor.channel)
        conflict = by_channel.get(key)
        if conflict is None and rotor.controller is None:
            conflict = any_by_channel.get(rotor.channel)
        if conflict is None:
            conflict = by_channel.get((None, rotor.channel))
        if conflict is not None:
            on_controller = (
                f" on controller {rotor.controller}"
                if rotor.controller is not None and conflict.controller == rotor.controller
                else ""
            )
            raise ValueError(
                f"{conflict.body} and {rotor.body} both declare channel {rotor.channel}{on_controller}; "
                "each ESC of a controller reads a channel of its own"
            )
        by_channel[key] = rotor
        any_by_channel.setdefault(rotor.channel, rotor)


def single_controller_rotors(
    source: str | Path | StageData | Sequence[Rotor] | Any,
    *,
    consumer: str,
    remedy: str = "fly the vehicle through Sim with its declared controllers",
) -> list[Rotor]:
    """Read or check rotors for a single-controller consumer.

    USD stage inputs return in ascending channel order; caller-supplied :class:`Rotor` sequences keep their order.

    Args:
        source: Vehicle USD path, open stage, :class:`StageData`, or sequence of :class:`Rotor` objects.
        consumer: Caller name reported in error messages.
        remedy: Actionable guidance appended when rotors read controls from two or more controllers.

    Returns:
        Validated list of :class:`Rotor` objects.

    Raises:
        ValueError: The rotors read controls from two or more controllers or share a channel.
    """
    is_seq = isinstance(source, Sequence) and not isinstance(source, str | bytes)
    declared = list(source) if is_seq else rotors(source)
    if is_seq:
        _check_unique_channels(declared)
    controllers = sorted({r.controller for r in declared if r.controller is not None})
    if len(controllers) > 1:
        raise ValueError(f"{consumer} does not support rotors driven by multiple controllers ({controllers}); {remedy}")
    channels = [int(r.channel) for r in declared]
    if len(set(channels)) != len(channels):
        raise ValueError(f"{consumer} rotor channels must be unique, got {channels}")
    return declared if is_seq else sorted(declared, key=lambda r: r.channel)


def _prim_tail(path: str) -> str:
    """Return the path below the vehicle root prim, for example ``/Physics/rotor_0_joint``."""
    parts = str(path).split("/", 2)
    return "/" + parts[2] if len(parts) > 2 else str(path)


def _order_by_world(
    matched: list[int],
    worlds: np.ndarray | None,
    world_count: int,
    label: str,
    kind: str,
) -> list[int]:
    """Order matched indices by world index ``0..world_count-1`` when a multi-world model supplies world metadata."""
    if worlds is None or world_count <= 1:
        return matched
    by_world: dict[int, list[int]] = {w: [] for w in range(world_count)}
    for idx in matched:
        w = int(worlds[idx])
        if w in by_world:
            by_world[w].append(idx)
    if any(len(bucket) != 1 for bucket in by_world.values()):
        counts = [len(by_world[w]) for w in range(world_count)]
        raise ValueError(f"{label}: expected one {kind} per world across {world_count} worlds, found {counts}")
    return [by_world[w][0] for w in range(world_count)]


def _match_labels(labels: Sequence[str], target: str, world_count: int = 1) -> list[int]:
    """Return indices matching ``target`` or genuine environment clones across the model.

    Tier 1 matches exact paths, prefixed clones (``/env_1/quad/Physics/rotor_0_joint``),
    renamed-root clones (``/quad_1/Physics/rotor_0_joint`` or ``/quad_1``), and prefixed
    renamed-root clones (``/World/quad_0/Physics/rotor_0_joint``).
    Only when Tier 1 finds no match and ``target`` has segments below its root prim, Tier 2 falls
    back to a single unambiguous root-replaced multi-segment mount group such as
    ``/World/envs/env_0/Robot/...`` while rejecting top-level siblings (``/scene/...``), subpaths
    nested under the original root (``/quad/payload/...``), and ambiguous multi-group fallbacks.
    """
    del world_count
    target_parts = tuple(p for p in target.split("/") if p)
    if not target_parts:
        return [i for i, label in enumerate(labels) if label == target]
    depth = len(target_parts)
    root, rest = target_parts[0], target_parts[1:]
    clone_root = re.compile(rf"^{re.escape(root)}(?:_\w+|\d+)$")
    matched: list[int] = []
    for i, label in enumerate(labels):
        parts = tuple(p for p in label.split("/") if p)
        root_pos = len(parts) - depth
        if (
            root_pos >= 0
            and parts[root_pos + 1 :] == rest
            and (parts[root_pos] == root or clone_root.match(parts[root_pos]))
        ):
            matched.append(i)
    if matched or not rest:
        return matched
    tail_len = len(rest)
    groups: dict[tuple[int, str], list[int]] = {}
    for i, label in enumerate(labels):
        parts = tuple(p for p in label.split("/") if p)
        if len(parts) <= tail_len or parts[-tail_len:] != rest:
            continue
        prefix = parts[:-tail_len]
        if len(prefix) < 2:
            continue
        if any(seg == root or clone_root.match(seg) for seg in prefix[:-1]):
            continue
        groups.setdefault((len(prefix), prefix[-1]), []).append(i)
    return next(iter(groups.values())) if len(groups) == 1 else []


def _check_rotor_joint(
    joint_idx: int,
    label: str,
    qd_starts: np.ndarray,
    parents: np.ndarray,
    children: np.ndarray,
    dof_dims: np.ndarray | None,
) -> None:
    """Verify a matched rotor joint has one angular velocity DOF and valid parent/child bodies."""
    if dof_dims is not None:
        linear, angular = (int(v) for v in dof_dims[joint_idx])
        if (linear, angular) != (0, 1):
            raise ValueError(
                f"{label}: joint has {linear} linear and {angular} angular DOFs; expected a 1-DOF revolute rotor joint"
            )
    elif int(qd_starts[joint_idx + 1] - qd_starts[joint_idx]) != 1:
        raise ValueError(f"{label}: rotor joint must have 1 velocity DOF")
    if int(parents[joint_idx]) < 0:
        raise ValueError(f"{label}: rotor joint must attach to an airframe body, not the world")
    if int(children[joint_idx]) < 0:
        raise ValueError(f"{label}: rotor joint has no child rotor body")


def rotors_of(
    model, body: str, *, num_envs: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find every copy of the rotor on rigid body ``body`` across environments in a finalized model.

    Matches exact or prefixed body labels across the whole model, falling back to the path tail
    below the vehicle root prim when cloning renames the root prim.

    Args:
        model: Finalized Newton model.
        body: Rigid body prim path in the vehicle Universal Scene Description (USD) stage.
        num_envs: Expected number of environment copies, or ``None`` to accept any positive count.

    Returns:
        Four ``int32`` NumPy arrays of shape ``(num_envs,)``: ``(vel_dofs, pos_coords, bodies, parents)``.

    Raises:
        ValueError: No body matches ``body``, the match count disagrees with ``num_envs``, or a
            matched body has no valid driving revolute joint with an airframe parent.
    """
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
    labels = [str(label) for label in model.body_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    matched = _match_labels(labels, body, world_count)
    if not matched:
        raise ValueError(f"{body}: the model has no rigid body of that path")
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    matched = _order_by_world(matched, body_worlds, world_count, body, "body")
    if num_envs is not None and len(matched) != num_envs:
        raise ValueError(f"{body}: found {len(matched)} matching rigid bodies for num_envs={num_envs}")
    child = model.joint_child.numpy()
    joint_of_body: dict[int, int] = {}
    for j, c in enumerate(child):
        joint_of_body.setdefault(int(c), j)
    qd_start = model.joint_qd_start.numpy()
    q_start = model.joint_q_start.numpy()
    parent = model.joint_parent.numpy()
    dof_dims = model.joint_dof_dim.numpy() if getattr(model, "joint_dof_dim", None) is not None else None
    joints = []
    for index in matched:
        j = joint_of_body.get(index)
        if j is None:
            raise ValueError(f"{body}: no revolute joint has it as child body, so it is no rotor")
        _check_rotor_joint(j, body, qd_start, parent, child, dof_dims)
        joints.append(j)
    j_arr = np.asarray(joints, dtype=np.int32)
    return (
        np.asarray(qd_start[j_arr], dtype=np.int32),
        np.asarray(q_start[j_arr], dtype=np.int32),
        np.asarray(matched, dtype=np.int32),
        np.asarray(parent[j_arr], dtype=np.int32),
    )


def rotor_of(model, body: str) -> tuple[int, int, int, int]:
    """Find the rotor on the rigid body at the prim path `body` in a built model.

    Returns:
        ``(vel_dof, pos_coord, body, parent)``: the DOF and coord index of the revolute joint whose child body it
        is, the body's index, and the joint's parent body, the airframe.

    Raises:
        ValueError: The model has no body of that path, or no joint has it as child body; the message names the
            prim.
    """
    dofs, coords, bodies, parents = rotors_of(model, body)
    body_labels = getattr(model, "body_label", None) or []
    for idx, b in enumerate(bodies.tolist()):
        if b < len(body_labels) and body_labels[b] == body:
            return int(dofs[idx]), int(coords[idx]), int(bodies[idx]), int(parents[idx])
    return int(dofs[0]), int(coords[0]), int(bodies[0]), int(parents[0])


def vehicle_rotors(model, joints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the rotors of every copy of one vehicle in a finalized model.

    A copy's rotor joint matches a declared joint's exact label or its path below the vehicle's
    root prim, such as ``/Physics/rotor_0_joint`` for ``/astro_max/Physics/rotor_0_joint``.

    Args:
        model: Finalized Newton model containing one or more copies of the vehicle.
        joints: Joint prim paths of each rotor declared in the vehicle USD stage.

    Returns:
        Three ``int32`` arrays of shape ``(copies, rotors)``: ``(rotor_dofs, rotor_bodies, rotor_bases)``,
        with copies in world order (or model order for single-world clones) and each copy's rotors in
        the order of ``joints``.

    Raises:
        ValueError: ``joints`` is empty or the model doesn't hold every declared rotor joint the
            same positive number of times.
    """
    joint_list = [str(joint) for joint in joints]
    if not joint_list:
        raise ValueError("vehicle_rotors requires at least one declared rotor joint")
    labels = [str(label) for label in model.joint_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    joint_worlds = model.joint_world.numpy() if getattr(model, "joint_world", None) is not None else None
    per_rotor: list[list[int]] = []
    for joint in joint_list:
        matched = _match_labels(labels, joint, world_count)
        if matched:
            matched = _order_by_world(matched, joint_worlds, world_count, joint, "joint")
        per_rotor.append(matched)
    counts = {len(bucket) for bucket in per_rotor}
    if len(counts) != 1 or 0 in counts:
        found = dict(zip((_prim_tail(j) for j in joint_list), (len(bucket) for bucket in per_rotor), strict=True))
        raise ValueError(f"the model must hold each declared rotor joint once per copy; found {found}")
    qd_starts = model.joint_qd_start.numpy()
    children = model.joint_child.numpy()
    parents = model.joint_parent.numpy()
    dof_dims = model.joint_dof_dim.numpy() if getattr(model, "joint_dof_dim", None) is not None else None
    for joint_name, bucket in zip(joint_list, per_rotor, strict=True):
        for j in bucket:
            _check_rotor_joint(j, joint_name, qd_starts, parents, children, dof_dims)
    index = np.array(per_rotor, dtype=np.int32).T  # (copies, rotors)
    return (
        np.asarray(qd_starts[index], dtype=np.int32),
        np.asarray(children[index], dtype=np.int32),
        np.asarray(parents[index], dtype=np.int32),
    )


def _check_air_density(path: str, air_density: Any) -> float:
    """Check that ambient air density is finite and non-negative."""
    if isinstance(air_density, (bool, np.bool_)) or not isinstance(air_density, (int, float, np.integer, np.floating)):
        raise ValueError(f"{path}: air_density must be a number, got {air_density!r}")
    rho = float(air_density)
    if not (math.isfinite(rho) and rho >= 0.0):
        raise ValueError(f"{path}: air_density must be finite and non-negative, got {rho:g}")
    return rho


def loaded_speed(
    voltage: float,
    ke: float,
    resistance: float,
    cd: float,
    ct: float,
    *,
    current_limit: float | None = None,
    air_density: float = STANDARD_AIR_DENSITY,
) -> float:
    """The speed [rad/s] a rotor settles at under the terminal voltage `voltage` [V]: the positive root of
    ``kd·(V/Ke − Ω) = cd·sigma·kf·Ω²``, capped by the motor's current-limited equilibrium
    ``sqrt(Kt·current_limit / (cd·sigma·kf))`` when the caller supplies a finite ``current_limit`` [A] and
    uncapped for ``inf`` or ``None``, where ``Kt = Ke``, ``kd = Ke²/R``, ``kf = ct·RPM_PER_RADS²``, and
    ``sigma = air_density / STANDARD_AIR_DENSITY``.
    """
    rho = _check_air_density("loaded_speed", air_density)
    i_lim: float | None = None
    if current_limit is not None:
        if isinstance(current_limit, (bool, np.bool_)) or not isinstance(
            current_limit, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"loaded_speed: current_limit must be a number, got {current_limit!r}")
        i_lim = float(current_limit)
        if math.isnan(i_lim) or i_lim <= 0.0:
            raise ValueError(f"loaded_speed: current_limit must be positive, got {i_lim:g}")
        if math.isinf(i_lim):
            i_lim = None
    sigma = rho / STANDARD_AIR_DENSITY
    kd = ke * ke / resistance
    a, b, c = cd * sigma * ct * RPM_PER_RADS**2, kd, -kd * voltage / ke
    if a == 0.0:
        return voltage / ke  # no drag: the no-load speed (steady current is zero)
    omega = (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
    if i_lim is not None:
        omega = min(omega, math.sqrt(ke * i_lim / a))
    return omega


def _esc_voltage_scale(rotor: Rotor) -> float:
    """Reference voltage scaling the ESC duty map: ``nominal_voltage`` when compensated, else ``bus_voltage``."""
    mode = rotor.esc["throttle_mode"]
    if mode not in ("open_loop", "voltage_compensated"):
        raise ValueError(f"{rotor.body}: nexus:throttleMode must be 'open_loop' or 'voltage_compensated', got {mode!r}")
    if mode == "voltage_compensated":
        nom = float(rotor.esc["nominal_voltage"])
        if not (math.isfinite(nom) and nom > 0.0):
            raise ValueError(
                f"{rotor.body}: nexus:nominalVoltage must be positive when nexus:throttleMode is 'voltage_compensated'"
            )
        return nom
    return float(rotor.esc["bus_voltage"])


def rotor_speeds(rotors, *, air_density: float = STANDARD_AIR_DENSITY) -> np.ndarray:
    """Each rotor's loaded speed at full command [rpm], in the order of `rotors`, the rotors the vehicle declares,
    each with its ESC's, its motor's and its propeller's values: the speed where the motor's current-limited
    torque at the voltage the ESC switches at command 1 meets the propeller's density-scaled drag,
    :func:`loaded_speed`.
    """
    rho = _check_air_density("rotor_speeds", air_density)
    speeds = []
    for r in rotors:
        v_full = r.esc["max_duty"] * _esc_voltage_scale(r)
        if r.esc["throttle_mode"] == "voltage_compensated":
            v_full = min(v_full, max(float(r.esc["bus_voltage"]), 0.0))
        speeds.append(
            loaded_speed(
                v_full,
                RPM_PER_RADS / r.motor["kv"],
                r.motor["resistance"],
                r.propeller["cd"],
                r.propeller["ct"],
                current_limit=r.motor["current_limit"],
                air_density=rho,
            )
            * RPM_PER_RADS
        )
    return np.array(speeds)


def command_lines(rotors, *, air_density: float = STANDARD_AIR_DENSITY) -> np.ndarray:
    """Each rotor's command line, ``(nr, 3)``: the ``a``, ``b`` and ``c`` of ``u = a·Ω + b·Ω² − c``, the command
    that holds the rotor at the steady speed ``Ω`` [rad/s] up to its reachable ceiling from :func:`rotor_speeds`,
    in the order of `rotors`. From the motor's torque against the propeller's density-scaled drag,
    ``kd·(V/Ke − Ω) = cd·sigma·kf·Ω²``, and the ESC's duty map, ``V = (idle + (max − idle)·u)·V_scale``:
    ``a = Ke / (V_scale·(max − idle))``, ``b = a·cd·sigma·kf/kd`` and ``c = idle / (max − idle)``. The inverse,
    the steady speed a command holds before bus-voltage or current-limit saturation, is the positive root of
    ``b·Ω² + a·Ω − (u + c) = 0``.
    """
    rho = _check_air_density("command_lines", air_density)
    sigma = rho / STANDARD_AIR_DENSITY
    lines = []
    for r in rotors:
        ke = RPM_PER_RADS / r.motor["kv"]
        kd = ke * ke / r.motor["resistance"]
        span = r.esc["max_duty"] - r.esc["idle_duty"]
        a = ke / (_esc_voltage_scale(r) * span)
        lines.append(
            (a, a * r.propeller["cd"] * sigma * r.propeller["ct"] * RPM_PER_RADS**2 / kd, r.esc["idle_duty"] / span)
        )
    return np.array(lines, dtype=np.float64)


def find_rotor_joints(model, joints) -> tuple[list[int], list[int], list[int], int]:
    """Find the rotor joints in a built model: the ones whose labels are ``joints``, the joint paths the
    vehicle declares its rotors on, in the model's order. Returns
    ``(rotor_vel_dofs, rotor_pos_coords, rotor_bodies, base_body)``: the DOF/coord indices, the rotor
    child-body indices for the per-rotor geometry, and the shared parent body index, the airframe.

    Raises:
        ValueError: The model has none of the declared joints, as a model collapsed to a single body.
    """
    declared = {str(joint) for joint in joints}
    qd_start = model.joint_qd_start.numpy()
    q_start = model.joint_q_start.numpy()
    child = model.joint_child.numpy()
    parent = model.joint_parent.numpy()
    vel_dofs, pos_coords, bodies, parents = [], [], [], []
    for j, label in enumerate(model.joint_label):
        if label not in declared:
            continue
        vel_dofs.append(int(qd_start[j]))
        pos_coords.append(int(q_start[j]))
        bodies.append(int(child[j]))
        parents.append(int(parent[j]))
    if not vel_dofs:
        raise ValueError(f"the model has none of the declared rotor joints {sorted(declared)}")
    base_body = parents[0]  # all rotors share the airframe as their parent
    return vel_dofs, pos_coords, bodies, base_body


def base_body_index(model, source: str | Path | StageData | Sequence[Rotor] | Any) -> int:
    """Resolve the airframe base-body index from declared rotor joints, falling back to body 0.

    Returns body ``0`` when the stage declares no rotors or when the model has no rotor joints, such as a
    collapsed single body. Still raises ``ValueError`` on malformed rotor declarations.
    """
    if isinstance(source, Sequence) and not isinstance(source, str | bytes):
        declared = list(source)
    else:
        try:
            declared = rotors(source)
        except NoRotor:
            return 0
    if not declared:
        return 0
    try:
        return find_rotor_joints(model, [rotor.joint for rotor in declared])[3]
    except ValueError as exc:
        logger.debug(f"no rotor joint in the model: {exc}")
        return 0


def hover_joint_velocities(
    model,
    source: str | Path | StageData | Sequence[Rotor] | Any,
    *,
    gravity: float = 9.81,
) -> dict[int, float]:
    """Compute equilibrium hover rotor speeds [rad/s] keyed by velocity DOF index.

    Each rotor's speed satisfies ``ct * (omega * RPM_PER_RADS)^2 = m * g / n`` using the finalized model's
    total body mass and each declared rotor's ``ct`` thrust coefficient.
    """
    if gravity <= 0.0:
        raise ValueError(f"gravity must be positive, got {gravity}")
    declared = (
        list(source) if (isinstance(source, Sequence) and not isinstance(source, str | bytes)) else rotors(source)
    )
    if not declared:
        raise NoRotor("hover_joint_velocities requires at least one rotor")
    body_mass = model.body_mass.numpy()
    neighbors: dict[int, list[int]] = {}
    j_parent = model.joint_parent.numpy().tolist()
    j_child = model.joint_child.numpy().tolist()
    for p, c in zip(j_parent, j_child, strict=True):
        if p >= 0 and c >= 0:
            neighbors.setdefault(p, []).append(c)
            neighbors.setdefault(c, []).append(p)
    articulation_masses: dict[int, float] = {}

    def _articulation_mass(base_body: int) -> float:
        if base_body not in articulation_masses:
            seen = {base_body}
            stack = [base_body]
            mass = 0.0
            while stack:
                b = stack.pop()
                mass += float(body_mass[b])
                for nxt in neighbors.get(b, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            articulation_masses[base_body] = mass
        return articulation_masses[base_body]

    velocities: dict[int, float] = {}
    for rotor in declared:
        ct = float(rotor.propeller["ct"])
        if not (ct > 0.0):
            raise ValueError(f"{rotor.body}: propeller ct must be positive, got {ct}")
        dofs, _coords, _bodies, bases = rotors_of(model, rotor.body)
        for e in range(len(dofs)):
            mass_e = _articulation_mass(int(bases[e]))
            hover_thrust = mass_e * float(gravity) / len(declared)
            velocities[int(dofs[e])] = float(np.sqrt(hover_thrust / ct) / RPM_PER_RADS)
    return velocities


def quat_to_R(q) -> np.ndarray:
    """Rotation matrix from a Newton quaternion in ``x, y, z, w`` order, the host twin of ``wp.quat`` → matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
