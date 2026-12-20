"""Shared rotor-layout discovery + small geometry helpers: the one home for these, imported by the rotors'
ESCs, the propellers, the examples' mixer and coupling, ``VehicleUsd`` and the RL task, so there is no
per-consumer copy.

* :data:`RPM_PER_RADS`: the rad/s → rpm factor. The authored unit of ``ct`` is N/min², so ``thrust = ct·rpm²``.
* :func:`rotor_of`: find one rotor in a finalized model by its rigid body's prim path: the Degrees Of
  Freedom (DOF) and coord index of its revolute joint, its body and the joint's parent body, so a declared
  ESC or propeller finds its rotor from its own prim, with no list of joints.
* :func:`rotor_speeds`: each declared rotor's loaded speed at full command, where its motor's torque at the
  voltage its ESC switches at command 1 meets its propeller's drag, and :func:`command_lines`, each rotor's
  steady map from its speed to the command that holds it, ``u = a·Ω + b·Ω² − c``: the declaration is the one
  source of both, and a model-based controller inverts the plant through them.
* :func:`find_rotor_joints`: find the joints the vehicle declares its rotors on in a finalized model,
  returning the DOF and coord indices, the rotor child bodies and the shared airframe
  parent, so the rotor indexing comes from the declaration and the model rather than an assumption, and
  stays correct regardless of what the ground plane, the scene or another joint added.
* :func:`quat_to_R`: rotation matrix from a Newton quaternion in ``x, y, z, w`` order, the host twin of
  ``wp.quat`` → matrix.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.usd.reader import StageData, read_declarations, read_stage

RPM_PER_RADS = 60.0 / (2.0 * math.pi)  # rad/s → rpm; ct is N/min², so thrust = ct·rpm²
PROPELLER_SCHEMA = "NexusPropellerAPI"  # the schema a rotor's rigid body applies to declare its propeller
ESC_SCHEMA = "NexusEscAPI"  # the schema a rotor's rigid body applies to declare its ESC, beside its propeller
MOTOR_SCHEMA = "NexusMotorAPI"  # the schema a rotor's rigid body applies to declare its motor, beside the two
ROTOR_SCHEMAS = (ESC_SCHEMA, MOTOR_SCHEMA, PROPELLER_SCHEMA)  # the three parts of a rotor, each on its body


class NoRotor(ValueError):
    """The vehicle declares no rotor: no body applies the ESC's, the motor's or the propeller's schema."""


@dataclass(frozen=True)
class Rotor:
    """One rotor the vehicle declares: an Electronic Speed Controller (ESC), a motor and a propeller on one rigid
    body, each from its own schema's attributes.

    Attributes:
        body: The rigid body's prim path.
        joint: The path of the revolute joint that has the body as its child.
        parent: The joint's parent body, the airframe.
        channel: The entry of the controls the ESC reads.
        esc: The ESC's values: ``idle_duty``, ``max_duty`` and ``bus_voltage``.
        motor: The motor's values: ``kv``, ``resistance`` and ``current_limit``.
        propeller: The propeller's values: ``ct``, ``cd``, ``aero_h`` and ``aero_hforce``.
    """

    body: str
    joint: str
    parent: str
    channel: int
    esc: dict
    motor: dict
    propeller: dict


def rotors(source: str | Path | StageData | Any) -> list[Rotor]:
    """Read the rotors the vehicle's Universal Scene Description (USD) stage declares, in channel order.

    A rotor is a rigid body that applies ``NexusEscAPI``, ``NexusMotorAPI`` and ``NexusPropellerAPI``. Its joint
    is the revolute joint that has it as child body, which its motor drives. A nexus actuator is the one way to
    drive a joint, so the file holds no ``NewtonActuator`` prim. Each rotor flies its own values.

    Returns:
        One :class:`Rotor` per rotor, ordered by channel.

    Raises:
        NoRotor: The vehicle declares no rotor; the message names the vehicle's root prim.
        ValueError: The file holds a ``NewtonActuator`` prim; a rotor's schema sits on a prim that isn't the child
            body of a revolute joint; a body applies one or two of the three schemas without the rest; two ESCs
            declare one channel; the rotors don't share one parent body; or a prim still authors a
            ``propeller:*`` attribute, which the schema replaces. The message names the prim.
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
        parent = next(iter(joint.GetRelationship("physics:body0").GetTargets()), None)
        found.append(
            Rotor(
                body=body,
                joint=str(joint.GetPath()),
                parent=str(parent),
                channel=int(schemas[ESC_SCHEMA]["channel"]),
                esc={k: float(v) for k, v in schemas[ESC_SCHEMA].items() if k != "channel"},
                motor={k: float(v) for k, v in schemas[MOTOR_SCHEMA].items()},
                propeller={k: float(v) for k, v in schemas[PROPELLER_SCHEMA].items()},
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
    by_channel: dict[int, Rotor] = {}
    for rotor in found:
        if rotor.channel in by_channel:
            raise ValueError(
                f"{by_channel[rotor.channel].body} and {rotor.body} both declare channel {rotor.channel}; "
                "each ESC reads a channel of its own"
            )
        by_channel[rotor.channel] = rotor
    return [by_channel[channel] for channel in sorted(by_channel)]


def rotor_of(model, body: str) -> tuple[int, int, int, int]:
    """Find the rotor on the rigid body at the prim path `body` in a built model.

    Returns:
        ``(vel_dof, pos_coord, body, parent)``: the DOF and coord index of the revolute joint whose child body it
        is, the body's index, and the joint's parent body, the airframe.

    Raises:
        ValueError: The model has no body of that path, or no joint has it as child body; the message names the
            prim.
    """
    labels = [str(label) for label in model.body_label]
    if body not in labels:
        raise ValueError(f"{body}: the model has no rigid body of that path")
    index = labels.index(body)
    child = model.joint_child.numpy()
    joints = [j for j in range(len(child)) if int(child[j]) == index]
    if not joints:
        raise ValueError(f"{body}: no revolute joint has it as child body, so it is no rotor")
    j = joints[0]
    return (
        int(model.joint_qd_start.numpy()[j]),
        int(model.joint_q_start.numpy()[j]),
        index,
        int(model.joint_parent.numpy()[j]),
    )


def loaded_speed(voltage: float, ke: float, resistance: float, cd: float, ct: float) -> float:
    """The speed [rad/s] a rotor settles at under the terminal voltage `voltage` [V]: the positive root of
    ``kd·(V/Ke − Ω) = cd·kf·Ω²``, the motor's torque, ``kd = Ke²/R``, against the propeller's drag,
    ``kf = ct·RPM_PER_RADS²``, with `ke` [V·s/rad] and `resistance` [Ω] the motor's and `cd` and `ct` the propeller's.
    """
    kd = ke * ke / resistance
    a, b, c = cd * ct * RPM_PER_RADS**2, kd, -kd * voltage / ke
    if a == 0.0:
        return voltage / ke  # no drag: the no-load speed
    return (-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)


def rotor_speeds(rotors) -> np.ndarray:
    """Each rotor's loaded speed at full command [rpm], in the order of `rotors`, the rotors the vehicle declares,
    each with its ESC's, its motor's and its propeller's values: the speed where the motor's torque at the voltage
    the ESC switches at command 1 meets the propeller's drag, :func:`loaded_speed`.
    """
    return np.array(
        [
            loaded_speed(
                r.esc["max_duty"] * r.esc["bus_voltage"],
                RPM_PER_RADS / r.motor["kv"],
                r.motor["resistance"],
                r.propeller["cd"],
                r.propeller["ct"],
            )
            * RPM_PER_RADS
            for r in rotors
        ]
    )


def command_lines(rotors) -> np.ndarray:
    """Each rotor's command line, ``(nr, 3)``: the ``a``, ``b`` and ``c`` of ``u = a·Ω + b·Ω² − c``, the command
    that holds the rotor at the steady speed ``Ω`` [rad/s], in the order of `rotors`. From the motor's torque
    against the propeller's drag, ``kd·(V/Ke − Ω) = cd·kf·Ω²``, and the ESC's duty map, ``V = (idle + (max −
    idle)·u)·bus``: ``a = Ke / (bus·(max − idle))``, ``b = a·cd·kf/kd`` and ``c = idle / (max − idle)``. The
    inverse, the steady speed a command holds, is the positive root of ``b·Ω² + a·Ω − (u + c) = 0``.
    """
    lines = []
    for r in rotors:
        ke = RPM_PER_RADS / r.motor["kv"]
        kd = ke * ke / r.motor["resistance"]
        span = r.esc["max_duty"] - r.esc["idle_duty"]
        a = ke / (r.esc["bus_voltage"] * span)
        lines.append((a, a * r.propeller["cd"] * r.propeller["ct"] * RPM_PER_RADS**2 / kd, r.esc["idle_duty"] / span))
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
    mass = float(model.body_mass.numpy().sum())
    hover_thrust = mass * float(gravity) / len(declared)
    velocities: dict[int, float] = {}
    for rotor in declared:
        ct = float(rotor.propeller["ct"])
        if ct <= 0.0:
            raise ValueError(f"{rotor.body}: propeller ct must be positive, got {ct}")
        dof, _coord, _body, _base = rotor_of(model, rotor.body)
        velocities[dof] = float(np.sqrt(hover_thrust / ct) / RPM_PER_RADS)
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
