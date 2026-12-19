from dataclasses import dataclass
from pathlib import Path
from typing import Any

import newton
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.usd.reader import StageData, read_declarations, read_stage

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


class VehicleUsd:
    """The vehicle from its **USD** asset: the unified vehicle definition, as physics loads it.

    The resolved, content-addressed and sha-verified USD path arrives as ``cfg['usd_path']``. In
    production that path comes from :mod:`nexus_uav._src.config`'s resolver, so the *same* USD asset serves
    every consumer: the standalone runtime, here, via ``ModelBuilder.add_usd``; the in-process render
    stage for RTX sensors; and the Isaac **Lab** RL app, ``nexus-rl``, via ``UsdFileCfg``. ``add_usd`` reads
    geometry, mass, inertia and joints natively.

    USD support needs ``usd-core`` to parse and ``newton-usd-schemas`` for the schema resolvers: newton's
    ``importers`` deps *minus* the open3d remesh and convex-decomp stack the lean runtime skips, see the
    pyproject. Each rotor declares its ESC, its motor and its propeller with the ``NexusEscAPI``,
    ``NexusMotorAPI`` and ``NexusPropellerAPI`` schemas on its rigid body, which :func:`rotors` reads at build
    time; the registry builds each as a component.

    Start pose: ``cfg['spawn_pos']``; the default is support-height placement, where the lowest point
    of the USD bounds, in the start attitude, lands 1 cm off the ground, so no more 2 m settle drop.
    Orientation is the FRD→world ``init_att``, 180° about X: the vehicle body's authored frame is
    **Forward-Right-Down (FRD)**, rotors on body −Z, so a 180° X rotation lands it **upright**, rotors
    up, in Newton's Z-up world *and* makes the Inertial Measurement Unit (IMU) and mag read the FRD
    frame PX4 Hardware In The Loop (HIL) expects. Placing it at identity instead leaves the FRD body
    **inverted**, rotors down: the vehicle reads an upside-down attitude, ``zacc ≈ +9.81``, and PX4
    refuses to arm and reports "Attitude failure (roll)" as the reason. Override with
    ``cfg['spawn_att']``, a wp.quat, if a future USD's authored frame differs.
    """

    def __init__(self, cfg: dict, *, stage: Any = None, stage_data: StageData | None = None):
        self.cfg = cfg
        self.stage = stage_data.stage if (stage is None and stage_data is not None) else stage
        self.stage_data = stage_data
        self._rotors_cache: list[Rotor] | None = None

    def rotors(self) -> list[Rotor]:
        """The rotors the USD declares, in channel order; see :func:`rotors`."""
        if self._rotors_cache is not None and self.stage_data is not None:
            return list(self._rotors_cache)
        source = (
            self.stage_data
            if self.stage_data is not None
            else (self.stage if self.stage is not None else self.cfg["usd_path"])
        )
        found = rotors(source)
        if self.stage_data is not None:
            self._rotors_cache = list(found)
        return found

    @staticmethod
    def _ground_spawn(usd_path, att, *, stage: Any = None) -> tuple:
        """Support-height placement: place the base so the model's lowest point, its USD bounds
        rotated into the start attitude, touches the ground plane. This is the conventional
        floating-base placement, a bounds-based snap to ground, for any vehicle USD. Replaces the old
        fixed 2 m drop; the contact settle then only seats the feet instead of breaking a fall.
        """
        from pxr import Gf, Usd, UsdGeom

        try:
            opened = stage if stage is not None else Usd.Stage.Open(str(usd_path))
            root = opened.GetDefaultPrim() or opened.GetPseudoRoot()
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            rng = cache.ComputeWorldBound(root).ComputeAlignedRange()
            if rng.IsEmpty():  # no boundable prim of a rendered purpose: as unreadable bounds
                return (0.0, 0.0, 2.0)
            lo, hi = rng.GetMin(), rng.GetMax()
            rot = Gf.Rotation(Gf.Quatd(float(att[3]), float(att[0]), float(att[1]), float(att[2])))
            min_z = min(
                rot.TransformDir(Gf.Vec3d(x, y, z))[2]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            )
            return (0.0, 0.0, -min_z + 0.01)  # lowest point 1 cm off the ground; settle seats contact
        except Exception:
            return (0.0, 0.0, 2.0)  # unreadable bounds: the old conservative drop

    def spawn_pose(self):
        """The resolved start pose, position and attitude: *the* one source of the placement. :meth:`build`
        consumes it. The default
        attitude is the FRD flip; the default position is support-height placement, :meth:`_ground_spawn`.
        """
        usd_path = self.cfg.get("usd_path")
        if self.stage is None:
            if not usd_path:
                raise FileNotFoundError("VehicleUsd requires cfg['usd_path'] (a resolved local USD path)")
            if not Path(usd_path).exists():
                raise FileNotFoundError(f"USD asset not found: {usd_path}")
        # FRD body → Newton Z-up world: rotors up plus the FRD sensor frame. See the class docstring.
        att = self.cfg.get("spawn_att", wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi))
        pos = self.cfg.get("spawn_pos") or self._ground_spawn(usd_path, att, stage=self.stage)
        return pos, att

    def build(self, builder: newton.ModelBuilder) -> None:
        pos, att = self.spawn_pose()
        usd_path = self.cfg.get("usd_path")
        source = self.stage if self.stage is not None else str(usd_path)
        xform = wp.transform(wp.vec3(*pos), att)

        n0 = builder.joint_count
        builder.add_usd(source, xform=xform, floating=True)

        # Guard: a free-flying drone needs a free base joint. `floating=True` only adds one for a
        # root body that isn't already joint-connected to the world, so a USD that authors a fixed
        # world->base joint, a common "fix base link" export, silently yields a vehicle with zero
        # degrees of freedom, pinned to the ground. Fail loudly instead of shipping a dead sim.
        added = [int(t) for t in builder.joint_type[n0:]]
        if int(newton.JointType.FREE) not in added:
            raise ValueError(
                f"USD {usd_path!r} did not yield a floating base: no FREE base joint was created "
                f"(joint types added: {added}). The vehicle would be pinned to the world and cannot "
                f"fly. Re-export the USD with a free/floating base (no fixed world->base joint)."
            )

    def model_debug_print(self, model: newton.Model) -> None:
        for i, key in enumerate(model.body_label):
            mass = model.body_mass.numpy()[i]
            inertia = model.body_inertia.numpy()[i]
            logger.debug(f"Body {i} ({key}): mass = {mass}, inertia =\n{inertia}")
