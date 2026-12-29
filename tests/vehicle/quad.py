"""The fixture quad the tests of the rotor chain share, and the helpers that fly it.

A quad authored per test: four rotor bodies on revolute joints under one airframe, each body carrying the
propeller's schema, the ESC's with its duty map and bus and the motor's with its constants, so a rotor's no-load
speed at full command is ``busVoltage·maxDuty / Ke``, 402 rad/s. With ``motor="newton"`` a ``NewtonActuator``
prim with Newton's velocity servo and DC motor clamp drives each joint instead, the shape the run refuses. A
test flies it on the Warp CPU backend around a stand-in controller that sends one fixed command every tick.
"""

import math

import numpy as np
import pytest
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from nexus_uav._src.api.sim import Sim
from nexus_uav._src.build.assembly import build_loop
from nexus_uav._src.physics.vehicle import VehicleUsd
from tests.usd.sensor_vehicle import HostController, scenario

ROOT = "/Vehicle"
ARM = 0.2  # rotor offset from the airframe's center on each axis [m]
LIFT_CT = 4e-7  # N/rpm²: four rotors at full command make about twice the 1.08 kg vehicle's weight
WEAK_CT = 1e-7  # N/rpm²: four rotors at full command make about half its weight
FLIGHT_STEPS = 125  # 0.5 s at the default 4 ms tick
PROPELLER = {"nexus:cd": 0.05, "nexus:aeroH": 0.0, "nexus:aeroHforce": 0.0}
# The ESC's duty map and bus, and the motor's constants, as the sheets give them: the no-load speed at full
# command is then 402 rad/s, and the torque falls with speed at kd = Ke²/R = 0.0127 N·m·s, so a rotor of 1e-4
# kg·m² lags by 8 ms, two ticks, which the solver's explicit step holds without overshoot.
ESC = {"nexus:idleDuty": 0.1, "nexus:maxDuty": 1.0, "nexus:busVoltage": 24.0}
MOTOR = {"nexus:kv": 160.0, "nexus:resistance": 0.28, "nexus:currentLimit": 130.0}
GIMBAL_JOINT = f"{ROOT}/gimbal_joint"  # the fifth revolute joint, with `gimbal` or `servo`
# The camera gimbal, with `camera`: a pan joint about z, a roll joint about x and a tilt joint about y, in that
# order from the airframe, through one point under it, and the camera's body behind the tilt joint.
CAMERA = f"{ROOT}/camera"
CAMERA_JOINTS = (f"{ROOT}/pan_joint", f"{ROOT}/roll_joint", f"{ROOT}/tilt_joint")
AUTOPILOT = f"{ROOT}/Autopilot"  # the first controller's `Scope`, which flies the rotors
GIMBAL_CONTROLLER = f"{ROOT}/GimbalController"  # the gimbal's controller's `Scope`
# Each gimbal joint's motor: 0.1 N·m at a command of 1.
CAMERA_MOTOR = {"nexus:torqueConstant": 0.05, "nexus:currentLimit": 2.0}
# The gimbal's law, tuned on this fixture at the 4 ms tick: the rate and integral gains are the pan, the roll and
# the tilt motor's.
GIMBAL_GAINS = {
    "nexus:attitudeGain": (Sdf.ValueTypeNames.Float, 40.0),
    "nexus:rateLimit": (Sdf.ValueTypeNames.Float, 2.5),
    "nexus:rateGain": (Sdf.ValueTypeNames.Float3, Gf.Vec3f(1.2, 1.0, 1.0)),
    "nexus:integralGain": (Sdf.ValueTypeNames.Float3, Gf.Vec3f(30.0, 30.0, 30.0)),
}


def author(
    path,
    *,
    ct=LIFT_CT,
    propeller=True,
    odd_ct=None,
    legacy_attr=False,
    pod=False,
    gimbal=False,
    reparent=False,
    servo=False,
    channels=(0, 1, 2, 3),
    motor="nexus",
    no_motor_schema=None,
    newton_motor=None,
    zero=None,
    motor_first=False,
    esc=None,
    motor_attrs=None,
    propeller_attrs=None,
    camera=False,
    prismatic=None,
    diagonal=False,
):
    """A quad whose rotor bodies each declare the propeller's, the ESC's and the motor's schema.

    Args:
        path: Where to write the vehicle.
        ct: The thrust coefficient every rotor declares.
        propeller: Whether the rotor bodies apply the propeller schema.
        odd_ct: A thrust coefficient rotor 2 declares instead of `ct`.
        legacy_attr: Also author `propeller:ct` on rotor 0's joint.
        pod: Add a fifth body on a fixed joint that applies the propeller schema.
        gimbal: Add a fifth body on a revolute joint that applies no propeller schema.
        reparent: Hang rotor 3's joint off rotor 0's body instead of the airframe.
        servo: Add the gimbal joint and a `NewtonActuator` position servo prim on it, the one way Newton drives a
            joint, which the build refuses.
        channels: The controls channel each rotor's ESC declares, `NexusEscAPI` on the rotor's body, in
            rotor order; `None` declares no ESC.
        motor: `"nexus"` declares the motor with `NexusMotorAPI` on the rotor's body, its ESC's duty map and bus
            beside it, and no actuator prim; `"newton"` drives each rotor joint with a `NewtonActuator` prim.
        no_motor_schema: With `motor="nexus"`, the index of a rotor whose body applies no `NexusMotorAPI`.
        newton_motor: With `motor="nexus"`, the index of a rotor whose joint keeps a `NewtonActuator` prim too.
        zero: With `motor="nexus"`, `(index, attribute)`: the rotor whose ESC's or motor's attribute the fixture authors as 0.
        motor_first: Apply the motor's schema before the ESC's on each rotor body, the reverse of the usual order.
        esc: Values of the ESC's attributes that replace the fixture's on every rotor, by attribute name.
        motor_attrs: Extra or replacement `NexusMotorAPI` attribute values on every rotor, by attribute name.
        propeller_attrs: Extra or replacement `NexusPropellerAPI` attribute values on every rotor, by attribute name.
        camera: Add the camera gimbal under the airframe: two links and the camera's body on the three revolute
            joints of `CAMERA_JOINTS`. The camera weighs 0.1 kg, and its center of mass sits 2 cm off each joint's
            axis.
        prismatic: With `camera`, the index of the gimbal joint to author as prismatic, not revolute.
        diagonal: The rotors on one diagonal turn the same way, as a real quad's do, so unequal commands on the
            two diagonals turn the airframe's heading and tip nothing, and unequal commands front and back tip it
            and turn nothing. Without it, rotors 1 and 3 turn against rotors 0 and 2.
    """
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    body = UsdGeom.Cube.Define(stage, f"{ROOT}/body")
    body.GetSizeAttr().Set(0.2)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).GetMassAttr().Set(1.0)
    imu = UsdGeom.Xform.Define(stage, f"{ROOT}/body/Imu").GetPrim()
    imu.CreateAttribute("sensor:type", Sdf.ValueTypeNames.Token, custom=True).Set("imu")

    def child_body(name, offset, flipped=False, mass=0.02, inertia=(5e-5, 5e-5, 1e-4), com=None):
        prim = UsdGeom.Cylinder.Define(stage, f"{ROOT}/{name}")
        prim.GetRadiusAttr().Set(0.1)
        prim.GetHeightAttr().Set(0.01)
        prim.AddTranslateOp().Set(Gf.Vec3d(*offset))
        if flipped:  # the spin axis points the other way: the rotor turns the other way for the same command
            prim.AddRotateXOp().Set(180.0)
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        api = UsdPhysics.MassAPI.Apply(prim.GetPrim())
        api.GetMassAttr().Set(mass)
        api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*inertia))
        if com is not None:
            api.GetCenterOfMassAttr().Set(Gf.Vec3f(*com))
        return prim

    def revolute(name, parent, child, offset, flipped=False, axis="Z", kind=UsdPhysics.RevoluteJoint):
        joint = kind.Define(stage, f"{ROOT}/{name}")
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([child])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*offset))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        if flipped:
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.0, 1.0, 0.0, 0.0))
        joint.CreateAxisAttr().Set(axis)
        return joint.GetPrim()

    def apply_propeller(prim, rotor_ct):
        prim.AddAppliedSchema("NexusPropellerAPI")
        prim.CreateAttribute("nexus:ct", Sdf.ValueTypeNames.Float).Set(rotor_ct)
        for name, value in {**PROPELLER, **(propeller_attrs or {})}.items():
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)

    for i, (x, y) in enumerate([(ARM, ARM), (-ARM, -ARM), (ARM, -ARM), (-ARM, ARM)]):
        offset = (x, y, -0.12)  # rotors on the airframe's -z, up once the run spawns it upright
        flipped = i >= 2 if diagonal else bool(i % 2)
        rotor = child_body(f"rotor_{i}", offset, flipped)
        parent = f"{ROOT}/rotor_0" if reparent and i == 3 else f"{ROOT}/body"
        joint = revolute(f"rotor_{i}_joint", parent, rotor.GetPath(), offset, flipped)
        if legacy_attr and i == 0:
            joint.CreateAttribute("propeller:ct", Sdf.ValueTypeNames.Float, custom=True).Set(ct)
        if motor == "newton" or i == newton_motor:
            prim = stage.DefinePrim(f"{ROOT}/rotor_{i}_motor", "NewtonActuator")
            prim.CreateRelationship("newton:targets").SetTargets([joint.GetPath()])
            prim.ApplyAPI("NewtonPIDControlAPI")
            prim.ApplyAPI("NewtonDCMotorClampingAPI")
            prim.GetAttribute("newton:kd").Set(0.025)
            prim.GetAttribute("newton:saturationEffort").Set(8.0)
            prim.GetAttribute("newton:maxMotorEffort").Set(8.0)
            prim.GetAttribute("newton:velocityLimit").Set(398.0)
        if propeller:
            apply_propeller(rotor.GetPrim(), odd_ct if odd_ct is not None and i == 2 else ct)
        if motor == "nexus" and motor_first and i != no_motor_schema:
            rotor.GetPrim().AddAppliedSchema("NexusMotorAPI")
        if channels is not None:
            rotor.GetPrim().AddAppliedSchema("NexusEscAPI")
            rotor.GetPrim().CreateAttribute("nexus:channel", Sdf.ValueTypeNames.Int).Set(int(channels[i]))
        if motor == "nexus":
            values = {**ESC, **(esc or {})} if channels is not None else {}
            if i != no_motor_schema:
                if not motor_first:
                    rotor.GetPrim().AddAppliedSchema("NexusMotorAPI")
                values.update({**MOTOR, **(motor_attrs or {})})
            if zero is not None and zero[0] == i:
                values[zero[1]] = 0.0
            for name, value in values.items():
                kind = Sdf.ValueTypeNames.String if isinstance(value, str) else Sdf.ValueTypeNames.Float
                rotor.GetPrim().CreateAttribute(name, kind).Set(value)
    if gimbal or servo:
        offset = (0.0, 0.0, 0.12)
        mount = child_body("gimbal", offset)
        joint = revolute("gimbal_joint", f"{ROOT}/body", mount.GetPath(), offset)
    if servo:
        motor = stage.DefinePrim(f"{ROOT}/gimbal_motor", "NewtonActuator")
        motor.CreateRelationship("newton:targets").SetTargets([joint.GetPath()])
        motor.ApplyAPI("NewtonPDControlAPI")  # critically damped at the 4 ms tick for the body's 1e-4 kg·m²
        motor.GetAttribute("newton:kp").Set(0.5)
        motor.GetAttribute("newton:kd").Set(0.01)
    if camera:
        under = (0.0, 0.0, 0.12)  # under the airframe, whose +z points down
        parent, offset = f"{ROOT}/body", under
        for i, (joint_path, axis) in enumerate(zip(CAMERA_JOINTS, "ZXY", strict=True)):
            if i == 2:  # 2 cm off each joint's axis: 1.414 cm along each
                link = child_body("camera", under, mass=0.1, inertia=(1e-3, 1e-3, 1e-3), com=(0.01414,) * 3)
            else:
                link = child_body(f"gimbal_link_{i}", under, inertia=(5e-5, 5e-5, 5e-5))
            kind = UsdPhysics.PrismaticJoint if i == prismatic else UsdPhysics.RevoluteJoint
            revolute(joint_path.rsplit("/", 1)[-1], parent, link.GetPath(), offset, axis=axis, kind=kind)
            parent, offset = link.GetPath(), (0.0, 0.0, 0.0)
    if pod:
        offset = (0.0, 0.0, -0.12)
        fixed = UsdPhysics.FixedJoint.Define(stage, f"{ROOT}/pod_joint")
        fixed.CreateBody0Rel().SetTargets([f"{ROOT}/body"])
        fixed.CreateBody1Rel().SetTargets([child_body("pod", offset).GetPath()])
        fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*offset))
        fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        apply_propeller(stage.GetPrimAtPath(f"{ROOT}/pod"), ct)
    stage.GetRootLayer().Save()
    return path


def declare_gimbal(path, *, camera=CAMERA, joints=CAMERA_JOINTS, motors=True, controller=True, gains=None):
    """Declare on the quad at `path`, authored with `camera`, its two controllers and the gimbal's motors.

    `NexusPx4API_1` sits on the `Scope` `Autopilot`, for a run that maps it to a stand-in, and each rotor's ESC
    reads its controls. With `controller`, `NexusGimbalControllerAPI` sits on the `Scope` `GimbalController` with
    the gains `GIMBAL_GAINS`, or `gains` in their place, its `nexus:inputs:camera` targets `camera`, none for
    `None`, and its `nexus:inputs:joints` targets `joints` in order. With `motors` too, each joint of
    `CAMERA_JOINTS` applies `NexusTorqueMotorAPI`, on the controls entry of its place in the chain, and reads the
    gimbal controller's controls. Returns the path.
    """
    stage = Usd.Stage.Open(str(path))
    UsdGeom.Scope.Define(stage, AUTOPILOT).GetPrim().AddAppliedSchema("NexusPx4API_1")
    for i in range(4):
        rotor = stage.GetPrimAtPath(f"{ROOT}/rotor_{i}")
        rotor.CreateRelationship("nexus:inputs:controls", custom=False).SetTargets([AUTOPILOT])
    if controller:
        scope = UsdGeom.Scope.Define(stage, GIMBAL_CONTROLLER).GetPrim()
        scope.AddAppliedSchema("NexusGimbalControllerAPI")
        for name, (kind, value) in (gains or GIMBAL_GAINS).items():
            scope.CreateAttribute(name, kind).Set(value)
        if camera is not None:
            scope.CreateRelationship("nexus:inputs:camera", custom=False).SetTargets([camera])
        scope.CreateRelationship("nexus:inputs:joints", custom=False).SetTargets(list(joints))
    if controller and motors:
        for channel, joint_path in enumerate(CAMERA_JOINTS):
            joint = stage.GetPrimAtPath(joint_path)
            joint.AddAppliedSchema("NexusTorqueMotorAPI")
            joint.CreateAttribute("nexus:channel", Sdf.ValueTypeNames.Int).Set(channel)
            for name, value in CAMERA_MOTOR.items():
                joint.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
            joint.CreateRelationship("nexus:inputs:controls", custom=False).SetTargets([GIMBAL_CONTROLLER])
    stage.GetRootLayer().Save()
    return str(path)


class Commands(HostController):
    """Answers the preroll at once and sends the same command every tick: one value per channel."""

    def __init__(self, values=(1.0, 1.0, 1.0, 1.0)):
        self.values = np.asarray(values, dtype=np.float32)
        self.width = len(self.values)  # the controls signal is as wide as the command
        super().__init__()

    def exchange(self, t, timeout=None):
        return self.values.copy()


def build(path, steps=0, controller=None):
    """The run the vehicle at `path` builds, around `controller`, full throttle with no controller."""
    cfg = scenario()
    cfg["physics"]["force_cpu"] = True
    return build_loop(
        "quad", cfg, VehicleUsd({"usd_path": str(path)}), controllers=[controller or Commands()], max_steps=steps
    )


def fly(orch, field="position"):
    """Fly the built run to its end and return the airframe's recorded `field`, one row per tick: its positions
    [m], or its orientations, `(x, y, z, w)`.
    """
    with wp.ScopedDevice("cpu"), Sim._from_loop(orch) as sim:
        sim.run()
        return sim["vehicle/body/body"].history_arrays()[field]


def tilt(orientation) -> float:
    """How far the airframe's axis is off vertical [degrees], from one recorded orientation, `(x, y, z, w)`."""
    x, y = float(orientation[0]), float(orientation[1])
    return math.degrees(math.acos(min(1.0, abs(1.0 - 2.0 * (x * x + y * y)))))


def climb(path, controller=None):
    """How far the airframe rises over the flight [m], at full throttle with no controller."""
    with wp.ScopedDevice("cpu"):
        rows = fly(build(path, FLIGHT_STEPS, controller))
    return float(rows[-1][2] - rows[0][2])


def build_error(path):
    """The message of the error the build of the vehicle at `path` raises."""
    with wp.ScopedDevice("cpu"), pytest.raises(ValueError) as e:
        build(path)
    return str(e.value)
