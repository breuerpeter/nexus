"""Author the conformance fixture: a minimal vehicle Universal Scene Description (USD) file that applies every schema the nexus plugin defines.

Run `uv run python tests/usd/author_conformance.py` to rewrite `conformance.usda` beside this script, or
pass an output path. A test checks that the committed file matches this script's output byte for byte.
"""

import sys
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

import nexus_uav  # noqa: F401  # registers the nexus schema plugin


def author(out: Path) -> None:
    """Write the fixture to `out`: PX4, its Software In The Loop (SITL) peer, the Micro XRCE-DDS agent peer, the companion peer, the serial bridge peer, the app container peer, and the Ouster User Datagram Protocol (UDP) peer each on a scope of its own under the default prim, one body under it with an Inertial Measurement Unit (IMU) on a lever arm and one prim for each other sensor schema, each analytic sensor a sphere of 1 cm, one rotor body with a propeller, an ESC and a motor, one revolute joint with a torque motor, and a gimbal's controller on a scope of its own."""
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    vehicle = UsdGeom.Xform.Define(stage, "/Vehicle")
    stage.SetDefaultPrim(vehicle.GetPrim())
    controller = UsdGeom.Scope.Define(stage, "/Vehicle/Controller").GetPrim()
    controller.ApplyAPI("NexusPx4API_1")
    peer = UsdGeom.Scope.Define(stage, "/Vehicle/Px4Sitl").GetPrim()
    peer.ApplyAPI("NexusPx4SitlAPI")
    peer.GetAttribute("nexus:airframe").Set("astro_max")
    UsdGeom.Scope.Define(stage, "/Vehicle/XrceAgent").GetPrim().ApplyAPI("NexusXrceAgentAPI")
    UsdGeom.Scope.Define(stage, "/Vehicle/Companion").GetPrim().ApplyAPI("NexusCompanionAPI")
    UsdGeom.Scope.Define(stage, "/Vehicle/Radio").GetPrim().ApplyAPI("NexusSerialBridgeAPI")
    UsdGeom.Scope.Define(stage, "/Vehicle/AppContainer").GetPrim().ApplyAPI("NexusAppContainerAPI")
    UsdGeom.Scope.Define(stage, "/Vehicle/OusterUdp").GetPrim().ApplyAPI("NexusOusterUdpAPI")
    body = UsdGeom.Xform.Define(stage, "/Vehicle/body").GetPrim()
    body.ApplyAPI("NexusDragAPI")
    body.GetAttribute("nexus:linearDrag").Set(Gf.Vec3f(0.1, 0.1, 0.2))
    body.GetAttribute("nexus:dragArea").Set(Gf.Vec3f(0.05, 0.05, 0.1))
    imu = UsdGeom.Sphere.Define(stage, "/Vehicle/body/Imu")
    imu.GetRadiusAttr().Set(0.01)
    imu.AddTranslateOp().Set(Gf.Vec3d(0.01, -0.02, 0.03))
    prim = imu.GetPrim()
    prim.ApplyAPI("NexusImuAPI")
    prim.GetAttribute("nexus:accNoise").Set(0.05)
    for name, schema in (("Mag", "NexusMagAPI"), ("Baro", "NexusBaroAPI"), ("Gps", "NexusGpsAPI")):
        sphere = UsdGeom.Sphere.Define(stage, f"/Vehicle/body/{name}")
        sphere.GetRadiusAttr().Set(0.01)
        sphere.GetPrim().ApplyAPI(schema)
    UsdGeom.Camera.Define(stage, "/Vehicle/body/Cam").GetPrim().ApplyAPI("NexusCameraAPI")
    UsdGeom.Camera.Define(stage, "/Vehicle/body/Ir").GetPrim().ApplyAPI("NexusThermalCameraAPI")
    # OpenUSD doesn't know the `OmniLidar` type here, so it can't check the schema against it.
    stage.DefinePrim("/Vehicle/body/Lidar", "OmniLidar").AddAppliedSchema("NexusLidarAPI")
    rotor = UsdGeom.Xform.Define(stage, "/Vehicle/rotor").GetPrim()
    rotor.ApplyAPI("NexusPropellerAPI")
    rotor.GetAttribute("nexus:ct").Set(3.463e-6)
    rotor.ApplyAPI("NexusEscAPI")
    rotor.GetAttribute("nexus:channel").Set(0)
    rotor.GetAttribute("nexus:busVoltage").Set(25.2)
    rotor.ApplyAPI("NexusMotorAPI")
    for name, value in (("nexus:kv", 151.0), ("nexus:resistance", 0.16), ("nexus:currentLimit", 126.0)):
        rotor.GetAttribute(name).Set(value)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Vehicle/joint").GetPrim()
    joint.ApplyAPI("NexusTorqueMotorAPI")
    for name, value in (("nexus:channel", 4), ("nexus:torqueConstant", 0.05), ("nexus:currentLimit", 2.0)):
        joint.GetAttribute(name).Set(value)
    gimbal = UsdGeom.Scope.Define(stage, "/Vehicle/GimbalController").GetPrim()
    gimbal.ApplyAPI("NexusGimbalControllerAPI")
    gimbal.GetAttribute("nexus:attitudeGain").Set(40.0)
    gimbal.GetAttribute("nexus:rateLimit").Set(2.5)
    battery = UsdGeom.Scope.Define(stage, "/Vehicle/Battery").GetPrim()
    battery.ApplyAPI("NexusBatteryAPI")
    battery.GetAttribute("nexus:capacity").Set(10.0)
    battery.GetAttribute("nexus:internalResistance").Set(0.03)
    battery.GetAttribute("nexus:ocvCurve").Set([Gf.Vec2f(0.0, 19.8), Gf.Vec2f(0.5, 22.8), Gf.Vec2f(1.0, 25.2)])
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    author(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("conformance.usda"))
