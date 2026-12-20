"""Author the openly licensed generic quadrotor ``quad`` Universal Scene Description (USD) asset.

Generates ``quad.usdz`` purely from USD geometric primitives (body, landing skids, four diagonal arms,
four motor housings, and four spinning rotors) with round-number inertia, propulsion, and sensor
parameters of its own. Declares PX4 as controller (``NexusPx4API_1``) and PX4 Software In The Loop (SITL)
with the stock ``iris`` airframe (``10016_none_iris``) and symmetric rotor positions.

    uv run python scripts/assets/author_quad_vehicle.py assets/local/quad.usdz
    uv run python scripts/assets/prepare_asset_upload.py --vehicle assets/local/quad.usdz --rotate-x 180
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = "/quad"
BODY_PATH = f"{ROOT}/Geometry/body_frd"

# Round-number generic quadrotor flight model (Forward Right Down (FRD) body frame, +X forward, +Y right, +Z down).
BODY_MASS = 1.20  # kg (total mass with 4 x 0.05 kg rotors = 1.40 kg)
BODY_INERTIA = (0.015, 0.015, 0.025)  # kg*m^2 diagonal inertia
ROTOR_MASS = 0.05  # kg per rotor assembly
ROTOR_INERTIA = (2.0e-5, 2.0e-5, 3.0e-5)  # kg*m^2 per rotor

ARM_XY = 0.20  # m: symmetric X layout at (+/-0.20, +/-0.20), 0.283 m arm length
ROTOR_Z = -0.04  # m in FRD (4 cm toward body -Z from center)
PROP_RADIUS = 0.12  # m (~9.5 inch propeller)

# 4S brushless drive + propeller round numbers: ~2.2 thrust-to-weight ratio at full command, ~0.5 hover.
ESC_ATTRS = {"nexus:idleDuty": 0.05, "nexus:maxDuty": 1.0, "nexus:busVoltage": 16.0}
MOTOR_ATTRS = {"nexus:kv": 900.0, "nexus:resistance": 0.15, "nexus:currentLimit": 40.0}
PROPELLER_ATTRS = {"nexus:ct": 8.0e-8, "nexus:cd": 0.05, "nexus:aeroH": 0.0, "nexus:aeroHforce": 0.0}

# Stock PX4 Quadrotor X channel order (matching 10016_none_iris):
#   ch 0: Front-Right (+X, +Y), counterclockwise (KM = +0.05 -> rotor +Z flipped to body -Z)
#   ch 1: Back-Left   (-X, -Y), counterclockwise (KM = +0.05 -> rotor +Z flipped to body -Z)
#   ch 2: Front-Left  (+X, -Y), clockwise (KM = -0.05 -> rotor +Z aligned with body +Z)
#   ch 3: Back-Right  (-X, +Y), clockwise (KM = -0.05 -> rotor +Z aligned with body +Z)
ROTORS = (
    ("rotor_0", 0, (ARM_XY, ARM_XY, ROTOR_Z), True),
    ("rotor_1", 1, (-ARM_XY, -ARM_XY, ROTOR_Z), True),
    ("rotor_2", 2, (ARM_XY, -ARM_XY, ROTOR_Z), False),
    ("rotor_3", 3, (-ARM_XY, ARM_XY, ROTOR_Z), False),
)

PX4_AIRFRAME = "iris"
PX4_PARAMS = [
    f"CA_ROTOR0_PX={ARM_XY:.2f}",
    f"CA_ROTOR0_PY={ARM_XY:.2f}",
    "CA_ROTOR0_KM=0.05",
    f"CA_ROTOR1_PX={-ARM_XY:.2f}",
    f"CA_ROTOR1_PY={-ARM_XY:.2f}",
    "CA_ROTOR1_KM=0.05",
    f"CA_ROTOR2_PX={ARM_XY:.2f}",
    f"CA_ROTOR2_PY={-ARM_XY:.2f}",
    "CA_ROTOR2_KM=-0.05",
    f"CA_ROTOR3_PX={-ARM_XY:.2f}",
    f"CA_ROTOR3_PY={ARM_XY:.2f}",
    "CA_ROTOR3_KM=-0.05",
    "EKF2_MAG_TYPE=6",
]


def _make_material(
    stage, name: str, color: tuple[float, float, float], *, metallic: float = 0.1, roughness: float = 0.5
):
    """Create a UsdPreviewSurface material whose interface inputs Blender and USD viewers both read."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, f"{ROOT}/Materials/{name}")
    c_in = mat.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    c_in.Set(Gf.Vec3f(*color))
    m_in = mat.CreateInput("metallic", Sdf.ValueTypeNames.Float)
    m_in.Set(float(metallic))
    r_in = mat.CreateInput("roughness", Sdf.ValueTypeNames.Float)
    r_in.Set(float(roughness))

    shader = UsdShade.Shader.Define(stage, f"{ROOT}/Materials/{name}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(c_in)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(m_in)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r_in)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _bind_visual(gprim, material, color: tuple[float, float, float]) -> None:
    """Bind material and displayColor so both Newton/Rerun and glTF previews render consistent colors."""
    from pxr import Gf, UsdShade

    gprim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdShade.MaterialBindingAPI.Apply(gprim.GetPrim()).Bind(material)


def _add_box(
    stage,
    path: str,
    dims: tuple[float, float, float],
    pos,
    material,
    color,
    *,
    rot_x_deg: float = 0.0,
    rot_z_deg: float = 0.0,
    collide: bool = False,
):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_x_deg:
        cube.AddRotateXOp().Set(float(rot_x_deg))
    if rot_z_deg:
        cube.AddRotateZOp().Set(float(rot_z_deg))
    cube.AddScaleOp().Set(Gf.Vec3f(*dims))
    _bind_visual(cube, material, color)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _add_cylinder(
    stage,
    path: str,
    radius: float,
    height: float,
    pos,
    material,
    color,
    *,
    rot_x_deg: float = 0.0,
    collide: bool = False,
):
    from pxr import Gf, UsdGeom, UsdPhysics

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.GetRadiusAttr().Set(float(radius))
    cyl.GetHeightAttr().Set(float(height))
    cyl.GetAxisAttr().Set("Z")
    cyl.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_x_deg:
        cyl.AddRotateXOp().Set(float(rot_x_deg))
    _bind_visual(cyl, material, color)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def _add_sensor_site(stage, name: str, schema: str, attrs: dict) -> None:
    from pxr import UsdGeom

    sphere = UsdGeom.Sphere.Define(stage, f"{BODY_PATH}/{name}")
    sphere.GetRadiusAttr().Set(0.01)
    prim = sphere.GetPrim()
    prim.AddAppliedSchema(schema)
    prim.AddAppliedSchema("NexusSensorRoleAPI")
    prim.AddAppliedSchema("NewtonSiteAPI")
    for attr_name, (val_type, val) in attrs.items():
        prim.CreateAttribute(attr_name, val_type).Set(val)


def author(out_path: str | Path) -> str:
    """Author ``quad.usdz`` at ``out_path`` from USD geometric primitives and return its path."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

    out = Path(out_path)
    if out.suffix not in (".usdz", ".usda", ".usdc"):
        raise ValueError(f"output must end in .usdz, .usda, or .usdc, got {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        if out.suffix != ".usdz":
            out.unlink(missing_ok=True)
        usd_file = str(out) if out.suffix != ".usdz" else str(Path(tmpdir) / "quad.usdc")
        stage = Usd.Stage.CreateNew(usd_file)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        root = UsdGeom.Xform.Define(stage, ROOT).GetPrim()
        stage.SetDefaultPrim(root)
        UsdGeom.Scope.Define(stage, f"{ROOT}/Materials")
        UsdGeom.Scope.Define(stage, f"{ROOT}/Geometry")
        UsdGeom.Scope.Define(stage, f"{ROOT}/Physics")

        # Materials
        c_body = (0.16, 0.18, 0.21)
        c_front = (0.90, 0.36, 0.12)  # orange front arms mark +X forward
        c_rear = (0.34, 0.38, 0.42)
        c_motor = (0.22, 0.24, 0.28)
        c_prop_ccw = (0.12, 0.14, 0.16)
        c_prop_cw = (0.20, 0.22, 0.26)
        m_body = _make_material(stage, "Body", c_body, metallic=0.15, roughness=0.55)
        m_front = _make_material(stage, "FrontArm", c_front, metallic=0.1, roughness=0.45)
        m_rear = _make_material(stage, "RearArm", c_rear, metallic=0.2, roughness=0.5)
        m_motor = _make_material(stage, "Motor", c_motor, metallic=0.6, roughness=0.35)
        m_prop_ccw = _make_material(stage, "PropCcw", c_prop_ccw, metallic=0.1, roughness=0.4)
        m_prop_cw = _make_material(stage, "PropCw", c_prop_cw, metallic=0.1, roughness=0.4)

        # Airframe rigid body (FRD: +X forward, +Y right, +Z down)
        body = UsdGeom.Xform.Define(stage, BODY_PATH).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.ArticulationRootAPI.Apply(body)
        body.AddAppliedSchema("NewtonArticulationRootAPI")
        mass_api = UsdPhysics.MassAPI.Apply(body)
        mass_api.GetMassAttr().Set(BODY_MASS)
        mass_api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*BODY_INERTIA))

        # Center hub + battery pack + landing skids (collision on chassis & skids for clean ground settle)
        _add_box(stage, f"{BODY_PATH}/chassis", (0.16, 0.12, 0.045), (0.0, 0.0, 0.0), m_body, c_body, collide=True)
        _add_box(stage, f"{BODY_PATH}/nose_marker", (0.025, 0.05, 0.02), (0.085, 0.0, -0.005), m_front, c_front)
        for side, y_skid in (("left", -0.085), ("right", 0.085)):
            _add_box(
                stage,
                f"{BODY_PATH}/skid_{side}",
                (0.20, 0.014, 0.014),
                (0.0, y_skid, 0.085),
                m_rear,
                c_rear,
                collide=True,
            )
            # Splay struts from inside the chassis underside (|y|=0.048, z=0.018) into the skid center (|y|=0.085, z=0.085).
            sign = 1.0 if y_skid > 0.0 else -1.0
            dy, dz = abs(y_skid) - 0.048, 0.085 - 0.018
            strut_len = math.hypot(dy, dz) + 0.002
            strut_tilt = -sign * math.degrees(math.atan2(dy, dz))
            for end, x_strut in (("front", 0.055), ("rear", -0.055)):
                _add_box(
                    stage,
                    f"{BODY_PATH}/strut_{side}_{end}",
                    (0.012, 0.012, strut_len),
                    (x_strut, sign * 0.0665, 0.0515),
                    m_rear,
                    c_rear,
                    rot_x_deg=strut_tilt,
                )

        # Fixed root joint matching VehicleUsd / Isaac Lab articulated vehicle convention
        root_joint = UsdPhysics.FixedJoint.Define(stage, f"{ROOT}/Physics/root_joint")
        root_joint.CreateBody0Rel().SetTargets([ROOT])
        root_joint.CreateBody1Rel().SetTargets([BODY_PATH])
        root_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        root_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

        # Arms, motors, and spinning rotor rigid bodies
        arm_len = math.hypot(ARM_XY, ARM_XY)
        for name, channel, (rx, ry, rz), ccw in ROTORS:
            is_front = rx > 0.0
            arm_mat, arm_col = (m_front, c_front) if is_front else (m_rear, c_rear)
            angle_deg = math.degrees(math.atan2(ry, rx))
            _add_box(
                stage,
                f"{BODY_PATH}/arm_{channel}",
                (arm_len, 0.020, 0.014),
                (0.5 * rx, 0.5 * ry, -0.005),
                arm_mat,
                arm_col,
                rot_z_deg=angle_deg,
            )
            _add_cylinder(stage, f"{BODY_PATH}/motor_{channel}", 0.018, 0.028, (rx, ry, -0.020), m_motor, c_motor)

            rotor_path = f"{BODY_PATH}/{name}"
            rotor_xf = UsdGeom.Xform.Define(stage, rotor_path)
            rotor_xf.AddTranslateOp().Set(Gf.Vec3d(rx, ry, rz))
            if ccw:
                rotor_xf.AddRotateXOp().Set(180.0)
            rotor_prim = rotor_xf.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(rotor_prim)
            rmass = UsdPhysics.MassAPI.Apply(rotor_prim)
            rmass.GetMassAttr().Set(ROTOR_MASS)
            rmass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*ROTOR_INERTIA))

            prop_mat, prop_col = (m_prop_ccw, c_prop_ccw) if ccw else (m_prop_cw, c_prop_cw)
            _add_cylinder(stage, f"{rotor_path}/hub", 0.012, 0.010, (0.0, 0.0, 0.0), m_motor, c_motor)
            _add_box(
                stage,
                f"{rotor_path}/blade",
                (2.0 * PROP_RADIUS, 0.024, 0.004),
                (0.0, 0.0, 0.0),
                prop_mat,
                prop_col,
            )

            # Propulsion schemas on rotor body
            for schema in (
                "NexusPropellerAPI",
                "NexusForceRoleAPI",
                "NexusEscAPI",
                "NexusCommandRoleAPI",
                "NexusMotorAPI",
                "NexusActuatorRoleAPI",
            ):
                rotor_prim.AddAppliedSchema(schema)
            rotor_prim.CreateAttribute("nexus:channel", Sdf.ValueTypeNames.Int).Set(channel)
            for attr_name, val in (*ESC_ATTRS.items(), *MOTOR_ATTRS.items(), *PROPELLER_ATTRS.items()):
                rotor_prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float).Set(float(val))

            joint = UsdPhysics.RevoluteJoint.Define(stage, f"{ROOT}/Physics/{name}_joint")
            joint.CreateAxisAttr().Set("Z")
            joint.CreateBody0Rel().SetTargets([BODY_PATH])
            joint.CreateBody1Rel().SetTargets([rotor_path])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(rx, ry, rz))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.0, 1.0, 0.0, 0.0) if ccw else Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        # Analytic sensors at body origin (round noise & rate values)
        _add_sensor_site(
            stage,
            "Imu",
            "NexusImuAPI",
            {
                "nexus:rate": (Sdf.ValueTypeNames.Float, 250.0),
                "nexus:accNoise": (Sdf.ValueTypeNames.Float, 0.02),
                "nexus:accRange": (Sdf.ValueTypeNames.Float, 16.0),
                "nexus:gyroNoise": (Sdf.ValueTypeNames.Float, 0.02),
            },
        )
        _add_sensor_site(
            stage,
            "Mag",
            "NexusMagAPI",
            {
                "nexus:rate": (Sdf.ValueTypeNames.Float, 100.0),
                "nexus:noise": (Sdf.ValueTypeNames.Float3, Gf.Vec3f(0.003, 0.003, 0.003)),
                "nexus:offset": (Sdf.ValueTypeNames.Float3, Gf.Vec3f(0.0, 0.0, 0.0)),
            },
        )
        _add_sensor_site(
            stage,
            "Baro",
            "NexusBaroAPI",
            {
                "nexus:rate": (Sdf.ValueTypeNames.Float, 50.0),
                "nexus:noise": (Sdf.ValueTypeNames.Float, 0.02),
            },
        )
        _add_sensor_site(
            stage,
            "Gps",
            "NexusGpsAPI",
            {
                "nexus:rate": (Sdf.ValueTypeNames.Float, 30.0),
                "nexus:fixType": (Sdf.ValueTypeNames.Int, 3),
            },
        )

        # PX4 controller and Software In The Loop (SITL) peer declarations
        ctrl = UsdGeom.Scope.Define(stage, f"{ROOT}/Controller").GetPrim()
        ctrl.AddAppliedSchema("NexusPx4API_1")
        ctrl.AddAppliedSchema("NexusControllerRoleAPI")

        sitl = UsdGeom.Scope.Define(stage, f"{ROOT}/Px4Sitl").GetPrim()
        sitl.AddAppliedSchema("NexusPx4SitlAPI")
        sitl.CreateAttribute("nexus:airframe", Sdf.ValueTypeNames.String).Set(PX4_AIRFRAME)
        sitl.CreateAttribute("nexus:params", Sdf.ValueTypeNames.StringArray).Set(PX4_PARAMS)

        stage.GetRootLayer().Save()
        if out.suffix == ".usdz":
            if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(usd_file), str(out)):
                raise RuntimeError(f"usdz packaging failed for {usd_file}")
    return str(out)


if __name__ == "__main__":
    print(author(sys.argv[1] if len(sys.argv) > 1 else "assets/local/quad.usdz"))
