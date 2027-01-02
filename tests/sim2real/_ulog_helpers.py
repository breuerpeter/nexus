"""Shared synthetic PX4 ULog writers and Universal Scene Description (USD) vehicle fixtures for CPU sim2real tests."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from nexus_uav.sim2real import (
    GRAVITY_M_S2,
    RHO_STD_KG_M3,
    RPM_PER_RAD_S,
    VehicleSpec,
    ned_to_nwu_vec,
    quat_nwu_xyzw_to_ned_wxyz,
)

_ULOG_TYPE_FMT: dict[str, str] = {
    "uint64_t": "Q",
    "int64_t": "q",
    "uint32_t": "I",
    "int32_t": "i",
    "uint16_t": "H",
    "int16_t": "h",
    "uint8_t": "B",
    "int8_t": "b",
    "bool": "?",
    "float": "f",
    "double": "d",
}


def _ulog_msg(kind: bytes, payload: bytes) -> bytes:
    return struct.pack("<HB", len(payload), kind[0]) + payload


def write_synthetic_ulog(
    path: Path,
    *,
    params: dict[str, int | float],
    topics: list[tuple[str, int, list[tuple[str, str, int]], dict[str, np.ndarray]]],
    info: dict[str, str] | None = None,
) -> Path:
    """Write a minimal valid PX4 ULog v1 binary readable by ``pyulog.ULog``."""
    parts: list[bytes] = [b"ULog\x01\x12\x35\x01" + struct.pack("<Q", 0)]
    parts.append(_ulog_msg(b"B", bytes(40)))

    defined: set[str] = set()
    for name, _multi_id, fields, _data in topics:
        if name in defined:
            continue
        defined.add(name)
        field_defs = [f"{ftype}[{cnt}] {fname}" if cnt > 1 else f"{ftype} {fname}" for ftype, fname, cnt in fields]
        parts.append(_ulog_msg(b"F", (f"{name}:" + ";".join(field_defs) + ";").encode("ascii")))

    for key, val in (info or {}).items():
        val_b = val.encode("utf-8")
        key_b = f"char[{len(val_b)}] {key}".encode("ascii")
        parts.append(_ulog_msg(b"I", bytes([len(key_b)]) + key_b + val_b))

    for key, val in params.items():
        if isinstance(val, int) and not isinstance(val, bool):
            key_b = f"int32_t {key}".encode("ascii")
            parts.append(_ulog_msg(b"P", bytes([len(key_b)]) + key_b + struct.pack("<i", val)))
        else:
            key_b = f"float {key}".encode("ascii")
            parts.append(_ulog_msg(b"P", bytes([len(key_b)]) + key_b + struct.pack("<f", float(val))))

    data_records: list[tuple[int, int, bytes]] = []
    for msg_id, (name, multi_id, fields, data) in enumerate(topics):
        sub_payload = struct.pack("<BH", multi_id, msg_id) + name.encode("ascii")
        parts.append(_ulog_msg(b"A", sub_payload))
        pack_fmt = "<" + "".join(_ULOG_TYPE_FMT[ft] * cnt for ft, _, cnt in fields)
        ts_arr = np.asarray(data["timestamp"], dtype=np.uint64)
        n_rows = int(ts_arr.shape[0])
        cols = [np.asarray(data[fname]).reshape(n_rows, 1 if cnt == 1 else cnt) for _ft, fname, cnt in fields]
        for r in range(n_rows):
            vals: list[Any] = []
            for col in cols:
                vals.extend(col[r].tolist())
            data_records.append((int(ts_arr[r]), msg_id, struct.pack(pack_fmt, *vals)))

    data_records.sort(key=lambda item: item[0])
    for _ts, msg_id, row_bytes in data_records:
        parts.append(_ulog_msg(b"D", struct.pack("<H", msg_id) + row_bytes))

    path.write_bytes(b"".join(parts))
    return path


def esc_topic_fields(n_rotors: int = 4) -> list[tuple[str, str, int]]:
    """Return ``esc_status`` ULog field definitions for ``n_rotors`` channels."""
    fields: list[tuple[str, str, int]] = [("uint64_t", "timestamp", 1)]
    for i in range(n_rotors):
        fields.extend(
            [
                ("int32_t", f"esc[{i}].esc_rpm", 1),
                ("float", f"esc[{i}].esc_voltage", 1),
                ("float", f"esc[{i}].esc_current", 1),
            ]
        )
    return fields


def rpy_to_ned_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic yaw-pitch-roll radians to a North East Down (NED) ``[w, x, y, z]`` unit quaternion."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def author_nested_multirotor(
    path: Path,
    *,
    cant_deg: float = 5.0,
    throttle_mode: str = "voltage_compensated",
    bus_voltage: float | tuple[float, ...] = 24.0,
    nominal_voltage: float | tuple[float, ...] = 24.8,
    linear_drag: tuple[float, float, float] = (0.0, 0.0, 1.2),
    drag_area: tuple[float, float, float] = (0.03, 0.03, 0.18),
    aero_h: float | tuple[float, ...] = 0.002,
    aero_hforce: float = 0.0009,
    translational_lift: float = 0.0004,
    axial_inflow: float = 0.0006,
    ct: float | tuple[float, ...] = 1.5e-6,
    kv: float | tuple[float, ...] = 240.0,
    battery_specs: tuple[tuple[str, tuple[int, ...]], ...] = (("Battery1", (0, 2)), ("Battery2", (1, 3))),
    battery_ocv_curve: tuple[tuple[float, float], ...] | None = None,
    imu_position_frd_m: tuple[float, float, float] | None = None,
    base_com_frd_m: tuple[float, float, float] | None = None,
) -> Path:
    """Author a Pure Plant vehicle with a nested prim hierarchy, canted rotors, drag, and dual batteries."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/multirotor").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    UsdGeom.Xform.Define(stage, "/multirotor/Geometry")

    body = UsdGeom.Cube.Define(stage, "/multirotor/Geometry/airframe")
    body.GetSizeAttr().Set(0.25)
    body_prim = body.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body_prim)
    UsdPhysics.CollisionAPI.Apply(body_prim)
    mass_api = UsdPhysics.MassAPI.Apply(body_prim)
    mass_api.GetMassAttr().Set(2.4)
    mass_api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0.04, 0.04, 0.07))
    if base_com_frd_m is not None:
        mass_api.GetCenterOfMassAttr().Set(Gf.Vec3f(*base_com_frd_m))
    body_prim.AddAppliedSchema("NexusDragAPI")
    body_prim.CreateAttribute("nexus:linearDrag", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*linear_drag))
    body_prim.CreateAttribute("nexus:dragArea", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*drag_area))

    if imu_position_frd_m is not None:
        imu_geom = UsdGeom.Sphere.Define(stage, "/multirotor/Geometry/airframe/Imu")
        imu_geom.GetRadiusAttr().Set(0.01)
        imu_geom.AddTranslateOp().Set(Gf.Vec3d(*imu_position_frd_m))
        imu_prim = imu_geom.GetPrim()
        imu_prim.AddAppliedSchema("NexusImuAPI")

    arm = 0.28
    # Four rotors nested directly under /multirotor/Geometry/airframe, canted inward around their tangential axes.
    coords = [(arm, arm), (-arm, arm), (-arm, -arm), (arm, -arm)]
    rotor_paths: list[str] = []
    for idx, (rx, ry) in enumerate(coords):
        rpath = f"/multirotor/Geometry/airframe/rotor_{idx + 1}"
        rotor_paths.append(rpath)
        rprim_geom = UsdGeom.Cylinder.Define(stage, rpath)
        rprim_geom.GetRadiusAttr().Set(0.14)
        rprim_geom.GetHeightAttr().Set(0.01)
        rprim_geom.AddTranslateOp().Set(Gf.Vec3d(rx, ry, -0.08))
        # Tilt rotor Z axis by cant_deg around X (inward cant in YZ plane).
        rot_x = (180.0 - cant_deg) if (idx % 2 == 1) else cant_deg
        rprim_geom.AddRotateXOp().Set(rot_x)
        rprim = rprim_geom.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rprim)
        rm = UsdPhysics.MassAPI.Apply(rprim)
        rm.GetMassAttr().Set(0.15)
        rm.GetDiagonalInertiaAttr().Set(Gf.Vec3f(8e-5, 8e-5, 1.5e-4))

        ct_i = ct[idx] if isinstance(ct, tuple) else ct
        ah_i = aero_h[idx] if isinstance(aero_h, tuple) else aero_h
        kv_i = kv[idx] if isinstance(kv, tuple) else kv

        rprim.AddAppliedSchema("NexusPropellerAPI")
        rprim.CreateAttribute("nexus:ct", Sdf.ValueTypeNames.Float).Set(float(ct_i))
        rprim.CreateAttribute("nexus:cd", Sdf.ValueTypeNames.Float).Set(0.03)
        rprim.CreateAttribute("nexus:aeroH", Sdf.ValueTypeNames.Float).Set(float(ah_i))
        rprim.CreateAttribute("nexus:aeroHforce", Sdf.ValueTypeNames.Float).Set(aero_hforce)
        rprim.CreateAttribute("nexus:translationalLift", Sdf.ValueTypeNames.Float).Set(translational_lift)
        rprim.CreateAttribute("nexus:axialInflow", Sdf.ValueTypeNames.Float).Set(axial_inflow)

        rprim.AddAppliedSchema("NexusEscAPI")
        rprim.CreateAttribute("nexus:channel", Sdf.ValueTypeNames.Int).Set(idx)
        rprim.CreateAttribute("nexus:idleDuty", Sdf.ValueTypeNames.Float).Set(0.08)
        rprim.CreateAttribute("nexus:maxDuty", Sdf.ValueTypeNames.Float).Set(0.85)
        bv_i = bus_voltage[idx] if isinstance(bus_voltage, tuple) else bus_voltage
        nv_i = nominal_voltage[idx] if isinstance(nominal_voltage, tuple) else nominal_voltage
        rprim.CreateAttribute("nexus:busVoltage", Sdf.ValueTypeNames.Float).Set(float(bv_i))
        rprim.CreateAttribute("nexus:throttleMode", Sdf.ValueTypeNames.String).Set(throttle_mode)
        rprim.CreateAttribute("nexus:nominalVoltage", Sdf.ValueTypeNames.Float).Set(float(nv_i))

        rprim.AddAppliedSchema("NexusMotorAPI")
        rprim.CreateAttribute("nexus:kv", Sdf.ValueTypeNames.Float).Set(float(kv_i))
        rprim.CreateAttribute("nexus:resistance", Sdf.ValueTypeNames.Float).Set(0.06)
        rprim.CreateAttribute("nexus:currentLimit", Sdf.ValueTypeNames.Float).Set(60.0)

        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/multirotor/rotor_{idx + 1}_joint")
        joint.CreateBody0Rel().SetTargets(["/multirotor/Geometry/airframe"])
        joint.CreateBody1Rel().SetTargets([rpath])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(rx, ry, -0.08))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rad = math.radians(rot_x)
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(math.cos(0.5 * rad), math.sin(0.5 * rad), 0.0, 0.0))
        joint.CreateAxisAttr().Set("Z")

    # Battery packs wired in exact declaration order.
    UsdGeom.Scope.Define(stage, "/multirotor/Power")
    for pack_name, group in battery_specs:
        bpath = f"/multirotor/Power/{pack_name}"
        bprim = UsdGeom.Scope.Define(stage, bpath).GetPrim()
        bprim.AddAppliedSchema("NexusBatteryAPI")
        bprim.CreateAttribute("nexus:capacity", Sdf.ValueTypeNames.Float).Set(6.0)
        bprim.CreateAttribute("nexus:internalResistance", Sdf.ValueTypeNames.Float).Set(0.015)
        bprim.CreateAttribute("nexus:initialCharge", Sdf.ValueTypeNames.Float).Set(0.9)
        if battery_ocv_curve is not None:
            bprim.CreateAttribute("nexus:ocvCurve", Sdf.ValueTypeNames.Float2Array).Set(
                [Gf.Vec2f(float(s), float(v)) for s, v in battery_ocv_curve]
            )
        bprim.CreateRelationship("nexus:inputs:bus_current", custom=False).SetTargets([rotor_paths[j] for j in group])
        for j in group:
            stage.GetPrimAtPath(rotor_paths[j]).CreateRelationship("nexus:inputs:bus_voltage", custom=False).SetTargets(
                [bpath]
            )

    stage.GetRootLayer().Save()
    return path


def serialize_rollout_to_ulog(
    path: Path,
    result: Any,
    commands: np.ndarray,
    *,
    spec: VehicleSpec,
    rho_kg_m3: float = RHO_STD_KG_M3,
    vbus_v: float | None = None,
    include_esc: bool = True,
    include_hover_prefix: bool = False,
    hover_mass_kg: float | None = None,
    hover_cg_frd_m: tuple[float, float] = (0.0, 0.0),
    pwm_min: float = 1000.0,
    pwm_max: float = 2000.0,
    sys_autostart: int = 4001,
) -> Path:
    """Serialize one single-environment ``RolloutResult`` (with optional steady-hover prefix) into a PX4 ULog."""
    k = spec.rotor_count
    v_nom = spec.nominal_bus_voltage_v if vbus_v is None else float(vbus_v)
    t_rel = np.asarray(result.time, dtype=np.float64)
    dt_s = float(t_rel[1] - t_rel[0])
    dt_us = round(dt_s * 1e6)

    pos_nwu = np.asarray(result.position[0], dtype=np.float64)
    q_nwu = np.asarray(result.orientation[0], dtype=np.float64)
    vel_nwu = np.asarray(result.linear_velocity[0], dtype=np.float64)
    rate_frd = np.asarray(result.body_rate[0], dtype=np.float64)
    sf_frd = np.asarray(result.specific_force[0], dtype=np.float64)
    rpm_trace = np.asarray(result.rotor_speeds[0], dtype=np.float64) * RPM_PER_RAD_S
    cmd_trace = np.asarray(commands[0] if commands.ndim == 3 else commands, dtype=np.float64)

    # Shift body linear velocity back to body origin if the rollout had a CoM offset (zero here unless caller shifts).
    pos_ned = ned_to_nwu_vec(pos_nwu)
    vel_ned = ned_to_nwu_vec(vel_nwu)
    q_ned = quat_nwu_xyzw_to_ned_wxyz(q_nwu)
    sf_padded = np.vstack([sf_frd[:1], sf_frd])
    cmd_padded = np.vstack([cmd_trace, cmd_trace[-1:]])

    t0_us = 1_000_000
    n_rollout = pos_ned.shape[0]
    if include_hover_prefix:
        n_hov = 40
        h_mass = spec.base_mass_kg if hover_mass_kg is None else float(hover_mass_kg)
        density_scale = rho_kg_m3 / RHO_STD_KG_M3
        rx = np.asarray([xy[0] for xy in spec.rotor_xy_frd_m], dtype=np.float64)
        ry = np.asarray([xy[1] for xy in spec.rotor_xy_frd_m], dtype=np.float64)
        # Solve vertical rotor thrusts matching total weight and CG offset (least-norm).
        a_mat = np.vstack([np.ones(k), rx, ry])
        b_vec = np.array(
            [
                h_mass * GRAVITY_M_S2,
                h_mass * GRAVITY_M_S2 * hover_cg_frd_m[0],
                h_mass * GRAVITY_M_S2 * hover_cg_frd_m[1],
            ]
        )
        t_vert, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        ct_arr = np.asarray(spec.per_rotor_ct0, dtype=np.float64)
        cant_arr = np.asarray(spec.rotor_cant_cos, dtype=np.float64)
        rpm_hov = np.sqrt(np.maximum(t_vert / (density_scale * ct_arr * cant_arr), 0.0))
        q_hov = rpy_to_ned_quat_wxyz(0.0, 0.0, 0.0)

        pos_ned = np.vstack([np.tile([0.0, 0.0, -5.0], (n_hov, 1)), pos_ned])
        vel_ned = np.vstack([np.zeros((n_hov, 3)), vel_ned])
        q_ned = np.vstack([np.tile(q_hov, (n_hov, 1)), q_ned])
        rate_frd = np.vstack([np.zeros((n_hov, 3)), rate_frd])
        sf_padded = np.vstack([np.tile([0.0, 0.0, -GRAVITY_M_S2], (n_hov, 1)), sf_padded])
        rpm_trace = np.vstack([np.tile(rpm_hov, (n_hov, 1)), rpm_trace])
        cmd_padded = np.vstack([np.tile(cmd_padded[0], (n_hov, 1)), cmd_padded])

        # Separate the synthetic hover prefix from the rollout segment by 1.0 s (> max_topic_gap_s)
        # so flying windows slice cleanly inside the continuous rollout without crossing the boundary.
        ts_hov = t0_us + np.arange(n_hov, dtype=np.uint64) * np.uint64(dt_us)
        ts_roll = ts_hov[-1] + np.uint64(1_000_000) + np.arange(n_rollout, dtype=np.uint64) * np.uint64(dt_us)
        ts = np.concatenate([ts_hov, ts_roll])
    else:
        ts = t0_us + np.arange(n_rollout, dtype=np.uint64) * np.uint64(dt_us)

    n_total = pos_ned.shape[0]

    params: dict[str, int | float] = {
        "SYS_AUTOSTART": sys_autostart,
        "SDLOG_PROFILE": 24,
        "CA_ROTOR_COUNT": k,
        "THR_MDL_FAC": 0.0,
    }
    for i in range(1, k + 1):
        params[f"PWM_MAIN_FUNC{i}"] = 100 + i
        params[f"PWM_MAIN_MIN{i}"] = pwm_min
        params[f"PWM_MAIN_MAX{i}"] = pwm_max

    ao_fields: list[tuple[str, str, int]] = [("uint64_t", "timestamp", 1), ("uint32_t", "noutputs", 1)]
    ao_data: dict[str, np.ndarray] = {"timestamp": ts, "noutputs": np.full(n_total, k, dtype=np.uint32)}
    for i in range(k):
        ao_fields.append(("float", f"output[{i}]", 1))
        ao_data[f"output[{i}]"] = (pwm_min + (pwm_max - pwm_min) * cmd_padded[:, i]).astype(np.float32)

    topics: list[tuple[str, int, list[tuple[str, str, int]], dict[str, np.ndarray]]] = [
        (
            "vehicle_local_position",
            0,
            [
                ("uint64_t", "timestamp", 1),
                ("float", "x", 1),
                ("float", "y", 1),
                ("float", "z", 1),
                ("float", "vx", 1),
                ("float", "vy", 1),
                ("float", "vz", 1),
                ("uint8_t", "xy_valid", 1),
                ("uint8_t", "z_valid", 1),
                ("uint8_t", "v_xy_valid", 1),
                ("uint8_t", "v_z_valid", 1),
            ],
            {
                "timestamp": ts,
                "x": pos_ned[:, 0].astype(np.float32),
                "y": pos_ned[:, 1].astype(np.float32),
                "z": pos_ned[:, 2].astype(np.float32),
                "vx": vel_ned[:, 0].astype(np.float32),
                "vy": vel_ned[:, 1].astype(np.float32),
                "vz": vel_ned[:, 2].astype(np.float32),
                "xy_valid": np.ones(n_total, dtype=np.uint8),
                "z_valid": np.ones(n_total, dtype=np.uint8),
                "v_xy_valid": np.ones(n_total, dtype=np.uint8),
                "v_z_valid": np.ones(n_total, dtype=np.uint8),
            },
        ),
        (
            "vehicle_attitude",
            0,
            [("uint64_t", "timestamp", 1), *[("float", f"q[{i}]", 1) for i in range(4)]],
            {
                "timestamp": ts,
                **{f"q[{i}]": q_ned[:, i].astype(np.float32) for i in range(4)},
            },
        ),
        (
            "vehicle_angular_velocity",
            0,
            [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
            {
                "timestamp": ts,
                **{f"xyz[{i}]": rate_frd[:, i].astype(np.float32) for i in range(3)},
            },
        ),
        (
            "vehicle_acceleration",
            0,
            [("uint64_t", "timestamp", 1), *[("float", f"xyz[{i}]", 1) for i in range(3)]],
            {
                "timestamp": ts,
                **{f"xyz[{i}]": sf_padded[:, i].astype(np.float32) for i in range(3)},
            },
        ),
        ("actuator_outputs", 0, ao_fields, ao_data),
        (
            "vehicle_land_detected",
            0,
            [("uint64_t", "timestamp", 1), ("uint8_t", "landed", 1), ("uint8_t", "ground_contact", 1)],
            {
                "timestamp": np.array([ts[0], ts[-1]], dtype=np.uint64),
                "landed": np.zeros(2, dtype=np.uint8),
                "ground_contact": np.zeros(2, dtype=np.uint8),
            },
        ),
        (
            "vehicle_status",
            0,
            [("uint64_t", "timestamp", 1), ("uint8_t", "arming_state", 1)],
            {
                "timestamp": np.array([ts[0], ts[-1]], dtype=np.uint64),
                "arming_state": np.full(2, 2, dtype=np.uint8),
            },
        ),
        (
            "vehicle_air_data",
            0,
            [("uint64_t", "timestamp", 1), ("float", "rho", 1)],
            {"timestamp": ts[::10], "rho": np.full(ts[::10].size, rho_kg_m3, dtype=np.float32)},
        ),
    ]

    if include_esc:
        esc_data: dict[str, np.ndarray] = {"timestamp": ts}
        density_scale = rho_kg_m3 / RHO_STD_KG_M3
        for i in range(k):
            r_i = rpm_trace[:, i]
            p_mech_i = spec.per_rotor_cd0[i] * density_scale * spec.per_rotor_ct0[i] * (r_i**2) * (r_i / RPM_PER_RAD_S)
            curr_i = np.maximum(p_mech_i / (0.65 * max(v_nom, 1.0)), 0.5)
            esc_data[f"esc[{i}].esc_rpm"] = np.round(r_i).astype(np.int32)
            esc_data[f"esc[{i}].esc_voltage"] = np.full(n_total, v_nom, dtype=np.float32)
            esc_data[f"esc[{i}].esc_current"] = curr_i.astype(np.float32)
        topics.append(("esc_status", 0, esc_topic_fields(k), esc_data))

    return write_synthetic_ulog(path, params=params, topics=topics)
