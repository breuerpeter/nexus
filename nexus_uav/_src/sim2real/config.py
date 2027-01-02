"""Vehicle-agnostic Universal Scene Description (USD) introspection and PX4 ULog metadata recovery."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core.errors import MissingExtraError

RHO_STD_KG_M3 = 1.225
GRAVITY_M_S2 = 9.80665
SYSID_LOG_BIT = 1 << 3
HIGH_RATE_LOG_BIT = 1 << 4
RPM_PER_RAD_S = 60.0 / (2.0 * math.pi)
DEFAULT_PWM_PREFIXES: tuple[str, ...] = ("PWM_MAIN", "PWM_AUX")
MAX_PX4_ROTOR_COUNT = 12

_RATE_TOPICS: tuple[str, ...] = (
    "actuator_motors",
    "actuator_outputs",
    "esc_status",
    "battery_status",
    "vehicle_air_data",
    "vehicle_local_position",
    "vehicle_attitude",
    "vehicle_angular_velocity",
    "vehicle_acceleration",
    "sensor_combined",
    "hover_thrust_estimate",
)


@dataclass(frozen=True)
class RotorSpec:
    """Per-rotor geometry, propulsion, and airflow parameters derived from a composed vehicle USD."""

    prim: str
    channel: int
    name: str
    position_frd_m: tuple[float, float, float]
    cant_cos: float
    thrust_dir_frd: tuple[float, float, float]
    mass_kg: float
    ct: float
    cd: float
    aero_h: float = 0.0
    aero_hforce: float = 0.0
    translational_lift: float = 0.0
    axial_inflow: float = 0.0
    kv_rpm_per_v: float = 0.0
    resistance_ohm: float = 0.0
    current_limit_a: float = 0.0
    idle_duty: float = 0.0
    max_duty: float = 1.0
    bus_voltage_v: float = 0.0
    throttle_mode: str = "open_loop"
    nominal_voltage_v: float = 0.0


@dataclass(frozen=True)
class VehicleSpec:
    """Generic physical, propulsion, aerodynamic, and wiring summary derived from a composed vehicle USD and Newton model.

    Attributes:
        vehicle: Catalog vehicle name or local Universal Scene Description (USD) path resolved for this spec.
        default_prim: Stage ``defaultPrim`` name used when emitting overlay ``.usda`` layers.
        body_path: Full USD prim path of the shared airframe base rigid body (for example ``/Vehicle/body``).
        rotor_paths: Full USD prim paths of declared rotor rigid bodies in ascending channel order.
        rotor_channels: Actuator channel index of each rotor in ascending order.
        rotor_names: Leaf prim names corresponding to ``rotor_paths``.
        rotor_xy_frd_m: Rotor hub coordinates ``(x, y)`` in meters in the base body Forward Right Down (FRD) frame.
        rotor_cant_cos: Cosine of each rotor's thrust axis with the body ``-Z`` (upward) axis.
        base_mass_kg: Total articulated vehicle mass in kilograms from the finalized Newton model.
        base_body_mass_kg: Airframe base rigid-body mass in kilograms from the finalized Newton model.
        rotor_masses_kg: Per-rotor rigid-body masses in kilograms from the finalized Newton model.
        base_com_frd_m: Base rigid body center of mass ``(x, y, z)`` in meters in the body FRD frame.
        non_base_mass_moment_xy_frd_kg_m: Combined ``(sum m_k x_k, sum m_k y_k)`` mass moment in kg*m of all
            non-base articulated bodies relative to the base body origin in the body FRD frame.
        base_inertia_kg_m2: Diagonal inertia moments ``(Ixx, Iyy, Izz)`` of the base rigid body in kg*m^2.
        ct0: Mean static propeller thrust coefficient in N per rpm squared at standard sea-level density.
        cd0: Mean propeller reaction-torque-to-thrust ratio in meters.
        kv_rpm_per_v: Mean motor velocity constant in Revolutions Per Minute (RPM) per volt.
        resistance_ohm: Mean line-to-line motor winding resistance in ohms.
        current_limit_a: Mean continuous motor/ESC current limit in amperes.
        idle_duty: Mean Electronic Speed Controller (ESC) duty fraction at normalized command 0.
        max_duty: Mean ESC duty fraction at normalized command 1.
        bus_voltage_v: Mean fallback DC bus voltage authored on ``NexusEscAPI`` in volts.
        throttle_mode: ESC throttle mode (``"open_loop"`` or ``"voltage_compensated"``).
        nominal_bus_voltage_v: Effective nominal DC bus voltage in volts (``nexus:nominalVoltage`` in
            ``"voltage_compensated"`` mode, else ``bus_voltage_v``).
        per_rotor_ct0: Per-rotor static thrust coefficients in N per rpm squared (defaults to repeating ``ct0``).
        per_rotor_cd0: Per-rotor reaction-torque-to-thrust ratios in meters (defaults to repeating ``cd0``).
        battery_rotor_groups: Zero-based rotor indices supplied by each ``NexusBatteryAPI`` pack in PX4 pack order.
        linear_drag_n_s_m: Authored ``NexusDragAPI`` linear drag ``(x, y, z)`` in N*s/m on the base body.
        drag_area_m2: Authored ``NexusDragAPI`` quadratic drag area ``(x, y, z)`` in m^2 at standard density.
        aero_h_kg_m: Mean ``NexusPropellerAPI`` quadratic forward-flight thrust-loss coefficient in kg/m.
        aero_hforce_kg_rad: Mean ``NexusPropellerAPI`` in-plane H-force drag coefficient in kg/rad.
        translational_lift_kg_rad: Mean ``NexusPropellerAPI`` effective translational lift coefficient in kg/rad.
        axial_inflow_kg_rad: Mean ``NexusPropellerAPI`` axial inflow thrust coefficient in kg/rad.
        rotors: Per-rotor :class:`RotorSpec` entries in ascending channel order.
        imu_position_frd_m: Primary Inertial Measurement Unit (IMU) position ``(x, y, z)`` relative to the base
            body origin in body FRD coordinates.
        min_battery_ocv_v: Lowest authored Open-Circuit Voltage (OCV) curve point across declared battery packs,
            or ``None`` when no battery pack declares an OCV curve.
        non_base_mass_moment_z_frd_kg_m: Vertical Z mass moment in kg*m of all non-base articulated bodies
            relative to the base body origin in body FRD coordinates.
        layers: Normalized ordered override layers composed when loading this specification.
        catalog: Optional catalog instance or path used when loading this specification.
    """

    vehicle: str
    default_prim: str
    body_path: str
    rotor_paths: tuple[str, ...]
    rotor_channels: tuple[int, ...]
    rotor_names: tuple[str, ...]
    rotor_xy_frd_m: tuple[tuple[float, float], ...]
    rotor_cant_cos: tuple[float, ...]
    base_mass_kg: float
    base_body_mass_kg: float
    rotor_masses_kg: tuple[float, ...]
    base_com_frd_m: tuple[float, float, float]
    non_base_mass_moment_xy_frd_kg_m: tuple[float, float]
    base_inertia_kg_m2: tuple[float, float, float]
    ct0: float
    cd0: float
    kv_rpm_per_v: float
    resistance_ohm: float
    current_limit_a: float
    idle_duty: float
    max_duty: float
    bus_voltage_v: float
    throttle_mode: str
    nominal_bus_voltage_v: float
    per_rotor_ct0: tuple[float, ...] = ()
    per_rotor_cd0: tuple[float, ...] = ()
    battery_rotor_groups: tuple[tuple[int, ...], ...] = ()
    linear_drag_n_s_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_area_m2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    aero_h_kg_m: float = 0.0
    aero_hforce_kg_rad: float = 0.0
    translational_lift_kg_rad: float = 0.0
    axial_inflow_kg_rad: float = 0.0
    rotors: tuple[RotorSpec, ...] = ()
    imu_position_frd_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    min_battery_ocv_v: float | None = None
    non_base_mass_moment_z_frd_kg_m: float = 0.0
    layers: tuple[str, ...] = ()
    catalog: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        k = len(self.rotor_paths)
        if k < 1:
            raise ValueError("VehicleSpec requires at least one rotor")
        if not self.per_rotor_ct0:
            object.__setattr__(self, "per_rotor_ct0", tuple(float(self.ct0) for _ in range(k)))
        if not self.per_rotor_cd0:
            object.__setattr__(self, "per_rotor_cd0", tuple(float(self.cd0) for _ in range(k)))
        if len(self.rotor_names) != k or len(self.rotor_channels) != k or len(self.rotor_xy_frd_m) != k:
            raise ValueError("VehicleSpec rotor tuples must all match len(rotor_paths)")
        if len(self.rotor_cant_cos) != k or len(self.rotor_masses_kg) != k:
            raise ValueError("VehicleSpec rotor_cant_cos and rotor_masses_kg must match len(rotor_paths)")
        if len(self.per_rotor_ct0) != k or len(self.per_rotor_cd0) != k:
            raise ValueError("VehicleSpec per_rotor_ct0 and per_rotor_cd0 must match len(rotor_paths)")
        if not self.rotors:
            synth = tuple(
                RotorSpec(
                    prim=self.rotor_paths[i],
                    channel=int(self.rotor_channels[i]),
                    name=self.rotor_names[i],
                    position_frd_m=(float(self.rotor_xy_frd_m[i][0]), float(self.rotor_xy_frd_m[i][1]), 0.0),
                    cant_cos=float(self.rotor_cant_cos[i]),
                    thrust_dir_frd=(0.0, 0.0, -1.0),
                    mass_kg=float(self.rotor_masses_kg[i]),
                    ct=float(self.per_rotor_ct0[i]),
                    cd=float(self.per_rotor_cd0[i]),
                    aero_h=float(self.aero_h_kg_m),
                    aero_hforce=float(self.aero_hforce_kg_rad),
                    translational_lift=float(self.translational_lift_kg_rad),
                    axial_inflow=float(self.axial_inflow_kg_rad),
                    kv_rpm_per_v=float(self.kv_rpm_per_v),
                    resistance_ohm=float(self.resistance_ohm),
                    current_limit_a=float(self.current_limit_a),
                    idle_duty=float(self.idle_duty),
                    max_duty=float(self.max_duty),
                    bus_voltage_v=float(self.bus_voltage_v),
                    throttle_mode=str(self.throttle_mode),
                    nominal_voltage_v=float(self.nominal_bus_voltage_v),
                )
                for i in range(k)
            )
            object.__setattr__(self, "rotors", synth)
        elif len(self.rotors) != k:
            raise ValueError("VehicleSpec rotors must match len(rotor_paths)")

    @property
    def min_valid_bus_voltage_v(self) -> float:
        """Lowest valid operating DC bus voltage in volts derived from authored battery and ESC ratings."""
        candidates = [
            v for v in (self.min_battery_ocv_v, self.nominal_bus_voltage_v, self.bus_voltage_v) if v and v > 0.0
        ]
        ref_v = min(candidates) if candidates else 20.0
        return max(0.5, 0.25 * float(ref_v))

    @property
    def rotor_count(self) -> int:
        """Number of declared rotors on this vehicle."""
        return len(self.rotor_paths)

    @property
    def non_base_mass_kg(self) -> float:
        """Total mass in kilograms of all articulated bodies other than the base airframe body."""
        return max(float(self.base_mass_kg) - float(self.base_body_mass_kg), 0.0)

    @property
    def rotor_mass_kg(self) -> float:
        """Mean single-rotor rigid-body mass in kilograms."""
        return float(np.mean(self.rotor_masses_kg)) if self.rotor_masses_kg else 0.0

    @property
    def root_prim(self) -> str:
        """Alias for ``default_prim``."""
        return self.default_prim

    @property
    def body_prim(self) -> str:
        """Leaf prim name of ``body_path``."""
        return self.body_path.rsplit("/", 1)[-1]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this vehicle specification to a JSON-compatible dictionary."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "catalog":
                if val is None or isinstance(val, str):
                    out[f.name] = val
                elif isinstance(val, os.PathLike):
                    out[f.name] = os.fspath(val)
                else:
                    out[f.name] = f"<{type(val).__name__}>"
            elif f.name == "rotors":
                out[f.name] = [asdict(r) for r in val]
            else:
                out[f.name] = val
        return out


def _normalize_layers(
    layer: str | os.PathLike[str] | None,
    layers: Sequence[str | os.PathLike[str]] | None,
) -> list[str]:
    """Check and normalize mutually exclusive ``layer`` and ``layers`` arguments."""
    if layer is not None and layers:
        raise ValueError("pass `layer` or `layers`, not both")
    if layer is not None:
        return [os.fspath(layer)]
    if layers is not None:
        return [os.fspath(item) for item in layers]
    return []


def _resolve_vehicle_stage_path(
    vehicle: str | os.PathLike[str],
    *,
    catalog: str | Any | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    layers: Sequence[str | os.PathLike[str]] | None = None,
) -> Path:
    """Resolve a catalog vehicle name or local USD path plus optional override layers without fetching a scene."""
    from nexus_uav._src.assets.resolver import StageLayer, materialize_standalone_asset, stack_layers
    from nexus_uav._src.config.catalog import Catalog, _materialize_asset, catalog_sources, load_sources
    from nexus_uav._src.config.resolve import _local_ref, _local_usd, _resolve_launch_layer

    vehicle_str = os.fspath(vehicle)
    layer_specs = _normalize_layers(layer, layers)
    resolved_cache = None if cache_dir is None else os.fspath(cache_dir)

    local = _local_usd(vehicle_str, "vehicle")
    loaded_catalog: Catalog | None = catalog if isinstance(catalog, Catalog) else None
    needs_catalog = local is None or any(not Path(spec).expanduser().is_file() for spec in layer_specs)
    if loaded_catalog is None and needs_catalog:
        cat_arg = os.fspath(catalog) if catalog is not None else None
        loaded_catalog = load_sources(catalog_sources(cat_arg))

    if local is not None:
        vehicle_ref, vehicle_layers = _local_ref(local), []
        veh_path = local
    else:
        assert loaded_catalog is not None
        vehicle_ref, vehicle_layers = loaded_catalog.stack(vehicle_str)
        veh_path = _materialize_asset(vehicle_ref, resolved_cache)

    override_refs = []
    for spec in layer_specs:
        if loaded_catalog is not None:
            override_refs.append(_resolve_launch_layer(spec, loaded_catalog))
        else:
            local_layer = Path(spec).expanduser()
            if not local_layer.is_file():
                raise FileNotFoundError(f"override layer not found: {local_layer}")
            ref = _local_ref(local_layer.resolve())
            from nexus_uav._src.config.models import LayerRef

            lr = LayerRef(
                url=ref.url,
                sha256=ref.sha256,
                filename=ref.filename,
                dependencies=dict(ref.dependencies),
            )
            lr.local_path = local_layer.resolve()
            override_refs.append(lr)

    all_layers = [*override_refs, *vehicle_layers]
    if all_layers:
        stage_layers: list[StageLayer] = []
        seen_sublayers: set[Path] = set()
        for ref in all_layers:
            mat_path = _materialize_asset(ref, resolved_cache)
            if ref.mount is None:
                resolved_mat = mat_path.resolve()
                if resolved_mat in seen_sublayers:
                    continue
                seen_sublayers.add(resolved_mat)
            stage_layers.append(StageLayer(path=mat_path, sha256=ref.sha256, mount=ref.mount, prim=ref.prim))
        veh_path = stack_layers(stage_layers, Path(veh_path), vehicle_ref.sha256, resolved_cache)
    else:
        veh_path = materialize_standalone_asset(Path(veh_path), vehicle_ref.sha256, resolved_cache)

    return Path(veh_path)


def _articulation_body_indices(model: Any, base_idx: int) -> list[int]:
    """Return all rigid body indices connected to ``base_idx`` in the finalized Newton model's joint graph."""
    j_parent = model.joint_parent.numpy().tolist()
    j_child = model.joint_child.numpy().tolist()
    neighbors: dict[int, list[int]] = {}
    for p, c in zip(j_parent, j_child, strict=True):
        if p >= 0 and c >= 0:
            neighbors.setdefault(p, []).append(c)
            neighbors.setdefault(c, []).append(p)
    seen = {base_idx}
    stack = [base_idx]
    while stack:
        cur = stack.pop()
        for nxt in neighbors.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return sorted(seen)


def load_vehicle_spec(
    vehicle: str | os.PathLike[str],
    *,
    catalog: str | Any | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    layer: str | os.PathLike[str] | None = None,
    layers: Sequence[str | os.PathLike[str]] | None = None,
) -> VehicleSpec:
    """Derive a generic :class:`VehicleSpec` directly from a composed Pure Plant vehicle USD and finalized Newton model.

    Reads rotor geometry, masses, inertias, center of mass, rotor cant angles, drag coefficients,
    ESC/motor/propeller parameters, and battery pack wiring directly from the composed stage and
    finalized single-copy CPU Newton model with zero hardcoded airframe tables.

    Args:
        vehicle: Catalog vehicle name or local path to a vehicle USD file.
        catalog: Optional :class:`~nexus_uav.Catalog` instance or catalog YAML path.
        cache_dir: Optional asset cache directory.
        layer: Optional override layer naming a catalog asset or local USD path.
        layers: Optional ordered list of override layers, strongest first.

    Returns:
        Derived :class:`VehicleSpec` for the resolved vehicle configuration.

    Raises:
        ValueError: The stage declares no single-controller rotors, lacks a valid default prim or
            floating base, or carries invalid propulsion parameters.
    """
    import newton
    import warp as wp

    from nexus_uav._src.physics.vehicle import VehicleUsd
    from nexus_uav._src.usd.reader import match_labels, read_stage, relative_mount_transform
    from nexus_uav._src.vehicle.commands.esc import check_esc_throttle_mode
    from nexus_uav._src.vehicle.forces.propellers import check_propeller_coeffs
    from nexus_uav._src.vehicle.rotors import base_body_index, quat_to_R, single_controller_rotors, vehicle_rotors

    resolved_cache = None if cache_dir is None else os.fspath(cache_dir)
    base_layers = tuple(_normalize_layers(layer, layers))
    norm_catalog = os.fspath(catalog) if isinstance(catalog, (str, os.PathLike)) else catalog
    veh_path = _resolve_vehicle_stage_path(
        vehicle, catalog=catalog, cache_dir=resolved_cache, layers=base_layers or None
    )
    stage_data = read_stage(veh_path, cache_dir=resolved_cache)
    stage = stage_data.stage
    declared = single_controller_rotors(stage_data, consumer="load_vehicle_spec")
    body_path = declared[0].parent

    default_prim_obj = stage.GetDefaultPrim()
    if default_prim_obj and default_prim_obj.IsValid():
        default_prim = str(default_prim_obj.GetName())
    else:
        default_prim = body_path.strip("/").split("/", 1)[0]

    for r in declared:
        check_esc_throttle_mode(r.body, r.esc["throttle_mode"], r.esc["nominal_voltage"])
        check_propeller_coeffs(
            r.body,
            ct=r.propeller["ct"],
            cd=r.propeller["cd"],
            aero_h=r.propeller["aero_h"],
            aero_hforce=r.propeller["aero_hforce"],
            translational_lift=r.propeller["translational_lift"],
            axial_inflow=r.propeller["axial_inflow"],
        )

    # Build a lightweight single-copy CPU Newton model to read authoritative masses, inertias, CoM, and hub frames.
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        VehicleUsd(
            {"usd_path": str(veh_path), "spawn_pos": (0.0, 0.0, 1.0), "cache_dir": resolved_cache},
            stage_data=stage_data,
        ).build(builder)
        model = builder.finalize(device="cpu")
        state0 = model.state()
        assert state0.joint_q is not None and state0.joint_qd is not None and state0.body_q is not None
        assert model.body_mass is not None and model.body_com is not None and model.body_inertia is not None
        newton.eval_fk(model, state0.joint_q, state0.joint_qd, state0)

        base_idx = base_body_index(model, declared)
        _rotor_dofs, rotor_bodies_2d, _rotor_bases = vehicle_rotors(model, [r.joint for r in declared])
        rotor_body_indices = [int(idx) for idx in rotor_bodies_2d[0]]

        body_masses = model.body_mass.numpy()
        body_com = model.body_com.numpy()
        body_inertia = model.body_inertia.numpy()
        body_q = state0.body_q.numpy()
        shape_labels = [str(label) for label in model.shape_label]
        shape_bodies = model.shape_body.numpy() if model.shape_body is not None else np.empty(0, dtype=np.int32)
        shape_transforms = (
            model.shape_transform.numpy() if model.shape_transform is not None else np.empty((0, 7), dtype=np.float32)
        )

    art_indices = _articulation_body_indices(model, base_idx)
    total_mass = float(sum(float(body_masses[b]) for b in art_indices))
    base_body_mass = float(body_masses[base_idx])
    rotor_masses = tuple(round(float(body_masses[bi]), 6) for bi in rotor_body_indices)

    base_com_vec = body_com[base_idx]
    base_com_frd = (
        round(float(base_com_vec[0]), 6),
        round(float(base_com_vec[1]), 6),
        round(float(base_com_vec[2]), 6),
    )
    inertia_mat = np.asarray(body_inertia[base_idx], dtype=np.float64)
    if inertia_mat.ndim == 2:
        diag_inertia = (float(inertia_mat[0, 0]), float(inertia_mat[1, 1]), float(inertia_mat[2, 2]))
    else:
        diag_inertia = (float(inertia_mat[0]), float(inertia_mat[1]), float(inertia_mat[2]))

    p_base = np.asarray(body_q[base_idx, :3], dtype=np.float64)
    r_base = quat_to_R(body_q[base_idx, 3:7])
    base_z_world = r_base @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Compute exact 3D mass moment of all non-base articulated bodies in base FRD coordinates.
    moment_xyz = np.zeros(3, dtype=np.float64)
    for b in art_indices:
        if b == base_idx:
            continue
        p_b = np.asarray(body_q[b, :3], dtype=np.float64)
        r_b = quat_to_R(body_q[b, 3:7])
        p_b_com_world = p_b + r_b @ np.asarray(body_com[b], dtype=np.float64)
        p_rel_frd = r_base.T @ (p_b_com_world - p_base)
        moment_xyz += float(body_masses[b]) * p_rel_frd

    rotor_xy_list: list[tuple[float, float]] = []
    rotor_pos_list: list[tuple[float, float, float]] = []
    rotor_cant_list: list[float] = []
    rotor_thrust_dir_list: list[tuple[float, float, float]] = []
    for bi in rotor_body_indices:
        p_rot = np.asarray(body_q[bi, :3], dtype=np.float64)
        r_rot = quat_to_R(body_q[bi, 3:7])
        p_rel_frd = r_base.T @ (p_rot - p_base)
        pos_3d = (round(float(p_rel_frd[0]), 6), round(float(p_rel_frd[1]), 6), round(float(p_rel_frd[2]), 6))
        rotor_pos_list.append(pos_3d)
        rotor_xy_list.append((pos_3d[0], pos_3d[1]))
        rotor_z_world = r_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        thrust_sign = -1.0 if float(np.dot(rotor_z_world, base_z_world)) >= 0.0 else 1.0
        thrust_dir_frd = r_base.T @ (thrust_sign * rotor_z_world)
        norm_t = float(np.linalg.norm(thrust_dir_frd))
        if norm_t > 1e-12:
            thrust_dir_frd = thrust_dir_frd / norm_t
        rotor_thrust_dir_list.append(
            (round(float(thrust_dir_frd[0]), 6), round(float(thrust_dir_frd[1]), 6), round(float(thrust_dir_frd[2]), 6))
        )
        cant_cos = float(np.clip(-thrust_dir_frd[2], 0.0, 1.0))
        rotor_cant_list.append(round(cant_cos, 6))

    # Extract NexusDragAPI on the base body (if authored).
    linear_drag = (0.0, 0.0, 0.0)
    drag_area = (0.0, 0.0, 0.0)
    for prim_path, schema, kwargs in stage_data.declarations:
        if schema == "NexusDragAPI" and prim_path == body_path:
            ld = kwargs.get("linear_drag", (0.0, 0.0, 0.0))
            da = kwargs.get("drag_area", (0.0, 0.0, 0.0))
            linear_drag = (float(ld[0]), float(ld[1]), float(ld[2]))
            drag_area = (float(da[0]), float(da[1]), float(da[2]))
            break

    # Extract primary IMU position relative to the base body origin in meters (body FRD).
    imu_pos_frd = (0.0, 0.0, 0.0)
    imu_prim_path: str | None = None
    for prim_path, schema, _ in stage_data.declarations:
        if schema == "NexusImuAPI":
            imu_prim_path = prim_path
            break
    if imu_prim_path is None:
        from pxr import Usd

        traverse_pred = getattr(Usd, "TraverseInstanceProxies", None)
        iter_prims = stage.Traverse(traverse_pred()) if callable(traverse_pred) else stage.Traverse()
        for prim in iter_prims:
            attr = prim.GetAttribute("sensor:type")
            if attr and attr.HasAuthoredValueOpinion() and str(attr.Get()).lower() == "imu":
                imu_prim_path = str(prim.GetPath())
                break
    if imu_prim_path is not None:
        matched_sites = [s_i for s_i in match_labels(shape_labels, imu_prim_path) if int(shape_bodies[s_i]) == base_idx]
        if matched_sites:
            t_site = shape_transforms[matched_sites[0], :3]
            imu_pos_frd = (round(float(t_site[0]), 6), round(float(t_site[1]), 6), round(float(t_site[2]), 6))
        else:
            raw_mpu = stage.GetMetadata("metersPerUnit")
            mpu = float(raw_mpu) if raw_mpu is not None else 1.0
            rel_mat = relative_mount_transform(stage, imu_prim_path, body_path)
            t_imu = rel_mat.ExtractTranslation()
            imu_pos_frd = (
                round(float(t_imu[0]) * mpu, 6),
                round(float(t_imu[1]) * mpu, 6),
                round(float(t_imu[2]) * mpu, 6),
            )

    # Extract battery pack -> rotor channel wiring in exact stage declaration order (matching PX4 bus_voltage.writers).
    rotor_idx_by_path = {r.body: idx for idx, r in enumerate(declared)}
    battery_prims: list[str] = []
    seen_battery_prims: set[str] = set()
    min_ocv_vals: list[float] = []
    for prim, schema, kwargs in stage_data.declarations:
        if schema == "NexusBatteryAPI":
            if prim not in seen_battery_prims:
                seen_battery_prims.add(prim)
                battery_prims.append(prim)
            curve = kwargs.get("ocv_curve")
            if curve:
                for pt in curve:
                    v_pt = float(pt[1])
                    if math.isfinite(v_pt) and v_pt > 0.0:
                        min_ocv_vals.append(v_pt)
    min_battery_ocv_v = min(min_ocv_vals) if min_ocv_vals else None

    bat_groups: list[tuple[int, ...]] = []
    for b_prim in battery_prims:
        connected: set[int] = set()
        for t in stage_data.connections.get(b_prim, {}).get("bus_current", ()):
            if t in rotor_idx_by_path:
                connected.add(rotor_idx_by_path[t])
        for idx, r in enumerate(declared):
            bv_targets = stage_data.connections.get(r.body, {}).get("bus_voltage", ())
            if b_prim in bv_targets or (not bv_targets and len(battery_prims) == 1):
                connected.add(idx)
        if connected:
            bat_groups.append(tuple(sorted(connected)))

    per_ct = tuple(float(r.propeller["ct"]) for r in declared)
    per_cd = tuple(float(r.propeller["cd"]) for r in declared)
    throttle_modes = {str(r.esc["throttle_mode"]) for r in declared}
    throttle_mode = next(iter(throttle_modes)) if len(throttle_modes) == 1 else str(declared[0].esc["throttle_mode"])
    bus_v = float(np.mean([float(r.esc["bus_voltage"]) for r in declared]))
    nom_v_vals = [
        float(r.esc["nominal_voltage"])
        if str(r.esc["throttle_mode"]) == "voltage_compensated" and float(r.esc["nominal_voltage"]) > 0.0
        else float(r.esc["bus_voltage"])
        for r in declared
    ]
    rotor_specs = tuple(
        RotorSpec(
            prim=r.body,
            channel=int(r.channel),
            name=r.body.rsplit("/", 1)[-1],
            position_frd_m=rotor_pos_list[idx],
            cant_cos=rotor_cant_list[idx],
            thrust_dir_frd=rotor_thrust_dir_list[idx],
            mass_kg=rotor_masses[idx],
            ct=float(r.propeller["ct"]),
            cd=float(r.propeller["cd"]),
            aero_h=float(r.propeller["aero_h"]),
            aero_hforce=float(r.propeller["aero_hforce"]),
            translational_lift=float(r.propeller["translational_lift"]),
            axial_inflow=float(r.propeller["axial_inflow"]),
            kv_rpm_per_v=float(r.motor["kv"]),
            resistance_ohm=float(r.motor["resistance"]),
            current_limit_a=float(r.motor["current_limit"]),
            idle_duty=float(r.esc["idle_duty"]),
            max_duty=float(r.esc["max_duty"]),
            bus_voltage_v=float(r.esc["bus_voltage"]),
            throttle_mode=str(r.esc["throttle_mode"]),
            nominal_voltage_v=float(nom_v_vals[idx]),
        )
        for idx, r in enumerate(declared)
    )

    return VehicleSpec(
        vehicle=os.fspath(vehicle),
        default_prim=default_prim,
        body_path=body_path,
        rotor_paths=tuple(r.body for r in declared),
        rotor_channels=tuple(int(r.channel) for r in declared),
        rotor_names=tuple(r.body.rsplit("/", 1)[-1] for r in declared),
        rotor_xy_frd_m=tuple(rotor_xy_list),
        rotor_cant_cos=tuple(rotor_cant_list),
        base_mass_kg=round(total_mass, 6),
        base_body_mass_kg=round(base_body_mass, 6),
        rotor_masses_kg=rotor_masses,
        base_com_frd_m=base_com_frd,
        non_base_mass_moment_xy_frd_kg_m=(round(float(moment_xyz[0]), 6), round(float(moment_xyz[1]), 6)),
        base_inertia_kg_m2=(round(diag_inertia[0], 8), round(diag_inertia[1], 8), round(diag_inertia[2], 8)),
        ct0=float(np.mean(per_ct)),
        cd0=float(np.mean(per_cd)),
        kv_rpm_per_v=float(np.mean([float(r.motor["kv"]) for r in declared])),
        resistance_ohm=float(np.mean([float(r.motor["resistance"]) for r in declared])),
        current_limit_a=float(np.mean([float(r.motor["current_limit"]) for r in declared])),
        idle_duty=float(np.mean([float(r.esc["idle_duty"]) for r in declared])),
        max_duty=float(np.mean([float(r.esc["max_duty"]) for r in declared])),
        bus_voltage_v=bus_v,
        throttle_mode=throttle_mode,
        nominal_bus_voltage_v=float(np.mean(nom_v_vals)),
        per_rotor_ct0=per_ct,
        per_rotor_cd0=per_cd,
        battery_rotor_groups=tuple(bat_groups),
        linear_drag_n_s_m=linear_drag,
        drag_area_m2=drag_area,
        aero_h_kg_m=float(np.mean([float(r.propeller["aero_h"]) for r in declared])),
        aero_hforce_kg_rad=float(np.mean([float(r.propeller["aero_hforce"]) for r in declared])),
        translational_lift_kg_rad=float(np.mean([float(r.propeller["translational_lift"]) for r in declared])),
        axial_inflow_kg_rad=float(np.mean([float(r.propeller["axial_inflow"]) for r in declared])),
        rotors=rotor_specs,
        imu_position_frd_m=imu_pos_frd,
        min_battery_ocv_v=min_battery_ocv_v,
        non_base_mass_moment_z_frd_kg_m=round(float(moment_xyz[2]), 6),
        layers=base_layers,
        catalog=norm_catalog,
    )


@dataclass(frozen=True)
class FlightConfig:
    """Recovered actuator, battery, logging, and atmospheric metadata for one PX4 ULog."""

    log_path: str
    sys_autostart: int | None
    ver_sw: str | None
    ver_hw: str | None
    sys_uuid: str | None
    sdlog_profile: int | None
    high_rate_logging: bool
    rotor_count: int
    pwm_min_us: tuple[float, ...]
    pwm_max_us: tuple[float, ...]
    pwm_source: str
    thr_mdl_fac: float
    mpc_thr_hover: float | None
    battery_n_cells: tuple[int | None, ...]
    battery_capacity_mah: tuple[float | None, ...]
    battery_pack_summary: str
    rho_kg_m3: float
    rho_source: str
    duration_s: float
    topic_rates_hz: dict[str, float]
    battery_pack_ids: tuple[int, ...] = ()
    pwm_output_indices: tuple[int, ...] = ()
    pwm_mapping_verified: bool = False
    pwm_mapping_ambiguous: bool = False
    pwm_motor_map: tuple[tuple[int, int, float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.pwm_output_indices and not self.pwm_mapping_ambiguous and self.rotor_count > 0:
            object.__setattr__(self, "pwm_output_indices", tuple(range(self.rotor_count)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize this flight configuration to a JSON-compatible dictionary."""
        return asdict(self)


def _require_pyulog() -> Any:
    """Import and return ``pyulog.ULog``, raising ``MissingExtraError`` when ``nexus-uav[sim2real]`` isn't installed."""
    try:
        from pyulog import ULog
    except ImportError as exc:
        raise MissingExtraError("Reading PX4 ULog files requires pyulog; install nexus-uav[sim2real]") from exc
    return ULog


def load_ulog(path: str | Path) -> Any:
    """Load a PX4 ULog binary using ``pyulog``.

    Raises:
        MissingExtraError: ``pyulog`` isn't installed; install ``nexus-uav[sim2real]``.
        FileNotFoundError: The log path doesn't exist.
    """
    ulog_cls = _require_pyulog()
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"ULog file not found: {resolved}")
    return ulog_cls(str(resolved))


def _ensure_ulog(ulog_or_path: Any, *, log_path: str | Path | None = None) -> tuple[Any, str]:
    """Return ``(ulog, path_label)`` from either an open ``ULog`` instance or a path."""
    if isinstance(ulog_or_path, (str, Path)):
        path = Path(ulog_or_path)
        return load_ulog(path), str(path if log_path is None else Path(log_path))
    fallback = getattr(ulog_or_path, "file_name", "<in-memory>")
    return ulog_or_path, str(fallback if log_path is None else Path(log_path))


def _int_param(params: dict[str, Any], name: str) -> int | None:
    val = params.get(name)
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _float_param(params: dict[str, Any], name: str) -> float | None:
    val = params.get(name)
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _infer_rotor_count(
    ulog: Any,
    params: dict[str, Any],
    *,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> int:
    """Recover rotor count from ``CA_ROTOR_COUNT``, ESC telemetry, Pulse Width Modulation (PWM) functions, or active actuator topics.

    Returns ``0`` when the log has no evidence of rotor count instead of assuming a quadrotor.
    """
    ca_count = _int_param(params, "CA_ROTOR_COUNT")
    if ca_count is not None:
        if ca_count < 0 or ca_count > MAX_PX4_ROTOR_COUNT:
            raise ValueError(f"Invalid CA_ROTOR_COUNT={ca_count} in ULog parameters; expected 0..{MAX_PX4_ROTOR_COUNT}")
        if ca_count > 0:
            return ca_count

    for topic in getattr(ulog, "data_list", ()):
        if topic.name == "esc_status":
            present_idx = 0
            while f"esc[{present_idx}].esc_rpm" in topic.data:
                present_idx += 1
            if "esc_count" in topic.data:
                counts = np.asarray(topic.data["esc_count"], dtype=np.float64)
                pos = counts[np.isfinite(counts) & (counts > 0)]
                if pos.size == 0:
                    continue
                med_count = round(float(np.median(pos)))
                if 1 <= med_count <= min(present_idx, MAX_PX4_ROTOR_COUNT):
                    return med_count
                continue
            fn_motors: set[int] = set()
            active_idx: list[int] = []
            for slot in range(present_idx):
                fn_key = f"esc[{slot}].actuator_function"
                if fn_key in topic.data:
                    fns = np.asarray(topic.data[fn_key], dtype=np.int64)
                    for fn in np.unique(fns[(fns >= 101) & (fns <= 112)]):
                        fn_motors.add(int(fn) - 101)
                vals = np.asarray(topic.data[f"esc[{slot}].esc_rpm"], dtype=np.float64)
                if np.any(np.isfinite(vals) & (np.abs(vals) > 0.0)):
                    active_idx.append(slot)
            if fn_motors:
                return len(fn_motors)
            if active_idx:
                return len(active_idx)

    motor_funcs: set[int] = set()
    for prefix in pwm_prefixes:
        for ch in range(1, 17):
            fn = _int_param(params, f"{prefix}_FUNC{ch}")
            if fn is not None and 101 <= fn <= 112:
                motor_funcs.add(fn - 101)
    if motor_funcs:
        return len(motor_funcs)

    best_am = 0
    for topic in getattr(ulog, "data_list", ()):
        if topic.name != "actuator_motors":
            continue
        active_ch: list[int] = []
        for idx in range(12):
            key = f"control[{idx}]"
            if key not in topic.data:
                break
            vals = np.asarray(topic.data[key], dtype=np.float64)
            if np.any(np.isfinite(vals)):
                active_ch.append(idx)
        if active_ch:
            best_am = max(best_am, len(active_ch))
    if best_am > 0:
        return best_am

    best_ao = 0
    for topic in getattr(ulog, "data_list", ()):
        if topic.name != "actuator_outputs":
            continue
        n_lim = 16
        if "noutputs" in topic.data:
            nout = np.asarray(topic.data["noutputs"], dtype=np.float64)
            pos_n = nout[np.isfinite(nout) & (nout > 0)]
            if pos_n.size > 0:
                n_lim = min(n_lim, round(float(np.max(pos_n))))
        active_out: list[int] = []
        for idx in range(n_lim):
            key = f"output[{idx}]"
            if key not in topic.data:
                break
            vals = np.asarray(topic.data[key], dtype=np.float64)
            fin = vals[np.isfinite(vals)]
            if fin.size > 0 and (float(np.max(fin)) > 0.0 and (float(np.ptp(fin)) > 5.0 or float(np.max(fin)) > 900.0)):
                active_out.append(idx)
        if active_out:
            best_ao = max(best_ao, len(active_out))
    return best_ao


def _recover_pwm_bounds(
    params: dict[str, Any],
    rotor_count: int,
    *,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[int, ...],
    tuple[tuple[int, int, float, float], ...],
    bool,
    bool,
    str,
]:
    """Recover logical-motor-ordered Pulse Width Modulation (PWM) bounds and output channel indices.

    Inspects PX4 ``<PREFIX>_FUNC1..16`` assignments (``101..112`` map to logical motors ``0..11``)
    and pairs each logical motor with its physical channel's ``<PREFIX>_MIN`` and ``<PREFIX>_MAX``.
    Returns ``(pwm_min_us, pwm_max_us, pwm_output_indices, pwm_motor_map, mapping_verified, mapping_ambiguous, source)``.
    """
    if rotor_count <= 0:
        return (), (), (), (), False, False, "none"
    if rotor_count > MAX_PX4_ROTOR_COUNT:
        raise ValueError(f"rotor_count={rotor_count} exceeds PX4 maximum of {MAX_PX4_ROTOR_COUNT}")

    saw_any_func = False
    for prefix in pwm_prefixes:
        motor_to_phys: dict[int, list[int]] = {}
        bank_has_func = False
        for ch in range(1, 17):
            fn = _int_param(params, f"{prefix}_FUNC{ch}")
            if fn is not None:
                bank_has_func = True
                saw_any_func = True
                if 101 <= fn <= 112:
                    motor_to_phys.setdefault(fn - 101, []).append(ch - 1)
        if not bank_has_func or not motor_to_phys:
            continue
        unique_per_motor = all(len(phys_list) == 1 for phys_list in motor_to_phys.values())
        if unique_per_motor and len(motor_to_phys) >= rotor_count:
            sorted_motors = sorted(motor_to_phys)
            all_phys = [motor_to_phys[m][0] for m in sorted_motors]
            if len(set(all_phys)) == len(sorted_motors):
                bank_mins = [_float_param(params, f"{prefix}_MIN{ch}") for ch in range(1, 17)]
                bank_maxs = [_float_param(params, f"{prefix}_MAX{ch}") for ch in range(1, 17)]
                fb_min = next((v for v in bank_mins if v is not None), 1000.0)
                fb_max = next((v for v in bank_maxs if v is not None), 2000.0)
                motor_map = tuple(
                    (
                        m,
                        motor_to_phys[m][0],
                        fb_min
                        if (vmin := _float_param(params, f"{prefix}_MIN{motor_to_phys[m][0] + 1}")) is None
                        else vmin,
                        fb_max
                        if (vmax := _float_param(params, f"{prefix}_MAX{motor_to_phys[m][0] + 1}")) is None
                        else vmax,
                    )
                    for m in sorted_motors
                )
                contiguous_entries = (
                    [next(entry for entry in motor_map if entry[0] == m) for m in range(rotor_count)]
                    if all(m in motor_to_phys for m in range(rotor_count))
                    else list(motor_map[:rotor_count])
                )
                phys_indices = tuple(entry[1] for entry in contiguous_entries)
                out_min = tuple(entry[2] for entry in contiguous_entries)
                out_max = tuple(entry[3] for entry in contiguous_entries)
                return out_min, out_max, phys_indices, motor_map, True, False, prefix

    if saw_any_func:
        # Motor function parameters exist but don't unambiguously map all K motors on one bank.
        return tuple([1000.0] * rotor_count), tuple([2000.0] * rotor_count), (), (), False, True, "ambiguous_func"

    for prefix in pwm_prefixes:
        mins = [_float_param(params, f"{prefix}_MIN{i}") for i in range(1, rotor_count + 1)]
        maxs = [_float_param(params, f"{prefix}_MAX{i}") for i in range(1, rotor_count + 1)]
        if any(v is not None for v in maxs):
            fallback_min = next((v for v in mins if v is not None), 1000.0)
            fallback_max = next((v for v in maxs if v is not None), 2000.0)
            out_min = tuple(fallback_min if v is None else v for v in mins)
            out_max = tuple(fallback_max if v is None else v for v in maxs)
            return out_min, out_max, tuple(range(rotor_count)), (), False, False, prefix
    return (
        tuple([1000.0] * rotor_count),
        tuple([2000.0] * rotor_count),
        tuple(range(rotor_count)),
        (),
        False,
        False,
        "default",
    )


def _recover_battery_metadata(
    ulog: Any, params: dict[str, Any]
) -> tuple[tuple[int, ...], tuple[int | None, ...], tuple[float | None, ...], str]:
    """Recover pack-ID-aligned battery cell counts, capacities, and a generic pack summary."""
    bat_topics = sorted(
        (d for d in ulog.data_list if d.name == "battery_status"),
        key=lambda d: d.multi_id,
    )
    bat_by_id = {bt.multi_id: bt for bt in bat_topics}
    param_pack_ids = {
        idx - 1
        for idx in range(1, 5)
        if _int_param(params, f"BAT{idx}_N_CELLS") is not None or _float_param(params, f"BAT{idx}_CAPACITY") is not None
    }
    pack_ids = tuple(sorted(set(bat_by_id) | param_pack_ids))

    cells: list[int | None] = []
    caps: list[float | None] = []
    active_voltage = False
    for pid in pack_ids:
        pnum = pid + 1
        topic = bat_by_id.get(pid)
        pack_cells = _int_param(params, f"BAT{pnum}_N_CELLS")
        if pack_cells is not None and pack_cells <= 0:
            pack_cells = None
        if pack_cells is None and topic is not None and "cell_count" in topic.data:
            cc = np.asarray(topic.data["cell_count"], dtype=np.float64)
            cc_pos = cc[np.isfinite(cc) & (cc > 0)]
            if cc_pos.size > 0:
                pack_cells = round(float(np.median(cc_pos)))
        cells.append(pack_cells)

        min_v_thresh = max(0.5, 1.5 * pack_cells) if pack_cells is not None else 0.5
        if topic is not None:
            v = np.asarray(topic.data.get("voltage_v", ()), dtype=np.float64)
            if np.any(np.isfinite(v) & (v > min_v_thresh)):
                active_voltage = True

        pack_cap: float | None = None
        if topic is not None and "capacity" in topic.data:
            cap = np.asarray(topic.data["capacity"], dtype=np.float64)
            cap_pos = cap[np.isfinite(cap) & (cap > 100.0)]
            if cap_pos.size > 0:
                pack_cap = float(np.median(cap_pos))
        if pack_cap is None:
            cap_p = _float_param(params, f"BAT{pnum}_CAPACITY")
            if cap_p is not None and cap_p > 100.0:
                pack_cap = cap_p
        caps.append(None if pack_cap is None else round(pack_cap, 1))

    known_cells = [c for c in cells if c is not None]
    known_caps = [c for c in caps if c is not None]
    n_cells = max(known_cells) if known_cells else None
    cap_med = float(np.median(known_caps)) if known_caps else None
    if bat_topics and not active_voltage:
        summary = "bench_psu"
    elif n_cells is not None and cap_med is not None:
        summary = f"{n_cells}S-{round(cap_med)}mAh"
    elif n_cells is not None:
        summary = f"{n_cells}S"
    elif cap_med is not None:
        summary = f"{round(cap_med)}mAh"
    else:
        summary = "unknown"
    return pack_ids, tuple(cells), tuple(caps), summary


def _recover_rho(ulog: Any) -> tuple[float, str]:
    """Recover median air density from ``vehicle_air_data.rho``, falling back to standard sea-level density."""
    for topic in ulog.data_list:
        if topic.name == "vehicle_air_data" and "rho" in topic.data:
            vals = np.asarray(topic.data["rho"], dtype=np.float64)
            valid = vals[np.isfinite(vals) & (vals > 0.2) & (vals < 2.5)]
            if valid.size > 0:
                return float(np.median(valid)), "vehicle_air_data"
    return RHO_STD_KG_M3, "std_fallback"


def _topic_rates_and_duration(ulog: Any) -> tuple[dict[str, float], float]:
    """Compute representative logging rates for key topics and total log duration in seconds."""
    rates: dict[str, float] = {}
    t_min: float | None = None
    t_max: float | None = None
    for topic in ulog.data_list:
        ts = np.asarray(topic.data.get("timestamp", ()), dtype=np.float64)
        if ts.size == 0:
            continue
        first_s = float(ts[0]) * 1e-6
        last_s = float(ts[-1]) * 1e-6
        if last_s > first_s:
            t_min = first_s if t_min is None else min(t_min, first_s)
            t_max = last_s if t_max is None else max(t_max, last_s)
        if topic.name in _RATE_TOPICS:
            dur = last_s - first_s
            hz = float((ts.size - 1) / dur) if (ts.size > 1 and dur > 0.0) else 0.0
            prev = rates.get(topic.name)
            if prev is None or hz > prev:
                rates[topic.name] = round(hz, 2)
    duration = max(0.0, (t_max - t_min)) if (t_min is not None and t_max is not None) else 0.0
    return rates, round(duration, 2)


def recover_flight_config(
    ulog_or_path: Any,
    *,
    log_path: str | Path | None = None,
    pwm_prefixes: Sequence[str] = DEFAULT_PWM_PREFIXES,
) -> FlightConfig:
    """Recover propulsion, battery, logging, and atmospheric metadata from a PX4 ULog.

    Args:
        ulog_or_path: Path to a ``.ulg`` file or an already-loaded ``pyulog.ULog`` instance.
        log_path: Optional explicit path label recorded on :class:`FlightConfig`.
        pwm_prefixes: Ordered PX4 parameter prefixes checked for ``<PREFIX>_MIN{i}`` / ``<PREFIX>_MAX{i}``.
            Defaults to ``("PWM_MAIN", "PWM_AUX")``.

    Returns:
        Recovered :class:`FlightConfig`.
    """
    ulog, path_label = _ensure_ulog(ulog_or_path, log_path=log_path)
    params: dict[str, Any] = dict(getattr(ulog, "initial_parameters", {}))
    info: dict[str, Any] = dict(getattr(ulog, "msg_info_dict", {}))

    sys_autostart = _int_param(params, "SYS_AUTOSTART")
    sdlog_profile = _int_param(params, "SDLOG_PROFILE")
    high_rate = bool(sdlog_profile is not None and (sdlog_profile & (SYSID_LOG_BIT | HIGH_RATE_LOG_BIT)))
    rotor_count = _infer_rotor_count(ulog, params, pwm_prefixes=pwm_prefixes)
    pwm_min, pwm_max, pwm_indices, pwm_motor_map, pwm_verified, pwm_ambiguous, pwm_source = _recover_pwm_bounds(
        params, rotor_count, pwm_prefixes=pwm_prefixes
    )
    thr_mdl_fac = _float_param(params, "THR_MDL_FAC") or 0.0
    mpc_thr_hover = _float_param(params, "MPC_THR_HOVER")
    pack_ids, n_cells, cap_mah, pack_summary = _recover_battery_metadata(ulog, params)
    rho, rho_source = _recover_rho(ulog)
    rates, duration_s = _topic_rates_and_duration(ulog)

    def _str_info(key: str) -> str | None:
        raw = info.get(key)
        return None if raw is None else str(raw)

    return FlightConfig(
        log_path=path_label,
        sys_autostart=sys_autostart,
        ver_sw=_str_info("ver_sw"),
        ver_hw=_str_info("ver_hw"),
        sys_uuid=_str_info("sys_uuid"),
        sdlog_profile=sdlog_profile,
        high_rate_logging=high_rate,
        rotor_count=rotor_count,
        pwm_min_us=pwm_min,
        pwm_max_us=pwm_max,
        pwm_source=pwm_source,
        thr_mdl_fac=thr_mdl_fac,
        mpc_thr_hover=mpc_thr_hover,
        battery_n_cells=n_cells,
        battery_capacity_mah=cap_mah,
        battery_pack_summary=pack_summary,
        rho_kg_m3=rho,
        rho_source=rho_source,
        duration_s=duration_s,
        topic_rates_hz=rates,
        battery_pack_ids=pack_ids,
        pwm_output_indices=pwm_indices,
        pwm_mapping_verified=pwm_verified,
        pwm_mapping_ambiguous=pwm_ambiguous,
        pwm_motor_map=pwm_motor_map,
    )
