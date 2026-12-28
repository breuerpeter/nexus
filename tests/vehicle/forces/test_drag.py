"""Airframe aerodynamic drag: kernel math, batched parity, closed-loop physics, and Universal Scene Description (USD) checks.

PYTEST_DONT_REWRITE: this module defines a ``@wp.kernel``; pytest's assertion rewriting feeds Warp's
codegen an exec()-compiled module, which Warp refuses.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from nexus_uav._src.api.sim import Sim
from nexus_uav._src.build.assembly import build_loop
from nexus_uav._src.build.components import resolve_components
from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.physics.physics import NewtonPhysics
from nexus_uav._src.physics.vehicle import VehicleUsd
from nexus_uav._src.usd.reader import read_declarations
from nexus_uav._src.vehicle.forces import STANDARD_AIR_DENSITY, AirframeDrag, airframe_drag_force
from nexus_uav._src.vehicle.propulsion import RotorPropulsion
from nexus_uav._src.vehicle.rotors import hover_joint_velocities, quat_to_R
from tests.usd import sensor_vehicle as sv
from tests.vehicle import quad

pytestmark = pytest.mark.usefixtures("warp_cpu")

CONFORMANCE = Path(__file__).resolve().parents[2] / "usd" / "conformance.usda"
_FREE_CFG = {
    "physics": {
        "dt": 0.004,
        "force_cpu": True,
        "contacts": False,
        "solver": "mujoco",
        "spawn": {"pos": [0.0, 0.0, 50.0]},
    }
}


@wp.kernel
def _eval_drag(
    v_body: wp.vec3, linear_drag: wp.vec3, drag_area: wp.vec3, air_density: float, out: wp.array(dtype=wp.vec3)
):
    out[0] = airframe_drag_force(v_body, linear_drag, drag_area, air_density)


def _run_drag_func(v_body, linear_drag, drag_area, air_density: float = STANDARD_AIR_DENSITY) -> np.ndarray:
    out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(
        _eval_drag,
        dim=1,
        inputs=(wp.vec3(*v_body), wp.vec3(*linear_drag), wp.vec3(*drag_area), float(air_density)),
        outputs=(out,),
    )
    return out.numpy()[0]


def _author_free_body(path: Path, *, mass: float = 2.0) -> Path:
    """Author a minimal single-body Universal Scene Description (USD) vehicle with one free rigid body."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Vehicle").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    body = UsdGeom.Cube.Define(stage, "/Vehicle/body")
    body.GetSizeAttr().Set(0.2)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass_api.GetMassAttr().Set(float(mass))
    mass_api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0.05, 0.05, 0.08))
    stage.GetRootLayer().Save()
    return path


def _author_drag_overlay(
    path: Path, base: Path | None, *, linear_drag=(0.0, 0.0, 0.0), drag_area=(0.0, 0.0, 0.0)
) -> Path:
    """Author a USD layer applying ``NexusDragAPI`` to ``/Vehicle/body``."""
    sublayers = f"    subLayers = [@{base}@]\n" if base is not None else ""
    lx, ly, lz = linear_drag
    ax, ay, az = drag_area
    path.write_text(
        f'#usda 1.0\n(\n    defaultPrim = "Vehicle"\n    metersPerUnit = 1\n    upAxis = "Z"\n{sublayers})\n\n'
        'over "Vehicle"\n{\n    over "body" (\n        prepend apiSchemas = ["NexusDragAPI"]\n    )\n    {\n'
        f"        float3 nexus:linearDrag = ({lx}, {ly}, {lz})\n"
        f"        float3 nexus:dragArea = ({ax}, {ay}, {az})\n    }}\n}}\n"
    )
    return path


def _free_body_model(mass: float = 2.0, label: str = "/Vehicle/body"):
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, 0.0)
    body = builder.add_link(mass=mass, inertia=wp.mat33(np.eye(3) * 0.05), label=label)
    builder.add_articulation([builder.add_joint_free(body)])
    return builder.finalize(device="cpu")


def test_zero_drag_and_zero_velocity_return_zero():
    """Zero coefficients or zero velocity produce an exact zero drag force."""
    np.testing.assert_array_equal(_run_drag_func((8.0, -5.0, 3.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), np.zeros(3))
    np.testing.assert_array_equal(_run_drag_func((0.0, 0.0, 0.0), (0.5, 0.8, 1.2), (0.2, 0.3, 0.4)), np.zeros(3))


def test_analytical_linear_quadratic_and_combined_drag_on_all_three_axes():
    """Body-frame linear, quadratic, and combined drag match hand-computed values on all three axes."""
    np.testing.assert_allclose(
        _run_drag_func((8.0, -3.5, 2.25), (0.4, 0.6, 1.2), (0.0, 0.0, 0.0)), [-3.2, 2.1, -2.7], rtol=1e-6
    )
    # -0.5 * 1.225 * (0.2, 0.3, 0.5) * |v| * v at v = (8, -4, 2) => (-7.84, +2.94, -1.225)
    np.testing.assert_allclose(
        _run_drag_func((8.0, -4.0, 2.0), (0.0, 0.0, 0.0), (0.2, 0.3, 0.5)), [-7.84, 2.94, -1.225], rtol=1e-6
    )
    # Combined at v = (8, -4, 2): linear (-3.2, 2.4, -2.4) + quadratic (-7.84, 2.94, -1.225)
    np.testing.assert_allclose(
        _run_drag_func((8.0, -4.0, 2.0), (0.4, 0.6, 1.2), (0.2, 0.3, 0.5)), [-11.04, 5.34, -3.625], rtol=1e-6
    )


def test_arbitrary_body_rotation_and_wrench_accumulation():
    """Drag rotates through an arbitrary 3D attitude, dissipates power, and adds into existing ``body_f``."""
    model = _free_body_model()
    state = model.state()
    q = wp.normalize(
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(37.0))
        * wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(-23.0))
        * wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(14.0))
    )
    v_world = np.array([6.5, -4.2, 1.8], dtype=np.float64)
    linear = np.array([0.3, 0.7, 1.1], dtype=np.float64)
    area = np.array([0.15, 0.25, 0.45], dtype=np.float64)

    state.body_q.assign(np.array([[0.0, 0.0, 5.0, q[0], q[1], q[2], q[3]]], dtype=np.float32))
    state.body_qd.assign(np.array([[*v_world, 0.5, -0.3, 0.2]], dtype=np.float32))
    existing = np.array([1.0, -2.0, 3.0, 0.1, 0.2, 0.3], dtype=np.float32)
    state.body_f.assign(existing[None, :])

    AirframeDrag(model, "/Vehicle/body", linear_drag=tuple(linear), drag_area=tuple(area)).add(state)

    rot = quat_to_R([q[0], q[1], q[2], q[3]])
    v_body = rot.T @ v_world
    expected_world = rot @ (-linear * v_body - 0.5 * STANDARD_AIR_DENSITY * area * np.abs(v_body) * v_body)
    result = state.body_f.numpy()[0]

    np.testing.assert_allclose(result[:3], existing[:3] + expected_world, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(result[3:], existing[3:])
    assert float(np.dot(expected_world, v_world)) < 0.0


def test_batched_multi_env_matches_independent_single_env_runs_bit_for_bit(tmp_path):
    """A batched ``num_envs=4`` drag run matches four independent ``num_envs=1`` runs bit-for-bit."""
    usd_path = _author_free_body(tmp_path / "body.usda", mass=2.0)
    linear, area = (0.25, 0.4, 0.9), (0.18, 0.22, 0.35)
    quats = [
        wp.quat_identity(),
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7),
        wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -0.4),
        wp.normalize(wp.quat(0.2, -0.3, 0.4, 0.85)),
    ]
    vels = [(8.0, 0.0, 0.0), (-5.5, 3.2, 1.1), (2.0, -7.5, -2.5), (4.0, 4.0, -3.0)]

    def _run_batch(env_indices: list[int]):
        n = len(env_indices)
        phys = NewtonPhysics(
            vehicle_usd=VehicleUsd({"usd_path": str(usd_path)}),
            cfg=_FREE_CFG,
            use_mujoco_cpu=False,
            deterministic=True,
            num_envs=n,
            env_spacing=(0.0, 0.0, 0.0),
        )
        drag = AirframeDrag(phys.model, "/Vehicle/body", linear_drag=linear, drag_area=area, num_envs=n)
        free_roots = phys._base_free_joints()
        qs, qds = phys.model.joint_q_start.numpy(), phys.model.joint_qd_start.numpy()
        jq, jqd = phys.state0.joint_q.numpy().copy(), phys.state0.joint_qd.numpy().copy()
        for slot, env in enumerate(env_indices):
            q0, qd0 = int(qs[free_roots[slot]]), int(qds[free_roots[slot]])
            qi = quats[env]
            jq[q0 : q0 + 7] = [0.0, 0.0, 10.0, qi[0], qi[1], qi[2], qi[3]]
            jqd[qd0 : qd0 + 6] = [*vels[env], 0.0, 0.0, 0.0]
        phys.state0.joint_q.assign(jq)
        phys.state0.joint_qd.assign(jqd)
        newton.eval_fk(phys.model, phys.state0.joint_q, phys.state0.joint_qd, phys.state0)
        phys.clear_forces(phys.state0)
        drag.add(phys.state0)
        first_wrench = phys.state0.body_f.numpy().copy()
        for _ in range(10):
            phys.clear_forces(phys.state0)
            drag.add(phys.state0)
            phys.step(phys.state0, 0.004)
        return first_wrench, phys.state0.body_qd.numpy().copy()

    batched_f, batched_qd = _run_batch([0, 1, 2, 3])
    for env in range(4):
        single_f, single_qd = _run_batch([env])
        np.testing.assert_array_equal(batched_f[env], single_f[0])
        np.testing.assert_array_equal(batched_qd[env], single_qd[0])


def _fly_free_body_horizontal(usd_path: Path, *, v0: float = 8.0, steps: int = 500):
    """Launch a free-flying single-body USD at horizontal speed ``v0`` and return ``(times, vx)``."""
    loop = build_loop("body", _FREE_CFG, VehicleUsd({"usd_path": str(usd_path)}), controllers=[quad.Commands((0.0,))])
    with Sim._from_loop(loop) as sim:
        sim.start()
        hist0 = sim["vehicle/body/body"].history_arrays()["t"]
        n0, t_launch = len(hist0), float(hist0[-1])
        phys = loop.physics
        qd0 = int(phys.model.joint_qd_start.numpy()[phys._base_free_joints()[0]])
        jqd = phys.state0.joint_qd.numpy().copy()
        jqd[qd0 : qd0 + 6] = [v0, 0.0, 0.0, 0.0, 0.0, 0.0]
        phys.state0.joint_qd.assign(jqd)
        newton.eval_fk(phys.model, phys.state0.joint_q, phys.state0.joint_qd, phys.state0)
        for _ in range(steps):
            sim.step()
        arr = sim["vehicle/body/body"].history_arrays()
        return arr["t"][n0:].astype(np.float64) - t_launch, arr["linear_velocity"][n0:, 0].astype(np.float64)


def test_closed_loop_free_body_matches_analytical_ode_and_coasts_without_drag(tmp_path):
    """A level body launched at 8 m/s coasts without drag and matches the analytical drag curve."""
    mass, v0 = 2.0, 8.0
    base = _author_free_body(tmp_path / "base.usda", mass=mass)

    _, vx_coast = _fly_free_body_horizontal(base, v0=v0)
    np.testing.assert_allclose(vx_coast, v0, atol=1e-5)

    # Quadratic drag: v(t) = v0 / (1 + k * v0 * t), k = rho * A_x / (2 * m).
    area_x = 0.4
    t_quad, vx_quad = _fly_free_body_horizontal(
        _author_drag_overlay(tmp_path / "quad_drag.usda", base, drag_area=(area_x, area_x, 0.6)), v0=v0
    )
    k = STANDARD_AIR_DENSITY * area_x / (2.0 * mass)
    np.testing.assert_allclose(vx_quad, v0 / (1.0 + k * v0 * t_quad), rtol=3e-3, atol=1e-2)
    assert vx_quad[-1] < 3.0

    # Linear drag: v(t) = v0 * exp(-c * t / m).
    c_x = 1.5
    t_lin, vx_lin = _fly_free_body_horizontal(
        _author_drag_overlay(tmp_path / "lin_drag.usda", base, linear_drag=(c_x, c_x, 2.0)), v0=v0
    )
    np.testing.assert_allclose(vx_lin, v0 * np.exp(-c_x * t_lin / mass), rtol=3e-3, atol=1e-2)
    assert vx_lin[-1] < 2.0


def test_quad_with_drag_layer_slows_horizontal_flight_and_adds_no_segment(tmp_path, caplog):
    """Applying ``NexusDragAPI`` to a quad via a USD layer slows 8 m/s flight and adds no host stage or segment."""
    base = quad.author(tmp_path / "quad.usda")
    stage = Usd.Stage.Open(str(base))
    UsdGeom.Scope.Define(stage, f"{quad.ROOT}/Controller").GetPrim().AddAppliedSchema("NexusPx4API_1")
    stage.GetRootLayer().Save()
    drag_layer = _author_drag_overlay(
        tmp_path / "drag_layer.usda", None, linear_drag=(0.2, 0.2, 0.3), drag_area=(0.3, 0.3, 0.5)
    )

    class _ZeroCommands(quad.Commands):
        def __init__(self, **kwargs):
            super().__init__((0.0,) * 4)

    def _plan(layer: str | None) -> str:
        caplog.clear()
        with (
            caplog.at_level(logging.INFO, logger="nexus"),
            Sim(
                str(base),
                scene=sv.SCENE,
                device="cpu",
                max_steps=2,
                layer=layer,
                registry=Registry({"NexusPx4API_1": _ZeroCommands}),
            ) as sim,
        ):
            sim.run()
        return next(m for m in (r.getMessage() for r in caplog.records) if m.startswith("stage plan:"))

    def _segments(plan: str) -> list[str]:
        parts = [part.rstrip(")") for part in plan.removeprefix("stage plan: ").split(") ")]
        return [part if part.startswith("host(") else part.split("(")[0] for part in parts]

    plain_plan, drag_plan = _plan(None), _plan(str(drag_layer))
    assert "airframe_drag" in drag_plan and _segments(drag_plan) == _segments(plain_plan)

    composed = _author_drag_overlay(tmp_path / "quad_with_drag.usda", base, drag_area=(0.35, 0.35, 0.5))

    def _fly_quad_horizontal(usd_path: Path) -> float:
        vusd = VehicleUsd({"usd_path": str(usd_path)})
        loop = build_loop("quad", _FREE_CFG, vusd, controllers=[quad.Commands((0.0,) * 4)], max_steps=250)
        phys = loop.physics
        qd0 = int(phys.model.joint_qd_start.numpy()[phys._base_free_joints()[0]])
        phys.set_initial_joint_qd({**hover_joint_velocities(phys.model, vusd), qd0: 8.0})
        with Sim._from_loop(loop) as sim:
            sim.run()
            return float(sim["vehicle/body/body"].history_arrays()["linear_velocity"][-1, 0])

    assert _fly_quad_horizontal(base) == pytest.approx(8.0, abs=1e-4)
    assert _fly_quad_horizontal(composed) < 4.0


def test_usd_schema_resolution_and_parameter_validation(tmp_path):
    """``NexusDragAPI`` resolves through the default registry, falls back to zero, and rejects invalid inputs."""
    (spec,) = [s for s in resolve_components(CONFORMANCE) if s.schema == "NexusDragAPI"]
    assert spec.cls is AirframeDrag
    np.testing.assert_allclose(list(spec.kwargs["linear_drag"]), [0.1, 0.1, 0.2], rtol=1e-6)
    np.testing.assert_allclose(list(spec.kwargs["drag_area"]), [0.05, 0.05, 0.1], rtol=1e-6)

    defaults_usd = _author_free_body(tmp_path / "defaults.usda")
    stage = Usd.Stage.Open(str(defaults_usd))
    stage.GetPrimAtPath("/Vehicle/body").ApplyAPI("NexusDragAPI")
    stage.GetRootLayer().Save()
    (default_spec,) = [s for s in resolve_components(defaults_usd) if s.schema == "NexusDragAPI"]
    assert tuple(default_spec.kwargs["linear_drag"]) == (0.0, 0.0, 0.0)
    assert tuple(default_spec.kwargs["drag_area"]) == (0.0, 0.0, 0.0)

    model = _free_body_model()
    AirframeDrag(model, "/Vehicle/body")

    for bad in ((-0.1, 0.0, 0.0), (0.0, float("nan"), 0.0), (0.0, 0.0, float("inf")), (0.0, 0.0), (True, 0.0, 0.0)):
        with pytest.raises(ValueError, match="nexus:linearDrag"):
            AirframeDrag(model, "/Vehicle/body", linear_drag=bad)
        with pytest.raises(ValueError, match="nexus:dragArea"):
            AirframeDrag(model, "/Vehicle/body", drag_area=bad)

    for bad_rho in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="air_density"):
            AirframeDrag(model, "/Vehicle/body", air_density=bad_rho)

    with pytest.raises(ValueError, match="NexusDragAPI"):
        AirframeDrag(model, "/Vehicle")

    bad_scope = tmp_path / "scope_drag.usda"
    sc_stage = Usd.Stage.CreateNew(str(bad_scope))
    UsdGeom.Scope.Define(sc_stage, "/Vehicle/DragScope").GetPrim().ApplyAPI("NexusDragAPI")
    sc_stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="Xformable"):
        read_declarations(bad_scope)


def test_non_rigid_prim_and_scene_body_sharing_suffix_are_rejected(tmp_path):
    """Non-rigid declaring prims fail in ``from_usd``, and scene bodies sharing a path suffix are never bound."""
    # Vehicle has a non-rigid /Vehicle/body Xform holding a rigid /Vehicle/body/body_frd; scene has /World/Crate/body.
    vehicle_usd = tmp_path / "nested_body.usda"
    stage = Usd.Stage.CreateNew(str(vehicle_usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Vehicle").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    parent = UsdGeom.Xform.Define(stage, "/Vehicle/body").GetPrim()
    parent.ApplyAPI("NexusDragAPI")
    parent.GetAttribute("nexus:dragArea").Set(Gf.Vec3f(0.2, 0.2, 0.2))
    child = UsdGeom.Cube.Define(stage, "/Vehicle/body/body_frd").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(child)
    UsdPhysics.MassAPI.Apply(child).GetMassAttr().Set(2.0)
    stage.GetRootLayer().Save()

    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, 0.0)
    crate = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.05), label="/World/Crate/body")
    builder.add_articulation([builder.add_joint_free(crate)])
    airframe = builder.add_link(mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05), label="/Vehicle/body/body_frd")
    builder.add_articulation([builder.add_joint_free(airframe)])
    model = builder.finalize(device="cpu")

    # Direct construction refuses to bind /World/Crate/body via path-suffix fallback.
    with pytest.raises(ValueError, match="no rigid body of that path"):
        AirframeDrag(model, "/Vehicle/body", drag_area=(0.2, 0.2, 0.2))

    # from_usd also rejects the non-rigid declaring prim before matching.
    ctx = BuildContext(stage=Usd.Stage.Open(str(vehicle_usd)), model=model, num_envs=1).for_prim("/Vehicle/body")
    with pytest.raises(ValueError, match="RigidBodyAPI"):
        AirframeDrag.from_usd(ctx, {"linear_drag": (0.0, 0.0, 0.0), "drag_area": (0.2, 0.2, 0.2)})

    # A rigid body with rigidBodyEnabled set to false also fails in from_usd.
    disabled_usd = _author_free_body(tmp_path / "disabled_body.usda")
    dstage = Usd.Stage.Open(str(disabled_usd))
    dbody = dstage.GetPrimAtPath("/Vehicle/body")
    dbody.ApplyAPI("NexusDragAPI")
    UsdPhysics.RigidBodyAPI(dbody).CreateRigidBodyEnabledAttr(False)
    dstage.GetRootLayer().Save()
    dctx = BuildContext(stage=Usd.Stage.Open(str(disabled_usd)), model=model, num_envs=1).for_prim("/Vehicle/body")
    with pytest.raises(ValueError, match="rigidBodyEnabled"):
        AirframeDrag.from_usd(dctx, {"linear_drag": (0.0, 0.0, 0.0), "drag_area": (0.2, 0.2, 0.2)})

    # When /Vehicle/body is a real rigid body alongside scene bodies /World/Crate/body and /World/Vehicle/body,
    # only /Vehicle/body receives the drag wrench.
    mixed = newton.ModelBuilder()
    mixed.gravity = (0.0, 0.0, 0.0)
    for label in ("/World/Crate/body", "/World/Vehicle/body", "/Vehicle/body"):
        link = mixed.add_link(mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05), label=label)
        mixed.add_articulation([mixed.add_joint_free(link)])
    mixed_model = mixed.finalize(device="cpu")
    state = mixed_model.state()
    state.body_q.assign(np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 1)))
    state.body_qd.assign(np.tile(np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1)))
    state.body_f.zero_()
    AirframeDrag(mixed_model, "/Vehicle/body", linear_drag=(1.0, 0.0, 0.0)).add(state)
    forces = state.body_f.numpy()
    np.testing.assert_array_equal(forces[0], np.zeros(6))
    np.testing.assert_array_equal(forces[1], np.zeros(6))
    np.testing.assert_allclose(forces[2, :3], [-5.0, 0.0, 0.0], rtol=1e-6)

    # Without an exact match: /env_0/Vehicle/body matches while scene /World/Vehicle/body and /World/Vehicle_crate/body
    # stay untouched (both when inferring num_envs and with explicit num_envs=1).
    env_only = newton.ModelBuilder()
    env_only.gravity = (0.0, 0.0, 0.0)
    for label in ("/World/Vehicle/body", "/World/Vehicle_crate/body", "/env_0/Vehicle/body"):
        link = env_only.add_link(mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05), label=label)
        env_only.add_articulation([env_only.add_joint_free(link)])
    env_only_model = env_only.finalize(device="cpu")
    env_state = env_only_model.state()
    env_state.body_q.assign(np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 1)))
    env_state.body_qd.assign(np.tile(np.array([4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1)))
    env_state.body_f.zero_()
    drag_env = AirframeDrag(env_only_model, "/Vehicle/body", linear_drag=(1.0, 0.0, 0.0))
    assert drag_env.num_envs == 1
    drag_env.add(env_state)
    env_forces = env_state.body_f.numpy()
    np.testing.assert_array_equal(env_forces[0], np.zeros(6))
    np.testing.assert_array_equal(env_forces[1], np.zeros(6))
    np.testing.assert_allclose(env_forces[2, :3], [-4.0, 0.0, 0.0], rtol=1e-6)
    assert AirframeDrag(env_only_model, "/Vehicle/body", linear_drag=(1.0, 0.0, 0.0), num_envs=1).num_envs == 1


def test_mixed_exact_and_clone_layouts_and_renamed_env_mounts_all_receive_drag():
    """Exact + prefixed + numeric clones and Isaac-style ``/World/envs/env_N/Robot`` mounts all bind cleanly."""
    # Mixed layout matching test_propulsion.py: exact + env_1 prefixed + numeric suffix clone, plus a scene bystander.
    mixed = newton.ModelBuilder()
    mixed.gravity = (0.0, 0.0, 0.0)
    labels = ("/quad/Physics/base", "/env_1/quad/Physics/base", "/quad_1/Physics/base", "/World/quad/Physics/base")
    for label in labels:
        link = mixed.add_link(mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05), label=label)
        mixed.add_articulation([mixed.add_joint_free(link)])
    model = mixed.finalize(device="cpu")
    drag = AirframeDrag(model, "/quad/Physics/base", linear_drag=(2.0, 0.0, 0.0), num_envs=3)
    assert drag.num_envs == 3
    state = model.state()
    state.body_q.assign(np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1)))
    state.body_qd.assign(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [9.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )
    state.body_f.zero_()
    drag.add(state)
    forces = state.body_f.numpy()
    np.testing.assert_allclose(forces[0, :3], [-2.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(forces[1, :3], [-4.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(forces[2, :3], [-6.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_array_equal(forces[3], np.zeros(6))

    # Root-renamed env mounts (/World/envs/env_N/Robot/body_frd) bind while scene /World/Crate/body_frd stays untouched.
    rl = newton.ModelBuilder()
    rl.gravity = (0.0, 0.0, 0.0)
    for label in ("/World/Crate/body_frd", "/World/envs/env_0/Robot/body_frd", "/World/envs/env_1/Robot/body_frd"):
        link = rl.add_link(mass=2.0, inertia=wp.mat33(np.eye(3) * 0.05), label=label)
        rl.add_articulation([rl.add_joint_free(link)])
    rl_model = rl.finalize(device="cpu")
    rl_drag = AirframeDrag(rl_model, "/astro_max/body_frd", linear_drag=(1.5, 0.0, 0.0), num_envs=2)
    rl_state = rl_model.state()
    rl_state.body_q.assign(np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (3, 1)))
    rl_state.body_qd.assign(np.tile(np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (3, 1)))
    rl_state.body_f.zero_()
    rl_drag.add(rl_state)
    rl_forces = rl_state.body_f.numpy()
    np.testing.assert_array_equal(rl_forces[0], np.zeros(6))
    np.testing.assert_allclose(rl_forces[1, :3], [-3.0, 0.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(rl_forces[2, :3], [-3.0, 0.0, 0.0], rtol=1e-6)


def test_rotor_propulsion_supports_nexus_drag_api_parity_tape_and_validation(tmp_path):
    """``RotorPropulsion`` builds ``AirframeDrag``, matches ``rollout_open_loop`` and 1-env ``Sim`` bit-for-bit, and differentiates on ``wp.Tape``."""
    import nexus_uav as nx
    from nexus_uav._src.core import Clock, Loop, TickEngine
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.recording import Recorder

    base = quad.author(tmp_path / "quad.usda")
    lin_d, area_d = (0.35, 0.45, 0.6), (0.25, 0.30, 0.5)
    composed = _author_drag_overlay(tmp_path / "quad_drag.usda", base, linear_drag=lin_d, drag_area=area_d)

    # Validation: non-rigid NexusDragAPI prim fails in RotorPropulsion via AirframeDrag.from_usd.
    bad_stage = Usd.Stage.Open(str(quad.author(tmp_path / "bad_drag.usda")))
    UsdGeom.Xform.Define(bad_stage, f"{quad.ROOT}/NotRigid").GetPrim().ApplyAPI("NexusDragAPI")
    bad_stage.GetRootLayer().Save()
    phys_bad = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(tmp_path / "bad_drag.usda")}), cfg=_FREE_CFG, use_mujoco_cpu=False)  # fmt: skip
    with pytest.raises(ValueError, match="RigidBodyAPI"):
        RotorPropulsion(phys_bad.model, tmp_path / "bad_drag.usda")

    # Batched (num_envs=2) RotorPropulsion matches rollout_open_loop and 1-env Sim bit-for-bit.
    cmds = np.array([[[0.55, 0.50, 0.55, 0.50]] * 15, [[0.70, 0.65, 0.60, 0.75]] * 15], dtype=np.float32)
    init_pos = np.array([[0.0, 0.0, 20.0], [1.0, -0.5, 18.0]], dtype=np.float32)
    init_quat = np.array([[1.0, 0.0, 0.0, 0.0], [0.95, 0.1, -0.2, 0.21794495]], dtype=np.float32)
    init_quat /= np.linalg.norm(init_quat, axis=1, keepdims=True)
    init_vel = np.array([[8.0, -2.0, 0.5], [-4.0, 6.0, -1.0]], dtype=np.float32)
    init_ang = np.array([[0.1, -0.1, 0.2], [-0.2, 0.15, -0.1]], dtype=np.float32)
    init_w = np.array([[220.0] * 4, [260.0, 250.0, 240.0, 270.0]], dtype=np.float32)

    class _Replay(Component):
        name = "replay"

        def __init__(self, trace: np.ndarray) -> None:
            self._trace = trace
            self._i = 0
            self.controls = Signal("controls", wp.float32, shape=(trace.shape[0], trace.shape[2]))

        def _write(self, tick) -> None:
            if self._i < self._trace.shape[1]:
                self.controls.write(self._trace[:, self._i, :])
                self._i += 1

        def stages(self) -> list[Stage]:
            return [Stage("replay", "host", self._write, writes=(self.controls,))]

    def _seed_state(phys: NewtonPhysics, pos, quat, vel, ang, w, rotor_dofs):
        roots = phys._base_free_joints()
        qs, qds = phys.model.joint_q_start.numpy(), phys.model.joint_qd_start.numpy()
        jq, jqd = phys.model.joint_q.numpy().copy(), phys.model.joint_qd.numpy().copy()
        for e, r in enumerate(roots):
            q0, qd0 = int(qs[r]), int(qds[r])
            jq[q0 : q0 + 3], jq[q0 + 3 : q0 + 7] = pos[e], quat[e]
            jqd[qd0 : qd0 + 3], jqd[qd0 + 3 : qd0 + 6] = vel[e], ang[e]
            jqd[rotor_dofs[e]] = w[e]
        for dst in (phys.model, phys.state0):
            dst.joint_q.assign(jq)
            dst.joint_qd.assign(jqd)
        newton.eval_fk(phys.model, phys.state0.joint_q, phys.state0.joint_qd, phys.state0)
        phys._snapshot_initial_state()

    # 1. RotorPropulsion inside batched TickEngine.
    phys_rp = NewtonPhysics(
        vehicle_usd=VehicleUsd({"usd_path": str(composed)}),
        cfg={**_FREE_CFG, "scene_usd_path": sv.SCENE},
        use_mujoco_cpu=False,
        deterministic=True,
        num_envs=2,
        env_spacing=(0.0, 0.0, 0.0),
    )
    prop = RotorPropulsion(phys_rp.model, composed)
    assert len(prop.drags) == 1 and prop.drags[0].num_envs == 2
    assert any(st.name == "airframe_drag" for st in prop.stages())
    rec_rp = Recorder()
    eng_rp = TickEngine(
        clock=Clock(0.004), physics=phys_rp, actuators=[prop], controllers=[_Replay(cmds)], recorder=rec_rp, num_envs=2
    )
    eng_rp.build()
    _seed_state(phys_rp, init_pos, init_quat, init_vel, init_ang, init_w, prop.rotor_dofs)
    eng_rp.run_start()
    eng_rp.capture()
    for _ in range(cmds.shape[1]):
        eng_rp.step_once()
    rp_body = rec_rp.histories[f"vehicle/body/{phys_rp.base_body}"].arrays()
    rp_pos = np.swapaxes(rp_body["position"], 0, 1).astype(np.float32)
    rp_vel = np.swapaxes(rp_body["linear_velocity"], 0, 1).astype(np.float32)

    # 2. Standalone RotorPropulsion.step() matches TickEngine bit-for-bit on the same initial state.
    phys_st = NewtonPhysics(
        vehicle_usd=VehicleUsd({"usd_path": str(composed)}),
        cfg={**_FREE_CFG, "scene_usd_path": sv.SCENE},
        use_mujoco_cpu=False,
        deterministic=True,
        num_envs=2,
        env_spacing=(0.0, 0.0, 0.0),
    )
    prop_st = RotorPropulsion(phys_st.model, composed)
    _seed_state(phys_st, init_pos, init_quat, init_vel, init_ang, init_w, prop_st.rotor_dofs)
    for t in range(cmds.shape[1]):
        phys_st.clear_forces(phys_st.state0)
        prop_st.step(phys_st.state0, phys_st.control, wp.array(cmds[:, t, :], dtype=float), 0.004, zero_joint_f=True)
        phys_st.step(phys_st.state0, 0.004)
    st_bases = prop_st.bases.numpy()
    np.testing.assert_array_equal(phys_st.state0.body_q.numpy()[st_bases, :3], rp_pos[:, -1, :])
    np.testing.assert_array_equal(phys_st.state0.body_qd.numpy()[st_bases, :3], rp_vel[:, -1, :])

    # 3. rollout_open_loop matches RotorPropulsion bit-for-bit.
    ro = nx.rollout_open_loop(
        composed,
        nx.RolloutState(init_pos, init_quat, init_vel, init_ang, init_w),
        cmds,
        dt=0.004,
        scene=sv.SCENE,
        device="cpu",
        contacts=False,
        use_mujoco_cpu=False,
    )
    np.testing.assert_array_equal(rp_pos, ro.position)
    np.testing.assert_array_equal(rp_vel, ro.linear_velocity)

    # 4. 1-env Sim (per-rotor Esc/Motor/Propeller + AirframeDrag) matches RotorPropulsion bit-for-bit.
    from nexus_uav._src.build.assembly import elements as build_elements

    for env in range(2):
        vusd = VehicleUsd({"usd_path": str(composed)})
        phys_sim = NewtonPhysics(
            vehicle_usd=vusd, cfg={**_FREE_CFG, "scene_usd_path": sv.SCENE}, use_mujoco_cpu=False, deterministic=True
        )
        c, a, f, links = build_elements(phys_sim, vusd)
        loop = Loop(
            clock=Clock(0.004),
            physics=phys_sim,
            commands=c,
            actuators=a,
            forces=f,
            sensors=[],
            controllers=[_Replay(cmds[env : env + 1])],
            connections=links,
            recorder=Recorder(),
            max_steps=cmds.shape[1],
        )
        with Sim._from_loop(loop) as sim:
            sim._orch.engine.build()
            _seed_state(
                phys_sim,
                init_pos[env : env + 1],
                init_quat[env : env + 1],
                init_vel[env : env + 1],
                init_ang[env : env + 1],
                init_w[env : env + 1],
                prop.rotor_dofs[0:1],
            )
            sim._orch.engine.run_start()
            for _ in range(cmds.shape[1]):
                sim._orch.engine.step_once()
            sim_body = sim[f"vehicle/body/{sim.base_body}"].history_arrays()
        np.testing.assert_array_equal(rp_pos[env], sim_body["position"].astype(np.float32))
        np.testing.assert_array_equal(rp_vel[env], sim_body["linear_velocity"].astype(np.float32))

    # 5. wp.Tape differentiation through RotorPropulsion.step() computes exact analytical drag gradients at v != 0 and v == 0.
    grad_mb = newton.ModelBuilder()
    VehicleUsd({"usd_path": str(composed), "spawn_pos": (0.0, 0.0, 5.0)}).build(grad_mb)
    grad_model = grad_mb.finalize(requires_grad=True)
    grad_prop = RotorPropulsion(grad_model, composed, requires_grad=True)
    base_idx = int(grad_prop.bases.numpy()[0])

    @wp.kernel
    def _dot_base_force(body_f: wp.array(dtype=wp.spatial_vector), idx: int, out: wp.array(dtype=float)):
        f = wp.spatial_top(body_f[idx])
        out[0] = f[0] + 2.0 * f[1] - 3.0 * f[2]

    for v_test in ((6.0, -4.0, 2.0), (0.0, 0.0, 0.0)):
        g_state = grad_model.state(requires_grad=True)
        g_ctrl = grad_model.control(requires_grad=True)
        bq = np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32), (grad_model.body_count, 1))
        bqd = np.zeros((grad_model.body_count, 6), dtype=np.float32)
        bqd[base_idx, :3] = v_test
        g_state.body_q.assign(bq)
        g_state.body_qd.assign(bqd)
        g_state.joint_qd.zero_()
        g_state.clear_forces()
        cmd = wp.array(np.full((1, 4), 0.3, dtype=np.float32), dtype=float, requires_grad=True)
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()
        with tape:
            grad_prop.step(g_state, g_ctrl, cmd, 0.004, zero_joint_f=True)
            wp.launch(_dot_base_force, dim=1, inputs=(g_state.body_f, base_idx), outputs=(loss,))
        tape.backward(loss=loss)
        weights = np.array([1.0, 2.0, -3.0], dtype=np.float64)
        expected_dv = weights * (-np.array(lin_d) - STANDARD_AIR_DENSITY * np.array(area_d) * np.abs(v_test))
        got_dv = g_state.body_qd.grad.numpy()[base_idx, :3]
        assert np.all(np.isfinite(got_dv))
        np.testing.assert_allclose(got_dv, expected_dv, rtol=1e-5, atol=1e-5)


def test_airframe_drag_validates_explicit_body_indices():
    """Explicit ``body_indices`` rejects booleans, duplicates, out-of-range or wrapped integers, and count mismatches."""
    builder = newton.ModelBuilder()
    builder.gravity = (0.0, 0.0, 0.0)
    for idx in range(2):
        link = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.05), label=f"/World/clone_{idx}/body")
        builder.add_articulation([builder.add_joint_free(link)])
    model = builder.finalize(device="cpu")

    drag = AirframeDrag(model, "/Vehicle/body", linear_drag=(1.0, 0.0, 0.0), num_envs=2, body_indices=[0, 1])
    assert drag.num_envs == 2
    for bad, pattern in (
        ([], "non-empty"),
        ([False, 1], "booleans"),
        ([0, 0], "duplicates"),
        ([-1, 0], "out of range"),
        ([0, 2], "out of range"),
        ([0, 1 << 32], "out of range"),
    ):
        with pytest.raises(ValueError, match=pattern):
            AirframeDrag(model, "/Vehicle/body", body_indices=bad)
    with pytest.raises(ValueError, match="num_envs"):
        AirframeDrag(model, "/Vehicle/body", num_envs=1, body_indices=[0, 1])


@pytest.mark.gpu
def test_rotor_propulsion_with_drag_captures_into_cuda_graph(tmp_path):
    """``RotorPropulsion.step()`` with ``NexusDragAPI`` captures cleanly into a CUDA graph with zero host syncs."""
    base = quad.author(tmp_path / "quad_gpu.usda")
    composed = _author_drag_overlay(tmp_path / "quad_gpu_drag.usda", base, linear_drag=(0.4, 0.4, 0.6), drag_area=(0.2, 0.2, 0.4))  # fmt: skip
    with wp.ScopedDevice("cuda:0"):
        root, vb = newton.ModelBuilder(), newton.ModelBuilder()
        VehicleUsd({"usd_path": str(composed), "spawn_pos": (0.0, 0.0, 5.0)}).build(vb)
        root.replicate(vb, 4, spacing=(3.0, 0.0, 0.0))
        model = root.finalize()
        prop = RotorPropulsion(model, composed)
        assert len(prop.drags) == 1 and prop.drags[0].num_envs == 4
        state, ctrl = model.state(), model.control()
        bqd = np.zeros((model.body_count, 6), dtype=np.float32)
        for i, b in enumerate(prop.bases.numpy()):
            bqd[int(b), :3] = [float(i + 2), -float(i + 1), 0.5]
        state.body_qd.assign(bqd)
        cmds = wp.array(np.full((4, 4), 0.5, dtype=np.float32), dtype=float, device="cuda:0")
        state.clear_forces()
        prop.step(state, ctrl, cmds, 0.004)
        wp.synchronize()
        eager_f = state.body_f.numpy()[prop.bases.numpy()].copy()
        assert np.all(eager_f[:, 0] < -0.5)
        with wp.ScopedCapture() as capture:
            state.clear_forces()
            prop.step(state, ctrl, cmds, 0.004)
        state.body_f.zero_()
        wp.capture_launch(capture.graph)
        wp.synchronize()
        np.testing.assert_array_equal(state.body_f.numpy()[prop.bases.numpy()], eager_f)
