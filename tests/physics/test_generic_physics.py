"""Vehicle-agnostic ``NewtonPhysics`` and per-world custom attribute handling for Universal Scene Description (USD) assets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import newton
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.scene import world
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, hover_joint_velocities, rotor_of, rotors
from tests.vehicle import quad

pytestmark = pytest.mark.usefixtures("warp_cpu")


def _author_pendulum(path: Path) -> Path:
    """Author a two-body floating pendulum USD with one revolute joint and no rotor schemas."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Pendulum")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    stage.SetDefaultPrim(root.GetPrim())

    base = UsdGeom.Cube.Define(stage, "/Pendulum/base")
    base.GetSizeAttr().Set(0.2)
    UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
    UsdPhysics.CollisionAPI.Apply(base.GetPrim())
    UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(1.0)

    arm = UsdGeom.Cube.Define(stage, "/Pendulum/arm")
    arm.GetSizeAttr().Set(0.1)
    arm.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.3))
    UsdPhysics.RigidBodyAPI.Apply(arm.GetPrim())
    UsdPhysics.CollisionAPI.Apply(arm.GetPrim())
    UsdPhysics.MassAPI.Apply(arm.GetPrim()).CreateMassAttr(0.5)

    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Pendulum/hinge")
    joint.CreateAxisAttr("Y")
    joint.CreateBody0Rel().SetTargets(["/Pendulum/base"])
    joint.CreateBody1Rel().SetTargets(["/Pendulum/arm"])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, -0.15))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.15))

    stage.GetRootLayer().Save()
    return path


def test_newton_physics_steps_non_rotor_articulated_mechanism_with_initial_joint_qd(tmp_path):
    """``NewtonPhysics`` builds, spawns, and steps a non-rotor articulated USD with generic ``initial_joint_qd``."""
    usd_path = _author_pendulum(tmp_path / "pendulum.usda")
    cfg = {
        "physics": {
            "dt": 0.004,
            "solver": "mujoco",
            "contacts": False,
            "spawn": {"pos": (0.0, 0.0, 2.0), "attitude": "native"},
        }
    }
    physics = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(usd_path)}), cfg=cfg)
    hinge_idx = list(physics.model.joint_label).index("/Pendulum/hinge")
    hinge_dof = int(physics.model.joint_qd_start.numpy()[hinge_idx])
    hinge_coord = int(physics.model.joint_q_start.numpy()[hinge_idx])

    physics.set_initial_joint_qd({hinge_dof: 3.5})
    state = physics.reset()
    assert physics.base_index == 0
    assert physics.base_body == "base"
    assert state.joint_qd.numpy()[hinge_dof] == pytest.approx(3.5, abs=1e-5)

    q0 = float(state.joint_q.numpy()[hinge_coord])
    for _ in range(5):
        physics.clear_forces(state)
        physics.step(state, 0.004)
    q1 = float(state.joint_q.numpy()[hinge_coord])
    assert abs(q1 - q0) > 0.02


def test_newton_physics_validates_base_index_and_initial_joint_qd_bounds(tmp_path):
    """``set_base_index`` and ``set_initial_joint_qd`` reject out-of-range indices cleanly."""
    usd_path = _author_pendulum(tmp_path / "pendulum.usda")
    physics = NewtonPhysics(
        vehicle_usd=VehicleUsd({"usd_path": str(usd_path)}),
        cfg={"physics": {"dt": 0.004, "solver": "mujoco", "contacts": False}},
    )
    physics.set_base_index(1)
    assert (physics.base_index, physics.base_body) == (1, "arm")

    with pytest.raises(ValueError, match="base_index"):
        physics.set_base_index(physics.model.body_count)
    with pytest.raises(ValueError, match="base_index"):
        physics.set_base_index(True)
    with pytest.raises(ValueError, match="joint DOF"):
        physics.set_initial_joint_qd({int(physics.model.joint_dof_count): 1.0})
    with pytest.raises(ValueError, match="joint DOF"):
        physics.set_initial_joint_qd({True: 1.0})
    with pytest.raises(ValueError, match="prespin"):
        NewtonPhysics(
            vehicle_usd=VehicleUsd({"usd_path": str(usd_path)}),
            cfg={"physics": {"dt": 0.004, "solver": "mujoco", "spawn": {"pos": (0.0, 0.0, 2.0), "prespin": "hover"}}},
        )


def test_hover_joint_velocities_matches_analytical_equilibrium(tmp_path):
    """``hover_joint_velocities`` maps each rotor's exact degree-of-freedom index to its equilibrium speed."""
    path = quad.author(tmp_path / "quad.usda", odd_ct=2 * quad.LIFT_CT)
    vusd = VehicleUsd({"usd_path": str(path)})
    declared = rotors(vusd)
    physics = NewtonPhysics(
        vehicle_usd=vusd,
        cfg={
            "physics": {
                "dt": 0.004,
                "solver": "mujoco",
                "contacts": False,
                "spawn": {"pos": (0.0, 0.0, 2.0), "attitude": "native"},
            }
        },
    )

    velocities = hover_joint_velocities(physics.model, declared)
    mass = float(physics.model.body_mass.numpy().sum())
    expected = {
        rotor_of(physics.model, rotor.body)[0]: float(
            np.sqrt(mass * world.GRAVITY / len(declared) / rotor.propeller["ct"]) / RPM_PER_RADS
        )
        for rotor in declared
    }

    assert set(velocities) == set(expected)
    assert len({round(v, 4) for v in expected.values()}) == 2
    physics.set_initial_joint_qd(velocities)
    state = physics.reset()
    jqd = state.joint_qd.numpy()
    for dof, omega in expected.items():
        assert velocities[dof] == pytest.approx(omega, rel=1e-5)
        assert jqd[dof] == pytest.approx(omega, rel=1e-5)

    with pytest.raises(ValueError, match="at least one rotor"):
        hover_joint_velocities(physics.model, ())
    with pytest.raises(ValueError, match="gravity"):
        hover_joint_velocities(physics.model, tuple(declared), gravity=0.0)


def test_world_origin_and_derive_do_not_leak_world_zero_into_world_one():
    """World 1 without an authored origin doesn't inherit world 0's geodetic origin or magnetic field."""
    builder = newton.ModelBuilder()
    world.declare(builder)

    builder.begin_world()
    builder.custom_attributes[world.ORIGIN].values[builder.current_world] = wp.vec3d(47.6, -122.3, 10.0)
    world.derive(builder)
    w0_origin = world.origin(builder)
    w0_field = builder.custom_attributes[world.FIELD].values.get(builder.current_world)
    builder.end_world()

    builder.begin_world()
    assert builder.current_world == 1
    assert world.origin(builder) is None
    world.derive(builder)
    assert builder.current_world not in builder.custom_attributes[world.FIELD].values
    # Giving world 1 its own origin derives world 1's magnetic field even though world 0 already has one.
    builder.custom_attributes[world.ORIGIN].values[builder.current_world] = wp.vec3d(-33.87, 151.21, 5.0)
    world.derive(builder)
    w1_field = builder.custom_attributes[world.FIELD].values.get(builder.current_world)
    builder.end_world()

    assert w0_origin == pytest.approx((47.6, -122.3, 10.0))
    assert w0_field is not None
    assert w1_field is not None
    assert not np.allclose(tuple(w1_field), tuple(w0_field))
