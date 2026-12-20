"""Batched open-loop rollout tests: ``rollout_open_loop``, ``RolloutState``, and ``RolloutResult``."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.vehicle.rotors import rotors
from tests.usd import sensor_vehicle as sv

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)]


def _frd_upright_quat(yaw_rad: float = 0.0) -> np.ndarray:
    """Unit quaternion [x, y, z, w] for an upright Forward Right Down (FRD) body rotated by ``yaw_rad`` about world Z."""
    # Rz(yaw) * Rx(pi): [cos(yaw/2), sin(yaw/2), 0, 0]
    half = 0.5 * yaw_rad
    return np.array([np.cos(half), np.sin(half), 0.0, 0.0], dtype=np.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_open_loop_rollout_matches_individual_single_copy_runs(device: str, tmp_path) -> None:
    """N parallel initial states under one recorded command trace match N independent N=1 rollouts."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    n_rotors = len(rotors(vehicle_path))
    steps = 15
    dt = 0.004

    initial = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0], [1.5, -0.5, 6.0], [-1.0, 2.0, 4.5], [0.5, 0.5, 7.0]], dtype=np.float32),
        orientation=np.stack(
            [_frd_upright_quat(0.0), _frd_upright_quat(0.4), _frd_upright_quat(-0.7), _frd_upright_quat(1.2)]
        ),
        linear_velocity=np.array(
            [[0.0, 0.0, 0.0], [1.0, -0.5, 0.3], [-0.8, 1.2, -0.4], [0.2, 0.2, 0.5]], dtype=np.float32
        ),
        angular_velocity=np.array(
            [[0.0, 0.0, 0.0], [0.1, -0.2, 0.3], [-0.3, 0.1, -0.1], [0.05, 0.05, -0.2]], dtype=np.float32
        ),
        rotor_speeds=np.array(
            [
                [300.0, 300.0, 300.0, 300.0],
                [450.0, 420.0, 450.0, 420.0],
                [600.0, 580.0, 620.0, 590.0],
                [200.0, 250.0, 200.0, 250.0],
            ],
            dtype=np.float32,
        )[:, :n_rotors],
    )
    # One shared time-varying command trace broadcast across all 4 initial states.
    t_grid = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    trace = np.clip(0.35 + 0.3 * t_grid + np.array([[0.0, 0.05, -0.02, 0.03]], dtype=np.float32), 0.0, 1.0)

    batched = nx.rollout_open_loop(
        vehicle_path,
        initial,
        trace,
        dt=dt,
        scene=sv.SCENE,
        device=device,
    )
    assert batched.time.shape == (steps + 1,)
    assert batched.position.shape == (4, steps + 1, 3)
    assert batched.orientation.shape == (4, steps + 1, 4)
    assert batched.linear_velocity.shape == (4, steps + 1, 3)
    assert batched.angular_velocity.shape == (4, steps + 1, 3)
    assert batched.body_rate.shape == (4, steps + 1, 3)
    assert batched.specific_force.shape == (4, steps, 3)
    assert batched.rotor_speeds.shape == (4, steps + 1, n_rotors)
    np.testing.assert_allclose(batched.time[-1], steps * dt, atol=1e-9)
    # Initial states appear verbatim at t=0.
    np.testing.assert_allclose(batched.position[:, 0, :], initial.position, atol=1e-5)
    np.testing.assert_allclose(batched.linear_velocity[:, 0, :], initial.linear_velocity, atol=1e-5)
    np.testing.assert_allclose(batched.rotor_speeds[:, 0, :], initial.rotor_speeds, atol=1e-4)

    for e in range(4):
        single_init = nx.RolloutState(
            position=initial.position[e : e + 1],
            orientation=initial.orientation[e : e + 1],
            linear_velocity=initial.linear_velocity[e : e + 1],
            angular_velocity=initial.angular_velocity[e : e + 1],
            rotor_speeds=initial.rotor_speeds[e : e + 1],
        )
        single = nx.rollout_open_loop(
            vehicle_path,
            single_init,
            trace,
            dt=dt,
            scene=sv.SCENE,
            device=device,
        )
        np.testing.assert_array_equal(batched.position[e], single.position[0])
        np.testing.assert_array_equal(batched.orientation[e], single.orientation[0])
        np.testing.assert_array_equal(batched.linear_velocity[e], single.linear_velocity[0])
        np.testing.assert_array_equal(batched.angular_velocity[e], single.angular_velocity[0])
        np.testing.assert_array_equal(batched.body_rate[e], single.body_rate[0])
        np.testing.assert_array_equal(batched.specific_force[e], single.specific_force[0])
        np.testing.assert_array_equal(batched.rotor_speeds[e], single.rotor_speeds[0])


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_open_loop_per_env_commands_substeps_and_contacts(tmp_path) -> None:
    """3D (N, T, C) commands drive each environment independently, substeps run, and contacts toggle cleanly."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    initial = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.stack([_frd_upright_quat(0.0), _frd_upright_quat(0.0)]),
        linear_velocity=np.zeros((2, 3), dtype=np.float32),
        angular_velocity=np.zeros((2, 3), dtype=np.float32),
    )
    cmds = np.zeros((2, 20, 4), dtype=np.float32)
    cmds[0, :, :] = np.nan  # env 0 disarmed: free fall
    cmds[1, :, :] = 0.8  # env 1 high thrust: climbs relative to env 0
    res = nx.rollout_open_loop(
        vehicle_path, initial, cmds, dt=0.004, substeps=2, scene=sv.SCENE, device="cpu", use_mujoco_cpu=False
    )
    assert res.position[1, -1, 2] > res.position[0, -1, 2] + 0.01
    # In FRD upright hover/thrust, upward thrust produces negative body-Z specific force.
    assert res.specific_force[1, -1, 2] < -5.0
    np.testing.assert_allclose(res.specific_force[0], 0.0, atol=1e-2)

    low = nx.RolloutState(
        position=np.array([[0.0, 0.0, 0.05]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.array([[0.0, 0.0, -2.0]], dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
    )
    no_contacts = nx.rollout_open_loop(
        vehicle_path,
        low,
        np.full((30, 4), np.nan, dtype=np.float32),
        dt=0.004,
        scene=sv.SCENE,
        device="cpu",
        contacts=False,
    )
    with_contacts = nx.rollout_open_loop(
        vehicle_path,
        low,
        np.full((30, 4), np.nan, dtype=np.float32),
        dt=0.004,
        scene=sv.SCENE,
        device="cpu",
        contacts=True,
    )
    assert no_contacts.position[0, -1, 2] < -0.1
    assert with_contacts.position[0, -1, 2] > 0.0


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_open_loop_restores_device_and_validates_inputs(tmp_path) -> None:
    """rollout_open_loop validates shapes, non-finite inputs, channels, and restores the caller's Warp device."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    valid = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.zeros((1, 3), dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
    )
    # Free fall under zero rotor commands gives near-zero specific force in body frame.
    before_device = wp.get_device()
    freefall = nx.rollout_open_loop(
        vehicle_path, valid, np.full((5, 4), np.nan, dtype=np.float32), dt=0.004, scene=sv.SCENE, device="cpu"
    )
    assert wp.get_device() == before_device
    np.testing.assert_allclose(freefall.specific_force[0], 0.0, atol=1e-2)
    np.testing.assert_allclose(freefall.rotor_speeds[0, 0], 0.0, atol=1e-6)

    # Disarmed-to-powered step change proves commands advance per tick (not frozen at t=0).
    step_cmds = np.full((1, 10, 4), np.nan, dtype=np.float32)
    step_cmds[0, 5:, :] = 0.8
    step_res = nx.rollout_open_loop(vehicle_path, valid, step_cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    np.testing.assert_allclose(step_res.rotor_speeds[0, :6], 0.0, atol=1e-5)
    assert float(np.min(step_res.rotor_speeds[0, 6])) > 5.0

    # Non-rotor actuator declarations such as NexusTorqueMotorAPI raise ValueError rather than silently dropping.
    gimbal_layer = tmp_path / "gimbal_motor.usda"
    gimbal_layer.write_text(
        '#usda 1.0\n(\n    defaultPrim = "vehicle"\n    upAxis = "Z"\n    metersPerUnit = 1\n)\n'
        'over "vehicle"\n{\n    def PhysicsRevoluteJoint "gimbal_joint" (\n'
        '        prepend apiSchemas = ["NexusTorqueMotorAPI"]\n    )\n    {\n'
        "        int nexus:channel = 4\n    }\n}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported declarations"):
        nx.rollout_open_loop(
            vehicle_path, valid, np.zeros((2, 5)), layer=str(gimbal_layer), scene=sv.SCENE, device="cpu"
        )

    with pytest.raises(ValueError, match="dt must be finite"):
        nx.rollout_open_loop(vehicle_path, valid, np.zeros((2, 4)), dt=0.0, scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="dt must be finite"):
        nx.rollout_open_loop(vehicle_path, valid, np.zeros((2, 4)), dt=True, scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="substeps"):
        nx.rollout_open_loop(vehicle_path, valid, np.zeros((2, 4)), substeps=0, scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="infinite"):
        nx.rollout_open_loop(vehicle_path, valid, np.full((2, 4), np.inf), scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="channels"):
        nx.rollout_open_loop(vehicle_path, valid, np.zeros((2, 2)), scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="positive norm"):
        bad_q = nx.RolloutState(
            position=valid.position,
            orientation=np.zeros((1, 4), dtype=np.float32),
            linear_velocity=valid.linear_velocity,
            angular_velocity=valid.angular_velocity,
        )
        nx.rollout_open_loop(vehicle_path, bad_q, np.zeros((2, 4)), scene=sv.SCENE, device="cpu")
    with pytest.raises(ValueError, match="solver='mujoco'"):
        nx.rollout_open_loop(
            vehicle_path, valid, np.zeros((2, 4)), solver="semi_implicit", scene=sv.SCENE, device="cpu"
        )
    with pytest.raises(ValueError, match="rotor_speeds"):
        bad_w = nx.RolloutState(
            position=valid.position,
            orientation=valid.orientation,
            linear_velocity=valid.linear_velocity,
            angular_velocity=valid.angular_velocity,
            rotor_speeds=np.zeros((1, 2), dtype=np.float32),
        )
        nx.rollout_open_loop(vehicle_path, bad_w, np.zeros((2, 4)), scene=sv.SCENE, device="cpu")


@pytest.mark.usefixtures("warp_cpu")
def test_contacts_disabled_reset_skips_ground_settling(tmp_path) -> None:
    """NewtonPhysics.reset() with no initial placement skips settling when contacts=False instead of falling."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    physics = NewtonPhysics(
        vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
        cfg={"physics": {"dt": 0.004, "solver": "mujoco", "contacts": False}, "scene_usd_path": sv.SCENE},
    )
    z_before = float(physics.state0.body_q.numpy()[physics.base_body_index, 2])
    state = physics.reset()
    z_after = float(state.body_q.numpy()[physics.base_body_index, 2])
    assert z_after == pytest.approx(z_before, abs=1e-6)


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_preserves_scene_body_velocity_and_tracks_offset_com(tmp_path) -> None:
    """rollout_open_loop preserves unrelated scene body velocities and reports center-of-mass linear velocity."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    # Scene with a dynamic free rigid body carrying an initial upward velocity of 2.5 m/s.
    moving_scene = tmp_path / "moving_scene.usda"
    moving_scene.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "World"\n{\n'
        '    def Cube "moving_box" (\n'
        '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMassAPI"]\n'
        "    )\n    {\n"
        "        double size = 0.5\n"
        "        float physics:mass = 2.0\n"
        "        vector3f physics:velocity = (0, 0, 2.5)\n"
        "        double3 xformOp:translate = (0, 0, 1.0)\n"
        '        uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "    }\n"
        '    def PhysicsScene "PhysicsScene" (\n'
        '        prepend apiSchemas = ["NexusSceneAPI"]\n'
        "    )\n    {\n"
        "        double3 nexus:geodeticOrigin = (47.747944, -122.163917, 5.02)\n"
        "    }\n}\n",
        encoding="utf-8",
    )
    # Vehicle layer offsetting the base body's center of mass by +0.5 m along body +X.
    com_layer = tmp_path / "offset_com.usda"
    com_layer.write_text(
        '#usda 1.0\n(\n    defaultPrim = "vehicle"\n    upAxis = "Z"\n    metersPerUnit = 1\n)\n'
        'over "vehicle"\n{\n    over "body"\n    {\n'
        "        point3f physics:centerOfMass = (0.5, 0, 0)\n"
        "    }\n}\n",
        encoding="utf-8",
    )
    vehicle_path = sv.vehicle(tmp_path)
    # Place the vehicle at z=1.35 m right over the rising box with contacts=True so the preserved
    # upward box velocity lifts the vehicle higher than a stationary box would.
    box_above = nx.RolloutState(
        position=np.array([[0.0, 0.0, 1.35]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.zeros((1, 3), dtype=np.float32),
        angular_velocity=np.zeros((1, 3), dtype=np.float32),
    )
    with_moving_box = nx.rollout_open_loop(
        vehicle_path,
        box_above,
        np.full((40, 4), np.nan, dtype=np.float32),
        dt=0.004,
        scene=str(moving_scene),
        device="cpu",
        contacts=True,
    )
    static_scene = tmp_path / "static_scene.usda"
    static_scene.write_text(
        moving_scene.read_text(encoding="utf-8").replace("(0, 0, 2.5)", "(0, 0, 0)"),
        encoding="utf-8",
    )
    with_static_box = nx.rollout_open_loop(
        vehicle_path,
        box_above,
        np.full((40, 4), np.nan, dtype=np.float32),
        dt=0.004,
        scene=str(static_scene),
        device="cpu",
        contacts=True,
    )
    assert with_moving_box.position[0, -1, 2] > with_static_box.position[0, -1, 2] + 0.05

    # Batched N > 1 rollout rejects a scene containing dynamic global bodies via SolverMuJoCo's world check.
    two_above = nx.RolloutState(
        position=np.array([[0.0, 0.0, 1.35], [0.0, 0.0, 1.45]], dtype=np.float32),
        orientation=np.stack([_frd_upright_quat(0.0), _frd_upright_quat(0.2)]),
        linear_velocity=np.zeros((2, 3), dtype=np.float32),
        angular_velocity=np.zeros((2, 3), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Global world"):
        nx.rollout_open_loop(
            vehicle_path,
            two_above,
            np.full((2, 5, 4), np.nan, dtype=np.float32),
            dt=0.004,
            scene=str(moving_scene),
            device="cpu",
            contacts=True,
        )

    # Spinning body with offset center of mass (0.5, 0, 0), v_com=0, omega=(0, 0, 2): center of mass stays near v_y=0
    # while body origin shifts along -Y by -omega_z * com_x * dt = -1.0 m/s * dt.
    spinning = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        linear_velocity=np.zeros((1, 3), dtype=np.float32),
        angular_velocity=np.array([[0.0, 0.0, 2.0]], dtype=np.float32),
    )
    spin_res = nx.rollout_open_loop(
        vehicle_path,
        spinning,
        np.full((5, 4), np.nan, dtype=np.float32),
        dt=0.004,
        scene=sv.SCENE,
        layer=str(com_layer),
        device="cpu",
        contacts=False,
    )
    # Center-of-mass horizontal linear velocity stays ~0 while body origin shifts along -Y.
    assert abs(float(spin_res.linear_velocity[0, 1, 1])) < 0.05
    assert float(spin_res.position[0, 1, 1]) < -0.002


@pytest.mark.parametrize("device", DEVICES)
def test_batched_contact_landing_matches_standalone_runs_exactly(device: str, tmp_path) -> None:
    """Contact-enabled batched landings match standalone single-copy runs bit-for-bit on CPU and CUDA."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    q_tilted = np.array([0.98, 0.1, 0.05, 0.16], dtype=np.float32)
    q_tilted /= np.linalg.norm(q_tilted)
    initial = nx.RolloutState(
        position=np.array([[0.0, 0.0, 0.08], [0.2, -0.1, 0.12]], dtype=np.float32),
        orientation=np.stack([np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), q_tilted]),
        linear_velocity=np.array([[0.0, 0.0, -1.5], [0.3, -0.2, -1.2]], dtype=np.float32),
        angular_velocity=np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3]], dtype=np.float32),
    )
    cmds = np.full((2, 30, 4), np.nan, dtype=np.float32)
    batched = nx.rollout_open_loop(vehicle_path, initial, cmds, dt=0.004, scene=sv.SCENE, device=device, contacts=True)
    for e in range(2):
        single_init = nx.RolloutState(
            position=initial.position[e : e + 1],
            orientation=initial.orientation[e : e + 1],
            linear_velocity=initial.linear_velocity[e : e + 1],
            angular_velocity=initial.angular_velocity[e : e + 1],
        )
        single = nx.rollout_open_loop(
            vehicle_path, single_init, cmds[e], dt=0.004, scene=sv.SCENE, device=device, contacts=True
        )
        assert batched.position[e, -1, 2] > 0.0  # ground contact prevented falling through z=0
        np.testing.assert_array_equal(batched.position[e], single.position[0])
        np.testing.assert_array_equal(batched.orientation[e], single.orientation[0])
        np.testing.assert_array_equal(batched.linear_velocity[e], single.linear_velocity[0])
        np.testing.assert_array_equal(batched.angular_velocity[e], single.angular_velocity[0])
        np.testing.assert_array_equal(batched.rotor_speeds[e], single.rotor_speeds[0])
