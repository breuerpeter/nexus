"""Batched open-loop rollout tests: ``rollout_open_loop``, ``RolloutState``, and ``RolloutResult``."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom

import nexus_uav as nx
from nexus_uav._src.build.assembly import elements as build_elements
from nexus_uav._src.core import Clock, Loop
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.recording import Recorder
from nexus_uav._src.vehicle.forces import STANDARD_AIR_DENSITY
from nexus_uav._src.vehicle.rotors import rotors, vehicle_rotors
from tests.conftest import sim_from_loop
from tests.usd import sensor_vehicle as sv
from tests.vehicle import quad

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


_SIM_KEYS = ("position", "orientation", "linear_velocity", "angular_velocity", "rotor_speeds")
_ALL_KEYS = (*_SIM_KEYS, "body_rate", "specific_force")


def _roll(usd, init, cmds, *, device="cpu", **kw) -> nx.RolloutResult:
    return nx.rollout_open_loop(usd, init, cmds, scene=sv.SCENE, device=device, **kw)


def _state(pos, yaws=None, lin=None, ang=None, w=None) -> nx.RolloutState:
    p = np.asarray(pos, dtype=np.float32)
    z = np.zeros((p.shape[0], 3), dtype=np.float32)
    q = np.stack([_frd_upright_quat(float(y)) for y in ([0.0] * p.shape[0] if yaws is None else yaws)])
    return nx.RolloutState(p, q, z if lin is None else np.asarray(lin, dtype=np.float32), z if ang is None else np.asarray(ang, dtype=np.float32), None if w is None else np.asarray(w, dtype=np.float32))  # fmt: skip


def _quad_usd(tmp_path, name: str, *, drag=None, batteries=None, esc=None, edit=None):
    path = quad.author(tmp_path / name, esc=esc)
    st = Usd.Stage.Open(str(path))
    if drag is not None:
        b = st.GetPrimAtPath(f"{quad.ROOT}/body")
        b.ApplyAPI("NexusDragAPI")
        b.GetAttribute("nexus:linearDrag").Set(Gf.Vec3f(*drag[0]))
        b.GetAttribute("nexus:dragArea").Set(Gf.Vec3f(*drag[1]))
    for bat in batteries or ():
        bp = f"{quad.ROOT}/{bat['name']}"
        prim = UsdGeom.Scope.Define(st, bp).GetPrim()
        prim.ApplyAPI("NexusBatteryAPI")
        ocv = [Gf.Vec2f(float(c), float(v)) for c, v in bat.get("ocv_curve", ((0.0, 19.8), (0.5, 22.8), (1.0, 25.2)))]
        for k, v in (
            ("nexus:capacity", float(bat.get("capacity", 0.5))), ("nexus:internalResistance", float(bat.get("resistance", 0.08))),
            ("nexus:ocvCurve", ocv), ("nexus:initialCharge", float(bat.get("initial_charge", 0.5))),
        ):  # fmt: skip
            prim.GetAttribute(k).Set(v)
        if "rotors" in bat:
            rps = [Sdf.Path(f"{quad.ROOT}/rotor_{k}") for k in bat["rotors"]]
            prim.GetRelationship("nexus:inputs:bus_current").SetTargets(rps)
            for rp in rps:
                st.GetPrimAtPath(rp).GetRelationship("nexus:inputs:bus_voltage").SetTargets([Sdf.Path(bp)])
    if edit is not None:
        edit(st)
    st.GetRootLayer().Save()
    return path


def _replay_cls(trace: np.ndarray):
    arr = np.asarray(trace, dtype=np.float32)

    class _Replay(sv.HostController):
        width = int(arr.shape[1])

        def __init__(self, **kw):
            super().__init__()
            self._i = 0

        def exchange(self, t, timeout=None):
            row = arr[min(self._i, len(arr) - 1)]
            self._i += 1
            return row.copy()

    return _Replay


def _sim_traj(sim: nx.Sim) -> dict[str, np.ndarray]:
    b = sim[f"vehicle/body/{sim.base_body}"].history_arrays()
    w = np.stack([sim[f"vehicle/joints/rotor_{k}_joint"].history_arrays()["qd"][:, 0] for k in range(4)], axis=-1)
    return {k: b[k].astype(np.float32) for k in _SIM_KEYS[:4]} | {"rotor_speeds": w.astype(np.float32)}


def _sim_ref(usd, trace: np.ndarray, init: nx.RolloutState | None = None, *, dt=0.004, substeps=1, use_cpu=True):
    with wp.ScopedDevice("cpu"):
        if init is None:
            with nx.Sim(
                str(usd),
                scene=sv.SCENE,
                device="cpu",
                max_steps=len(trace),
                components=[_replay_cls(trace)()],
            ) as sim:
                sim.start()
                tr0 = _sim_traj(sim)
                sim.run()
                return nx.RolloutState(*(tr0[k][0:1] for k in _SIM_KEYS)), _sim_traj(sim)
        cfg = {"physics": {"dt": dt, "force_cpu": True, "contacts": False, "solver": "mujoco"}, "scene_usd_path": sv.SCENE}  # fmt: skip
        vusd = VehicleUsd({"usd_path": str(usd)})
        phys = NewtonPhysics(vehicle_usd=vusd, cfg=cfg, use_mujoco_cpu=use_cpu, deterministic=True)
        r = phys._base_free_joints()[0]
        q0, qd0 = int(phys.model.joint_q_start.numpy()[r]), int(phys.model.joint_qd_start.numpy()[r])
        jq, jqd = phys.model.joint_q.numpy().copy(), phys.model.joint_qd.numpy().copy()
        jq[q0 : q0 + 3], jq[q0 + 3 : q0 + 7] = init.position[0], init.orientation[0]
        jqd[qd0 : qd0 + 3], jqd[qd0 + 3 : qd0 + 6] = init.linear_velocity[0], init.angular_velocity[0]
        if init.rotor_speeds is not None:
            jqd[vehicle_rotors(phys.model, [x.joint for x in rotors(usd)])[0][0]] = init.rotor_speeds[0]
        for dst in (phys.model, phys.state0):
            dst.joint_q.assign(jq)
            dst.joint_qd.assign(jqd)
        c, a, f, links = build_elements(phys, vusd)
        loop = Loop(
            clock=Clock(dt), physics=phys, commands=c, actuators=a, forces=f, sensors=[],
            controllers=[_replay_cls(trace)()], connections=links, recorder=Recorder(), max_steps=len(trace), physics_substeps=substeps,
        )  # fmt: skip
        with sim_from_loop(loop) as sim:
            sim.run()
            return init, _sim_traj(sim)


def _assert_sim(res: nx.RolloutResult, ref: dict[str, np.ndarray], *, tol: float | None = None) -> None:
    for k in _SIM_KEYS:
        if tol is None:
            np.testing.assert_array_equal(getattr(res, k)[0], ref[k])
        else:
            np.testing.assert_allclose(getattr(res, k)[0], ref[k], rtol=tol, atol=tol)


def _assert_batched(usd, init: nx.RolloutState, cmds: np.ndarray, *, device: str, **kw) -> nx.RolloutResult:
    batched, bv = _roll(usd, init, cmds, device=device, **kw), kw.get("bus_voltage")
    for e in range(init.position.shape[0]):
        s_init = nx.RolloutState(*(None if v is None else v[e : e + 1] for v in (init.position, init.orientation, init.linear_velocity, init.angular_velocity, init.rotor_speeds)))  # fmt: skip
        s_kw = {**kw, "bus_voltage": bv[e : e + 1]} if isinstance(bv, np.ndarray) and bv.ndim >= 2 else kw
        single = _roll(usd, s_init, cmds[e : e + 1] if cmds.ndim == 3 else cmds, device=device, **s_kw)
        for field in _ALL_KEYS:
            np.testing.assert_array_equal(getattr(batched, field)[e], getattr(single, field)[0])
    return batched


@pytest.mark.parametrize("device", DEVICES)
def test_rollout_open_loop_drag_matches_sim_analytical_and_batched(device: str, tmp_path) -> None:
    """``NexusDragAPI`` slows high-speed flight analytically, matches 1-env ``Sim``, and batches bit-for-bit."""
    lin_d, area_d = (0.35, 0.35, 0.5), (0.4, 0.4, 0.6)
    plain, with_drag = _quad_usd(tmp_path, "plain.usda"), _quad_usd(tmp_path, "drag.usda", drag=(lin_d, area_d))
    if device == "cpu":
        fast, disarmed = _state([[0, 0, 20]], lin=[[10, 0, 0]]), np.full((100, 4), np.nan, dtype=np.float32)
        res_plain, res_drag = _roll(plain, fast, disarmed), _roll(with_drag, fast, disarmed)
        np.testing.assert_allclose(res_plain.linear_velocity[0, :, 0], 10.0, atol=1e-4)
        assert float(res_drag.linear_velocity[0, -1, 0]) < 7.0
        # Combined linear + quadratic drag on 1.08 kg quad: m*dv/dt = -c*v - k*v^2.
        mass, c, k, v0 = 1.08, lin_d[0], 0.5 * STANDARD_AIR_DENSITY * area_d[0], 10.0
        exp_t = np.exp(-c * res_drag.time / mass)
        np.testing.assert_allclose(res_drag.linear_velocity[0, :, 0], (c * v0 * exp_t) / (c + k * v0 * (1.0 - exp_t)), rtol=5e-3, atol=2e-2)  # fmt: skip

        ramp = np.linspace(0.0, 1.0, 25, dtype=np.float32)[:, None]
        trace = np.clip(0.4 + 0.35 * ramp + [[0.0, 0.04, -0.02, 0.02]], 0.0, 1.0).astype(np.float32)
        init = _state([[0, 0, 10]], [0.3], [[10, -2.5, 0.5]], [[0.1, -0.1, 0.2]], [[220] * 4])
        for use_cpu in (True, False):
            _, ref = _sim_ref(with_drag, trace, init, use_cpu=use_cpu)
            _assert_sim(_roll(with_drag, init, trace, use_mujoco_cpu=use_cpu), ref)

    b_init = _state(
        [[0, 0, 10], [1, -1, 12], [-2, 0.5, 8]], [0.0, 0.6, -0.9], [[10, 0, 0], [-6, 4, -1], [2, -8, 1.5]],
        [[0, 0, 0], [0.2, -0.1, 0.3], [-0.2, 0.2, -0.1]], [[0] * 4, [250] * 4, [320, 300, 310, 290]],
    )  # fmt: skip
    b_cmds = np.full((3, 15, 4), 0.6, dtype=np.float32)
    b_cmds[0] = np.nan
    _assert_batched(with_drag, b_init, b_cmds, device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_rollout_open_loop_batteries_and_combined_drag_match_sim(device: str, tmp_path) -> None:
    """Single-pack, dual-pack, and combined drag+battery rollouts match 1-env ``Sim`` and batch bit-for-bit."""
    bat = {"name": "Battery", "capacity": 0.5, "resistance": 0.08, "initial_charge": 0.5}
    bat_usd = _quad_usd(tmp_path, "single_bat.usda", batteries=[bat], esc={"nexus:efficiency": 0.85})
    const_usd = _quad_usd(tmp_path, "const_22_8v.usda", esc={"nexus:busVoltage": 22.8, "nexus:efficiency": 0.85})
    dual_usd = _quad_usd(
        tmp_path, "dual_bat.usda",
        batteries=[
            {"name": "Battery1", "resistance": 0.04, "initial_charge": 1.0, "rotors": (0, 2)},
            {"name": "Battery2", "resistance": 0.12, "initial_charge": 0.25, "rotors": (1, 3)},
        ],
    )  # fmt: skip
    combined_usd = _quad_usd(
        tmp_path, "combined.usda", drag=((0.3, 0.3, 0.4), (0.35, 0.35, 0.5)),
        batteries=[{"name": "Battery", "resistance": 0.06, "initial_charge": 0.6}],
    )  # fmt: skip
    if device == "cpu":
        airborne, full = _state([[0, 0, 5]]), np.ones((20, 4), dtype=np.float32)
        res_bat, res_const = _roll(bat_usd, airborne, full), _roll(const_usd, airborne, full)
        assert float(np.mean(res_bat.rotor_speeds[0, -1])) < float(np.mean(res_const.rotor_speeds[0, -1])) - 5.0

        trace = np.full((20, 4), 0.2, dtype=np.float32)
        trace[5:] = [1.0, 0.9, 1.0, 0.9]
        t0, sim_ref = _sim_ref(bat_usd, trace)
        _assert_sim(_roll(bat_usd, t0, trace, contacts=True, use_mujoco_cpu=True), sim_ref)
        _assert_sim(_roll(bat_usd, t0, trace, contacts=True, use_mujoco_cpu=False), sim_ref, tol=2e-3)

        full_usd = _quad_usd(tmp_path, "bat_full.usda", batteries=[{**bat, "initial_charge": 1.0}], esc={"nexus:efficiency": 0.85})  # fmt: skip
        res_soc = _roll(bat_usd, airborne, full, initial_soc=1.0)
        np.testing.assert_array_equal(res_soc.rotor_speeds, _roll(full_usd, airborne, full).rotor_speeds)
        assert float(np.mean(res_soc.rotor_speeds[0, -1])) > float(np.mean(res_bat.rotor_speeds[0, -1])) + 15.0
        np.testing.assert_allclose(_roll(bat_usd, airborne, full, initial_soc=0.0).rotor_speeds[0], 0.0, atol=1e-5)

        t0_d, ref_d = _sim_ref(dual_usd, full)
        out_d = _roll(dual_usd, t0_d, full, contacts=True, use_mujoco_cpu=True)
        _assert_sim(out_d, ref_d)
        w = out_d.rotor_speeds[0, -1]
        assert min(float(w[0]), float(w[2])) > max(float(w[1]), float(w[3])) + 20.0
        ws = _roll(dual_usd, airborne, full, initial_soc={f"{quad.ROOT}/Battery1": 0.25, "battery2": 1.0}).rotor_speeds[0, -1]  # fmt: skip
        assert min(float(ws[1]), float(ws[3])) > max(float(ws[0]), float(ws[2])) + 20.0

        c_init = _state([[0, 0, 10]], [0.2], [[8, -1.5, 0.3]], [[0.05, -0.05, 0.1]], [[200] * 4])
        for substeps in (1, 2):
            _, c_ref = _sim_ref(combined_usd, full * 0.85, c_init, substeps=substeps, use_cpu=False)
            _assert_sim(_roll(combined_usd, c_init, full * 0.85, substeps=substeps), c_ref)

    b_init = _state(
        [[0, 0, 10], [1, -1, 12], [-1, 1, 8]], [0.0, 0.4, -0.8], [[9, 0, 0], [-4, 6, -1], [1, -3, 0.5]],
        None, [[0] * 4, [150] * 4, [250] * 4],
    )  # fmt: skip
    b_cmds = np.stack([np.full((15, 4), np.nan), np.full((15, 4), 0.35), np.ones((15, 4))], axis=0).astype(np.float32)
    _assert_batched(bat_usd, b_init, b_cmds, device=device)
    _assert_batched(dual_usd, b_init, b_cmds, device=device)
    _assert_batched(combined_usd, b_init, b_cmds, device=device, substeps=2)
    bv_2d = np.stack([np.full(15, 18.0), np.full(15, 22.0), np.full(15, 26.0)], axis=0).astype(np.float32)
    _assert_batched(dual_usd, b_init, b_cmds, device=device, bus_voltage=bv_2d)


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_open_loop_bus_voltage_override_and_validation(tmp_path) -> None:
    """Explicit ``bus_voltage`` overrides battery packs across all shapes, and invalid inputs raise ``ValueError``."""
    drag = ((0.2, 0.2, 0.2), (0.3, 0.3, 0.4))
    plain, const_22 = _quad_usd(tmp_path, "plain_bv.usda"), _quad_usd(tmp_path, "c22.usda", esc={"nexus:busVoltage": 22.0})  # fmt: skip
    combined = _quad_usd(tmp_path, "comb_bv.usda", drag=drag, batteries=[{"name": "Battery", "resistance": 0.1}])
    const_22_drag = _quad_usd(tmp_path, "c22_d.usda", drag=drag, esc={"nexus:busVoltage": 22.0})
    init, cmds = _state([[0, 0, 10]], lin=[[6, 0, 0]]), np.ones((20, 4), dtype=np.float32)

    res_ov, res_ref = _roll(combined, init, cmds, bus_voltage=22.0), _roll(const_22_drag, init, cmds)
    np.testing.assert_array_equal(res_ov.position, res_ref.position)
    np.testing.assert_array_equal(res_ov.rotor_speeds, res_ref.rotor_speeds)
    np.testing.assert_array_equal(_roll(plain, init, cmds, bus_voltage=22.0).rotor_speeds, _roll(const_22, init, cmds).rotor_speeds)  # fmt: skip

    v_step = np.concatenate([np.full(10, 16.0), np.full(10, 26.0)]).astype(np.float32)
    res_step, res_low = _roll(combined, init, cmds, bus_voltage=v_step), _roll(combined, init, cmds, bus_voltage=16.0)
    np.testing.assert_array_equal(res_step.rotor_speeds[0, :11], res_low.rotor_speeds[0, :11])
    assert float(np.mean(res_step.rotor_speeds[0, -1])) > float(np.mean(res_low.rotor_speeds[0, -1])) + 40.0

    init2, cmds12 = _state([[0, 0, 10], [0, 0, 10]]), np.ones((12, 4), dtype=np.float32)
    bv_3d = np.broadcast_to(np.array([[[25.0, 18.0, 25.0, 18.0]]], dtype=np.float32), (2, 12, 4)).copy()
    res_3d = _assert_batched(combined, init2, cmds12, device="cpu", bus_voltage=bv_3d)
    assert float(res_3d.rotor_speeds[0, -1, 0]) > float(res_3d.rotor_speeds[0, -1, 1]) + 30.0

    with pytest.raises(ValueError, match="mutually exclusive"):
        _roll(combined, init, cmds, bus_voltage=22.0, initial_soc=0.5)
    with pytest.raises(ValueError, match="NexusBatteryAPI"):
        _roll(plain, init, cmds, initial_soc=0.5)
    for bad in (-0.1, 1.1, float("nan"), True, np.timedelta64(0, "ms"), {"NoSuchPack": 0.5}, {"Battery": 0.5, f"{quad.ROOT}/Battery": 0.5}):  # fmt: skip
        with pytest.raises(ValueError, match="initial_soc"):
            _roll(combined, init, cmds, initial_soc=bad)
    for bad in (-1.0, float("nan"), float("inf"), True, [True, 22.0], np.arange(20).astype("timedelta64[ms]"), np.full(5, 22.0), np.full((2, 20), 22.0), np.full((1, 20, 2), 22.0)):  # fmt: skip
        with pytest.raises(ValueError, match="bus_voltage"):
            _roll(combined, init, cmds, bus_voltage=bad)

    with pytest.raises(ValueError, match="RigidBodyAPI"):
        _roll(_quad_usd(tmp_path, "nr.usda", edit=lambda s: UsdGeom.Xform.Define(s, f"{quad.ROOT}/NR").GetPrim().ApplyAPI("NexusDragAPI")), init, cmds)  # fmt: skip
    with pytest.raises(ValueError, match="cross-wired"):
        _roll(_quad_usd(tmp_path, "cv.usda", edit=lambda s: s.GetPrimAtPath(f"{quad.ROOT}/rotor_1").CreateRelationship("nexus:inputs:voltage").SetTargets([f"{quad.ROOT}/rotor_0"])), init, cmds)  # fmt: skip
    with pytest.raises(ValueError, match="no battery"):
        _roll(_quad_usd(tmp_path, "dbv.usda", edit=lambda s: s.GetPrimAtPath(f"{quad.ROOT}/rotor_0").GetRelationship("nexus:inputs:bus_voltage").SetTargets([f"{quad.ROOT}/Missing"])), init, cmds)  # fmt: skip
    with pytest.raises(ValueError, match="bus_voltage"):
        _roll(_quad_usd(tmp_path, "unwired_dual.usda", batteries=[{"name": "Bat1"}, {"name": "Bat2"}]), init, cmds)

    # Packs with the same leaf name under distinct parents disambiguate via full prim paths without recorder collisions.
    same_leaf = _quad_usd(
        tmp_path, "same_leaf.usda",
        batteries=[{"name": "Left/Battery", "rotors": (0, 2)}, {"name": "Right/Battery", "rotors": (1, 3)}],
    )  # fmt: skip
    with pytest.raises(ValueError, match="multiple packs"):
        _roll(same_leaf, init, cmds, initial_soc={"Battery": 0.5})
    w_sl = _roll(same_leaf, init, cmds, initial_soc={f"{quad.ROOT}/Left/Battery": 1.0, f"{quad.ROOT}/Right/Battery": 0.25}).rotor_speeds[0, -1]  # fmt: skip
    assert min(float(w_sl[0]), float(w_sl[2])) > max(float(w_sl[1]), float(w_sl[3])) + 20.0

    # Negative propeller coefficients fail consistently on the simulated-battery path too.
    bad_prop = _quad_usd(
        tmp_path, "bad_prop_bat.usda", batteries=[{"name": "Battery"}],
        edit=lambda s: s.GetPrimAtPath(f"{quad.ROOT}/rotor_0").GetAttribute("nexus:aeroHforce").Set(-0.1),
    )  # fmt: skip
    with pytest.raises(ValueError, match="aero_hforce"):
        _roll(bad_prop, init, cmds)


@wp.kernel
def _rollout_upward_boost(
    bodies: wp.array(dtype=wp.int32),
    force_z: float,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    bi = bodies[wp.tid()]
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=wp.vec3(0.0, 0.0, force_z), v=wp.vec3(0.0, 0.0, 0.0)))


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_open_loop_tier1_python_force_component_and_role_guard(tmp_path) -> None:
    """``rollout_open_loop(..., components=[...])`` binds custom Python force models and rejects controllers."""

    class _RolloutBoost(nx.Component):
        role = "force"
        name = "rollout_boost"

        def __init__(self, force_z: float) -> None:
            self.force_z = float(force_z)
            self._bodies: wp.array | None = None

        def bind(self, ctx) -> None:
            indices = [i for i, lbl in enumerate(ctx.model.body_label) if lbl.endswith("/body")]
            self._bodies = wp.array(indices, dtype=wp.int32, device=ctx.model.device)

        def stages(self) -> list[nx.Stage]:
            return [nx.Stage("boost", "device", self._apply)]

        def _apply(self, tick) -> None:
            assert self._bodies is not None
            wp.launch(
                _rollout_upward_boost,
                dim=len(self._bodies),
                inputs=(self._bodies, self.force_z, tick.state.body_f),
                device=self._bodies.device,
            )

    class _BadController(nx.Component):
        role = "controller"

        def stages(self) -> list[nx.Stage]:
            return [nx.Stage("act", "host", lambda _t: None)]

    vehicle_path = sv.vehicle(tmp_path)
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.stack([_frd_upright_quat(0.0), _frd_upright_quat(0.0)]),
        linear_velocity=np.zeros((2, 3), dtype=np.float32),
        angular_velocity=np.zeros((2, 3), dtype=np.float32),
        rotor_speeds=np.full((2, 4), 200.0, dtype=np.float32),
    )
    cmds = np.full((15, 4), 0.2, dtype=np.float32)

    base = nx.rollout_open_loop(vehicle_path, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    boosted = nx.rollout_open_loop(
        vehicle_path,
        init,
        cmds,
        dt=0.004,
        scene=sv.SCENE,
        device="cpu",
        components=[_RolloutBoost(force_z=200.0)],
    )
    assert np.all(boosted.position[:, -1, 2] > base.position[:, -1, 2] + 0.02)

    with pytest.raises(ValueError, match="controller"):
        nx.rollout_open_loop(
            vehicle_path,
            init,
            cmds,
            dt=0.004,
            scene=sv.SCENE,
            device="cpu",
            components=[_BadController()],
        )


@pytest.mark.usefixtures("warp_cpu")
def test_rollout_open_loop_pathlike_layer_prefers_local_file_over_named_catalog_entry(tmp_path, monkeypatch) -> None:
    """``rollout_open_loop`` treats ``Path`` layer arguments as local files even when a named layer matches."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from pathlib import Path

    proj = tmp_path / "proj"
    proj.mkdir()
    _quad_usd(proj, "quad.usda")
    cat_layer = proj / "cat_cal.usda"
    cat_layer.write_text(
        '#usda 1.0\nover "Vehicle"\n{\n    over "rotor_0"\n    {\n        float nexus:aeroHforce = -0.5\n    }\n}\n'
    )
    local_target = proj / "local_cal.usda"
    local_target.write_text(
        '#usda 1.0\nover "Vehicle"\n{\n    over "rotor_0"\n    {\n        float nexus:busVoltage = 30.0\n    }\n}\n'
    )
    local_cal = proj / "calibration"
    local_cal.symlink_to(local_target)
    cat = proj / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n"
        "  q:\n    usd: { path: quad.usda }\n"
        "layers:\n"
        "  calibration:\n    usd: { path: cat_cal.usda }\n"
        "scenes:\n"
        f"  s:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )
    monkeypatch.chdir(proj)
    init = _state([[0, 0, 10]])
    cmds = np.full((5, 4), 0.6, dtype=np.float32)

    # Named entry 'calibration' authors invalid negative aeroHforce and fails; Path('calibration') uses local file.
    with pytest.raises(ValueError, match="aero_hforce"):
        nx.rollout_open_loop("q", init, cmds, scene="s", catalog=str(cat), layers=["calibration"], device="cpu")

    res_base = nx.rollout_open_loop("q", init, cmds, scene="s", catalog=str(cat), device="cpu")
    res_plural = nx.rollout_open_loop(
        "q", init, cmds, scene="s", catalog=str(cat), layers=[Path("calibration")], device="cpu"
    )
    res_singular = nx.rollout_open_loop(
        "q", init, cmds, scene="s", catalog=str(cat), layer=Path("calibration"), device="cpu"
    )
    np.testing.assert_array_equal(res_plural.rotor_speeds, res_singular.rotor_speeds)
    assert float(res_plural.rotor_speeds[0, -1, 0]) > float(res_base.rotor_speeds[0, -1, 0]) + 5.0


@pytest.mark.usefixtures("warp_cpu")
def test_usdz_cache_dir_propagation_stays_inside_explicit_cache_with_readonly_home(tmp_path, monkeypatch) -> None:
    """``read_stage``, ``rollout_open_loop``, and ``build_from_launch`` honor ``cache_dir`` and hash each ``.usdz`` once."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import zipfile
    from pathlib import Path

    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.usd import snapshot as snap_mod
    from nexus_uav._src.usd.reader import read_stage

    ro_home = tmp_path / "ro_home"
    ro_xdg = tmp_path / "ro_xdg"
    ro_home.mkdir()
    ro_xdg.mkdir()
    ro_home.chmod(0o555)
    ro_xdg.chmod(0o555)
    monkeypatch.setenv("HOME", str(ro_home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(ro_xdg))
    monkeypatch.delenv("NEXUS_ASSET_CACHE", raising=False)

    try:
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        veh_usda = _quad_usd(src_dir, "quad.usda")
        veh_usdz = src_dir / "quad.usdz"
        with zipfile.ZipFile(veh_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(veh_usda, arcname="quad.usda")

        scene_usdz = src_dir / "scene.usdz"
        with zipfile.ZipFile(scene_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(Path(sv.SCENE), arcname="scene.usda")

        no_origin_usdz = src_dir / "no_origin_scene.usdz"
        with zipfile.ZipFile(no_origin_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(
                "scene.usda",
                '#usda 1.0\n(\n    defaultPrim = "World"\n    upAxis = "Z"\n    metersPerUnit = 1\n)\n'
                'def Xform "World" {}\n',
            )

        explicit_cache = tmp_path / "writable_cache"
        stage_data = read_stage(veh_usdz, cache_dir=explicit_cache)
        assert stage_data.declarations

        # A content-addressed cache archive (<cache>/<sha256>/<file>.usdz) hashes once and skips duplicate copies.
        veh_sha = snap_mod._sha256_file(veh_usdz)
        cached_usdz = explicit_cache / veh_sha / "quad.usdz"
        cached_usdz.parent.mkdir(parents=True, exist_ok=True)
        cached_usdz.write_bytes(veh_usdz.read_bytes())
        hash_calls = 0
        real_hash = snap_mod._sha256_file

        def _count_hash(path: Path) -> str:
            nonlocal hash_calls
            hash_calls += 1
            return real_hash(path)

        monkeypatch.setattr(snap_mod, "_sha256_file", _count_hash)
        snap = snap_mod.snapshot_usdz(cached_usdz, cache_dir=explicit_cache)
        assert snap == cached_usdz.resolve()
        assert hash_calls == 1
        monkeypatch.setattr(snap_mod, "_sha256_file", real_hash)

        init = _state([[0, 0, 10]])
        cmds = np.full((3, 4), 0.4, dtype=np.float32)
        res = nx.rollout_open_loop(veh_usdz, init, cmds, scene=scene_usdz, device="cpu", cache_dir=explicit_cache)
        assert res.position.shape == (1, 4, 3)

        # Scene .usdz missing PhysicsScene triggers world.missing_origin() strictly within explicit_cache.
        with pytest.raises(ValueError, match="PhysicsScene"):
            build_from_launch(
                LaunchConfig(vehicle=str(veh_usdz), scene=str(no_origin_usdz), runtime={"device": "cpu"}),
                cache_dir=explicit_cache,
                components=sv.components(),
                extra_components=[sv.Controller()],
                run_dir=tmp_path / "run_no_origin",
            )
    finally:
        ro_home.chmod(0o755)
        ro_xdg.chmod(0o755)


def test_rollout_open_loop_rejects_duplicate_component_name_with_usd_plant(tmp_path) -> None:
    """``rollout_open_loop(components=[...])`` is add-only and rejects ``(role, name)`` collisions with stage prims."""
    from pxr import Sdf, Usd, UsdGeom

    from nexus_uav._src.core.interfaces import Component, Stage

    bat = {"name": "Battery", "capacity": 0.5, "resistance": 0.08, "initial_charge": 0.5}
    usd = _quad_usd(tmp_path, "dup_rollout_plant.usda", batteries=[bat])
    stage = Usd.Stage.Open(str(usd))
    imu_prim = UsdGeom.Sphere.Define(stage, f"{quad.ROOT}/body/Imu").GetPrim()
    imu_prim.AddAppliedSchema("NexusImuAPI")
    imu_prim.CreateAttribute("nexus:rate", Sdf.ValueTypeNames.Float).Set(250.0)
    stage.GetRootLayer().Save()

    init = _state([[0, 0, 10]])
    cmds = np.full((4, 4), 0.5, dtype=np.float32)

    class _NamedComp(Component):
        def __init__(self, role: str, label: str) -> None:
            self.role = role
            self.name = label

        def stages(self) -> list[Stage]:
            return [Stage("noop", "host", lambda _t: None)]

    with pytest.raises(ValueError, match=r"duplicate 'command' component name 'Battery'.*OpenUSD layer"):
        _roll(usd, init, cmds, components=[_NamedComp("command", "Battery")])
    with pytest.raises(ValueError, match=r"duplicate 'force' component name 'rotor_0'.*Registry"):
        _roll(usd, init, cmds, components=[_NamedComp("force", "rotor_0")])
    with pytest.raises(ValueError, match=r"duplicate 'sensor' component name 'imu'.*Registry"):
        _roll(usd, init, cmds, components=[_NamedComp("sensor", "imu")])


def test_rollout_open_loop_rejects_components_requiring_peers(tmp_path) -> None:
    """``rollout_open_loop`` starts no peers and rejects components declaring ``requires`` with a pointer to ``Sim``."""
    from nexus_uav._src.core.interfaces import Component, Stage

    usd = _quad_usd(tmp_path, "peer_req_rollout.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((4, 4), 0.5, dtype=np.float32)

    class _PeerBackedSensor(Component):
        role = "sensor"
        name = "rtx_cam"
        requires = ("ovrtx",)

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda _tick: None)]

    with pytest.raises(ValueError, match=r"starts no peers.*'ovrtx'.*Sim"):
        _roll(usd, init, cmds, components=[_PeerBackedSensor()])


def test_rollout_open_loop_calls_component_close_and_populates_seed(tmp_path) -> None:
    """``rollout_open_loop`` invokes ``Component.close()`` on normal and error exits and sets distinct ``ctx.seed``."""
    from nexus_uav._src.core.interfaces import Component, Stage

    usd = _quad_usd(tmp_path, "close_seed.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((5, 4), 0.5, dtype=np.float32)
    closed: list[str] = []

    class _SeedProbe(Component):
        role = "sensor"

        def __init__(self, label: str, *, fail_on_step: int | None = None, fail_close: bool = False) -> None:
            self.name = label
            self.bound_prim: str | None = "unset"
            self.bound_seed: int = 0
            self.bound_inputs: dict[str, tuple[str, ...]] = {"stale": ("x",)}
            self._fail_on_step = fail_on_step
            self._fail_close = fail_close
            self._step = 0

        def bind(self, ctx) -> None:
            self.bound_prim = ctx.prim_path
            self.bound_seed = ctx.seed
            self.bound_inputs = dict(ctx.inputs)

        def _sense(self, _tick) -> None:
            self._step += 1
            if self._fail_on_step is not None and self._step >= self._fail_on_step:
                raise RuntimeError("injected close test error")

        def close(self) -> None:
            closed.append(self.name)
            if self._fail_close:
                raise RuntimeError("close failure")

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", self._sense)]

    s_a, s_b = _SeedProbe("probe_a"), _SeedProbe("probe_b", fail_close=True)
    _roll(usd, init, cmds, components=[s_a, s_b])
    assert s_a.bound_prim is None and s_b.bound_prim is None
    assert s_a.bound_inputs == {} and s_b.bound_inputs == {}
    assert s_a.bound_seed != 0 and s_b.bound_seed != 0 and s_a.bound_seed != s_b.bound_seed
    # Raising inside one close() still lets remaining components close cleanly.
    assert set(closed) == {"probe_a", "probe_b"}

    closed.clear()
    with pytest.raises(RuntimeError, match="injected close test error"):
        _roll(usd, init, cmds, components=[_SeedProbe("ok_probe"), _SeedProbe("boom_probe", fail_on_step=2)])
    assert set(closed) == {"ok_probe", "boom_probe"}


def test_rollout_open_loop_raises_when_host_stage_returns_false(tmp_path) -> None:
    """A host stage returning ``False`` causes ``rollout_open_loop`` to raise ``RuntimeError`` instead of truncating."""
    from nexus_uav._src.core.interfaces import Component, Stage

    usd = _quad_usd(tmp_path, "uncommitted.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((5, 4), 0.5, dtype=np.float32)

    class _DroppingSensor(Component):
        role = "sensor"
        name = "dropper"

        def __init__(self) -> None:
            self._calls = 0

        def _sense(self, _tick):
            self._calls += 1
            return False if self._calls == 3 else None

        def stages(self) -> list[Stage]:
            return [Stage("drop_sense", "host", self._sense)]

    with pytest.raises(RuntimeError, match=r"did not commit.*dropper"):
        _roll(usd, init, cmds, components=[_DroppingSensor()])


def test_rollout_open_loop_adds_python_battery_to_battery_free_vehicle(tmp_path) -> None:
    """Adding a Python component writing ``(N,)`` ``bus_voltage`` to a battery-free vehicle drives modular ESCs cleanly."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd_no_bat = _quad_usd(tmp_path, "no_bat_add_py.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((60, 4), 0.7, dtype=np.float32)

    class _FixedBusVoltage(Component):
        role = "command"
        name = "py_battery"

        def __init__(self, volts: float) -> None:
            self._volts = float(volts)
            self._buf: wp.array | None = None
            self._sig: Signal | None = None

        def bind(self, ctx) -> None:
            self._buf = wp.full((ctx.num_envs,), self._volts, dtype=wp.float32)
            self._sig = Signal("bus_voltage", wp.float32, shape=(ctx.num_envs,))

        def stages(self) -> list[Stage]:
            assert self._sig is not None and self._buf is not None
            return [Stage("py_bat", "host", lambda _t: self._sig.write(self._buf), writes=(self._sig,))]

    low_v = _roll(usd_no_bat, init, cmds, components=[_FixedBusVoltage(12.0)])
    high_v = _roll(usd_no_bat, init, cmds, components=[_FixedBusVoltage(30.0)])
    assert float(high_v.rotor_speeds[0, -1].mean()) > float(low_v.rotor_speeds[0, -1].mean()) + 150.0
    assert float(high_v.position[0, -1, 2]) > float(low_v.position[0, -1, 2]) + 0.15


def test_rollout_open_loop_exposes_per_rotor_signals_when_component_requests_them(tmp_path) -> None:
    """A Python sensor requesting ``voltage`` from ``rotor_0`` switches a battery-free quad to modular propulsion."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd_no_bat = _quad_usd(tmp_path, "rotor_sig_probe.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((6, 4), 0.5, dtype=np.float32)
    seen_voltages: list[float] = []

    class _VoltageProbe(Component):
        role = "sensor"
        name = "volt_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_0",)}

        def _sense(self, _tick) -> None:
            seen_voltages.append(float(np.asarray(self.voltage.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [Stage("volt_probe", "host", self._sense, reads=(self.voltage,))]

    res = _roll(usd_no_bat, init, cmds, components=[_VoltageProbe()])
    assert res.position.shape == (1, 7, 3)
    assert len(seen_voltages) == 6
    assert all(v > 1.0 for v in seen_voltages)


def test_rollout_open_loop_explicit_bus_voltage_overrides_python_battery_without_ambiguity(tmp_path) -> None:
    """Passing explicit ``bus_voltage=`` overrides a Python battery cleanly just as it bypasses authored packs."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd_no_bat = _quad_usd(tmp_path, "bus_override_py_bat.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((25, 4), 0.65, dtype=np.float32)

    class _FixedBusVoltage(Component):
        role = "command"
        name = "py_battery"

        def __init__(self, volts: float) -> None:
            self._volts = float(volts)
            self._buf: wp.array | None = None
            self._sig: Signal | None = None

        def bind(self, ctx) -> None:
            self._buf = wp.full((ctx.num_envs,), self._volts, dtype=wp.float32)
            self._sig = Signal("bus_voltage", wp.float32, shape=(ctx.num_envs,))

        def stages(self) -> list[Stage]:
            assert self._sig is not None and self._buf is not None
            return [Stage("py_bat", "host", lambda _t: self._sig.write(self._buf), writes=(self._sig,))]

    ref = _roll(usd_no_bat, init, cmds, bus_voltage=22.0)
    with_py = _roll(usd_no_bat, init, cmds, bus_voltage=22.0, components=[_FixedBusVoltage(10.0)])
    np.testing.assert_allclose(with_py.rotor_speeds, ref.rotor_speeds, atol=1e-4)
    np.testing.assert_allclose(with_py.position, ref.position, atol=1e-5)


def test_rollout_open_loop_component_inputs_keeps_motor_wired_to_own_esc(tmp_path) -> None:
    """An added Python sensor requesting ``rotor_1`` voltage keeps ``rotor_0``'s motor wired to ``rotor_0``'s ESC."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd = _quad_usd(tmp_path, "cross_volt_rollout.usda")
    init = _state([[0, 0, 10]])
    cmds = np.tile(np.array([[0.1, 0.9, 0.5, 0.5]], dtype=np.float32), (25, 1))
    seen_voltages: list[float] = []

    class _CrossRotorVoltageProbe(Component):
        role = "sensor"
        name = "rotor1_volt_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_1",)}

        def _sense(self, _tick) -> None:
            seen_voltages.append(float(np.asarray(self.voltage.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [Stage("volt_probe", "host", self._sense, reads=(self.voltage,))]

    ref = _roll(usd, init, cmds)
    with_probe = _roll(usd, init, cmds, components=[_CrossRotorVoltageProbe()])
    # Rotor 0's motor kept rotor 0's low ESC voltage (not hijacked to rotor 1's 0.9 throttle).
    np.testing.assert_allclose(with_probe.rotor_speeds, ref.rotor_speeds, atol=1e-3)
    assert float(with_probe.rotor_speeds[0, -1, 1]) > float(with_probe.rotor_speeds[0, -1, 0]) + 150.0
    # The probe received rotor 1's high voltage (~0.9 * bus) instead of rotor 0's low voltage (~0.1 * bus).
    assert len(seen_voltages) == 25
    assert all(v > 10.0 for v in seen_voltages)


def test_rollout_open_loop_connects_components_after_engine_build_and_closes_on_connect_error(tmp_path) -> None:
    """``rollout_open_loop`` connects components after ``engine.build()`` and closes earlier ones on failure."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd = _quad_usd(tmp_path, "connect_after_build.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((3, 4), 0.2, dtype=np.float32)
    seen_initial: list[float] = []
    closed_events: list[str] = []

    class _WriteInConnectSensor(Component):
        role = "sensor"
        name = "seed_sensor"

        def __init__(self) -> None:
            self.out = Signal("seed_val", wp.float32, shape=(1,))

        def connect(self, links) -> None:
            del links
            # engine.build() allocates Signal.buffer before connect() runs.
            self.out.write(wp.full((1,), 7.5, dtype=wp.float32, device="cpu"))

        def close(self) -> None:
            closed_events.append("seed_sensor")

        def stages(self) -> list[Stage]:
            return [Stage("seed", "host", lambda _t: None, writes=(self.out,))]

    class _ReadSeedEstimator(Component):
        role = "estimator"
        name = "seed_reader"

        def __init__(self) -> None:
            self.inp = Signal("seed_val", wp.float32, shape=(1,))

        def _read(self, _tick) -> None:
            seen_initial.append(float(np.asarray(self.inp.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [Stage("read_seed", "host", self._read, reads=(self.inp,))]

    _roll(usd, init, cmds, components=[_WriteInConnectSensor(), _ReadSeedEstimator()])
    assert seen_initial and all(abs(v - 7.5) < 1e-4 for v in seen_initial)
    assert closed_events == ["seed_sensor"]

    closed_events.clear()

    class _FailingConnectEstimator(Component):
        role = "estimator"
        name = "boom_est"

        def connect(self, links) -> None:
            del links
            raise RuntimeError("connect boom")

        def stages(self) -> list[Stage]:
            return [Stage("boom", "host", lambda _t: None)]

    with pytest.raises(RuntimeError, match="connect boom"):
        _roll(usd, init, cmds, components=[_WriteInConnectSensor(), _FailingConnectEstimator()])
    assert closed_events == ["seed_sensor"]


def test_rollout_open_loop_rejects_guidance_component_before_building_physics(tmp_path, monkeypatch) -> None:
    """``rollout_open_loop`` rejects ``role='guidance'`` upfront before constructing physics."""
    from nexus_uav._src.api import rollout as rollout_mod
    from nexus_uav._src.core.interfaces import Component, Stage

    usd = _quad_usd(tmp_path, "guidance_reject.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((3, 4), 0.2, dtype=np.float32)

    class _DummyGuidance(Component):
        role = "guidance"
        name = "wp_guidance"

        def stages(self) -> list[Stage]:
            return [Stage("guide", "host", lambda _t: None)]

    def _boom_physics(*args, **kwargs):
        raise AssertionError("NewtonPhysics must not construct when guidance is rejected upfront")

    monkeypatch.setattr(rollout_mod, "NewtonPhysics", _boom_physics)
    with pytest.raises(ValueError, match=r"guidance.*Sim"):
        _roll(usd, init, cmds, components=[_DummyGuidance()])


def test_rollout_open_loop_custom_rotor_class_uses_modular_propulsion_with_or_without_probe(
    tmp_path, monkeypatch
) -> None:
    """Overriding ``NexusMotorAPI`` selects modular propulsion unconditionally so probes never alter dynamics."""
    from nexus_uav._src.core import registry as reg_mod
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.actuators.motor import Motor

    class _HighResistanceMotor(Motor):
        @classmethod
        def from_usd(cls, ctx, attrs):
            scaled = {**attrs, "resistance": float(attrs.get("resistance", 0.1)) * 5.0}
            return super().from_usd(ctx, scaled)

    class _VoltageProbe(Component):
        role = "sensor"
        name = "volt_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_0",)}

        def stages(self) -> list[Stage]:
            return [Stage("probe", "host", lambda _t: None, reads=(self.voltage,))]

    usd = _quad_usd(tmp_path, "custom_motor_rollout.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((30, 4), 0.7, dtype=np.float32)

    default_res = _roll(usd, init, cmds)
    custom_no_probe = _roll(usd, init, cmds, registry=Registry({"NexusMotorAPI": _HighResistanceMotor}))
    custom_with_probe = _roll(
        usd,
        init,
        cmds,
        registry=Registry({"NexusMotorAPI": _HighResistanceMotor}),
        components=[_VoltageProbe()],
    )

    # Custom motor must actually run (higher resistance => noticeably slower rotor spin than default fused propulsion).
    assert float(default_res.rotor_speeds[0, -1].mean()) > float(custom_no_probe.rotor_speeds[0, -1].mean()) + 25.0
    # Adding a passive voltage probe must not change simulated dynamics.
    np.testing.assert_allclose(custom_no_probe.rotor_speeds, custom_with_probe.rotor_speeds, atol=1e-4)
    np.testing.assert_allclose(custom_no_probe.position, custom_with_probe.position, atol=1e-5)

    # Process-level register() override selects modular propulsion identically too.
    monkeypatch.setitem(reg_mod._CUSTOM_ENTRIES, "NexusMotorAPI", _HighResistanceMotor)
    registered_res = _roll(usd, init, cmds)
    np.testing.assert_allclose(registered_res.rotor_speeds, custom_no_probe.rotor_speeds, atol=1e-4)
    np.testing.assert_allclose(registered_res.position, custom_no_probe.position, atol=1e-5)


def test_rollout_open_loop_rejects_cross_wired_voltage_even_with_voltage_probe(tmp_path) -> None:
    """Cross-wired ``nexus:inputs:voltage`` fails loudly even when a passive voltage probe triggers modular mode."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    class _VoltageProbe(Component):
        role = "sensor"
        name = "volt_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_0",)}

        def stages(self) -> list[Stage]:
            return [Stage("probe", "host", lambda _t: None, reads=(self.voltage,))]

    usd = _quad_usd(
        tmp_path,
        "cross_wired_with_probe.usda",
        edit=lambda s: s.GetPrimAtPath(f"{quad.ROOT}/rotor_1")
        .CreateRelationship("nexus:inputs:voltage")
        .SetTargets([f"{quad.ROOT}/rotor_0"]),
    )
    init = _state([[0, 0, 10]])
    cmds = np.full((4, 4), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match="cross-wired nexus:inputs:voltage"):
        _roll(usd, init, cmds, components=[_VoltageProbe()])


def test_rollout_open_loop_sensor_receives_trace_controls_on_fused_and_modular_paths(tmp_path) -> None:
    """A Python sensor requesting ``controls`` via ``component_inputs`` resolves ``_TraceController`` on both paths."""
    from nexus_uav._src.api.rollout import _needs_modular_rotors
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.usd.reader import read_stage
    from nexus_uav._src.vehicle.rotors import single_controller_rotors

    class _ControlsProbe(Component):
        role = "sensor"
        name = "controls_probe"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))
            self.seen: list[np.ndarray] = []

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"controls": ("*",)}

        def _sense(self, _tick) -> None:
            self.seen.append(np.asarray(self.controls.read(), dtype=np.float32).reshape(4).copy())

        def stages(self) -> list[Stage]:
            return [Stage("controls_probe", "host", self._sense, reads=(self.controls,))]

    init = _state([[0, 0, 10]])
    cmds = np.array(
        [
            [0.20, 0.30, 0.40, 0.50],
            [0.25, 0.35, 0.45, 0.55],
            [0.30, 0.40, 0.50, 0.60],
            [0.35, 0.45, 0.55, 0.65],
            [0.40, 0.50, 0.60, 0.70],
        ],
        dtype=np.float32,
    )

    # 1) Battery-free vehicle (fused path).
    usd_fused = _quad_usd(tmp_path, "controls_probe_fused.usda")
    probe_fused = _ControlsProbe()
    declared_fused = single_controller_rotors(read_stage(usd_fused), consumer="test")
    assert not _needs_modular_rotors([(probe_fused, "sensor", "controls_probe")], declared_fused)
    _roll(usd_fused, init, cmds, components=[probe_fused])
    assert len(probe_fused.seen) == len(cmds)
    np.testing.assert_allclose(np.stack(probe_fused.seen, axis=0), cmds, atol=1e-6)

    # 2) Battery-backed vehicle (modular path).
    bat = {"name": "Battery", "capacity": 1.0, "resistance": 0.05, "initial_charge": 0.8}
    usd_mod = _quad_usd(tmp_path, "controls_probe_mod.usda", batteries=[bat])
    probe_mod = _ControlsProbe()
    _roll(usd_mod, init, cmds, components=[probe_mod])
    assert len(probe_mod.seen) == len(cmds)
    np.testing.assert_allclose(np.stack(probe_mod.seen, axis=0), cmds, atol=1e-6)


def test_rollout_open_loop_forwards_build_ctx_and_seedtree_to_declared_elements(tmp_path) -> None:
    """Custom ``Registry`` element classes receive actual ``dt``, ``seed``, and ``physics`` on both paths."""
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.actuators.motor import Motor
    from nexus_uav._src.vehicle.forces.drag import AirframeDrag

    seen_motor_ctxs: list[tuple[float, int, bool, int]] = []
    seen_drag_ctxs: list[tuple[float, int, bool, int]] = []

    class _CtxMotor(Motor):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_motor_ctxs.append((ctx.dt, ctx.seed, ctx.physics is not None, ctx.num_envs))
            return super().from_usd(ctx, attrs)

    class _CtxDrag(AirframeDrag):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_drag_ctxs.append((ctx.dt, ctx.seed, ctx.physics is not None, ctx.num_envs))
            return super().from_usd(ctx, attrs)

    usd = _quad_usd(tmp_path, "ctx_drag_motor.usda", drag=((0.1, 0.1, 0.2), (0.05, 0.05, 0.1)))
    init = _state([[0, 0, 10], [1, 0, 10]])
    cmds = np.full((2, 3, 4), 0.4, dtype=np.float32)

    # 1) Modular path via custom NexusMotorAPI.
    _roll(usd, init, cmds, dt=0.01, registry=Registry({"NexusMotorAPI": _CtxMotor}))
    assert len(seen_motor_ctxs) == 4
    assert all(
        dt == pytest.approx(0.01) and seed != 0 and has_phys and n == 2 for dt, seed, has_phys, n in seen_motor_ctxs
    )
    assert len({seed for _, seed, _, _ in seen_motor_ctxs}) == 4

    # 2) Fused path via custom NexusDragAPI.
    _roll(usd, init, cmds, dt=0.01, registry=Registry({"NexusDragAPI": _CtxDrag}))
    assert len(seen_drag_ctxs) == 1
    dt_val, seed_val, has_phys, n_envs = seen_drag_ctxs[0]
    assert dt_val == pytest.approx(0.01) and seed_val != 0 and has_phys and n_envs == 2


def test_rollout_open_loop_rejects_registry_element_declaring_requires_before_connect(tmp_path) -> None:
    """``rollout_open_loop`` rejects ``requires`` on ``Registry``-resolved stage elements before calling ``connect``."""
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.actuators.motor import Motor

    class _PeerRequiringMotor(Motor):
        requires = ("telemetry",)

        def connect(self, links) -> None:
            del links
            raise AssertionError("connect must not run when a registry element requires a peer")

    usd = _quad_usd(tmp_path, "peer_req_motor.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((3, 4), 0.5, dtype=np.float32)

    with pytest.raises(ValueError, match=r"starts no peers.*'telemetry'.*Sim"):
        _roll(usd, init, cmds, registry=Registry({"NexusMotorAPI": _PeerRequiringMotor}))


def test_rollout_open_loop_stops_immediately_when_component_sets_tick_done(tmp_path) -> None:
    """Setting ``tick.done = True`` halts ``rollout_open_loop`` immediately without running later ticks."""
    from nexus_uav._src.core.interfaces import Component, Stage

    usd = _quad_usd(tmp_path, "tick_done_rollout.usda")
    init = _state([[0, 0, 10]])

    class _EarlyStopSensor(Component):
        role = "sensor"
        name = "early_stop"

        def __init__(self, stop_at: int) -> None:
            self._stop_at = stop_at
            self.calls = 0

        def _sense(self, tick) -> None:
            self.calls += 1
            if self.calls >= self._stop_at:
                tick.done = True

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", self._sense)]

    # Early termination on tick 3 of 10 raises RuntimeError and never runs ticks 4..10.
    early = _EarlyStopSensor(stop_at=3)
    with pytest.raises(RuntimeError, match=r"terminated early at step 3 of 10"):
        _roll(usd, init, np.full((10, 4), 0.4, dtype=np.float32), components=[early])
    assert early.calls == 3

    # Setting tick.done on the final tick completes cleanly and returns the full rollout.
    final = _EarlyStopSensor(stop_at=5)
    res = _roll(usd, init, np.full((5, 4), 0.4, dtype=np.float32), components=[final])
    assert final.calls == 5
    assert res.position.shape == (1, 6, 3)


def test_rollout_open_loop_preserves_aggregate_bus_voltage_signal_on_modular_path(tmp_path) -> None:
    """Measured ``bus_voltage`` stays readable as ``(N, K)`` even when another probe triggers modular propulsion."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    usd = _quad_usd(tmp_path, "agg_bus_modular.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((5, 4), 0.6, dtype=np.float32)

    class _BusVoltageProbe(Component):
        role = "sensor"
        name = "bus_probe"

        def __init__(self) -> None:
            self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(1, 4))
            self.seen: list[np.ndarray] = []

        def _sense(self, _tick) -> None:
            self.seen.append(np.asarray(self.bus_voltage.read(), dtype=np.float32).reshape(4).copy())

        def stages(self) -> list[Stage]:
            return [Stage("bus_probe", "host", self._sense, reads=(self.bus_voltage,))]

    class _RotorVoltageProbe(Component):
        role = "sensor"
        name = "rotor_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))
            self.seen: list[float] = []

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_0",)}

        def _sense(self, _tick) -> None:
            self.seen.append(float(np.asarray(self.voltage.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [Stage("rotor_probe", "host", self._sense, reads=(self.voltage,))]

    bus_probe = _BusVoltageProbe()
    rotor_probe = _RotorVoltageProbe()
    _roll(usd, init, cmds, bus_voltage=22.0, components=[bus_probe, rotor_probe])
    assert len(bus_probe.seen) == 5
    np.testing.assert_allclose(np.stack(bus_probe.seen, axis=0), np.full((5, 4), 22.0, dtype=np.float32), atol=1e-5)
    assert len(rotor_probe.seen) == 5 and all(v > 10.0 for v in rotor_probe.seen)


def test_rollout_open_loop_build_context_receives_canonical_device_and_cache_dir(tmp_path, monkeypatch) -> None:
    """``rollout_open_loop`` passes canonical ``'cpu'``/``'cuda'`` and ``cache_dir`` into ``BuildContext``."""
    from contextlib import nullcontext
    from pathlib import Path

    from nexus_uav import rollout_open_loop
    from nexus_uav._src.api import rollout as rollout_mod
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.forces.drag import AirframeDrag

    seen_drag: list[tuple[str, Path | None]] = []
    seen_probe: list[tuple[str, Path | None]] = []

    class _InspectDrag(AirframeDrag):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_drag.append((ctx.device, ctx.cache_dir))
            return super().from_usd(ctx, attrs)

    class _InspectSensor(Component):
        role = "sensor"
        name = "ctx_probe"

        def bind(self, ctx) -> None:
            seen_probe.append((ctx.device, ctx.cache_dir))

        def stages(self) -> list[Stage]:
            return [Stage("ctx_probe", "host", lambda _t: None)]

    usd = _quad_usd(tmp_path, "ctx_dev_cache.usda", drag=((0.1, 0.1, 0.2), (0.05, 0.05, 0.1)))
    init = _state([[0, 0, 10]])
    cmds = np.full((2, 4), 0.4, dtype=np.float32)
    explicit_cache = tmp_path / "custom_cache"

    # 1) End-to-end CPU rollout forwards canonical device "cpu" and explicit Path cache_dir.
    rollout_open_loop(
        usd,
        init,
        cmds,
        dt=0.01,
        device="cpu",
        cache_dir=explicit_cache,
        registry=Registry({"NexusDragAPI": _InspectDrag}),
        components=[_InspectSensor()],
    )
    assert seen_drag == [("cpu", explicit_cache)]
    assert seen_probe == [("cpu", explicit_cache)]

    # 2) CUDA-resolved launch keeps Warp's selector ("cuda:0") on ScopedDevice while passing canonical "cuda" to BuildContext.
    captured_scoped: list[str] = []
    captured_ctx: list[tuple[str, Path | None]] = []
    real_resolve = rollout_mod.resolve_scenario

    def _cuda_resolve(*args, **kwargs):
        veh, res, cfg = real_resolve(*args, **kwargs)
        res.tested_config.runtime = res.tested_config.runtime.model_copy(update={"device": "cuda"})
        return veh, res, cfg

    class _StubPhysics:
        model = object()

        def __init__(self, **_kw):
            pass

        def set_base_index(self, _idx: int) -> None:
            pass

    class _StopSentinel(RuntimeError):
        pass

    def _capture_scoped(dev: str):
        captured_scoped.append(dev)
        return nullcontext()

    def _capture_build(*args, **kwargs):
        ctx = kwargs["rollout_ctx"]
        captured_ctx.append((ctx.device, ctx.cache_dir))
        raise _StopSentinel("captured")

    monkeypatch.setattr(rollout_mod, "resolve_scenario", _cuda_resolve)
    monkeypatch.setattr(rollout_mod.wp, "ScopedDevice", _capture_scoped)
    monkeypatch.setattr(rollout_mod, "NewtonPhysics", _StubPhysics)
    monkeypatch.setattr(rollout_mod, "base_body_index", lambda _m, _sd: 0)
    monkeypatch.setattr(rollout_mod, "_build_rollout_elements", _capture_build)

    with pytest.raises(_StopSentinel, match="captured"):
        rollout_open_loop(usd, init, cmds, dt=0.01, device="cpu", cache_dir=explicit_cache)
    assert captured_scoped == ["cuda:0"]
    assert captured_ctx == [("cuda", explicit_cache)]


def test_rollout_open_loop_skips_duplicate_bus_voltage_link_for_explicitly_wired_actuator(tmp_path) -> None:
    """An added actuator declaring ``component_inputs() = {'bus_voltage': ('trace',)}`` gets one bus link, not two."""
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    class _WiredBusActuator(Component):
        role = "actuator"
        name = "bus_monitor_actuator"

        def __init__(self) -> None:
            self.bus_voltage = Signal("bus_voltage", wp.float32, shape=(1, 4))
            self.seen: list[np.ndarray] = []

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"bus_voltage": ("trace",)}

        def _act(self, _tick) -> None:
            self.seen.append(np.asarray(self.bus_voltage.read(), dtype=np.float32).reshape(4).copy())

        def stages(self) -> list[Stage]:
            return [Stage("bus_monitor", "host", self._act, reads=(self.bus_voltage,))]

    usd = _quad_usd(tmp_path, "wired_bus_act.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((4, 4), 0.5, dtype=np.float32)
    monitor = _WiredBusActuator()

    res = _roll(usd, init, cmds, bus_voltage=22.0, components=[monitor])
    assert res.position.shape == (1, 5, 3)
    assert len(monitor.seen) == 4
    np.testing.assert_allclose(np.stack(monitor.seen, axis=0), np.full((4, 4), 22.0, dtype=np.float32), atol=1e-5)


def test_rollout_open_loop_rejects_unordered_layers_collection(tmp_path) -> None:
    """``rollout_open_loop(layers=...)`` rejects unordered collections such as sets and dicts."""
    from nexus_uav import rollout_open_loop

    usd = _quad_usd(tmp_path, "unordered_layers.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((2, 4), 0.4, dtype=np.float32)

    for bad_layers in ({"a", "b"}, frozenset({"a"}), {"a": 1}):
        with pytest.raises(TypeError, match="ordered sequence of layer names or paths"):
            rollout_open_loop(usd, init, cmds, layers=bad_layers, device="cpu")  # type: ignore[arg-type]


def test_rollout_open_loop_fused_propulsion_runs_in_forces_allowing_actuator_named_propulsion(tmp_path) -> None:
    """Fused ``RotorPropulsion`` sits in ``forces`` so an added ``actuator`` named ``propulsion`` runs before it."""
    from nexus_uav._src.core.interfaces import Component, Stage

    order: list[str] = []

    class _ActuatorNamedPropulsion(Component):
        role = "actuator"
        name = "propulsion"

        def _act(self, _tick) -> None:
            order.append("actuator")

        def stages(self) -> list[Stage]:
            return [Stage("act_prop", "host", self._act)]

    class _ForceProbe(Component):
        role = "force"
        name = "force_probe"

        def _force(self, _tick) -> None:
            order.append("force")

        def stages(self) -> list[Stage]:
            return [Stage("force_probe", "host", self._force)]

    usd = _quad_usd(tmp_path, "fused_force_role.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((3, 4), 0.7, dtype=np.float32)

    base = _roll(usd, init, cmds, bus_voltage=22.0)
    with_extra = _roll(
        usd,
        init,
        cmds,
        bus_voltage=22.0,
        components=[_ActuatorNamedPropulsion(), _ForceProbe()],
    )
    assert order == ["actuator", "force", "actuator", "force", "actuator", "force"]
    np.testing.assert_allclose(with_extra.position, base.position, atol=1e-6)
    np.testing.assert_allclose(with_extra.rotor_speeds, base.rotor_speeds, atol=1e-6)


def test_rollout_open_loop_raises_before_step_1_when_run_start_sets_tick_done(tmp_path) -> None:
    """Setting ``tick.done = True`` during ``run_start()`` halts ``rollout_open_loop`` before running any physics step."""
    from nexus_uav._src.core.interfaces import Component, Stage

    force_steps = 0

    class _StartStopEstimator(Component):
        role = "estimator"
        name = "start_stopper"

        def _estimate(self, tick) -> None:
            tick.done = True

        def stages(self) -> list[Stage]:
            return [Stage("stop_at_start", "host", self._estimate)]

    class _StepCounterForce(Component):
        role = "force"
        name = "step_counter"

        def _count(self, _tick) -> None:
            nonlocal force_steps
            force_steps += 1

        def stages(self) -> list[Stage]:
            return [Stage("count_step", "host", self._count)]

    usd = _quad_usd(tmp_path, "start_done.usda")
    init = _state([[0, 0, 10]])
    cmds = np.full((1, 4), 0.5, dtype=np.float32)

    with pytest.raises(RuntimeError, match="terminated at start before step 1"):
        _roll(usd, init, cmds, components=[_StartStopEstimator(), _StepCounterForce()])
    assert force_steps == 0


def test_rollout_open_loop_registered_drag_reading_rotor_current_selects_modular_propulsion(tmp_path) -> None:
    """A ``Registry``-registered ``NexusDragAPI`` reading ``rotor_0`` current selects modular propulsion cleanly."""
    import warp as wp

    from nexus_uav import rollout_open_loop
    from nexus_uav._src.core.interfaces import Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.forces.drag import AirframeDrag

    from_usd_calls = 0
    seen_currents: list[float] = []

    class _RotorCurrentDrag(AirframeDrag):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.current = Signal("current", wp.float32, shape=(self.num_envs,))

        @classmethod
        def from_usd(cls, ctx, attrs):
            nonlocal from_usd_calls
            from_usd_calls += 1
            return super().from_usd(ctx, attrs)

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"current": ("rotor_0",)}

        def _record_current(self, _tick) -> None:
            seen_currents.append(float(np.asarray(self.current.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [
                *super().stages(),
                Stage("record_rotor_current", "host", self._record_current, reads=(self.current,)),
            ]

    usd = _quad_usd(tmp_path, "drag_reads_current.usda", drag=((0.1, 0.1, 0.2), (0.05, 0.05, 0.1)))
    init = _state([[0, 0, 10]])
    cmds = np.full((5, 4), 0.7, dtype=np.float32)

    rollout_open_loop(
        usd,
        init,
        cmds,
        dt=0.004,
        device="cpu",
        registry=Registry({"NexusDragAPI": _RotorCurrentDrag}),
    )
    assert from_usd_calls == 1
    assert len(seen_currents) == 5
    assert any(c > 0.0 for c in seen_currents)
