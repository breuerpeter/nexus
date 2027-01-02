"""Batched propulsion: ``Esc``, ``Motor``, ``TorqueMotor``, ``Propeller``, ``RotorPropulsion``, and ``rotors``."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.core import TickEngine
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.vehicle.actuators.motor import Motor, Motors
from nexus_uav._src.vehicle.actuators.torque_motor import TorqueMotor, TorqueMotors
from nexus_uav._src.vehicle.commands.esc import Esc, Escs
from nexus_uav._src.vehicle.forces.propellers import Propeller, Propellers
from nexus_uav._src.vehicle.rotors import Rotor, hover_joint_velocities, rotors, rotors_of, vehicle_rotors
from tests.usd import sensor_vehicle as sv

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


class _ConstControls(Component):
    name = "const_ctrl"

    def __init__(self, commands: np.ndarray) -> None:
        self._cmd = np.asarray(commands, dtype=np.float32)
        self.controls = Signal("controls", wp.float32, shape=self._cmd.shape, default=self._cmd)

    def stages(self) -> list[Stage]:
        return [Stage("hold", "device", lambda tick: None, writes=(self.controls,))]


class _ConstBus(Component):
    name = "const_bus"

    def __init__(self, bus: np.ndarray) -> None:
        self._bus = np.asarray(bus, dtype=np.float32)
        self.bus_voltage = Signal("bus_voltage", wp.float32, shape=self._bus.shape, default=self._bus)

    def stages(self) -> list[Stage]:
        return [Stage("bus", "device", lambda tick: None, writes=(self.bus_voltage,))]


def _cfg() -> dict:
    return {
        "physics": {"dt": 0.004, "solver": "mujoco", "contacts": False, "spawn": {"pos": [0.0, 0.0, 5.0]}},
        "scene_usd_path": sv.SCENE,
    }


@pytest.mark.parametrize("device", DEVICES)
def test_batched_rotor_propulsion_and_per_rotor_components_match_single_runs(device: str, tmp_path) -> None:
    """Batched RotorPropulsion and per-rotor Esc/Motor/Propeller components match N single-vehicle runs."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    vehicle_path = sv.vehicle(tmp_path)
    declared = rotors(vehicle_path)
    commands = np.array(
        [[0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.5, 0.5], [0.8, 0.7, 0.8, 0.7], [1.0, 0.9, 1.0, 0.9]],
        dtype=np.float32,
    )
    num_envs = commands.shape[0]
    cfg = _cfg()

    with wp.ScopedDevice(device):
        # 1. Unified RotorPropulsion in a batched TickEngine (with hover spin-up across all 4 worlds).
        phys_batched = NewtonPhysics(
            vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
            cfg=cfg,
            num_envs=num_envs,
            env_spacing=(4.0, 4.0, 0.0),
        )
        hover_batched = hover_joint_velocities(phys_batched.model, declared)
        assert len(hover_batched) == num_envs * len(declared)
        phys_batched.set_initial_joint_qd(hover_batched)

        prop = nx.RotorPropulsion(phys_batched.model, vehicle_path)
        ctrl = _ConstControls(commands)
        engine = TickEngine(
            clock=Clock(0.004), physics=phys_batched, actuators=[prop], controllers=[ctrl], num_envs=num_envs
        )
        engine.build()
        ctrl.controls.write(commands)
        engine.run_start()
        engine.capture()
        for _ in range(5):
            assert engine.step_once().answered is True
        batched_pos = phys_batched.outputs.by_label[phys_batched.model.body_label[phys_batched.base_body_index]].read()
        batched_volt = prop.voltage_signal.read()
        batched_curr = prop.current_signal.read()

        # Partial reset zeroes voltage and current only for reset environments, and rejects out-of-range indices.
        engine.reset_envs([1, 3])
        np.testing.assert_allclose(prop.voltage_signal.read(env=1), 0.0, atol=1e-6)
        np.testing.assert_allclose(prop.current_signal.read(env=3), 0.0, atol=1e-6)
        assert np.all(prop.voltage_signal.read(env=0) > 0.0)
        assert np.all(prop.voltage_signal.read(env=2) > 0.0)
        with pytest.raises(IndexError, match="out of range"):
            prop.on_reset([num_envs])
        with pytest.raises(ValueError, match="world_count"):
            Esc(phys_batched.model, declared[0].body, channel=0, num_envs=2, **declared[0].esc)

        # Standalone RotorPropulsion.step matches TickEngine voltages, currents, torques, and wrenches from the same state.
        prop_standalone = nx.RotorPropulsion(phys_batched.model, vehicle_path)
        ref_state = phys_batched.model.state()
        ref_state.assign(phys_batched.state0)
        ref_ctrl = phys_batched.model.control()
        phys_batched.clear_forces(phys_batched.state0)
        prop.escs.write(ctrl.controls.buffer, prop.bus_voltage.buffer, prop.voltage_signal.buffer)
        prop.motors.step(
            prop.voltage_signal.buffer, phys_batched.state0, phys_batched.control, 0.004, prop.current_signal.buffer
        )
        prop.propellers.add(phys_batched.state0)

        ref_state.clear_forces()
        prop_standalone.step(ref_state, ref_ctrl, wp.array(commands, dtype=float), 0.004, zero_joint_f=True)
        np.testing.assert_allclose(prop_standalone.voltage.numpy(), prop.voltage_signal.read(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(prop_standalone.current.numpy(), prop.current_signal.read(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            ref_ctrl.joint_f.numpy()[prop_standalone.rotor_dofs],
            phys_batched.control.joint_f.numpy()[prop.rotor_dofs],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            ref_state.body_f.numpy()[prop_standalone.rotor_bodies],
            phys_batched.state0.body_f.numpy()[prop.rotor_bodies],
            rtol=1e-5,
            atol=1e-5,
        )

        # zero_joint_f=False preserves pre-existing joint_f and reports only the motor's own applied torque as current.
        pre_f = np.zeros_like(ref_ctrl.joint_f.numpy())
        pre_f[prop_standalone.rotor_dofs] = 0.1
        ref_ctrl.joint_f.assign(pre_f)
        zero_vel = phys_batched.model.state()
        zero_vel.assign(ref_state)
        zero_vel.joint_qd.zero_()
        disarmed = wp.array(np.full_like(commands, np.nan), dtype=float)
        prop_standalone.step(zero_vel, ref_ctrl, disarmed, 0.004, zero_joint_f=False)
        np.testing.assert_allclose(ref_ctrl.joint_f.numpy()[prop_standalone.rotor_dofs], 0.1, atol=1e-6)
        np.testing.assert_allclose(prop_standalone.current.numpy(), 0.0, atol=1e-6)

        # Seed distinct nonzero voltages and currents before testing standalone partial reset.
        nonzero_state = phys_batched.model.state()
        nonzero_state.assign(ref_state)
        nonzero_state.joint_qd.zero_()
        prop_standalone.step(nonzero_state, ref_ctrl, wp.array(commands, dtype=float), 0.004, zero_joint_f=True)
        v_before = prop_standalone.voltage.numpy().copy()
        i_before = prop_standalone.current.numpy().copy()
        assert np.all(v_before > 0.0) and np.all(i_before > 0.0)
        prop_standalone.on_reset([0])
        np.testing.assert_allclose(prop_standalone.voltage.numpy()[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(prop_standalone.current.numpy()[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(prop_standalone.voltage.numpy()[1:], v_before[1:], atol=1e-6)
        np.testing.assert_allclose(prop_standalone.current.numpy()[1:], i_before[1:], atol=1e-6)

        # 2. Per-rotor Esc + Motor + Propeller components on a 4-world model match RotorPropulsion.
        phys_split = NewtonPhysics(
            vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
            cfg=cfg,
            num_envs=num_envs,
            env_spacing=(4.0, 4.0, 0.0),
        )
        phys_split.set_initial_joint_qd(hover_joint_velocities(phys_split.model, declared))
        escs = [Esc(phys_split.model, r.body, channel=r.channel, num_envs=num_envs, **r.esc) for r in declared]
        motors = [Motor(phys_split.model, r.body, num_envs=num_envs, **r.motor) for r in declared]
        props = [Propeller(phys_split.model, r.body, num_envs=num_envs, **r.propeller) for r in declared]
        for idx, (e, m, p) in enumerate(zip(escs, motors, props, strict=True)):
            e.name, m.name, p.name = f"esc_{idx}", f"motor_{idx}", f"prop_{idx}"
        conns = [(m, "voltage", e, "voltage") for e, m in zip(escs, motors, strict=True)]
        ctrl_split = _ConstControls(commands)
        eng_split = TickEngine(
            clock=Clock(0.004),
            physics=phys_split,
            commands=escs,
            actuators=motors,
            forces=props,
            controllers=[ctrl_split],
            connections=conns,
            num_envs=num_envs,
        )
        eng_split.build()
        ctrl_split.controls.write(commands)
        eng_split.run_start()
        eng_split.capture()
        for _ in range(5):
            assert eng_split.step_once().answered is True
        split_pos = phys_split.outputs.by_label[phys_split.model.body_label[phys_split.base_body_index]].read()
        for e in range(num_envs):
            np.testing.assert_allclose(split_pos[e].position, batched_pos[e].position, atol=1e-5)
            np.testing.assert_allclose([m.current.read(env=e) for m in motors], batched_curr[e], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose([esc.voltage.read(env=e) for esc in escs], batched_volt[e], rtol=1e-5, atol=1e-5)

        eng_split.reset_envs([0, 2])
        assert all(float(esc.voltage.read(env=0)) == 0.0 for esc in escs)
        assert all(float(m.current.read(env=2)) == 0.0 for m in motors)
        assert all(float(esc.voltage.read(env=1)) > 0.0 for esc in escs)

        # 3. Single-vehicle reference runs across all environments (unequal ct hover lookup + trajectory parity).
        unequal = [
            type(r)(
                body=r.body,
                joint=r.joint,
                parent=r.parent,
                channel=r.channel,
                esc=r.esc,
                motor=r.motor,
                propeller={**r.propeller, "ct": r.propeller["ct"] * (1.0 + 0.15 * idx)},
            )
            for idx, r in enumerate(declared)
        ]
        hover_batched_unequal = hover_joint_velocities(phys_batched.model, unequal)
        for e in range(num_envs):
            phys_one = NewtonPhysics(
                vehicle_usd=VehicleUsd({"usd_path": vehicle_path}),
                cfg=cfg,
                use_mujoco_cpu=False if device == "cpu" else None,
            )
            hover_one_unequal = hover_joint_velocities(phys_one.model, unequal)
            prop_one = nx.RotorPropulsion(phys_one.model, vehicle_path)
            batched_env_hover = [hover_batched_unequal[int(d)] for d in prop.rotor_dofs[e]]
            one_env_hover = [hover_one_unequal[int(d)] for d in prop_one.rotor_dofs[0]]
            np.testing.assert_allclose(batched_env_hover, one_env_hover, rtol=1e-5)

            phys_one.set_initial_joint_qd(hover_joint_velocities(phys_one.model, declared))
            ctrl_one = _ConstControls(commands[e : e + 1])
            eng_one = TickEngine(clock=Clock(0.004), physics=phys_one, actuators=[prop_one], controllers=[ctrl_one])
            eng_one.build()
            ctrl_one.controls.write(commands[e : e + 1])
            eng_one.run_start()
            for _ in range(5):
                assert eng_one.step_once().answered is True
            one_pos = phys_one.outputs.by_label[phys_one.model.body_label[phys_one.base_body_index]].read()
            assert batched_pos[e].position[2] == pytest.approx(one_pos.position[2], abs=1e-4)
            np.testing.assert_allclose(batched_volt[e], prop_one.voltage_signal.read(), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(batched_curr[e], prop_one.current_signal.read(), rtol=1e-4, atol=1e-4)


@pytest.mark.usefixtures("warp_cpu")
def test_batched_torque_motor_and_propulsion_validation() -> None:
    """TorqueMotor batches across replicated worlds, resets cleanly, and batched kernels reject invalid shapes."""
    newton = pytest.importorskip("newton")
    vb = newton.ModelBuilder()
    base = vb.add_link(label="/rig/base")
    vb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05)
    j_fix = vb.add_joint_fixed(parent=-1, child=base, label="/rig/fix")
    arm = vb.add_link(label="/rig/arm")
    vb.add_shape_box(arm, hx=0.05, hy=0.2, hz=0.02)
    j_rev = vb.add_joint_revolute(parent=base, child=arm, axis=(0.0, 0.0, 1.0), label="/rig/hinge")
    vb.add_articulation([j_fix, j_rev])
    mb = newton.ModelBuilder()
    mb.replicate(vb, 2, spacing=(3.0, 0.0, 0.0))
    phys = NewtonPhysics(model=mb.finalize(), cfg={"physics": {"dt": 0.004, "solver": "mujoco", "contacts": False}})
    tm = TorqueMotor(phys.model, "/rig/hinge", torque_constant=0.2, current_limit=5.0, channel=0, num_envs=2)
    cmds = np.array([[0.5], [-1.0]], dtype=np.float32)
    ctrl = _ConstControls(cmds)
    eng = TickEngine(clock=Clock(0.004), physics=phys, actuators=[tm], controllers=[ctrl], num_envs=2)
    eng.build()
    ctrl.controls.write(cmds)
    eng.run_start()
    assert eng.step_once().answered is True
    np.testing.assert_allclose(tm.current.read(), [2.5, -5.0], atol=1e-5)
    eng.reset_envs([0])
    np.testing.assert_allclose(tm.current.read(), [0.0, -5.0], atol=1e-5)

    with pytest.raises(ValueError, match="2-D"):
        Propellers(
            rotor_vel_dofs=wp.zeros(2, dtype=wp.int32),
            rotor_bodies=wp.zeros(2, dtype=wp.int32),
            rotor_bases=wp.zeros(2, dtype=wp.int32),
            ct=[1.0, 1.0],
            cd=[0.0, 0.0],
            aero_h=[0.0, 0.0],
            aero_hforce=[0.0, 0.0],
        )
    with pytest.raises(ValueError, match="2-D"):
        Motors(rotor_vel_dofs=wp.zeros(2, dtype=wp.int32), kv=[100.0], resistance=[1.0], current_limit=[1.0])
    with pytest.raises(ValueError, match="2-D"):
        TorqueMotors(joint_dofs=wp.zeros(2, dtype=wp.int32), channels=[0], torque_constant=[0.1], current_limit=[1.0])
    with pytest.raises(ValueError, match="command channels"):
        Escs(channels=[2], idle_duty=[0.0], max_duty=[1.0]).write(
            wp.zeros((1, 2), dtype=float), wp.ones((1, 1), dtype=float), wp.zeros((1, 1), dtype=float)
        )
    with pytest.raises(ValueError, match="non-empty sequence of Rotor"):
        nx.RotorPropulsion(phys.model, [])
    with pytest.raises(ValueError, match="non-empty sequence of Rotor"):
        nx.RotorPropulsion(phys.model, ["not_a_rotor"])


@pytest.mark.usefixtures("warp_cpu")
def test_propulsion_edge_cases_clones_joints_wiring_and_wide_bus(tmp_path) -> None:
    """Prefixed clones, invalid joints, cross-wired voltage, wider bus_voltage, and bad ESC configs behave cleanly."""
    newton = pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    # 1. Exact, prefixed, and renamed-root clones in one model discover all three copies.
    mb = newton.ModelBuilder()
    for root_prefix in ("/quad", "/env_1/quad", "/quad_1"):
        base = mb.add_link(label=f"{root_prefix}/Physics/base")
        mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05)
        j_fix = mb.add_joint_fixed(parent=-1, child=base, label=f"{root_prefix}/Physics/fix")
        rotor = mb.add_link(label=f"{root_prefix}/Physics/rotor_0")
        mb.add_shape_cylinder(rotor, radius=0.05, half_height=0.01)
        j_rev = mb.add_joint_revolute(
            parent=base, child=rotor, axis=(0.0, 0.0, 1.0), label=f"{root_prefix}/Physics/rotor_0_j"
        )
        mb.add_articulation([j_fix, j_rev])
    clone_model = mb.finalize()
    dofs, bodies, bases = vehicle_rotors(clone_model, ["/quad/Physics/rotor_0_j"])
    assert dofs.shape == (3, 1) and bodies.shape == (3, 1) and bases.shape == (3, 1)
    r_dofs, _, _, _ = rotors_of(clone_model, "/quad/Physics/rotor_0")
    assert r_dofs.shape == (3,)
    tm_clone = TorqueMotor(clone_model, "/quad/Physics/rotor_0_j", torque_constant=0.1, current_limit=2.0, channel=0)
    assert tm_clone.num_envs == 3

    # 2. Fixed rotor joint or world-parented rotor joint raises ValueError.
    with pytest.raises(ValueError, match="revolute rotor joint"):
        vehicle_rotors(clone_model, ["/quad/Physics/fix"])
    wb = newton.ModelBuilder()
    w_rotor = wb.add_link(label="/w/rotor_0")
    wb.add_shape_cylinder(w_rotor, radius=0.05, half_height=0.01)
    wj = wb.add_joint_revolute(parent=-1, child=w_rotor, axis=(0.0, 0.0, 1.0), label="/w/rotor_0_j")
    wb.add_articulation([wj])
    w_model = wb.finalize()
    with pytest.raises(ValueError, match="airframe body"):
        vehicle_rotors(w_model, ["/w/rotor_0_j"])
    with pytest.raises(ValueError, match="airframe body"):
        rotors_of(w_model, "/w/rotor_0")

    # 3. Cross-wired nexus:inputs:voltage raises ValueError in RotorPropulsion.
    vehicle_path = sv.vehicle(tmp_path)
    declared = rotors(vehicle_path)
    cross_path = tmp_path / "cross_wired.usda"
    stage = pxr.Usd.Stage.Open(str(vehicle_path))
    stage.GetPrimAtPath(declared[1].body).CreateRelationship("nexus:inputs:voltage").SetTargets([declared[0].body])
    stage.Export(str(cross_path))
    phys = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": vehicle_path}), cfg=_cfg())
    with pytest.raises(ValueError, match="cross-wired"):
        nx.RotorPropulsion(phys.model, cross_path)

    # 4. ESC validation runs before command_lines/rotor_speeds and rejects NaN bus_voltage and flat duty map.
    bad_duty = [
        Rotor(
            declared[0].body,
            declared[0].joint,
            declared[0].parent,
            0,
            {**declared[0].esc, "idle_duty": 1.0, "max_duty": 1.0},
            declared[0].motor,
            declared[0].propeller,
        )
    ]
    with pytest.raises(ValueError, match="duty map"):
        nx.RotorPropulsion(phys.model, bad_duty)
    bad_bus = [
        Rotor(
            declared[0].body,
            declared[0].joint,
            declared[0].parent,
            0,
            {**declared[0].esc, "bus_voltage": float("nan")},
            declared[0].motor,
            declared[0].propeller,
        )
    ]
    with pytest.raises(ValueError, match="bus_voltage"):
        nx.RotorPropulsion(phys.model, bad_bus)

    # 5. Wider bus_voltage writer (N, 8) wires cleanly and prop.bus exposes a (N, 4) column view.
    wide_bus = np.full((1, 8), 20.0, dtype=np.float32)
    wide_bus[0, :4] = [18.0, 19.0, 20.0, 21.0]
    bus_comp = _ConstBus(wide_bus)
    ctrl = _ConstControls(np.full((1, 4), 1.0, dtype=np.float32))
    prop = nx.RotorPropulsion(phys.model, vehicle_path)
    eng = TickEngine(
        clock=Clock(0.004),
        physics=phys,
        commands=[bus_comp],
        actuators=[prop],
        controllers=[ctrl],
        connections=[(prop, "bus_voltage", bus_comp, "bus_voltage")],
    )
    eng.build()
    ctrl.controls.write(np.full((1, 4), 1.0, dtype=np.float32))
    bus_comp.bus_voltage.write(wide_bus)
    eng.run_start()
    assert eng.step_once().answered is True
    expected_v = np.array([r.esc["max_duty"] for r in declared], dtype=np.float32) * wide_bus[0, :4]
    np.testing.assert_allclose(prop.voltage_signal.read(), expected_v, rtol=1e-5, atol=1e-5)
    assert prop.bus.shape == (1, len(declared))
    prop.bus.assign(np.full((1, len(declared)), 22.0, dtype=np.float32))
    np.testing.assert_allclose(bus_comp.bus_voltage.buffer.numpy()[0, 4:], 20.0, atol=1e-6)

    # 6. Duplicate resolved rotor joint/body and NaN TorqueMotors constants raise ValueError.
    dup = [
        declared[0],
        Rotor(
            declared[0].body,
            declared[0].joint,
            declared[0].parent,
            1,
            declared[0].esc,
            declared[0].motor,
            declared[0].propeller,
        ),
    ]
    with pytest.raises(ValueError, match="distinct joints"):
        nx.RotorPropulsion(phys.model, dup)
    with pytest.raises(ValueError, match="positive"):
        TorqueMotors(
            joint_dofs=wp.zeros((1, 1), dtype=wp.int32),
            channels=[0],
            torque_constant=[float("nan")],
            current_limit=[1.0],
        )

    # 7. requires_grad=True propagates command gradients through voltage into joint torque on a Warp tape.
    from nexus_uav._src.vehicle.actuators.motor import motor_constant

    grad_mb = newton.ModelBuilder()
    VehicleUsd({"usd_path": vehicle_path, "spawn_pos": (0.0, 0.0, 5.0)}).build(grad_mb)
    grad_model = grad_mb.finalize(requires_grad=True)
    grad_prop = nx.RotorPropulsion(grad_model, vehicle_path, requires_grad=True)
    grad_state = grad_model.state(requires_grad=True)
    grad_state.joint_qd.zero_()
    grad_ctrl = grad_model.control(requires_grad=True)
    cmd = wp.array(np.full((1, 4), 0.2, dtype=np.float32), dtype=float, requires_grad=True)
    loss = wp.zeros(1, dtype=float, requires_grad=True)

    @wp.kernel
    def _sum_rotor_torques(joint_f: wp.array(dtype=float), dofs: wp.array(dtype=wp.int32), out: wp.array(dtype=float)):
        wp.atomic_add(out, 0, joint_f[dofs[wp.tid()]])

    dofs_1d = wp.array(grad_prop.rotor_dofs[0], dtype=wp.int32)
    tape = wp.Tape()
    with tape:
        grad_prop.step(grad_state, grad_ctrl, cmd, 0.004, zero_joint_f=True)
        wp.launch(_sum_rotor_torques, dim=4, inputs=(grad_ctrl.joint_f, dofs_1d), outputs=(loss,))
    tape.backward(loss=loss)
    expected_grad = np.array(
        [
            (r.esc["max_duty"] - r.esc["idle_duty"])
            * r.esc["bus_voltage"]
            * motor_constant(r.motor["kv"])
            / r.motor["resistance"]
            for r in declared
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(cmd.grad.numpy()[0], expected_grad, rtol=1e-4, atol=1e-4)

    # 8. Unrelated scene/nested paths sharing a leaf don't match; rotor_of prefers exact path over preceding clone.
    from nexus_uav._src.vehicle.rotors import rotor_of

    iso_mb = newton.ModelBuilder()
    no_mass = newton.ModelBuilder.ShapeConfig(density=0.0)
    eye = wp.mat33(np.eye(3, dtype=np.float32) * 0.01)
    for pfx, b_mass in (("/quad_1", 3.0), ("/quad", 1.0), ("/scene", 5.0), ("/quad/payload", 2.0)):
        base = iso_mb.add_link(label=f"{pfx}/base", mass=b_mass, inertia=eye)
        iso_mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
        j_fix = iso_mb.add_joint_fixed(parent=-1, child=base, label=f"{pfx}/fix")
        r_body = iso_mb.add_link(label=f"{pfx}/rotor_0", mass=0.0, inertia=eye)
        iso_mb.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
        j_rev = iso_mb.add_joint_revolute(parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label=f"{pfx}/hinge")
        iso_mb.add_articulation([j_fix, j_rev])
    iso_model = iso_mb.finalize()
    tm_iso = TorqueMotor(iso_model, "/quad/hinge", torque_constant=0.1, current_limit=2.0, channel=0)
    assert tm_iso.num_envs == 2
    _, _, exact_body, _ = rotor_of(iso_model, "/quad/rotor_0")
    assert iso_model.body_label[exact_body] == "/quad/rotor_0"

    # 8b. Root-replaced mounts such as Isaac Lab's /World/envs/env_k/Robot/... match via the root-stripped tail.
    rl_mb = newton.ModelBuilder()
    for env_idx in range(2):
        pfx = f"/World/envs/env_{env_idx}/Robot"
        base = rl_mb.add_link(label=f"{pfx}/Geometry/base", mass=1.0, inertia=eye)
        rl_mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
        j_fix = rl_mb.add_joint_fixed(parent=-1, child=base, label=f"{pfx}/Physics/fix")
        r_body = rl_mb.add_link(label=f"{pfx}/Geometry/rotor_0", mass=0.05, inertia=eye)
        rl_mb.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
        j_rev = rl_mb.add_joint_revolute(
            parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label=f"{pfx}/Physics/rotor_0_j"
        )
        rl_mb.add_articulation([j_fix, j_rev])
    rl_model = rl_mb.finalize()
    rl_dofs, _, _ = vehicle_rotors(rl_model, ["/astro_max/Physics/rotor_0_j"])
    assert rl_dofs.shape == (2, 1)

    # 8c. RotorPropulsion binds NexusDragAPI on root-replaced /World/envs/env_k/Robot/... mounts too.
    rl_usd = tmp_path / "rl_drag_vehicle.usda"
    rl_stage = pxr.Usd.Stage.CreateNew(str(rl_usd))
    pxr.UsdGeom.SetStageUpAxis(rl_stage, pxr.UsdGeom.Tokens.z)
    pxr.UsdGeom.SetStageMetersPerUnit(rl_stage, 1.0)
    rl_root = pxr.UsdGeom.Xform.Define(rl_stage, "/astro_max").GetPrim()
    rl_stage.SetDefaultPrim(rl_root)
    rl_base = pxr.UsdGeom.Xform.Define(rl_stage, "/astro_max/Geometry/base").GetPrim()
    pxr.UsdPhysics.RigidBodyAPI.Apply(rl_base)
    rl_base.ApplyAPI("NexusDragAPI")
    rl_base.GetAttribute("nexus:linearDrag").Set(pxr.Gf.Vec3f(1.5, 1.5, 2.0))
    rl_base.GetAttribute("nexus:dragArea").Set(pxr.Gf.Vec3f(0.2, 0.2, 0.4))
    rl_r0 = pxr.UsdGeom.Xform.Define(rl_stage, "/astro_max/Geometry/rotor_0").GetPrim()
    pxr.UsdPhysics.RigidBodyAPI.Apply(rl_r0)
    for schema in ("NexusEscAPI", "NexusMotorAPI", "NexusPropellerAPI"):
        rl_r0.ApplyAPI(schema)
    rl_r0.GetAttribute("nexus:channel").Set(0)
    rl_r0.GetAttribute("nexus:idleDuty").Set(0.05)
    rl_r0.GetAttribute("nexus:maxDuty").Set(1.0)
    rl_r0.GetAttribute("nexus:busVoltage").Set(24.0)
    rl_r0.GetAttribute("nexus:kv").Set(500.0)
    rl_r0.GetAttribute("nexus:resistance").Set(0.2)
    rl_r0.GetAttribute("nexus:currentLimit").Set(30.0)
    rl_r0.GetAttribute("nexus:ct").Set(1.0e-7)
    rl_r0.GetAttribute("nexus:cd").Set(0.05)
    rl_j0 = pxr.UsdPhysics.RevoluteJoint.Define(rl_stage, "/astro_max/Physics/rotor_0_j")
    rl_j0.CreateBody0Rel().SetTargets(["/astro_max/Geometry/base"])
    rl_j0.CreateBody1Rel().SetTargets(["/astro_max/Geometry/rotor_0"])
    rl_stage.GetRootLayer().Save()
    rl_prop = nx.RotorPropulsion(rl_model, rl_usd)
    assert len(rl_prop.drags) == 1 and rl_prop.drags[0].num_envs == 2
    rl_state, rl_ctrl = rl_model.state(), rl_model.control()
    rl_bqd = np.zeros((rl_model.body_count, 6), dtype=np.float32)
    for idx, b in enumerate(rl_prop.bases.numpy()):
        rl_bqd[int(b), 0] = 4.0 * (idx + 1)
    rl_state.body_qd.assign(rl_bqd)
    rl_state.clear_forces()
    rl_prop.step(rl_state, rl_ctrl, wp.zeros((2, 1), dtype=float), 0.004)
    rl_bf = rl_state.body_f.numpy()[rl_prop.bases.numpy(), 0]
    np.testing.assert_allclose(rl_bf, [-1.5 * 4.0 - 0.5 * 1.225 * 0.2 * 16.0, -1.5 * 8.0 - 0.5 * 1.225 * 0.2 * 64.0], rtol=1e-5)  # fmt: skip

    # Prefixed clone drag: RotorPropulsion binds NexusDragAPI on /World/<root>_k clones (airframe + sibling body)
    # while leaving unrelated /World scene bystanders untouched.
    prefixed_mb = newton.ModelBuilder()
    bystander = prefixed_mb.add_link(label="/World/Crate/Geometry/base", mass=1.0, inertia=eye)
    prefixed_mb.add_shape_box(bystander, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
    prefixed_mb.add_articulation([prefixed_mb.add_joint_fixed(parent=-1, child=bystander, label="/World/Crate/fix")])
    for clone_idx in range(2):
        pfx = f"/World/astro_max_{clone_idx}"
        base = prefixed_mb.add_link(label=f"{pfx}/Geometry/base", mass=1.0, inertia=eye)
        prefixed_mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
        j_fix = prefixed_mb.add_joint_fixed(parent=-1, child=base, label=f"{pfx}/Physics/fix")
        r_body = prefixed_mb.add_link(label=f"{pfx}/Geometry/rotor_0", mass=0.05, inertia=eye)
        prefixed_mb.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
        j_rev = prefixed_mb.add_joint_revolute(
            parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label=f"{pfx}/Physics/rotor_0_j"
        )
        pod = prefixed_mb.add_link(label=f"{pfx}/Geometry/pod", mass=0.2, inertia=eye)
        prefixed_mb.add_shape_box(pod, hx=0.05, hy=0.05, hz=0.05, cfg=no_mass)
        j_pod = prefixed_mb.add_joint_fixed(parent=base, child=pod, label=f"{pfx}/Physics/pod_fix")
        prefixed_mb.add_articulation([j_fix, j_rev, j_pod])
    prefixed_model = prefixed_mb.finalize()

    prefixed_usd = tmp_path / "prefixed_drag_vehicle.usda"
    p_stage = pxr.Usd.Stage.Open(str(rl_usd))
    pod_prim = pxr.UsdGeom.Xform.Define(p_stage, "/astro_max/Geometry/pod").GetPrim()
    pxr.UsdPhysics.RigidBodyAPI.Apply(pod_prim)
    pod_prim.ApplyAPI("NexusDragAPI")
    pod_prim.GetAttribute("nexus:linearDrag").Set(pxr.Gf.Vec3f(0.5, 0.0, 0.0))
    pod_prim.GetAttribute("nexus:dragArea").Set(pxr.Gf.Vec3f(0.0, 0.0, 0.0))
    p_stage.Export(str(prefixed_usd))

    prefixed_prop = nx.RotorPropulsion(prefixed_model, prefixed_usd)
    assert len(prefixed_prop.drags) == 2 and all(d.num_envs == 2 for d in prefixed_prop.drags)
    p_state, p_ctrl = prefixed_model.state(), prefixed_model.control()
    p_bqd = np.zeros((prefixed_model.body_count, 6), dtype=np.float32)
    p_bqd[:, 0] = 6.0  # bystander and both clones move at 6 m/s
    p_state.body_qd.assign(p_bqd)
    p_state.clear_forces()
    prefixed_prop.step(p_state, p_ctrl, wp.zeros((2, 1), dtype=float), 0.004)
    p_bf = p_state.body_f.numpy()
    bystander_idx = prefixed_model.body_label.index("/World/Crate/Geometry/base")
    np.testing.assert_array_equal(p_bf[bystander_idx], np.zeros(6))
    np.testing.assert_allclose(p_bf[prefixed_prop.bases.numpy(), 0], -1.5 * 6.0 - 0.5 * 1.225 * 0.2 * 36.0, rtol=1e-5)
    pod_indices = [prefixed_model.body_label.index(f"/World/astro_max_{i}/Geometry/pod") for i in range(2)]
    np.testing.assert_allclose(p_bf[pod_indices, 0], -0.5 * 6.0, rtol=1e-5)

    # Repeated exact labels in one builder: sibling bodies resolve within each vehicle copy's articulation.
    dup_mb = newton.ModelBuilder()
    bystander = dup_mb.add_link(label="/World/Crate/Geometry/pod", mass=1.0, inertia=eye)
    dup_mb.add_shape_box(bystander, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
    dup_mb.add_articulation([dup_mb.add_joint_fixed(parent=-1, child=bystander, label="/World/Crate/fix")])
    dup_pods: list[int] = []
    for _ in range(2):
        base = dup_mb.add_link(label="/astro_max/Geometry/base", mass=1.0, inertia=eye)
        dup_mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
        j_fix = dup_mb.add_joint_fixed(parent=-1, child=base, label="/astro_max/Physics/fix")
        r_body = dup_mb.add_link(label="/astro_max/Geometry/rotor_0", mass=0.05, inertia=eye)
        dup_mb.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
        j_rev = dup_mb.add_joint_revolute(
            parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label="/astro_max/Physics/rotor_0_j"
        )
        pod = dup_mb.add_link(label="/astro_max/Geometry/pod", mass=0.2, inertia=eye)
        dup_mb.add_shape_box(pod, hx=0.05, hy=0.05, hz=0.05, cfg=no_mass)
        j_pod = dup_mb.add_joint_fixed(parent=base, child=pod, label="/astro_max/Physics/pod_fix")
        dup_mb.add_articulation([j_fix, j_rev, j_pod])
        dup_pods.append(pod)
    dup_model = dup_mb.finalize()
    dup_prop = nx.RotorPropulsion(dup_model, prefixed_usd)
    assert len(dup_prop.drags) == 2 and all(d.num_envs == 2 for d in dup_prop.drags)
    d_state, d_ctrl = dup_model.state(), dup_model.control()
    d_bqd = np.zeros((dup_model.body_count, 6), dtype=np.float32)
    d_bqd[bystander, 0] = 6.0
    for idx, (b_idx, p_idx) in enumerate(zip(dup_prop.bases.numpy(), dup_pods, strict=True)):
        d_bqd[int(b_idx), 0] = 3.0 * (idx + 1)
        d_bqd[p_idx, 0] = 2.0 * (idx + 1)
    d_state.body_qd.assign(d_bqd)
    d_state.clear_forces()
    dup_prop.step(d_state, d_ctrl, wp.zeros((2, 1), dtype=float), 0.004)
    d_bf = d_state.body_f.numpy()
    np.testing.assert_array_equal(d_bf[bystander], np.zeros(6))
    np.testing.assert_allclose(
        d_bf[dup_prop.bases.numpy(), 0],
        [-1.5 * 3.0 - 0.5 * 1.225 * 0.2 * 9.0, -1.5 * 6.0 - 0.5 * 1.225 * 0.2 * 36.0],
        rtol=1e-5,
    )
    np.testing.assert_allclose(d_bf[dup_pods, 0], [-0.5 * 2.0, -0.5 * 4.0], rtol=1e-5)

    # 9. hover_joint_velocities uses each single-world clone's own articulation mass (not average across clones).
    one_rotor = [
        Rotor(
            body="/quad/rotor_0",
            joint="/quad/hinge",
            parent="/quad/base",
            channel=0,
            esc=declared[0].esc,
            motor=declared[0].motor,
            propeller={
                "ct": 1.0e-7,
                "cd": 0.0,
                "aero_h": 0.0,
                "aero_hforce": 0.0,
                "translational_lift": 0.0,
                "axial_inflow": 0.0,
            },
        )
    ]
    hv = hover_joint_velocities(iso_model, one_rotor, gravity=9.81)
    r_dofs_iso, _, _, _ = rotors_of(iso_model, "/quad/rotor_0")
    assert len(r_dofs_iso) == 2
    assert hv[int(r_dofs_iso[0])] / hv[int(r_dofs_iso[1])] == pytest.approx(np.sqrt(3.0), rel=1e-5)

    # 9b. Multi-world hover_joint_velocities ignores unrelated movable obstacle bodies in the same world.
    mw_speeds: list[float] = []
    for obstacle_mass in (2.0, 50.0):
        mw = newton.ModelBuilder()
        for w in range(2):
            mw.begin_world()
            base = mw.add_link(label="/quad/base", mass=1.0, inertia=eye)
            mw.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
            j_fix = mw.add_joint_fixed(parent=-1, child=base, label="/quad/fix")
            r_body = mw.add_link(label="/quad/rotor_0", mass=0.05, inertia=eye)
            mw.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
            j_rev = mw.add_joint_revolute(parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label="/quad/hinge")
            mw.add_articulation([j_fix, j_rev])
            box = mw.add_link(label="/obstacle/box", mass=obstacle_mass, inertia=eye)
            mw.add_shape_box(box, hx=0.2, hy=0.2, hz=0.2, cfg=no_mass)
            mw.add_articulation([mw.add_joint_free(box, label="/obstacle/free")])
            mw.end_world()
            assert w in (0, 1)
        mw_model = mw.finalize()
        mw_hv = hover_joint_velocities(mw_model, one_rotor, gravity=9.81)
        mw_dofs, _, _, _ = rotors_of(mw_model, "/quad/rotor_0")
        mw_speeds.append(mw_hv[int(mw_dofs[0])])
    assert mw_speeds[0] == pytest.approx(mw_speeds[1], rel=1e-6)

    # 10. Negative or NaN propeller aero terms and invalid ESC throttle modes raise ValueError.
    for bad_key, bad_val in (
        ("aero_h", -0.1),
        ("aero_hforce", -1.0),
        ("aero_hforce", float("nan")),
        ("translational_lift", -0.01),
        ("axial_inflow", float("nan")),
    ):
        bad_prop = {**declared[0].propeller, bad_key: bad_val}
        bad_rotors = [
            Rotor(
                declared[0].body, declared[0].joint, declared[0].parent, 0, declared[0].esc, declared[0].motor, bad_prop
            )
        ]
        with pytest.raises(ValueError, match=bad_key):
            nx.RotorPropulsion(phys.model, bad_rotors)
    for bad_esc, pattern in (
        ({"throttle_mode": "invalid"}, "nexus:throttleMode"),
        ({"throttle_mode": "voltage_compensated", "nominal_voltage": 0.0}, "nexus:nominalVoltage"),
    ):
        bad_rotors = [
            Rotor(
                declared[0].body,
                declared[0].joint,
                declared[0].parent,
                0,
                {**declared[0].esc, **bad_esc},
                declared[0].motor,
                declared[0].propeller,
            )
        ]
        with pytest.raises(ValueError, match=pattern):
            nx.RotorPropulsion(phys.model, bad_rotors)

    class _ExtVoltage(Component):
        name = "ext_v"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1, len(declared)))

        def stages(self) -> list[Stage]:
            return [Stage("ext_v", "host", lambda tick: None, writes=(self.voltage,))]

    ext_v = _ExtVoltage()
    prop_ext = nx.RotorPropulsion(phys.model, vehicle_path)
    eng_ext = TickEngine(
        clock=Clock(0.004),
        physics=phys,
        commands=[ext_v, prop_ext],
        controllers=[_ConstControls(np.zeros((1, 4), dtype=np.float32))],
        connections=[(prop_ext, "voltage", ext_v)],
    )
    eng_ext.build()
    assert prop_ext.voltage_signal.buffer is not ext_v.voltage.buffer
    ext_v.voltage.write(np.full((1, len(declared)), 99.0, dtype=np.float32))
    eng_ext.run_start()
    assert eng_ext.step_once().answered is True
    np.testing.assert_allclose(ext_v.voltage.read(), 99.0)
    prop_ext.on_reset([0])
    np.testing.assert_allclose(ext_v.voltage.read(), 99.0)


@pytest.mark.usefixtures("warp_cpu")
def test_rotor_propulsion_rejects_multi_controller_rotors(tmp_path) -> None:
    """`RotorPropulsion` rejects vehicles whose rotors read controls from two or more controllers."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from tests.vehicle import quad

    left, right = f"{quad.ROOT}/Left", f"{quad.ROOT}/Right"
    for label, channels in (("overlapping", (0, 1, 0, 1)), ("disjoint", (2, 3, 0, 1))):
        path = tmp_path / f"{label}.usda"
        quad.author(path, channels=channels)
        stage = pxr.Usd.Stage.Open(str(path))
        pxr.UsdGeom.Scope.Define(stage, left).GetPrim().AddAppliedSchema("StandInControllerAPI")
        pxr.UsdGeom.Scope.Define(stage, right).GetPrim().AddAppliedSchema("StandInControllerAPI")
        for i, ctrl_path in enumerate((left, left, right, right)):
            stage.GetPrimAtPath(f"{quad.ROOT}/rotor_{i}").CreateRelationship(
                "nexus:inputs:controls", custom=False
            ).SetTargets([ctrl_path])
        stage.GetRootLayer().Save()

        phys = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(path)}), cfg=_cfg())
        with pytest.raises(ValueError, match="multiple controllers"):
            nx.RotorPropulsion(phys.model, path)
        with pytest.raises(ValueError, match="multiple controllers"):
            nx.RotorPropulsion(phys.model, rotors(path))

    partial = tmp_path / "partial.usda"
    quad.author(partial, channels=(1, 0, 2, 3))
    stage = pxr.Usd.Stage.Open(str(partial))
    pxr.UsdGeom.Scope.Define(stage, left).GetPrim().AddAppliedSchema("StandInControllerAPI")
    pxr.UsdGeom.Scope.Define(stage, right).GetPrim().AddAppliedSchema("StandInControllerAPI")
    stage.GetPrimAtPath(f"{quad.ROOT}/rotor_0").CreateRelationship("nexus:inputs:controls", custom=False).SetTargets(
        [left]
    )
    stage.GetRootLayer().Save()
    phys_partial = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(partial)}), cfg=_cfg())
    from_stage = nx.RotorPropulsion(phys_partial.model, partial)
    from_seq = nx.RotorPropulsion(phys_partial.model, rotors(partial)[::-1])
    assert [r.channel for r in from_stage.rotors] == [0, 1, 2, 3]
    assert [r.channel for r in from_seq.rotors] == [r.channel for r in rotors(partial)[::-1]]

    r0, r1 = from_stage.rotors[0], from_stage.rotors[1]
    dup_seq = [
        Rotor(r0.body, r0.joint, r0.parent, 0, r0.esc, r0.motor, r0.propeller, controller=left),
        Rotor(r1.body, r1.joint, r1.parent, 0, r1.esc, r1.motor, r1.propeller, controller=left),
    ]
    with pytest.raises(ValueError) as exc_dup:
        nx.RotorPropulsion(phys_partial.model, dup_seq)
    assert all(token in str(exc_dup.value) for token in (r0.body, r1.body, "channel 0", left))


@pytest.mark.usefixtures("warp_cpu")
def test_rotor_propulsion_density_adjusted_rpm_max_and_command_lines_match_equilibrium(tmp_path) -> None:
    """At non-standard air density, ``rpm_max``, ``command_lines``, and ``kf`` match simulated steady state."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, STANDARD_AIR_DENSITY, command_lines, rotor_speeds
    from tests.vehicle import quad

    usd = quad.author(tmp_path / "quad_alt_rho.usda")
    declared = rotors(usd)
    rho = 0.98  # high-altitude air density [kg/m^3], sigma = 0.8

    def _run_steady(u_cmd: float) -> tuple[nx.RotorPropulsion, float, float]:
        phys = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(usd)}), cfg=_cfg())
        prop = nx.RotorPropulsion(phys.model, usd, air_density=rho)
        cmds = wp.array(np.full((1, 4), u_cmd, dtype=np.float32), dtype=float)
        for _ in range(150):
            phys.clear_forces(phys.state0)
            prop.step(phys.state0, phys.control, cmds, 0.004, zero_joint_f=True)
            phys.step(phys.state0, 0.004)
        # Compute propeller wrench at settled speed to check static thrust against prop.kf * omega^2.
        phys.clear_forces(phys.state0)
        prop.step(phys.state0, phys.control, cmds, 0.004, zero_joint_f=True)
        omega_ss = float(phys.state0.joint_qd.numpy()[prop.rotor_dofs[0, 0]])
        thrust_ss = float(np.linalg.norm(phys.state0.body_f.numpy()[prop.rotor_bodies[0, 0], :3]))
        return prop, omega_ss, thrust_ss

    prop_full, omega_full, thrust_full = _run_steady(1.0)
    sea_rpm_max = rotor_speeds(declared)
    # Lower air density reduces propeller drag torque, raising steady-state full-command speed over sea level.
    assert np.all(prop_full.rpm_max > sea_rpm_max + 20.0)
    np.testing.assert_allclose(prop_full.rpm_max, rotor_speeds(declared, air_density=rho), rtol=1e-6)
    np.testing.assert_allclose(prop_full.command_lines, command_lines(declared, air_density=rho), rtol=1e-6)
    assert omega_full * RPM_PER_RADS == pytest.approx(float(prop_full.rpm_max[0]), rel=3e-3)
    assert thrust_full == pytest.approx(float(prop_full.kf[0]) * omega_full * omega_full, rel=1e-4)

    # Interior command u = 0.6: density-adjusted command_lines inverts simulated equilibrium speed back to u = 0.6.
    u_mid = 0.6
    prop_mid, omega_mid, thrust_mid = _run_steady(u_mid)
    a, b, c = prop_mid.command_lines[0]
    u_recovered = a * omega_mid + b * omega_mid * omega_mid - c
    assert u_recovered == pytest.approx(u_mid, abs=1e-3)
    assert thrust_mid == pytest.approx(float(prop_mid.kf[0]) * omega_mid * omega_mid, rel=1e-4)
    # Sea-level command_lines over-predicts the command required at lower air density.
    a0, b0, c0 = command_lines(declared)[0]
    u_sea = a0 * omega_mid + b0 * omega_mid * omega_mid - c0
    assert u_sea - u_mid > 4.0e-3 and abs(u_recovered - u_mid) < 0.25 * abs(u_sea - u_mid)
    assert rho < STANDARD_AIR_DENSITY


@pytest.mark.usefixtures("warp_cpu")
def test_rotor_speeds_and_rpm_max_respect_motor_current_limit_in_propulsion_and_sim(tmp_path) -> None:
    """``loaded_speed``, ``rotor_speeds``, and ``RotorPropulsion.rpm_max`` match current-limited equilibrium."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import math

    from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, STANDARD_AIR_DENSITY, loaded_speed, rotor_speeds
    from tests.conftest import sim_from_loop
    from tests.vehicle import quad

    kv, resistance, current_limit = 900.0, 0.15, 30.0
    ct, cd = 8.0e-8, 0.05
    idle_duty, max_duty, bus_v, nom_v = 0.0, 0.85, 16.0, 18.5
    ke = RPM_PER_RADS / kv
    a_drag = cd * ct * RPM_PER_RADS**2

    # Analytical expectations for open_loop (V = 13.6 V, current ~ 27.45 A < 30 A) and voltage_compensated
    # (V = 15.725 V, unclamped current ~ 34.24 A > 30 A -> clamped at 30 A).
    v_open = max_duty * bus_v
    v_comp = min(max_duty * nom_v, bus_v)
    omega_open_exp = loaded_speed(v_open, ke, resistance, cd, ct, current_limit=current_limit)
    omega_comp_unclamped = loaded_speed(v_comp, ke, resistance, cd, ct)
    omega_comp_lim = math.sqrt(ke * current_limit / a_drag)
    omega_comp_exp = loaded_speed(v_comp, ke, resistance, cd, ct, current_limit=current_limit)

    assert omega_open_exp * RPM_PER_RADS == pytest.approx(8533.69, abs=0.5)
    assert (v_open - ke * omega_open_exp) / resistance == pytest.approx(27.454, abs=0.05)
    assert omega_comp_unclamped * RPM_PER_RADS == pytest.approx(9530.17, abs=0.5)
    assert (v_comp - ke * omega_comp_unclamped) / resistance == pytest.approx(34.24, abs=0.05)
    assert omega_comp_exp == pytest.approx(omega_comp_lim, rel=1e-12)
    assert omega_comp_exp * RPM_PER_RADS == pytest.approx(8920.62, abs=0.5)

    # Zero aerodynamic drag still yields the no-load speed (zero steady current), positive inf leaves speed uncapped,
    # and invalid limits raise.
    assert loaded_speed(v_comp, ke, resistance, 0.0, ct, current_limit=current_limit) == pytest.approx(v_comp / ke)
    assert loaded_speed(v_comp, ke, resistance, cd, ct, current_limit=float("inf")) == pytest.approx(
        omega_comp_unclamped, rel=1e-12
    )
    inf_rotor = [
        Rotor(
            body="/Vehicle/rotor_0",
            joint="/Vehicle/rotor_0_joint",
            parent="/Vehicle/body",
            channel=0,
            esc={
                "idle_duty": idle_duty,
                "max_duty": max_duty,
                "bus_voltage": bus_v,
                "efficiency": 1.0,
                "throttle_mode": "voltage_compensated",
                "nominal_voltage": nom_v,
            },
            motor={"kv": kv, "resistance": resistance, "current_limit": float("inf")},
            propeller={
                "ct": ct,
                "cd": cd,
                "aero_h": 0.0,
                "aero_hforce": 0.0,
                "translational_lift": 0.0,
                "axial_inflow": 0.0,
            },
        )
    ]
    np.testing.assert_allclose(rotor_speeds(inf_rotor), omega_comp_unclamped * RPM_PER_RADS, rtol=1e-12)
    for bad_limit in (0.0, -5.0, float("nan"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="current_limit"):
            loaded_speed(v_comp, ke, resistance, cd, ct, current_limit=bad_limit)

    # Non-standard air density scales the current-limited ceiling as 1 / sqrt(sigma).
    rho_alt = 0.98
    sigma_alt = rho_alt / STANDARD_AIR_DENSITY
    omega_comp_alt = loaded_speed(v_comp, ke, resistance, cd, ct, current_limit=current_limit, air_density=rho_alt)
    assert omega_comp_alt == pytest.approx(
        min(loaded_speed(v_comp, ke, resistance, cd, ct, air_density=rho_alt), omega_comp_lim / math.sqrt(sigma_alt)),
        rel=1e-12,
    )

    motor_attrs = {"nexus:kv": kv, "nexus:resistance": resistance, "nexus:currentLimit": current_limit}
    base_esc = {"nexus:idleDuty": idle_duty, "nexus:maxDuty": max_duty, "nexus:busVoltage": bus_v}
    open_usd = quad.author(
        tmp_path / "quad_ilim_open.usda",
        ct=ct,
        esc={**base_esc, "nexus:throttleMode": "open_loop"},
        motor_attrs=motor_attrs,
        propeller_attrs={"nexus:cd": cd},
    )
    comp_usd = quad.author(
        tmp_path / "quad_ilim_comp.usda",
        ct=ct,
        esc={**base_esc, "nexus:throttleMode": "voltage_compensated", "nexus:nominalVoltage": nom_v},
        motor_attrs=motor_attrs,
        propeller_attrs={"nexus:cd": cd},
    )

    def _settle_propulsion(usd_path, u_cmd: float) -> tuple[nx.RotorPropulsion, float, float]:
        phys = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(usd_path)}), cfg=_cfg())
        prop = nx.RotorPropulsion(phys.model, usd_path)
        cmds = wp.array(np.full((1, 4), u_cmd, dtype=np.float32), dtype=float)
        for _ in range(300):
            phys.clear_forces(phys.state0)
            prop.step(phys.state0, phys.control, cmds, 0.004, zero_joint_f=True)
            phys.step(phys.state0, 0.004)
        omega_ss = float(phys.state0.joint_qd.numpy()[prop.rotor_dofs[0, 0]])
        curr_ss = float(prop.current.numpy()[0, 0])
        return prop, omega_ss, curr_ss

    prop_open, omega_open_sim, curr_open_sim = _settle_propulsion(open_usd, 1.0)
    np.testing.assert_allclose(prop_open.rpm_max, omega_open_exp * RPM_PER_RADS, rtol=1e-6)
    np.testing.assert_allclose(rotor_speeds(rotors(open_usd)), omega_open_exp * RPM_PER_RADS, rtol=1e-6)
    assert omega_open_sim * RPM_PER_RADS == pytest.approx(float(prop_open.rpm_max[0]), rel=3e-3)
    assert curr_open_sim == pytest.approx(27.454, rel=1e-2)

    prop_comp, omega_comp_sim, curr_comp_sim = _settle_propulsion(comp_usd, 1.0)
    np.testing.assert_allclose(prop_comp.rpm_max, omega_comp_exp * RPM_PER_RADS, rtol=1e-6)
    np.testing.assert_allclose(rotor_speeds(rotors(comp_usd)), omega_comp_exp * RPM_PER_RADS, rtol=1e-6)
    assert omega_comp_sim * RPM_PER_RADS == pytest.approx(float(prop_comp.rpm_max[0]), rel=3e-3)
    assert curr_comp_sim == pytest.approx(current_limit, rel=1e-4)

    # Interior unsaturated command (u = 0.7, below current limit) inverts cleanly through command_lines.
    prop_mid, omega_mid_sim, curr_mid_sim = _settle_propulsion(comp_usd, 0.7)
    assert curr_mid_sim < current_limit - 5.0
    a_line, b_line, c_line = prop_mid.command_lines[0]
    assert a_line * omega_mid_sim + b_line * omega_mid_sim * omega_mid_sim - c_line == pytest.approx(0.7, abs=2e-3)

    # Live Sim with per-rotor Esc/Motor/Propeller settles at the same current-limited equilibrium.
    with sim_from_loop(quad.build(comp_usd, 300, quad.Commands((1.0, 1.0, 1.0, 1.0)))) as sim:
        sim.run()
        sim_rpm = float(sim["vehicle/joints/rotor_0_joint"].history()[-1]["qd"][0]) * RPM_PER_RADS
        sim_curr = float(sim["vehicle/actuators/rotor_0/current"].history()[-1]["current"])
    assert sim_rpm == pytest.approx(float(prop_comp.rpm_max[0]), rel=3e-3)
    assert sim_curr == pytest.approx(current_limit, rel=1e-4)


@pytest.mark.usefixtures("warp_cpu")
def test_rotor_propulsion_accepts_pre_change_four_key_rotor_dicts(tmp_path) -> None:
    """Hand-built ``Rotor`` instances with original 4-key ``esc`` and ``propeller`` dicts normalize without mutating inputs."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from nexus_uav._src.vehicle.rotors import command_lines, rotor_speeds
    from tests.vehicle import quad

    usd = quad.author(tmp_path / "quad_legacy_dicts.usda")
    declared = rotors(usd)

    raw_escs: list[dict] = []
    raw_props: list[dict] = []
    legacy_rotors: list[Rotor] = []
    for r in declared:
        esc_4 = {k: r.esc[k] for k in ("idle_duty", "max_duty", "bus_voltage", "efficiency")}
        prop_4 = {k: r.propeller[k] for k in ("ct", "cd", "aero_h", "aero_hforce")}
        raw_escs.append(esc_4)
        raw_props.append(prop_4)
        legacy_rotors.append(Rotor(r.body, r.joint, r.parent, r.channel, esc_4, dict(r.motor), prop_4))

    # Caller-supplied dicts stay untouched while Rotor fills schema defaults for the four new keys.
    for esc_4, prop_4, lr in zip(raw_escs, raw_props, legacy_rotors, strict=True):
        assert set(esc_4) == {"idle_duty", "max_duty", "bus_voltage", "efficiency"}
        assert set(prop_4) == {"ct", "cd", "aero_h", "aero_hforce"}
        assert lr.esc["throttle_mode"] == "open_loop" and lr.esc["nominal_voltage"] == 0.0
        assert lr.propeller["translational_lift"] == 0.0 and lr.propeller["axial_inflow"] == 0.0

    np.testing.assert_array_equal(rotor_speeds(legacy_rotors), rotor_speeds(declared))
    np.testing.assert_array_equal(command_lines(legacy_rotors), command_lines(declared))

    phys = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": str(usd)}), cfg=_cfg())
    prop_legacy = nx.RotorPropulsion(phys.model, legacy_rotors)
    prop_ref = nx.RotorPropulsion(phys.model, usd)
    np.testing.assert_array_equal(prop_legacy.rpm_max, prop_ref.rpm_max)
    np.testing.assert_array_equal(prop_legacy.command_lines, prop_ref.command_lines)
    np.testing.assert_array_equal(prop_legacy.kf, prop_ref.kf)

    st_leg, st_ref = phys.model.state(), phys.model.state()
    ctrl_leg, ctrl_ref = phys.model.control(), phys.model.control()
    jqd = np.zeros(phys.model.joint_dof_count, dtype=np.float32)
    jqd[prop_ref.rotor_dofs[0]] = 220.0
    for st in (st_leg, st_ref):
        st.joint_qd.assign(jqd)
        st.clear_forces()
    cmds = wp.array(np.array([[0.3, 0.5, 0.7, 0.9]], dtype=np.float32), dtype=float)
    prop_legacy.step(st_leg, ctrl_leg, cmds, 0.004, zero_joint_f=True)
    prop_ref.step(st_ref, ctrl_ref, cmds, 0.004, zero_joint_f=True)
    np.testing.assert_array_equal(prop_legacy.voltage.numpy(), prop_ref.voltage.numpy())
    np.testing.assert_array_equal(prop_legacy.current.numpy(), prop_ref.current.numpy())
    np.testing.assert_array_equal(ctrl_leg.joint_f.numpy(), ctrl_ref.joint_f.numpy())
    np.testing.assert_array_equal(st_leg.body_f.numpy(), st_ref.body_f.numpy())

    # Missing required pre-existing keys still fail fast with KeyError.
    bad_esc = {k: declared[0].esc[k] for k in ("idle_duty", "bus_voltage", "efficiency")}
    with pytest.raises(KeyError, match="max_duty"):
        nx.RotorPropulsion(
            phys.model,
            [
                Rotor(
                    declared[0].body,
                    declared[0].joint,
                    declared[0].parent,
                    0,
                    bad_esc,
                    dict(declared[0].motor),
                    raw_props[0],
                )
            ],
        )


@pytest.mark.gpu
def test_rotor_propulsion_aero_and_voltage_compensated_esc_capture_in_cuda_graph(tmp_path) -> None:
    """``RotorPropulsion`` with translational lift, axial inflow, and voltage-compensated ESC captures cleanly on CUDA."""
    newton = pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from tests.vehicle import quad

    usd = quad.author(
        tmp_path / "quad_aero_comp.usda",
        esc={
            "nexus:idleDuty": 0.088,
            "nexus:maxDuty": 0.624,
            "nexus:busVoltage": 20.0,
            "nexus:throttleMode": "voltage_compensated",
            "nexus:nominalVoltage": 24.8,
        },
        propeller_attrs={"nexus:translationalLift": 9.26e-4, "nexus:axialInflow": 1.285e-3},
    )
    with wp.ScopedDevice("cuda:0"):
        root, vb = newton.ModelBuilder(), newton.ModelBuilder()
        VehicleUsd({"usd_path": str(usd), "spawn_pos": (0.0, 0.0, 5.0)}).build(vb)
        root.replicate(vb, 4, spacing=(3.0, 0.0, 0.0))
        model = root.finalize()
        prop = nx.RotorPropulsion(model, usd, air_density=1.1)
        state, ctrl = model.state(), model.control()
        jqd = np.zeros(model.joint_dof_count, dtype=np.float32)
        jqd[prop.rotor_dofs.ravel()] = 240.0
        state.joint_qd.assign(jqd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        bqd = state.body_qd.numpy().copy()
        for e in range(4):
            for b in prop.rotor_bodies[e]:
                bqd[int(b), :3] = [10.0, -3.0, 2.0 * (e - 1)]
        state.body_qd.assign(bqd)
        cmds = wp.array(np.full((4, 4), 0.7, dtype=np.float32), dtype=float, device="cuda:0")
        state.clear_forces()
        prop.step(state, ctrl, cmds, 0.004)
        wp.synchronize()
        eager_f = state.body_f.numpy()[prop.rotor_bodies].copy()
        eager_v = prop.voltage.numpy().copy()
        # Voltage-compensated at 20 V bus holds duty * 24.8 V (unsaturated: 0.4632 * 24.8 = 11.487 V).
        np.testing.assert_allclose(eager_v, (0.088 + 0.536 * 0.7) * 24.8, rtol=1e-5)
        with wp.ScopedCapture() as capture:
            state.clear_forces()
            prop.step(state, ctrl, cmds, 0.004)
        state.body_f.zero_()
        prop.voltage.zero_()
        wp.capture_launch(capture.graph)
        wp.synchronize()
        np.testing.assert_array_equal(state.body_f.numpy()[prop.rotor_bodies], eager_f)
        np.testing.assert_array_equal(prop.voltage.numpy(), eager_v)
