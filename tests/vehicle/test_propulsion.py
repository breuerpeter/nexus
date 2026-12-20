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
from nexus_uav._src.vehicle.rotors import hover_joint_velocities, rotors
from tests.usd import sensor_vehicle as sv

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]


class _ConstControls(Component):
    name = "const_ctrl"

    def __init__(self, commands: np.ndarray) -> None:
        self._cmd = np.asarray(commands, dtype=np.float32)
        self.controls = Signal("controls", wp.float32, shape=self._cmd.shape, default=self._cmd)

    def stages(self) -> list[Stage]:
        return [Stage("hold", "device", lambda tick: None, writes=(self.controls,))]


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

        # Standalone RotorPropulsion.step writes the same voltages and currents without TickEngine wiring.
        prop_standalone = nx.RotorPropulsion(phys_batched.model, vehicle_path)
        prop_standalone.step(
            phys_batched.state0, phys_batched.control, wp.array(commands, dtype=float), 0.004, zero_joint_f=True
        )
        np.testing.assert_allclose(prop_standalone.voltage.numpy(), batched_volt, rtol=1e-5, atol=1e-5)
        prop_standalone.on_reset([0])
        np.testing.assert_allclose(prop_standalone.voltage.numpy()[0], 0.0, atol=1e-6)
        assert np.all(prop_standalone.voltage.numpy()[1] > 0.0)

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

        # 3. Single-vehicle reference run (hover speed and Z trajectory match batched env 1).
        phys_one = NewtonPhysics(vehicle_usd=VehicleUsd({"usd_path": vehicle_path}), cfg=cfg)
        hover_one = hover_joint_velocities(phys_one.model, declared)
        np.testing.assert_allclose(
            sorted(hover_one.values()), sorted(list(hover_batched.values())[: len(declared)]), rtol=1e-5
        )
        phys_one.set_initial_joint_qd(hover_one)
        prop_one = nx.RotorPropulsion(phys_one.model, vehicle_path)
        ctrl_one = _ConstControls(commands[1:2])
        eng_one = TickEngine(clock=Clock(0.004), physics=phys_one, actuators=[prop_one], controllers=[ctrl_one])
        eng_one.build()
        ctrl_one.controls.write(commands[1:2])
        eng_one.run_start()
        for _ in range(5):
            assert eng_one.step_once().answered is True
        one_pos = phys_one.outputs.by_label[phys_one.model.body_label[phys_one.base_body_index]].read()
        assert batched_pos[1].position[2] == pytest.approx(one_pos.position[2], abs=1e-4)
        np.testing.assert_allclose(batched_volt[1], prop_one.voltage_signal.read(), rtol=1e-5, atol=1e-5)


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
