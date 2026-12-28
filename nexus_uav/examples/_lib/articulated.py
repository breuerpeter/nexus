"""The articulated plant as a differentiable rollout: the vehicle every run flies, recorded on a tape.

:class:`ArticulatedRollout` builds the vehicle from its Universal Scene Description (USD) file as physics does:
its rotor joints turn under the core's motors, the core's ESCs write each motor's terminal voltage, and the
core's propellers turn each rotor's speed into its force. So a gradient example tunes the plant PX4 flies, not a
stand-in. Three things make the rollout differentiable:

* ``SolverSemiImplicit``, the solver whose step has an adjoint, at :data:`SUBSTEPS` steps per control tick, with
  its joint springs at :data:`JOINT_KE` and :data:`JOINT_KD`: at its defaults the stiff springs go NaN on the light
  rotors at any step that a run can afford.
* One state, one control, one voltage and one set of motors per solver step. A tape replays each step backward
  from the arrays that step wrote, so no step can overwrite another's. A motor's Newton actuator writes its torque
  into scratch buffers it owns, so the rollout builds the rotors' motors once per step, the way it keeps a state
  per step.
* :class:`CapturedGradient`, which replays the whole forward and backward pass from one CUDA graph: tens of
  thousands of small launches cost seconds as a graph and minutes from Python.
"""

from __future__ import annotations

import newton
import newton.solvers
import numpy as np
import warp as wp

from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.physics.vehicle import VehicleUsd
from nexus_uav._src.scene.world import GRAVITY
from nexus_uav._src.usd.reader import read_stage
from nexus_uav._src.vehicle.actuators import Motors
from nexus_uav._src.vehicle.commands import Escs
from nexus_uav._src.vehicle.forces import AirframeDrag, Propellers
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, rotor_of, rotor_speeds, single_controller_rotors

SUBSTEPS = 16  # solver steps per 4 ms control tick: 0.25 ms, the step SemiImplicit holds the rotor joints at
JOINT_KE = 1000.0  # SemiImplicit's joint spring stiffness; its default goes NaN on a rotor of 1.5e-4 kg·m²
JOINT_KD = 1.0  # its joint spring damping


class ArticulatedRollout:
    """The vehicle's articulated plant over ``ticks`` control ticks, ready to record on a tape.

    Args:
        vehicle_usd: The vehicle, as the run resolved it.
        ticks: The control ticks the rollout records.
        dt: The control tick [s]; the solver steps at ``dt / SUBSTEPS``.
        start: Where the airframe starts [m], upright with its rotors spinning at hover speed.
        requires_grad: Record the gradient of the rollout; off for a forward-only flight.
    """

    def __init__(self, vehicle_usd, *, ticks: int, dt: float = 0.004, start=(0.0, 0.0, 2.0), requires_grad=True):
        builder = newton.ModelBuilder()
        VehicleUsd({**vehicle_usd.cfg, "spawn_pos": tuple(float(v) for v in start)}).build(builder)
        builder.gravity = (0.0, 0.0, -GRAVITY)
        self.model = model = builder.finalize(requires_grad=requires_grad)
        self.ticks = int(ticks)
        self.steps = self.ticks * SUBSTEPS
        self.dt = float(dt) / SUBSTEPS
        self.solver = newton.solvers.SolverSemiImplicit(model, joint_attach_ke=JOINT_KE, joint_attach_kd=JOINT_KD)
        self.states = [model.state(requires_grad=requires_grad) for _ in range(self.steps + 1)]
        self.controls = [model.control(requires_grad=requires_grad) for _ in range(self.steps)]
        rotors = single_controller_rotors(vehicle_usd, consumer="ArticulatedRollout")
        found = [rotor_of(model, rotor.body) for rotor in rotors]  # each rotor's dof, coord, body and airframe
        self.rotor_dofs = [dof for dof, _coord, _body, _base in found]
        self.rotor_bodies = [body for _dof, _coord, body, _base in found]
        self.base = found[0][3]
        nr = len(rotors)
        values = {
            key: [rotor.propeller.get(key, 0.0) for rotor in rotors]
            for key in ("ct", "cd", "aero_h", "aero_hforce", "translational_lift", "axial_inflow")
        }
        self.rpm_max = rotor_speeds(rotors)  # each rotor's loaded speed at full command [rpm]
        self.command = Escs(
            channels=[rotor.channel for rotor in rotors],
            idle_duty=[rotor.esc["idle_duty"] for rotor in rotors],
            max_duty=[rotor.esc["max_duty"] for rotor in rotors],
            throttle_mode=[rotor.esc.get("throttle_mode", "open_loop") for rotor in rotors],
            nominal_voltage=[rotor.esc.get("nominal_voltage", 0.0) for rotor in rotors],
        )
        self.bus = wp.array([[rotor.esc["bus_voltage"] for rotor in rotors]], dtype=float)  # (1, nr), no battery
        dofs = wp.array([self.rotor_dofs], dtype=wp.int32)
        motor = {key: [rotor.motor[key] for rotor in rotors] for key in ("kv", "resistance", "current_limit")}
        self.motors = [Motors(rotor_vel_dofs=dofs, requires_grad=requires_grad, **motor) for _ in range(self.steps)]
        self.voltages = [wp.zeros((1, nr), dtype=float, requires_grad=requires_grad) for _ in range(self.steps)]
        self.currents = [wp.zeros((1, nr), dtype=float, requires_grad=requires_grad) for _ in range(self.steps)]
        self.propellers = Propellers(
            rotor_vel_dofs=wp.array([self.rotor_dofs], dtype=wp.int32),
            rotor_bodies=wp.array([self.rotor_bodies], dtype=wp.int32),
            rotor_bases=wp.array([[self.base] * len(found)], dtype=wp.int32),
            **values,
        )
        stage_data = read_stage(vehicle_usd.stage_source())
        drag_decls = [(prim, kwargs) for prim, schema, kwargs in stage_data.declarations if schema == "NexusDragAPI"]
        base_ctx = BuildContext(stage=stage_data.stage, model=model, num_envs=1)
        self.drags = tuple(AirframeDrag.from_usd(base_ctx.for_prim(prim), kwargs) for prim, kwargs in drag_decls)
        self.mass = float(model.body_mass.numpy().sum())
        kf = np.asarray(values["ct"], dtype=np.float64) * RPM_PER_RADS * RPM_PER_RADS
        self.hover_speed = np.sqrt(self.mass * GRAVITY / len(self.rotor_dofs) / kf)  # (nr,) rad/s, each rotor's

    def reset(self) -> None:
        """Put the vehicle back at its start, at rest with each rotor at its hover speed."""
        joint_q = self.model.joint_q.numpy()
        joint_qd = np.zeros_like(self.model.joint_qd.numpy())
        joint_qd[self.rotor_dofs] = self.hover_speed
        start = self.states[0]
        start.joint_q.assign(joint_q)
        start.joint_qd.assign(joint_qd)
        newton.eval_fk(self.model, start.joint_q, start.joint_qd, start)

    def step(self, i: int, cmd: wp.array) -> None:
        """Solver step ``i`` under ``cmd``, one row of normalized rotor commands, in the order a run steps physics:
        the ESCs, the motors, the propellers, then the solver. The joints' coordinates of the next state follow its
        bodies, since the solver integrates the bodies alone.
        """
        state, nxt, control = self.states[i], self.states[i + 1], self.controls[i]
        state.clear_forces()
        control.joint_f.zero_()
        self.command.write(cmd, self.bus, self.voltages[i])
        self.motors[i].step(self.voltages[i], state, control, self.dt, self.currents[i])
        self.propellers.add(state)
        for drag in self.drags:
            drag.add(state)
        self.solver.step(state, nxt, control, None, self.dt)
        newton.eval_ik(self.model, nxt, nxt.joint_q, nxt.joint_qd)

    def tick(self, t: int, cmd: wp.array) -> None:
        """Control tick ``t``: its :data:`SUBSTEPS` solver steps under ``cmd``."""
        for j in range(SUBSTEPS):
            self.step(t * SUBSTEPS + j, cmd)

    def state_at(self, t: int):
        """The state at the start of control tick ``t``, the end of tick ``t - 1``."""
        return self.states[t * SUBSTEPS]

    def rotor_speeds(self, t: int) -> np.ndarray:
        """Each rotor's speed at the start of control tick ``t`` [rad/s]."""
        return np.abs(self.state_at(t).joint_qd.numpy()[self.rotor_dofs])


class CapturedGradient:
    """The loss and gradient of a recorded rollout, replayed from one CUDA graph.

    On a CUDA device the first call captures the forward pass, the backward pass, the copy-out of the loss and the
    gradient, and the zeroing of every gradient for the next call, all in one graph, since the solver allocates per
    step and that memory exists only while the graph runs. Warp loads each kernel as the capture first launches it.
    Every call, the first too, then replays the graph, so the graph reads ``params`` as the caller last wrote it. On
    the CPU every call records eagerly.

    Args:
        forward: Runs the rollout and accumulates the loss into ``loss``; it reads ``params``.
        params: The array whose gradient the call returns.
        loss: The one-element loss array ``forward`` accumulates into.
    """

    def __init__(self, forward, params: wp.array, loss: wp.array):
        self.forward, self.params, self.loss = forward, params, loss
        self._grad = wp.zeros_like(params, requires_grad=False)
        self._loss = wp.zeros(1, dtype=float)
        self._graph = None

    def _record(self) -> wp.Tape:
        tape = wp.Tape()
        with tape:
            self.forward()
        tape.backward(self.loss)
        wp.copy(self._grad, self.params.grad)
        wp.copy(self._loss, self.loss)
        tape.zero()
        return tape

    def __call__(self) -> tuple[float, wp.array]:
        """Run the rollout once more: the loss, and the gradient as a device array the next call overwrites."""
        if not self.params.device.is_cuda:
            self._tape = self._record()
        else:
            if self._graph is None:
                with wp.ScopedCapture() as capture:
                    self._tape = self._record()
                self._graph = capture.graph
            wp.capture_launch(self._graph)
        return float(self._loss.numpy()[0]), self._grad
