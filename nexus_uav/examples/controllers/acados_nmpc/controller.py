"""``AcadosNMPCController``: analytic real-time Nonlinear Model Predictive Control (NMPC) via acados, the
controller.

A first-class Controller, alongside the Proportional Integral Derivative (PID), PX4, sampling
Model Predictive Control (MPC), and trained-policy controllers. It solves the optimal-control problem
directly with **acados**, using the High-Performance Interior Point Method (HPIPM) quadratic-program solver
and Sequential Quadratic Programming (SQP) real-time iteration, with fixed cost weights, to **track** a
smooth flat-state reference.

A pure *tracking* controller: the planner lives with the **guidance**, by default the min-snap plus
differential-flatness ``nexus_uav.examples._lib.min_snap.MinSnapReference``, with the ruckig
``FlatnessReference`` as the jerk-limited fallback, which plans
the whole-path flat-state reference and writes it to the setpoint, a ``ReferenceTrajectory`` on the host.
The controller reads that queryable reference and tracks it.

The formulation:
  * **State, 13 wide:** position, quaternion orientation, velocity, body rate.
  * **Input, 4 wide:** the four single-rotor thrusts.
  * **Cost, nonlinear least-squares:** track a full flat-state reference of position, attitude, velocity,
    and body rate, plus a thrust regulariser, weights ``Q_pos=(200,200,500)``, ``Q_att=(5,5,200)``,
    ``Q_vel=5``, ``Q_omega=5``, ``R=6``. The reference attitude/body-rate/thrust come from the position
    trajectory by differential flatness.
  * **Solver:** ``N=20`` shooting nodes, HPIPM partial condensing, SQP Real-Time Iteration (RTI) re-solved
    every control tick. The per-tick tracking error feeds the evo-style Absolute Pose Error (APE) gate.

acados / casadi are **lazy-imported**, inside the methods, so importing this module never requires the
optional ``acados`` extra; only constructing the controller does. Building the solver finds the
``acados_template`` interface and acados' C libraries in the provisioned acados tree,
:func:`provision.require`, and raises with the command to run when the extra or the tree is missing. So
the caller sets no ``LD_LIBRARY_PATH``, whichever way it builds the controller.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import numpy as np
import warp as wp

from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.interfaces import Component, Role, Stage
from nexus_uav._src.core.schema import PoseTwist, ReferenceTrajectory
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.vehicle.forces import STANDARD_AIR_DENSITY
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, command_lines, rotor_speeds

GRAVITY = 9.81


def _quat_to_rot_ca(q):
    import casadi as ca

    w, x, y, z = q[0], q[1], q[2], q[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        ca.horzcat(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        ca.horzcat(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def _quat_mult_ca(a, b):
    import casadi as ca

    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[0], b[1], b[2], b[3]
    return ca.vertcat(
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_to_rot_np(qw, qx, qy, qz) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
            [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
            [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def build_acados_model(
    *,
    mass,
    inertia,
    rotor_offsets,
    turning_dirs,
    reaction_k,
    linear_drag=(0.0, 0.0, 0.0),
    drag_area=(0.0, 0.0, 0.0),
    air_density=STANDARD_AIR_DENSITY,
):
    """A 13-state quadrotor model whose dynamics mirror the Newton proxy exactly: per-rotor thrust →
    body +z force, airframe linear and quadratic drag, and ``r×F`` moment + spin reaction, integrated
    as a rigid body. Inertia is the proxy's full body-inertia matrix; the geometry/coeffs are the same
    constants the actuator and force kernels use.
    """
    import casadi as ca
    from acados_template import AcadosModel

    nx, nu = 13, 4
    px = ca.SX.sym("p", 3)
    q = ca.SX.sym("q", 4)  # wxyz
    v = ca.SX.sym("v", 3)
    w = ca.SX.sym("w", 3)  # body frame
    x = ca.vertcat(px, q, v, w)
    u = ca.SX.sym("u", nu)  # per-rotor thrust [N]
    q_ref = ca.SX.sym("q_ref", 4)  # online parameter: reference quaternion for the attitude-error residual

    rot = _quat_to_rot_ca(q)
    thrust = u[0] + u[1] + u[2] + u[3]
    # body torque: Σ r_i × [0,0,T_i]  +  [0,0, reaction_k·T_i·dir_i], per-rotor offset thrust → r×F
    tau = ca.SX.zeros(3)
    for i in range(nu):
        rx, ry, _ = (float(c) for c in rotor_offsets[i])
        tau[0] += ry * u[i]
        tau[1] += -rx * u[i]
        tau[2] += reaction_k * u[i] * float(turning_dirs[i])
    inertia = np.asarray(inertia, dtype=np.float64).reshape(3, 3)
    inv_inertia = ca.DM(np.linalg.inv(inertia))
    inertia_dm = ca.DM(inertia)

    v_body = ca.mtimes(rot.T, v)
    lin_d = ca.DM(np.asarray(linear_drag, dtype=np.float64).reshape(3))
    area_d = ca.DM(np.asarray(drag_area, dtype=np.float64).reshape(3))
    drag_body = -lin_d * v_body - (0.5 * float(air_density)) * area_d * ca.fabs(v_body) * v_body

    p_dot = v
    q_dot = 0.5 * _quat_mult_ca(q, ca.vertcat(0.0, w[0], w[1], w[2]))
    v_dot = ca.vertcat(0.0, 0.0, -GRAVITY) + (1.0 / float(mass)) * ca.mtimes(
        rot, ca.vertcat(0.0, 0.0, thrust) + drag_body
    )
    w_dot = ca.mtimes(inv_inertia, tau - ca.cross(w, ca.mtimes(inertia_dm, w)))
    f_expl = ca.vertcat(p_dot, q_dot, v_dot, w_dot)

    model = AcadosModel()
    model.name = "quad_nmpc"
    model.x = x
    model.u = u
    model.p = q_ref
    model.f_expl_expr = f_expl
    xdot = ca.SX.sym("xdot", nx)
    model.xdot = xdot
    model.f_impl_expr = xdot - f_expl
    # attitude error = vector part of (q_ref⁻¹ ⊗ q); zero when aligned. Used in the cost residual below.
    q_ref_inv = ca.vertcat(q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3])
    att_err = _quat_mult_ca(q_ref_inv, q)[1:4]
    return model, att_err


class AcadosNMPCController(Component):
    """Receding-horizon NMPC. Each control tick it seeds the current measured state, sets
    a full flat-state reference over the horizon, queried from the guidance-planned reference, runs one SQP
    real-time iteration with HPIPM, and applies the first rotor-thrust command, converted to the actuator's
    normalised throttle. The solver warm-starts from the earlier solution, which is what makes one
    real-time iteration per tick enough.

    This controller doesn't own the reference: the guidance plans it, min-snap → flatness, and writes it to
    the setpoint. The controller restarts its reference's clock and its warm start on each new reference it
    reads there. Before a reference arrives, the one tick between the run starting and the guidance's first
    tick, the controller holds hover.
    """

    role: ClassVar[Role] = "controller"

    def __init__(
        self,
        *,
        mass=None,
        inertia=None,
        rotor_offsets=None,
        turning_dirs=None,
        rotors=None,
        dt=None,
        horizon=20,  # N=20 shooting nodes
        tf=1.0,  # horizon length [s] → node dt = tf/N = 50 ms
        reaction_k=0.05,
        linear_drag=None,
        drag_area=None,
        air_density=STANDARD_AIR_DENSITY,
        q_pos=(200.0, 200.0, 500.0),
        q_att=(5.0, 5.0, 200.0),
        q_vel=(5.0, 5.0, 5.0),
        q_omega=(5.0, 5.0, 5.0),
        r_thrust=(6.0, 6.0, 6.0, 6.0),
        snapshot_every=6,  # log the predicted horizon every Nth tick, viz only
        codegen_dir=None,  # where acados writes the generated C solver; None takes the cache root's, out of the repo
        pre_spin_hover: bool = True,
    ):
        self.N = int(horizon)
        self._tf = float(tf)
        self.node_dt = self._tf / self.N
        self._reaction_k = float(reaction_k)
        self._explicit_linear_drag = None if linear_drag is None else tuple(float(x) for x in linear_drag)
        self._explicit_drag_area = None if drag_area is None else tuple(float(x) for x in drag_area)
        self._init_linear_drag = (0.0, 0.0, 0.0) if self._explicit_linear_drag is None else self._explicit_linear_drag
        self._init_drag_area = (0.0, 0.0, 0.0) if self._explicit_drag_area is None else self._explicit_drag_area
        self._linear_drag = self._init_linear_drag
        self._drag_area = self._init_drag_area
        self._air_density = float(air_density)
        self._q_pos = tuple(float(x) for x in q_pos)
        self._q_att = tuple(float(x) for x in q_att)
        self._q_vel = tuple(float(x) for x in q_vel)
        self._q_omega = tuple(float(x) for x in q_omega)
        self._r_thrust = tuple(float(x) for x in r_thrust)
        self._weights = np.array(
            [*self._q_pos, *self._q_att, *self._q_vel, *self._q_omega, *self._r_thrust], dtype=np.float64
        )
        self._pre_spin_hover = bool(pre_spin_hover)
        structural = {
            "mass": mass,
            "inertia": inertia,
            "rotor_offsets": rotor_offsets,
            "turning_dirs": turning_dirs,
            "rotors": rotors,
            "dt": dt,
        }
        provided = [k for k, v in structural.items() if v is not None]
        if provided and len(provided) != len(structural):
            raise ValueError(
                f"AcadosNMPCController received partial explicit plant parameters ({', '.join(provided)}); "
                f"supply all of ({', '.join(structural)}) or omit all to bind from USD"
            )
        self._explicit_plant = bool(provided)
        self.snapshot_every = int(snapshot_every)
        self.codegen_dir = str(codegen_dir or cache_root() / "acados_codegen" / "quad_nmpc")
        self.mass = None if mass is None else float(mass)
        self.n = 0
        self.dt = 0.0 if dt is None else float(dt)
        # The setpoint the guidance writes, a ReferenceTrajectory on the host, and the one this controller
        # last read, so it notices a new reference by its identity.
        self.setpoint = Signal("setpoint", ReferenceTrajectory)
        # The vehicle's estimate, the base body's pose and twist an estimator writes: each solve starts there.
        self.estimate = Signal("estimate", PoseTwist, shape=(1,))
        self.controls = None
        self._cmd = None
        self._solver = None
        self._reset_run_state()

        if self._explicit_plant:
            self._init_plant(
                mass=mass,
                inertia=inertia,
                rotor_offsets=rotor_offsets,
                turning_dirs=turning_dirs,
                rotors=rotors,
                dt=dt,
                linear_drag=self._init_linear_drag,
                drag_area=self._init_drag_area,
            )

    def _reset_controls(self, n_rotors: int) -> None:
        if self.controls is not None and self.controls.shape == (1, n_rotors):
            self.controls.buffer = None
            self.controls.writers = ()
        else:
            self.controls = Signal("controls", wp.float32, shape=(1, n_rotors))
        self._cmd = np.zeros((1, n_rotors), dtype=np.float32)

    def _reset_run_state(self) -> None:
        """Reset per-run signals, tracking metrics, and solver warm-start state."""
        # Preserve Signal object identities for any caller holding references before bind().
        self.setpoint.buffer = None
        self.setpoint.writers = ()
        self.estimate.buffer = None
        self.estimate.writers = ()
        self._read = None
        self.reference = None  # the tracked reference, from the setpoint
        self._ref_step0 = None  # the control step at which the active reference started, the time anchor
        self._logger = None  # the loop hands over the Logger, None when off; gates the horizon viz
        self.track_err = []  # per-tick ‖realized − reference‖ world position error, the evo-style APE gate
        self._step = 0
        self._first = True
        self.solve_time_total = 0.0  # accumulated acados solve time → mean per-tick, the realtime metric
        self._linear_drag = self._init_linear_drag
        self._drag_area = self._init_drag_area

    def _init_plant(
        self,
        *,
        mass,
        inertia,
        rotor_offsets,
        turning_dirs,
        rotors,
        dt,
        linear_drag,
        drag_area,
    ) -> None:
        self._reset_run_state()
        self.mass = float(mass)
        self.n = len(turning_dirs)
        self.dt = float(dt)
        self._linear_drag = tuple(float(x) for x in linear_drag)
        self._drag_area = tuple(float(x) for x in drag_area)
        # Each rotor's thrust map, in channel order: kf [N·s²], the loaded speed at full command [rad/s] and the
        # command line, u = a·Ω + b·Ω² − c, the throttle that holds a speed.
        self.kf = np.array([rotor.propeller["ct"] for rotor in rotors], dtype=np.float64) * RPM_PER_RADS**2
        self.omega_max = rotor_speeds(rotors) / RPM_PER_RADS
        self.lines = command_lines(rotors)
        self.t_max = self.kf * self.omega_max**2  # each rotor's max thrust [N] = its clamp at throttle 1
        self.hover = self.mass * GRAVITY / self.n
        # The controls this controller writes: one throttle per rotor.
        self._reset_controls(self.n)
        self._solver = self._build_solver(
            mass=self.mass,
            inertia=inertia,
            rotor_offsets=rotor_offsets,
            turning_dirs=turning_dirs,
            reaction_k=self._reaction_k,
            linear_drag=linear_drag,
            drag_area=drag_area,
            air_density=self._air_density,
            tf=self._tf,
            weights=self._weights,
        )

    def bind(self, ctx) -> None:
        """Bind vehicle inertia, rotor geometry, drag, and optional hover pre-spin from the build context."""
        self._reset_run_state()
        if ctx.model is None or ctx.stage is None:
            if self._explicit_plant and self.n > 0:
                self._reset_controls(self.n)
            return

        import newton

        from nexus_uav._src.core import logger
        from nexus_uav._src.usd.reader import read_stage
        from nexus_uav._src.vehicle.rotors import hover_joint_velocities, rotor_of, single_controller_rotors

        declared_rotors = single_controller_rotors(ctx.stage, consumer="AcadosNMPCController")
        if self._pre_spin_hover and ctx.physics is not None:
            ctx.physics.set_initial_joint_qd(hover_joint_velocities(ctx.model, declared_rotors))

        if self._explicit_plant:
            self._reset_controls(self.n)
            return

        found = [rotor_of(ctx.model, rotor.body) for rotor in declared_rotors]
        bodies, base = [body for _dof, _coord, body, _base in found], found[0][3]
        rest = ctx.model.state()
        newton.eval_fk(ctx.model, ctx.model.joint_q, ctx.model.joint_qd, rest)
        bq = rest.body_q.numpy()
        mass = float(ctx.model.body_mass.numpy().sum())
        base_inertia = np.asarray(ctx.model.body_inertia.numpy()[base]).reshape(3, 3)
        rotor_offsets = (bq[bodies, :3] - bq[base, :3]).astype(np.float32)
        rotor_zz = 1.0 - 2.0 * (bq[bodies, 3] ** 2 + bq[bodies, 4] ** 2)
        turning_dirs = (-np.sign(rotor_zz)).astype(np.float32)
        airframe_path = declared_rotors[0].parent
        stage_data = read_stage(ctx.stage)
        drags = [
            attrs
            for prim, schema, attrs in stage_data.declarations
            if prim == airframe_path and schema == "NexusDragAPI"
        ]
        usd_linear_drag = tuple(float(sum(d.get("linear_drag", (0.0, 0.0, 0.0))[i] for d in drags)) for i in range(3))
        usd_drag_area = tuple(float(sum(d.get("drag_area", (0.0, 0.0, 0.0))[i] for d in drags)) for i in range(3))
        linear_drag = self._explicit_linear_drag if self._explicit_linear_drag is not None else usd_linear_drag
        drag_area = self._explicit_drag_area if self._explicit_drag_area is not None else usd_drag_area
        logger.info(f"acados-loop: mass={mass:.4f} kg")
        self._init_plant(
            mass=mass,
            inertia=base_inertia,
            rotor_offsets=rotor_offsets,
            turning_dirs=turning_dirs,
            rotors=declared_rotors,
            dt=ctx.dt,
            linear_drag=linear_drag,
            drag_area=drag_area,
        )

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive acados NMPC settings for ``TestedConfig`` receipts."""
        return {
            "horizon": int(self.N),
            "tf": float(self._tf),
            "reaction_k": float(self._reaction_k),
            "linear_drag": [float(x) for x in self._linear_drag],
            "drag_area": [float(x) for x in self._drag_area],
            "air_density": float(self._air_density),
            "q_pos": list(self._q_pos),
            "q_att": list(self._q_att),
            "q_vel": list(self._q_vel),
            "q_omega": list(self._q_omega),
            "r_thrust": list(self._r_thrust),
            "snapshot_every": int(self.snapshot_every),
            "pre_spin_hover": bool(self._pre_spin_hover),
        }

    def _build_solver(
        self,
        *,
        mass,
        inertia,
        rotor_offsets,
        turning_dirs,
        reaction_k,
        linear_drag,
        drag_area,
        air_density,
        tf,
        weights,
    ):
        from nexus_uav.examples.controllers.acados_nmpc.provision import require

        require()  # the interface and the C libraries live in the provisioned acados tree
        from acados_template import AcadosOcp, AcadosOcpSolver

        model, att_err = build_acados_model(
            mass=mass,
            inertia=inertia,
            rotor_offsets=rotor_offsets,
            turning_dirs=turning_dirs,
            reaction_k=reaction_k,
            linear_drag=linear_drag,
            drag_area=drag_area,
            air_density=air_density,
        )
        import casadi as ca

        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = float(tf)
        nx, nu = 13, 4

        # Nonlinear least-squares tracking residual: [pos, attitude-error, vel, body-rate, thrust].
        px, v, w = model.x[0:3], model.x[7:10], model.x[10:13]
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.model.cost_y_expr = ca.vertcat(px, att_err, v, w, model.u)  # NY = 16
        ocp.model.cost_y_expr_e = ca.vertcat(px, att_err, v, w)  # terminal-node output dimension = 12
        ocp.cost.W = np.diag(weights)  # [Q_pos(3), Q_att(3), Q_vel(3), Q_omega(3), R(4)]
        ocp.cost.W_e = np.diag(weights[:12])
        ocp.cost.yref = np.zeros(16)  # set per stage each solve
        ocp.cost.yref_e = np.zeros(12)

        # Inputs: 0 ≤ per-rotor thrust ≤ t_max; the actuator saturates throttle at [0,1] ⇒ thrust [0, t_max].
        ocp.constraints.lbu = np.zeros(nu)
        ocp.constraints.ubu = np.full(nu, self.t_max)
        ocp.constraints.idxbu = np.arange(nu)
        ocp.constraints.x0 = np.zeros(nx)  # overwritten every tick with the measured state
        ocp.parameter_values = np.array([1.0, 0.0, 0.0, 0.0])  # q_ref, set per stage each solve

        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.sim_method_num_stages = 4
        ocp.solver_options.sim_method_num_steps = 1
        ocp.solver_options.nlp_solver_type = "SQP_RTI"  # one real-time iteration per control tick
        ocp.code_export_directory = os.path.join(self.codegen_dir, "c_generated_code")
        os.makedirs(self.codegen_dir, exist_ok=True)
        return AcadosOcpSolver(ocp, json_file=os.path.join(self.codegen_dir, "acados_ocp.json"), verbose=False)

    def connect(self, links) -> None:
        pass

    def stages(self):
        """The ``exchange`` host stage: the per-tick solve runs on the host between replays,
        from the estimate, tracking the reference the exchange reads from the setpoint.
        """
        return [
            Stage("exchange", "host", self._exchange, reads=(self.setpoint, self.estimate), writes=(self.controls,))
        ]

    def _exchange(self, tick) -> bool:
        self._cmd[0, :] = np.asarray(self.exchange(tick.t, tick.timeout).command, dtype=np.float32).reshape(-1)
        self.controls.write(self._cmd)
        return True

    name = "acados_nmpc"  # the instance name: its rows land at sim/vehicle/controllers/acados_nmpc

    def set_logger(self, logger) -> None:
        """The loop hands over the Logger scoped to this controller, ``None`` when off: the
        gate for the horizon viz.
        """
        self._logger = logger

    def close(self) -> None:  # lifecycle teardown: nothing to release, the horizon logs from exchange()
        pass

    def _read_setpoint(self) -> None:
        """Read the setpoint, and on a new reference, a :class:`ReferenceTrajectory` carrying a queryable
        ``FlatnessReference``, track it from this exchange: the time anchor and the warm start reset, so the
        trajectory plays from its start.
        """
        setpoint = self.setpoint.read() if self.setpoint.buffer is not None else None
        if setpoint is self._read:
            return
        self._read = setpoint
        self.reference = None if setpoint is None else setpoint.reference
        self._ref_step0 = None  # re-anchor: the trajectory plays from t=0 at this exchange
        self._first = True  # cold-seed the warm start at the current state for the fresh reference

    def reference_path(self, n: int = 300) -> np.ndarray:
        return self.reference.reference_path(n) if self.reference is not None else np.zeros((0, 3))

    def _throttle(self, thrust) -> np.ndarray:
        """Each rotor's throttle for the thrust [N] it must make: the speed that makes it, ``√(thrust/kf)``, then
        the command that holds that speed along the rotor's command line.
        """
        omega = np.sqrt(np.clip(thrust, 0.0, self.t_max) / self.kf)
        a, b, c = self.lines.T
        return (a * omega + b * omega**2 - c).astype(np.float32)

    def _hover_throttle(self) -> np.ndarray:
        """Per-rotor hover throttle, held until the guidance writes a reference."""
        return self._throttle(np.full(self.n, self.hover))

    def exchange(self, t, timeout=None):
        from nexus_uav.examples._lib.mixer import Controls

        self._read_setpoint()
        if self.reference is None:  # the guidance hasn't planned the reference yet → hold hover
            self._step += 1
            return Controls(command=self._hover_throttle())

        est = self.estimate.read()  # world frame

        # measured state → NMPC state. The estimate's angular velocity is in world axes; the model uses a
        # body-frame rate, so rotate ω into the body frame. Quaternion order: warp xyzw → model wxyz.
        pos = np.asarray(est.position, dtype=np.float64)
        qx, qy, qz, qw = (float(x) for x in est.orientation)
        rot = _quat_to_rot_np(qw, qx, qy, qz)  # world ← real Forward Right Down (FRD) body
        vel = np.asarray(est.linear_velocity, dtype=np.float64)
        omega_body = rot.T @ np.asarray(est.angular_velocity, dtype=np.float64)  # ω in the real FRD body frame
        # FRD → NMPC-upright adapter. The framework's vehicle USDs carry the FRD convention, body +z down and
        # thrust along −body z, handled by the production aero kernel's sign, but the NMPC model stands
        # upright, thrust = +body z. Re-express the measured attitude/rate in the NMPC's frame via the fixed
        # 180°-about-x flip q_flip=(w0,x1,y0,z0): q_nmpc = q_meas ⊗ q_flip, ω_nmpc = diag(1,−1,−1)·ω.
        # Spawned at FRD, q_meas = q_flip ⇒ q_nmpc = identity, the NMPC's hover attitude. The per-rotor
        # throttle the NMPC emits is frame-independent, so only the state read needs this remap.
        q_nmpc = np.array([-qx, qw, qz, -qy])  # wxyz, = quat_mult(q_meas, q_flip)
        omega_nmpc = np.array([omega_body[0], -omega_body[1], -omega_body[2]])
        x0 = np.concatenate([pos, q_nmpc, vel, omega_nmpc])

        if self._first:  # cold start: seed every node at the current state + hover thrust
            for k in range(self.N + 1):
                self._solver.set(k, "x", x0)
            for k in range(self.N):
                self._solver.set(k, "u", np.full(self.n, self.hover))
            self._first = False

        self._solver.set(0, "lbx", x0)
        self._solver.set(0, "ubx", x0)
        # Anchor the reference clock to the first exchange that reads a new reference, so the planned
        # trajectory plays from t=0 here; the guidance set its start to about this position.
        if self._ref_step0 is None:
            self._ref_step0 = self._step
        t0 = (self._step - self._ref_step0) * self.dt
        for k in range(self.N + 1):
            p_r, q_r, v_r, w_r, thrust_c = self.reference.flat_state_at(t0 + k * self.node_dt)
            if k == 0:  # realized-minus-reference position error at the current tick, world frame, time-synced
                self.track_err.append(float(np.linalg.norm(pos - p_r)))
            self._solver.set(k, "p", q_r)  # reference quaternion for the attitude-error residual
            if k < self.N:
                u_ref = np.full(self.n, thrust_c / self.n)  # collective split evenly across rotors
                self._solver.set(k, "yref", np.concatenate([p_r, np.zeros(3), v_r, w_r, u_ref]))
            else:
                self._solver.set(k, "yref", np.concatenate([p_r, np.zeros(3), v_r, w_r]))

        self._solver.solve()
        self.solve_time_total += float(self._solver.get_stats("time_tot"))
        u0 = self._solver.get(0, "u")  # per-rotor thrust [N]
        throttle = self._throttle(u0)

        # Component-owned horizon viz, event-driven: when recording, emit the predicted NMPC horizon to
        # its row ``horizon`` every snapshot_every ticks; the newest entry at each time means scrubbing
        # shows the active horizon. Gated on self._logger so the solver-state extraction never runs when
        # not recording. The loop set the timeline at tick start, so this just hands the path to
        # the Logger.
        if self._logger is not None and self._step % self.snapshot_every == 0:
            pred = np.array([self._solver.get(k, "x")[:3] for k in range(self.N + 1)], dtype=np.float32)
            self._logger.log_strip("horizon", pred, color=(255, 140, 0))
        self._step += 1
        return Controls(command=throttle.astype(np.float32))
