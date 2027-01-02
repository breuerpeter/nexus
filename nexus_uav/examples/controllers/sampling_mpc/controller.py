"""``SamplingMPCController``: receding-horizon sampling + gradient diffsim Model Predictive
Control (MPC) as the controller.

A first-class Controller, alongside :class:`~nexus_uav.examples.controllers.pid.PidController`,
:class:`~nexus_uav._src.vehicle.controllers.px4.Px4MavlinkController`, and the trained-policy controller. Each
tick it samples ``num_rollouts`` noisy plans around the nominal, refines them all in parallel by
back-propagating an obstacle-aware cost through a batched differentiable rollout, a forward/backward
captured as a Compute Unified Device Architecture (CUDA) graph, keeps the lowest-cost one, and applies
its first control. Mirrors NVIDIA's ``example_diffsim_drone``: control-point trajectories interpolated
over the horizon, the optimisation replayed from a captured graph, the sampling done outside the graph.

The controller is task-parameterized: the caller passes the **batched rollout model**, ``num_rollouts``
differentiable drones + the cost-only obstacle pillars, the obstacle shape indices, the rotor geometry,
and the initial ``goal_w``; the guidance advances the active target, the ``PositionGoal`` setpoint the
rollout reads, uniform with policy/pid. The planner models the vehicle as one rigid body, through the
single-body motor model :func:`~nexus_uav.examples._lib.rigid_body_wrench_world`: per-rotor commands, a
motor lag and spin inertia from the vehicle's motors, and the forward-``B`` allocation; the plant it flies
is the articulated vehicle. The cost-weight defaults below tune a gentle arrive-and-stop with
obstacle avoidance. The vehicle's Universal Scene Description (USD) asset uses the Forward Right
Down (FRD) convention: thrust points along −body-z.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import warp as wp
import warp.optim
from newton.geometry import sdf_capsule  # warp-callable Signed Distance Field (SDF) for the collision-cost kernel

from nexus_uav._src.core.interfaces import Component, Role, Stage
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav.examples._lib import build_rotor_mixer_from_layout, motor_alpha, rigid_body_wrench_world

GRAVITY = 9.81

# Cost weights, following the NVIDIA example's balance. The task stays gentle, a short hop to a nearby
# target, reachable within the planning horizon, so the controller plans a smooth arrive-and-stop rather
# than perpetual max-acceleration: the obstacle detour is then the only real maneuver. A modest upright
# term and a nose-first heading term mop up the residual tilt and turn the nose to face the direction of
# travel. The yaw lesson: a first-order method can't null a yaw *rate*, so penalize the *angle*, here the
# angle between the nose and the velocity, so the drone flies nose-first through the slalom.
POS_WEIGHT = 400.0  # horizontal xy position tracking, strong enough to station-keep at the target
# against drift: the velocity damping alone settles velocity but lets position wander during the hold
ALTITUDE_WEIGHT = 6000.0  # vertical z held hard: rolling to strafe tilts the thrust off vertical and the drone
# sags, then overshoots recovering; a strong altitude term makes it plan the extra thrust to hold height
UPRIGHT_WEIGHT = 600.0  # > the position weight so the optimizer never trades uprightness for a faster reach,
# which keeps tilt gentle
# Nose-first heading, a SECONDARY term. The cost scales with speed², up to ~9 at cruise, so a big weight,
# 200 made it ~1800, co-equal with the ~1600 position cost, makes the planner sacrifice the sharp waypoint
# reversals to keep the nose aligned: it slows/lingers at a turn instead of powering to the next waypoint.
# 60 keeps the nose tracking the velocity, ~14° median, while staying well below the position term.
HEAD_WEIGHT = 60.0
VEL_WEIGHT = 44.0  # damps linear+angular velocity → a crisp arrive-and-stop. On the articulated plant, whose
# motors answer in milliseconds, half this damping tilts the flight past 60° and wanders its altitude, and
# twice it holds tilt under 30° with the rate weight halved or doubled
CONTROL_WEIGHT = 3.0
# How fast a plan changes its rotor commands, knot to knot and from the command flying now: the plant's motors
# follow a speed change in milliseconds but push it back on the airframe, so a plan that swings its commands
# asks for a flight the plant can't follow.
RATE_WEIGHT = 300.0  # without it, a velocity weight a third off either way wanders the altitude past 0.4 m
COLLISION_WEIGHT = 8.0e3  # the SDF barrier; large so proximity dominates the pull toward the target


@wp.kernel
def sample_gaussian(
    nominal: wp.array3d(dtype=float),  # (1, n_points, control_dim) current lowest-cost plan
    noise_scale: float,
    n_points: int,
    control_dim: int,
    control_limits: wp.array2d(dtype=float),
    seed: wp.array(dtype=int),
    rollouts: wp.array3d(dtype=float),  # (num_rollouts, n_points, control_dim) out
):
    w, pt, c = wp.tid()
    uid = (w * n_points + pt) * control_dim + c
    r = wp.rand_init(seed[0], uid)
    mean = nominal[0, pt, c]
    lo, hi = control_limits[c, 0], control_limits[c, 1]
    s = mean + noise_scale * wp.randn(r)
    for _ in range(10):  # rejection-resample to stay in bounds, NVIDIA's trick
        if s < lo or s > hi:
            s = mean + noise_scale * wp.randn(r)
        else:
            break
    rollouts[w, pt, c] = wp.clamp(s, lo, hi)


@wp.kernel
def increment_seed(seed: wp.array(dtype=int)):
    seed[0] += 1


@wp.kernel
def replicate_state(
    estimate: wp.array(dtype=PoseTwist),
    dst_q: wp.array(dtype=wp.transform),
    dst_qd: wp.array(dtype=wp.spatial_vector),
):
    w = wp.tid()
    e = estimate[0]
    dst_q[w] = wp.transform(e.position, e.orientation)
    dst_qd[w] = wp.spatial_vector(e.linear_velocity, e.angular_velocity)


@wp.kernel
def interpolate_control(
    rollouts: wp.array3d(dtype=float),  # (num_rollouts, n_points, control_dim)
    point_coord: float,  # continuous control-point coordinate at this rollout step
    control_dim: int,
    controls: wp.array2d(dtype=float),  # (num_rollouts, control_dim) out: the per-rotor command the motor model reads
):
    w, c = wp.tid()
    ti = int(point_coord)
    frac = point_coord - wp.floor(point_coord)
    left = rollouts[w, ti, c]
    right = rollouts[w, ti + 1, c]
    controls[w, c] = left * (1.0 - frac) + right * frac


@wp.kernel
def drone_cost(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    target: wp.array(dtype=wp.vec3),
    controls: wp.array2d(dtype=float),  # (num_rollouts, n_rotors) per-rotor command
    n_rotors: int,
    horizon: int,
    cost: wp.array(dtype=float),
):
    w = wp.tid()
    tf = body_q[w]
    pos = wp.transform_get_translation(tf)
    d = pos - target[0]
    pos_cost = d[0] * d[0] + d[1] * d[1]  # horizontal only; altitude gets its own, harder weight
    alt_cost = d[2] * d[2]
    up = wp.transform_vector(tf, wp.vec3(0.0, 0.0, -1.0))  # thrust/up axis in world: −body-z on the FRD-authored USD
    upright_cost = 1.0 - up[2]  # 0 level, grows with tilt → keeps it upright instead of flipping
    fwd = wp.transform_vector(tf, wp.vec3(1.0, 0.0, 0.0))  # body-forward axis in world
    vel_w = wp.spatial_top(body_qd[w])  # world linear velocity
    # Nose-first: penalize the horizontal velocity not explained by forward motion along the nose:
    # heading_cost = |v_hor|² − relu(fwd·v_hor)². This is zero only when the nose points along the velocity
    # in the forward direction. A sin²/cross² term is also zero flying tail-first, and with real yaw
    # authority the planner settles into 180°, measured 167°; the relu keeps backward motion fully penalized
    # so it flies nose-forward. Scales with speed² ⇒ vanishes at hover, heading free; no division ⇒ smooth
    # Backpropagation Through Time (BPTT).
    vx = vel_w[0]
    vy = vel_w[1]
    fdot = wp.max(fwd[0] * vx + fwd[1] * vy, 0.0)  # forward speed: velocity along the nose, backward clamped to 0
    heading_cost = (vx * vx + vy * vy) - fdot * fdot
    vel_cost = wp.length_sq(body_qd[w])  # damp linear + angular velocity → settle at the target
    control = wp.vec4(controls[w, 0], controls[w, 1], controls[w, 2], controls[w, 3])  # quad: 4 rotors
    control_cost = wp.dot(control, control)
    # Uniform per-step weighting, no terminal discount: attitude/heading/altitude carry their full
    # weight at every step, including the first, which is the control actually executed, so the drone
    # stays upright and on-heading throughout and settles level at the target, instead of drifting off once
    # the position error, the only term a terminal discount keeps alive, vanishes.
    inv_h = 1.0 / wp.float(horizon)
    wp.atomic_add(
        cost,
        w,
        (
            POS_WEIGHT * pos_cost
            + ALTITUDE_WEIGHT * alt_cost
            + UPRIGHT_WEIGHT * upright_cost
            + HEAD_WEIGHT * heading_cost
            + VEL_WEIGHT * vel_cost
            + CONTROL_WEIGHT * control_cost
        )
        * inv_h,
    )


@wp.kernel
def command_jump_cost(
    rollouts: wp.array3d(dtype=float),  # (num_rollouts, n_points, n_rotors) each plan's command knots
    nominal: wp.array3d(dtype=float),  # (1, n_points, n_rotors) the plan flying now; its first knot is the command
    cost: wp.array(dtype=float),
):
    """How far each plan's first command jumps from the command flying now."""
    w, i = wp.tid()
    d = rollouts[w, 0, i] - nominal[0, 0, i]
    wp.atomic_add(cost, w, RATE_WEIGHT * d * d)


@wp.kernel
def command_rate_cost(
    rollouts: wp.array3d(dtype=float),  # (num_rollouts, n_points, n_rotors) each plan's command knots
    cost: wp.array(dtype=float),
):
    """How far each plan moves its commands from one knot to the next. The plan interpolates linearly between
    knots, so this is its per-step change summed over the segment, up to the knot spacing.
    """
    w, k, i = wp.tid()
    d = rollouts[w, k + 1, i] - rollouts[w, k, i]
    wp.atomic_add(cost, w, RATE_WEIGHT * d * d)


@wp.kernel
def collision_cost(
    body_q: wp.array(dtype=wp.transform),
    obs_indices: wp.array(dtype=int),  # shape indices of the obstacle pillars
    shape_transform: wp.array(dtype=wp.transform),
    shape_scale: wp.array(dtype=wp.vec3),
    margin: float,
    horizon: int,
    cost: wp.array(dtype=float),
):
    w, oid = wp.tid()  # one thread per rollout-obstacle pair: the drone avoids every pillar at once
    si = obs_indices[oid]
    px = wp.transform_get_translation(body_q[w])
    x_local = wp.transform_point(wp.transform_inverse(shape_transform[si]), px)
    scale = shape_scale[si]
    d = sdf_capsule(x_local, scale[0], scale[1], 2)  # 2 = Axis.Z, the capsule's long axis
    d = wp.max(d, 0.0)
    if d < margin:
        wp.atomic_add(cost, w, COLLISION_WEIGHT * (margin - d) / wp.float(horizon))


@wp.kernel
def enforce_limits(control_limits: wp.array2d(dtype=float), rollouts: wp.array3d(dtype=float)):
    w, pt, c = wp.tid()
    lo, hi = control_limits[c, 0], control_limits[c, 1]
    rollouts[w, pt, c] = wp.clamp(rollouts[w, pt, c], lo, hi)


@wp.kernel
def pick_best(rollouts: wp.array3d(dtype=float), best_id: int, nominal: wp.array3d(dtype=float)):
    pt, c = wp.tid()
    nominal[0, pt, c] = rollouts[best_id, pt, c]


class SamplingMPCController(Component):
    """Receding-horizon sampling MPC. Each tick: sample ``num_rollouts`` noisy plans around the nominal,
    refine them all in parallel by back-propagating an obstacle-aware cost through a batched
    differentiable rollout, keep the lowest-cost one, apply its first control. Mirrors NVIDIA's
    ``example_diffsim_drone``: control-point trajectories interpolated over the horizon, a CUDA-graph-
    captured forward/backward replayed for the optimisation steps, sampling done outside the graph.
    """

    role: ClassVar[Role] = "controller"

    def __init__(
        self,
        *,
        batch_model=None,
        mass=None,
        rotor_offsets=None,
        turning_dirs=None,
        rotors=None,  # the rotors the vehicle declares, in the layout's order, each with its own values
        goal_w=(0.0, 0.0, 1.0),  # initial target; the guidance advances it, through the setpoint
        dt=None,
        num_rollouts=16,
        control_points=5,  # trajectory knots; interpolated over the horizon: low-dim → effective sampling
        point_step=16,  # rollout steps between knots → horizon = control_points * point_step, 80 steps ≈ 0.8 s:
        # long enough to plan a gentle arrive-and-stop over the hop; a short horizon forces aggressive flips
        plan_dt=0.01,  # planning rollout dt, deliberately fine: an agile quad needs it, a coarse dt mispredicts turns
        optim_steps=12,
        replan_every=4,
        lr=0.03,
        noise_scale=0.10,
        collision_margin=0.6,
        motor_tau=None,  # the rotors' speed time constant [s], from the vehicle's motors, motor_time_constant
        rotor_inertia=None,  # the rotors' spin inertia [kg·m²], from the vehicle's rotors, rotor_spin_inertia
        pre_spin_hover: bool = True,
    ):
        self.num_rollouts = int(num_rollouts)
        self._control_points = int(control_points)
        self.n_points = self._control_points + 1  # +1 knot for the final interpolation segment
        self.point_step = int(point_step)
        self.horizon = self._control_points * self.point_step
        self.plan_dt = float(plan_dt)
        self.optim_steps = int(optim_steps)
        self.replan_every = int(replan_every)
        self.noise_scale = float(noise_scale)
        self.collision_margin = float(collision_margin)
        self.lr = float(lr)
        self._goal_w = tuple(float(x) for x in goal_w)
        self._pre_spin_hover = bool(pre_spin_hover)
        structural = {
            "batch_model": batch_model,
            "mass": mass,
            "rotor_offsets": rotor_offsets,
            "turning_dirs": turning_dirs,
            "rotors": rotors,
            "dt": dt,
        }
        provided = [k for k, v in structural.items() if v is not None]
        if provided and len(provided) != len(structural):
            raise ValueError(
                f"SamplingMPCController received partial explicit plant parameters ({', '.join(provided)}); "
                f"supply all of ({', '.join(structural)}, motor_tau, rotor_inertia) or omit all structural "
                "plant parameters to bind from USD"
            )
        if provided and (motor_tau is None or rotor_inertia is None):
            raise ValueError(
                "SamplingMPCController requires motor_tau and rotor_inertia when explicit plant parameters are supplied"
            )
        self._explicit_plant = bool(provided)
        self._init_motor_tau = None if motor_tau is None else float(motor_tau)
        self._init_rotor_inertia = None if rotor_inertia is None else float(rotor_inertia)
        self._motor_tau: float | None = self._init_motor_tau
        self._rotor_inertia: float | None = self._init_rotor_inertia
        # The ACTIVE target: the setpoint, a persistent (1,) vec3 buffer the rollout reads. The guidance
        # writes it in place without invalidating the captured CUDA graph, because the rollout reads its
        # current contents. The guidance owns mission sequencing, advance on arrival, uniform with policy/pid.
        self.setpoint = Signal("setpoint", wp.vec3, shape=(1,), default=[self._goal_w])
        # The vehicle's estimate, the base body's pose and twist an estimator writes: each plan starts there.
        self.estimate = Signal("estimate", PoseTwist, shape=(1,))
        self.controls = None
        self._cmd = None
        self.model = None
        self.solver = None
        self.tape = None
        self._graph = None
        self._k = 0
        self._step = 0
        self._logger = None  # the loop hands over the Logger, None when off; gates the horizon viz

        if self._explicit_plant:
            self._init_planner(
                batch_model=batch_model,
                mass=mass,
                rotor_offsets=rotor_offsets,
                turning_dirs=turning_dirs,
                rotors=rotors,
                dt=dt,
                motor_tau=motor_tau,
                rotor_inertia=rotor_inertia,
            )

    def _reset_controls(self, n_rotors: int) -> None:
        if self.controls is not None and self.controls.shape == (1, n_rotors):
            self.controls.buffer = None
            self.controls.writers = ()
        else:
            self.controls = Signal("controls", wp.float32, shape=(1, n_rotors))
        self._cmd = np.zeros((1, n_rotors), dtype=np.float32)

    def _init_planner(
        self,
        *,
        batch_model,
        mass,
        rotor_offsets,
        turning_dirs,
        rotors,
        dt,
        motor_tau,
        rotor_inertia,
    ) -> None:
        import newton.solvers

        # Preserve Signal object identities for any caller holding references before bind().
        self.setpoint.buffer = None
        self.setpoint.writers = ()
        self.estimate.buffer = None
        self.estimate.writers = ()
        self.tape = None
        self._graph = None
        self._k = 0
        self._step = 0
        self._logger = None
        self.control_dim = len(turning_dirs)
        self.n_rotors = len(turning_dirs)
        self.dt = float(dt)
        # The obstacles are simply the scene: its static capsule shapes, discovered from the model.
        # The scene USD authored them; nothing threads in anything scene-specific. The avoidance SDF
        # supports capsules; the cost ignores other static scene shapes.
        sb = batch_model.shape_body.numpy()
        st = batch_model.shape_type.numpy()
        obs_indices = [i for i in range(len(sb)) if sb[i] == -1 and st[i] == int(newton.GeoType.CAPSULE)]
        self.obs_indices = wp.array(np.asarray(obs_indices, dtype=np.int32), dtype=int)
        self.num_obstacles = len(obs_indices)
        # The controls this controller writes: one command per rotor.
        self._reset_controls(self.n_rotors)

        self.model = batch_model
        self.solver = newton.solvers.SolverSemiImplicit(batch_model)
        # Airframe mixer from the rotor layout, the planner's single-body model of the vehicle's rotors, each with
        # its own thrust map and command line. κ is the yaw allocation, each rotor's cd.
        mixer = build_rotor_mixer_from_layout(rotor_offsets, turning_dirs, rotors=rotors)
        self.B_wp = wp.array(mixer.B.astype(np.float32), dtype=float)  # (4, nr) forward allocation
        self._offsets_wp = wp.array(mixer.rotor_offsets.astype(np.float32), dtype=wp.vec3)  # (nr,) base-frame offsets
        self._spins_wp = wp.array(np.asarray(mixer.spins, dtype=np.float32), dtype=float)  # (nr,) spin signs
        self.rotor_inertia = float(rotor_inertia)
        self._motor_tau = float(motor_tau)
        self._rotor_inertia = float(rotor_inertia)
        self.thrust_sign = -1.0  # FRD-authored USD: thrust along −body-z, rotors spawned up
        # Each rotor's hover speed and the command that holds it, its share of the weight through its own thrust
        # map and command line, in channel order.
        omega_hover = np.sqrt(mass * GRAVITY / self.n_rotors / mixer.kf)  # (nr,) rad/s
        a, b, c = mixer.lines.T
        self.hover = a * omega_hover + b * omega_hover**2 - c
        # Per-rotor motor lag: the sampled per-rotor command sets a rotor-speed target; Ω relaxes toward it
        # with time constant tau, and thrust = kf·Ω² re-mixes through forward B. Stable filter ⇒ the BPTT
        # stays bounded. alpha uses the plan step, plan_dt. Ω starts each plan from each rotor's hover speed.
        self.kf = wp.array(mixer.kf.astype(np.float32), dtype=float)
        self.omega_max_motor = wp.array(mixer.omega_max_motor.astype(np.float32), dtype=float)
        self.lines = wp.array(mixer.lines.astype(np.float32), dtype=wp.vec3)
        self.motor_alpha = motor_alpha(motor_tau, self.plan_dt)
        self._omega_hover = wp.array(np.tile(omega_hover.astype(np.float32), (self.num_rollouts, 1)), dtype=float)

        lo_hi = np.array([[0.05, 1.0]] * self.control_dim, dtype=np.float32)
        self.control_limits = wp.array(lo_hi, dtype=float)

        # Plans: the single nominal, and the sampled rollouts, which get optimised.
        self.nominal = wp.zeros((1, self.n_points, self.control_dim), dtype=float)
        self.nominal.assign(np.tile(self.hover.astype(np.float32), (1, self.n_points, 1)))
        self.rollouts = wp.zeros((self.num_rollouts, self.n_points, self.control_dim), dtype=float, requires_grad=True)
        self.seed = wp.zeros(1, dtype=int)

        # Per-rollout-step states + control buffers for the taped rollout.
        self.S = [batch_model.state(requires_grad=True) for _ in range(self.horizon + 1)]
        self.step_controls = [
            wp.zeros((self.num_rollouts, self.control_dim), dtype=float, requires_grad=True)
            for _ in range(self.horizon)
        ]
        # Per-step per-rotor motor-speed state Ω[h] -> Ω[h+1]; distinct buffers ⇒ clean BPTT through the lag.
        self.omega = [
            wp.zeros((self.num_rollouts, self.n_rotors), dtype=float, requires_grad=True)
            for _ in range(self.horizon + 1)
        ]
        self.costs = wp.zeros(self.num_rollouts, dtype=float, requires_grad=True)
        self.opt = warp.optim.Adam([self.rollouts.flatten()], lr=self.lr)  # per-param normalised: stable over the
        # deep, long-horizon backprop where Stochastic Gradient Descent (SGD) explodes, and follows the weak
        # heading/attitude gradients

    def bind(self, ctx) -> None:
        """Build the collapsed single-body planning model and bind rotor dynamics from the build context."""
        from nexus_uav._src.core import logger
        from nexus_uav._src.physics import VehicleUsd
        from nexus_uav._src.vehicle.rotors import hover_joint_velocities, single_controller_rotors
        from nexus_uav.examples._lib.motor import motor_time_constant, rotor_spin_inertia
        from nexus_uav.examples._lib.single_body import collapse_to_single_body

        # Preserve Signal object identities for any caller holding references before bind().
        self.setpoint.buffer = None
        self.setpoint.writers = ()
        self.estimate.buffer = None
        self.estimate.writers = ()
        self.tape = None
        self._graph = None
        self._k = 0
        self._step = 0
        self._logger = None

        if ctx.model is None or ctx.stage is None:
            if self._explicit_plant and self.model is not None:
                self._reset_controls(self.n_rotors)
                self.seed.zero_()
                self.nominal.assign(np.tile(self.hover.astype(np.float32), (1, self.n_points, 1)))
                self.opt = warp.optim.Adam([self.rollouts.flatten()], lr=self.lr)
            return

        declared_rotors = single_controller_rotors(ctx.stage, consumer="SamplingMPCController")
        if self._pre_spin_hover and ctx.physics is not None:
            ctx.physics.set_initial_joint_qd(hover_joint_velocities(ctx.model, declared_rotors))

        if self._explicit_plant:
            self._reset_controls(self.n_rotors)
            self.seed.zero_()
            self.nominal.assign(np.tile(self.hover.astype(np.float32), (1, self.n_points, 1)))
            self.opt = warp.optim.Adam([self.rollouts.flatten()], lr=self.lr)
            return

        if not ctx.scene_file:
            raise ValueError("the sampling MPC needs a scene with obstacles (resolve with scene='slalom')")
        vehicle_usd = VehicleUsd({"usd_path": str(ctx.vehicle_file)})
        batch = collapse_to_single_body(
            vehicle_usd,
            count=self.num_rollouts,
            requires_grad=True,
            cfg={"scene_usd_path": str(ctx.scene_file), "scene_start": ctx.scene_start},
        )
        mass, offsets, dirs, rotors = batch.mass, batch.offsets, batch.dirs, batch.rotors
        tau = self._init_motor_tau if self._init_motor_tau is not None else motor_time_constant(ctx.model, rotors)
        inertia = (
            self._init_rotor_inertia
            if self._init_rotor_inertia is not None
            else rotor_spin_inertia(ctx.model, [rotor.joint for rotor in rotors])
        )
        logger.info(
            f"sampling-mpc-loop: mass={mass:.4f} kg, goal={self._goal_w}, num_rollouts={self.num_rollouts}, "
            f"motor time constant {tau * 1000:.1f} ms"
        )
        self._init_planner(
            batch_model=batch.model,
            mass=mass,
            rotor_offsets=offsets,
            turning_dirs=dirs,
            rotors=rotors,
            dt=ctx.dt,
            motor_tau=tau,
            rotor_inertia=inertia,
        )

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive sampling MPC settings for ``TestedConfig`` receipts."""
        cfg: dict[str, Any] = {
            "goal_w": [float(x) for x in self._goal_w],
            "num_rollouts": int(self.num_rollouts),
            "control_points": int(self._control_points),
            "point_step": int(self.point_step),
            "horizon": int(self.horizon),
            "plan_dt": float(self.plan_dt),
            "optim_steps": int(self.optim_steps),
            "replan_every": int(self.replan_every),
            "lr": float(self.lr),
            "noise_scale": float(self.noise_scale),
            "collision_margin": float(self.collision_margin),
            "pre_spin_hover": bool(self._pre_spin_hover),
        }
        if self._motor_tau is not None:
            cfg["motor_tau"] = float(self._motor_tau)
        if self._rotor_inertia is not None:
            cfg["rotor_inertia"] = float(self._rotor_inertia)
        return cfg

    def connect(self, links) -> None:
        pass

    def stages(self):
        """The ``exchange`` host stage: the per-tick solve runs on the host between replays,
        from the estimate and toward the setpoint the exchange reads.
        """
        return [
            Stage("exchange", "host", self._exchange, reads=(self.setpoint, self.estimate), writes=(self.controls,))
        ]

    def _exchange(self, tick) -> bool:
        self._cmd[0, :] = np.asarray(self.exchange(tick.t, tick.timeout).command, dtype=np.float32).reshape(-1)
        self.controls.write(self._cmd)
        return True

    name = "sampling_mpc"  # the instance name: its rows land at sim/vehicle/controllers/sampling_mpc

    def set_logger(self, logger) -> None:
        """The loop hands over the Logger scoped to this controller, ``None`` when off: the
        gate for the horizon viz.
        """
        self._logger = logger

    def close(self) -> None:  # lifecycle teardown: nothing to release; the horizon logs from _plan()
        pass

    def _seed_states(self) -> None:
        wp.launch(
            replicate_state,
            dim=self.num_rollouts,
            inputs=(self.estimate.buffer,),
            outputs=(self.S[0].body_q, self.S[0].body_qd),
        )

    def _rollout(self) -> None:
        self.costs.zero_()
        wp.launch(
            command_jump_cost, dim=(self.num_rollouts, self.control_dim), inputs=(self.rollouts, self.nominal),
            outputs=(self.costs,),
        )  # fmt: skip
        wp.launch(
            command_rate_cost, dim=(self.num_rollouts, self.n_points - 1, self.control_dim), inputs=(self.rollouts,),
            outputs=(self.costs,),
        )  # fmt: skip
        wp.copy(self.omega[0], self._omega_hover)  # each plan starts from each rotor's hover speed, a graph-safe reset
        for h in range(self.horizon):
            self.S[h].clear_forces()
            wp.launch(
                interpolate_control,
                dim=(self.num_rollouts, self.control_dim),
                inputs=(self.rollouts, float(h) / float(self.point_step), self.control_dim),
                outputs=(self.step_controls[h],),
            )
            wp.launch(
                rigid_body_wrench_world,
                dim=self.num_rollouts,  # one thread per rollout, looping the rotors; differentiable for BPTT
                inputs=(
                    self.step_controls[h],  # (num_rollouts, n_rotors) per-rotor command
                    self.S[h].body_q,
                    self.S[h].body_qd,  # base twist, for the airflow inflow; airflow off here
                    0,  # base = 0: rollout w drives body w, bodies 0..N-1
                    self._offsets_wp,  # (nr,) base-frame rotor offsets
                    self._spins_wp,  # (nr,) each rotor's spin sign, for its speed-change reaction
                    self.B_wp,
                    self.kf,
                    self.omega_max_motor,
                    self.lines,
                    self.motor_alpha,
                    self.rotor_inertia,
                    self.plan_dt,  # Ω changes over one plan step
                    self.thrust_sign,
                    0.0,  # aero_h: airflow off; single-body proxy, no inflow model
                    0.0,  # aero_hforce
                    self.n_rotors,
                    self.omega[h],  # Ω[h] in
                    self.omega[h + 1],  # Ω[h+1] out; distinct ⇒ clean BPTT
                ),
                outputs=(self.S[h].body_f,),
            )
            self.solver.step(self.S[h], self.S[h + 1], None, None, self.plan_dt)
            wp.launch(
                drone_cost,
                dim=self.num_rollouts,
                inputs=(
                    self.S[h + 1].body_q,
                    self.S[h + 1].body_qd,
                    self.setpoint.buffer,
                    self.step_controls[h],
                    self.n_rotors,
                    self.horizon,
                ),
                outputs=(self.costs,),
            )
            wp.launch(
                collision_cost,
                dim=(self.num_rollouts, self.num_obstacles),
                inputs=(
                    self.S[h + 1].body_q,
                    self.obs_indices,
                    self.model.shape_transform,
                    self.model.shape_scale,
                    self.collision_margin,
                    self.horizon,
                ),
                outputs=(self.costs,),
            )

    def _forward_backward(self) -> None:
        self.tape = wp.Tape()
        with self.tape:
            self._rollout()
        self.costs.grad.fill_(1.0)
        self.tape.backward()

    def _plan(self) -> None:
        self._seed_states()
        # Sample noisy plans around the nominal, outside the captured graph; keep the last slot = nominal.
        wp.launch(
            sample_gaussian,
            dim=(self.num_rollouts - 1, self.n_points, self.control_dim),
            inputs=(self.nominal, self.noise_scale, self.n_points, self.control_dim, self.control_limits, self.seed),
            outputs=(self.rollouts,),
        )
        wp.launch(increment_seed, dim=1, inputs=(), outputs=(self.seed,))
        self.rollouts[-1].assign(self.nominal[0])

        if self._graph is None and wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self._forward_backward()
            self._graph = capture.graph

        for _ in range(self.optim_steps):
            if self._graph is not None:
                wp.capture_launch(self._graph)
            else:
                self._forward_backward()
            self.opt.step([self.rollouts.grad.flatten()])
            wp.launch(enforce_limits, dim=self.rollouts.shape, inputs=(self.control_limits,), outputs=(self.rollouts,))
            self.tape.zero()

        best = int(np.argmin(self.costs.numpy()))
        wp.launch(
            pick_best, dim=(self.n_points, self.control_dim), inputs=(self.rollouts, best), outputs=(self.nominal,)
        )
        # Component-owned horizon viz, event-driven, per replan: emit the lowest-cost rollout's predicted
        # path to its row ``horizon``. Gated on self._logger so the code skips the horizon+1 GPU→CPU
        # reads below entirely when not recording; they're pure viz cost. The loop set the timeline
        # at tick start, so scrubbing shows the plan logged most recently before the cursor, the active one.
        if self._logger is not None:
            pred = np.array([self.S[h].body_q.numpy()[best, :3] for h in range(self.horizon + 1)], dtype=np.float32)
            self._logger.log_strip("horizon", pred, color=(255, 140, 0))

    def exchange(self, t, timeout=None):
        from nexus_uav.examples._lib.mixer import Controls

        if not hasattr(self, "_step"):
            self._step = 0
        if self._k == 0:
            self._plan()
        # Apply the first control of the lowest-cost plan: interpolate the nominal at t=0, the first knot.
        u0 = self.nominal.numpy()[0, 0].astype(np.float32)
        self._k = (self._k + 1) % self.replan_every
        self._step += 1
        return Controls(command=u0)
