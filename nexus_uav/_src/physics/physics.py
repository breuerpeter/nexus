"""Physics, backed by Newton.

Owns the model build + solver + double-buffered step + the settle after
placing the vehicle. Consumes a per-body Wrench at the shared ``state.body_f`` buffer, which the force
elements add to before ``step``, and the joint efforts the actuators add into the model's
``newton.Control``; ``step`` steps the solver.

**The solver is configurable** via ``cfg["physics"]["solver"]``: ``mujoco``, the default, is the
high-fidelity contact solver the Software In The Loop (SITL) path uses. On CPU (``--device cpu``) it steps
native float64 MuJoCo-C (``use_mujoco_cpu=True``), which is bit-exact across CPU runs and serves as the
determinism authority; on CUDA (``--device cuda``) it steps float32 ``mujoco-warp``. The gradient-capable
``semi_implicit`` and ``featherstone`` integrators stay selectable, though the gradient examples step their own
recorded rollout of the same vehicle, since ``mujoco-warp`` isn't differentiable, see
``nexus_uav/examples/_lib/articulated.py``. All three share the ``solver.step(state_in, state_out, control,
contacts, dt)`` signature, so only the constructor differs.

**One class, three regimes**, selected by ``cfg["physics"]``, so the production runtime and the
standalone Model Predictive Control (MPC) examples drive the same ``reset``, ``clear_forces`` and ``step``:

* *Production*, the default: build the model from ``vehicle_usd`` + ``cfg``, with ground plane and scene,
  settle on the ground at ``reset``, contacts on, MuJoCo solver. The SITL path.
* *Free articulated*, with ``spawn`` set and contacts optional: the real multi-body vehicle placed in free
  flight at ``spawn['pos']`` with no ground-settle, rotors pre-spun to hover via ``prespin: 'hover'``. The
  regime of the acados, Proportional Integral Derivative (PID) and sampling MPC examples.
* *Pre-built*: pass a finalized ``model=``, as a test that builds its own model does; a single rigid
  body spawns upright via the Forward Right Down (FRD) flip, ``attitude: 'flip'``.

The reset / step paths branch on ``model.body_count``: a single collapsed body uses maximal
coordinates, ``body_q``, with no joint control; the articulated vehicle uses generalized
coordinates, ``joint_q``, + the joint control buffer. Vehicle USDs follow FRD authoring, body +z down,
and spawned free they sit upright; see ``docs/design/conventions.md``.

Three device stages, ``clear``, ``step`` and ``state``: the collide + solver.step + double-buffer ping-pong
is a static launch over persistent buffers, so it joins a CUDA graph with the command, actuator and force
stages between ``clear`` and ``step``. ``state`` writes the plant's outputs once per tick, after the last
substep. Each actuator's own stage, such as the motor's in ``nexus_uav/_src/vehicle/actuators/motor.py``,
adds its torque into ``control.joint_f`` before ``step``, which steps the solver.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.labels import leaf_keys
from nexus_uav._src.vehicle.rotors import RPM_PER_RADS, find_rotor_joints, rotor_of

from ..scene import world
from ..scene.ingest import add_scene  # ingestion only: the handlers are the renderer's side
from ..scene.world import GRAVITY
from .outputs import Outputs
from .vehicle import NoRotor

STABILIZE_VEL_THRESHOLD = 0.01  # m/s
STABILIZE_MIN_STEPS = 10
STABILIZE_MAX_STEPS = 10000


def _deterministic_mode(value: wp.DeterministicMode | bool | str | None) -> wp.DeterministicMode | None:
    """Normalize a physics ``deterministic`` setting to :class:`warp.DeterministicMode` or ``None`` (inherit
    ``wp.config.deterministic``).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return wp.DeterministicMode.RUN_TO_RUN if value else wp.DeterministicMode.NOT_GUARANTEED
    if isinstance(value, wp.DeterministicMode):
        return value
    if isinstance(value, str):
        key = value.strip().upper().replace("-", "_")
        if key in wp.DeterministicMode.__members__:
            return wp.DeterministicMode[key]
    raise ValueError(
        f"unknown deterministic mode {value!r} (expected None, bool, wp.DeterministicMode, or "
        "'not_guaranteed'|'run_to_run'|'gpu_to_gpu')"
    )


def make_solver(
    name: str,
    model,
    *,
    njmax: int = 224,
    use_mujoco_cpu: bool | None = None,
    use_mujoco_contacts: bool = True,
    deterministic: wp.DeterministicMode | bool | str | None = None,
):
    """Construct a Newton solver by config name and report whether it needs Newton's collision pipeline.

    Returns:
        tuple[newton.solvers.SolverBase, bool]: ``(solver, needs_newton_contacts)``. For ``mujoco``, when
        ``use_mujoco_cpu`` is ``None`` it enables native float64 MuJoCo-C on CPU whenever ``use_mujoco_contacts``
        is ``True`` (and uses ``mujoco-warp`` when ``use_mujoco_contacts`` is ``False`` or on CUDA),
        ``deterministic`` configures Warp 1.20 deterministic execution for ``mujoco-warp``
        (``wp.DeterministicMode.RUN_TO_RUN`` or ``None`` to inherit ``wp.config.deterministic``), and
        ``needs_newton_contacts`` is ``not use_mujoco_contacts``. ``semi_implicit`` and ``featherstone`` are the
        gradient-capable integrators used by the differentiable design-optimization rollout; all expose the same
        ``step`` signature.
    """
    name = (name or "mujoco").lower()
    if name == "mujoco":
        mujoco_contacts = bool(use_mujoco_contacts)
        if use_mujoco_cpu is None:
            cpu_backend = bool(model.device.is_cpu) and mujoco_contacts
        else:
            if isinstance(use_mujoco_cpu, str):
                raise TypeError(f"use_mujoco_cpu must be a bool or None, got {type(use_mujoco_cpu).__name__}")
            cpu_backend = bool(use_mujoco_cpu)
            if cpu_backend and not model.device.is_cpu:
                raise ValueError("use_mujoco_cpu=True requires a CPU model")
            if cpu_backend and not mujoco_contacts:
                raise ValueError("use_mujoco_cpu=True requires use_mujoco_contacts=True")
        det = _deterministic_mode(deterministic)
        solver = newton.solvers.SolverMuJoCo(
            model,
            njmax=njmax,
            use_mujoco_cpu=cpu_backend,
            use_mujoco_contacts=mujoco_contacts,
            deterministic=det,
        )
        return solver, not mujoco_contacts
    if name in ("semi_implicit", "semi-implicit", "semiimplicit"):
        return newton.solvers.SolverSemiImplicit(model), True
    if name == "featherstone":
        return newton.solvers.SolverFeatherstone(model), True
    raise ValueError(f"unknown physics solver {name!r} (expected mujoco|semi_implicit|featherstone)")


class NewtonPhysics:
    def __init__(
        self,
        *,
        vehicle_usd=None,
        model=None,
        cfg: dict,
        njmax: int = 224,
        use_mujoco_cpu: bool | None = None,
        deterministic: wp.DeterministicMode | bool | str | None = None,
    ):
        self.cfg = cfg
        phys = cfg["physics"]
        self.sim_dt = phys["dt"]
        self.vehicle_usd = vehicle_usd
        self.contacts_on = phys.get("contacts", True)
        self.spawn_cfg = phys.get("spawn")  # None → ground-settle; dict → free placement at spawn['pos']

        if model is not None:
            # Pre-built model: a test that builds its own model hands it over.
            self.model = model
        else:
            logger.info(f"Default warp device: {wp.get_device()}")
            builder = newton.ModelBuilder()
            # The world's values the scene's PhysicsScene authors, which the sensors read from the model:
            # declared before any add_usd, so the importer reads them, and derived after the last.
            world.declare(builder)
            builder.add_ground_plane()
            add_scene(builder, cfg)  # scene USD -> builder, exactly as for the vehicle USD
            vehicle_usd.build(builder)
            # The world's gravity, the one value the inertial measurement unit reports too. add_usd resets the builder's gravity
            # from any PhysicsScene the USD holds, authored or not, so it is set after the last add.
            builder.gravity = (0.0, 0.0, -GRAVITY)
            world.derive(builder)
            # The model holds no motor: the build fails a NewtonActuator prim, and each actuator component adds
            # its torque into the control's joint_f in its own stage, before step(). A collapsed single
            # body has no joints, so no motors.
            self.model = builder.finalize()
            if vehicle_usd is not None:
                vehicle_usd.model_debug_print(self.model)

        # A collapsed single body uses maximal coordinates, body_q, with no joint actuation; the articulated
        # vehicle uses generalized coordinates, joint_q, + the joint control buffer + contacts.
        self.articulated = self.model.body_count > 1

        solver_name = phys.get("solver", "mujoco")
        logger.info(f"physics solver: {solver_name}")
        solver_cpu = phys.get("use_mujoco_cpu") if use_mujoco_cpu is None else use_mujoco_cpu
        self._deterministic = _deterministic_mode(phys.get("deterministic") if deterministic is None else deterministic)
        mujoco_contacts = phys.get("use_mujoco_contacts", True)
        self.solver, self._newton_collide = make_solver(
            solver_name,
            self.model,
            njmax=njmax,
            use_mujoco_cpu=solver_cpu,
            use_mujoco_contacts=mujoco_contacts,
            deterministic=self._deterministic,
        )
        self.state0 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state0)
        self.state1 = self.model.state()
        self.control = self.model.control() if self.articulated else None
        # The plant's outputs, a PoseTwist per body and a struct per joint, which the state stage writes.
        self.outputs = Outputs(self.model, self.state0)
        self.collision_pipeline = (
            newton.CollisionPipeline(self.model, deterministic=self._deterministic) if self._newton_collide else None
        )
        self.contacts = (
            self.collision_pipeline.contacts() if self.collision_pipeline is not None and self.contacts_on else None
        )
        if self.contacts is not None:
            self.collision_pipeline.collide(self.state0, self.contacts)
        self.base_index = self._find_base()
        # The base body's label, the leaf of its model label when unique: Sim's default vehicle entity,
        # ``sim[f"vehicle/body/{sim.base_body}"]``, and the Recorder's key for its history.
        self.base_body = leaf_keys([str(k) for k in self.model.body_label])[self.base_index]
        logger.info(f"control dim {self.model.joint_dof_count}")

        # Free-placement rotor pre-spin: start the articulated vehicle at the hover rotor speeds so it's in
        # equilibrium, with no spin-up dip. Each rotor's Ω = √(mg/(n·ct))/RPM_PER_RADS from the model mass + its
        # own ct, read straight from the vehicle's file, the single hash-pinned source, not a config value.
        self._hover_omega: dict[int, float] = {}  # each rotor's hover speed [rad/s], by its velocity dof
        if self.articulated and self.spawn_cfg and self.spawn_cfg.get("prespin") == "hover":
            if self.vehicle_usd is None:
                raise ValueError("prespin='hover' needs a vehicle_usd to read each rotor's ct from the USD")
            rotors = self.vehicle_usd.rotors()
            mass = float(self.model.body_mass.numpy().sum())
            hover_thrust = mass * GRAVITY / len(rotors)
            for rotor in rotors:
                dof, _coord, _body, _base = rotor_of(self.model, rotor.body)
                self._hover_omega[dof] = float(np.sqrt(hover_thrust / rotor.propeller["ct"]) / RPM_PER_RADS)

    @property
    def current_state(self):
        """The live ``newton.State``, ``state0``, which ``step`` mutates in place: the uniform
        accessor the shared assembly and the renderer read.
        """
        return self.state0

    def reset(self):
        if self.spawn_cfg is None:
            self._settle()  # production: step with zero forces until the body settles on the ground
        elif self.articulated:
            self._spawn_articulated()
        else:
            self._spawn_single_body()
        return self.state0

    def _find_base(self) -> int:
        """The index of the base body, the vehicle's airframe: the declared rotor joints' shared parent, else body 0.

        Raises:
            ValueError: A rotor's declaration is wrong, as :func:`~nexus_uav._src.physics.vehicle.rotors` states;
                a vehicle that declares no rotor builds, with body 0 as its base.
        """
        if self.vehicle_usd is None:
            return 0
        try:
            rotors = self.vehicle_usd.rotors()  # a wrong rotor declaration fails the build here
        except NoRotor:
            return 0  # no rotor declared, as a lone body: body 0 is the base body
        try:  # articulated: the declared rotor joints' shared parent
            return find_rotor_joints(self.model, [rotor.joint for rotor in rotors])[3]
        except ValueError as exc:
            logger.debug(f"no rotor joint in the model: {exc}")
            return 0  # single body, no rotor joints: body 0 is the base body

    def clear_forces(self, state) -> None:
        """Zero the forces the substep's elements accumulate: the bodies' wrenches in ``state`` and the joints'
        efforts in the control, which the actuators add their torque into.
        """
        state.clear_forces()
        if self.control is not None:
            self.control.joint_f.zero_()

    def step(self, state, dt):
        """Step the solver, which consumes the actuators' ``joint_f`` and the force elements' ``body_f`` in one solve."""
        if self.contacts_on and self.collision_pipeline is not None:
            self.collision_pipeline.collide(state, self.contacts)
            contacts = self.contacts
        else:
            contacts = None
        self.solver.step(state, self.state1, self.control, contacts, dt)
        state.assign(self.state1)
        return state

    def stages(self) -> list[Stage]:
        """The ``clear``, ``step`` and ``state`` device stages: the loop runs the command, actuator and force stages
        between ``clear`` and ``step`` once per substep, and ``state`` once per tick after the last substep,
        which writes the plant's outputs, one signal per body and per joint, from the stepped state.
        """
        return [
            Stage("clear", "device", lambda tick: self.clear_forces(tick.state)),
            Stage("step", "device", lambda tick: self.step(tick.state, tick.dt)),
            Stage("state", "device", lambda tick: self.outputs.write(tick.state), writes=self.outputs.signals),
        ]

    def _spawn_single_body(self) -> None:
        """Place a single rigid body, in maximal coords, in free flight at ``spawn['pos']``, zero velocity.
        ``attitude`` ``'flip'`` applies the 180°-about-X, ``[1,0,0,0]`` as an x, y, z, w quaternion, that flips
        an FRD body, body +z down, upright in the world, so thrust along −body z goes to world +z: the
        standard framework placement for FRD vehicles.
        """
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state0)
        bq = self.state0.body_q.numpy()
        bq[0, 0:3] = self.spawn_cfg["pos"]
        if self.spawn_cfg.get("attitude", "flip") == "flip":
            bq[0, 3:7] = [1.0, 0.0, 0.0, 0.0]
        self.state0.body_q.assign(bq)
        bqd = self.state0.body_qd.numpy()
        bqd[0, :] = 0.0
        self.state0.body_qd.assign(bqd)

    def _spawn_articulated(self) -> None:
        """Place the articulated vehicle, in generalized coords, in free flight at ``spawn['pos']``, keeping
        the USD's authored FRD base orientation, with the rotors optionally pre-spun to hover. The native FRD
        orientation is a must: the propeller aero kernel's thrust-sign assumes body +z down, so
        re-spawning upright would drive the thrust into the ground.
        """
        jq = self.model.joint_q.numpy().copy()
        jqd = self.model.joint_qd.numpy().copy()
        jq[0:3] = self.spawn_cfg["pos"]  # reposition the free-joint base; keep the authored orientation
        jqd[:] = 0.0
        for d, omega in self._hover_omega.items():
            jqd[d] = omega
        self.state0.joint_q.assign(jq)
        self.state0.joint_qd.assign(jqd)
        newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)

    def _settle(self) -> None:
        """Step physics with zero forces until the body settles to rest at the
        start origin, so PX4 establishes lockstep / Global
        Positioning System (GPS) origin at the resting pose, not the start height.
        """
        if self.collision_pipeline is not None and self.contacts is None:
            self.contacts = self.collision_pipeline.contacts()
        linear_vel = float("inf")
        for i in range(STABILIZE_MAX_STEPS):
            self.state0.clear_forces()
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state0, self.contacts)
            self.solver.step(self.state0, self.state1, self.control, self.contacts, self.sim_dt)
            self.state0.assign(self.state1)
            wp.synchronize()
            body_qd = self.state0.body_qd.numpy()
            linear_vel = np.linalg.norm(body_qd[0, :3])
            if i > STABILIZE_MIN_STEPS and linear_vel < STABILIZE_VEL_THRESHOLD:
                logger.info(f"Stabilized after {i + 1} steps (vel={linear_vel:.4f} m/s)")
                return
        logger.warning(f"Stabilization did not converge after {STABILIZE_MAX_STEPS} steps (vel={linear_vel:.4f} m/s)")
