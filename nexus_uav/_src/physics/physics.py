"""Physics, backed by Newton.

Owns the model build + solver + double-buffered step + the settle after
placing the vehicle. Consumes a per-body Wrench at the shared ``state.body_f`` buffer, which the force
elements add to before ``step``, and the joint efforts the actuators add into the model's
``newton.Control``; ``step`` steps the solver.

**The solver is configurable** via ``cfg["physics"]["solver"]``: ``mujoco``, the default, is the
high-fidelity contact solver the Software In The Loop (SITL) path uses. On CPU (``--device cpu``) single-world
models step native float64 MuJoCo-C (``use_mujoco_cpu=True``), which is bit-exact across CPU runs and serves
as the determinism authority, while multi-world CPU models and CUDA (``--device cuda``) runs step float32
``mujoco-warp``. The gradient-capable
``semi_implicit`` and ``featherstone`` integrators stay selectable, though the gradient examples step their own
recorded rollout of the same vehicle, since ``mujoco-warp`` isn't differentiable, see
``nexus_uav/examples/_lib/articulated.py``. All three share the ``solver.step(state_in, state_out, control,
contacts, dt)`` signature, so only the constructor differs.

**One class, three regimes**, selected by ``cfg["physics"]``, so the production runtime and the
standalone Model Predictive Control (MPC) examples drive the same ``reset``, ``clear_forces`` and ``step``:

* *Production*, the default: build the model from ``vehicle_usd`` + ``cfg``, with ground plane and scene,
  settle on the ground at ``reset``, contacts on, MuJoCo solver. The SITL path.
* *Free articulated*, with ``spawn`` set and contacts optional: the real multi-body asset placed in free
  flight at ``spawn['pos']`` with no ground-settle, with optional initial joint velocities via
  ``initial_joint_qd`` or :meth:`NewtonPhysics.set_initial_joint_qd`. The regime of the acados,
  Proportional Integral Derivative (PID) and sampling MPC examples.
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

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence

import newton
import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.labels import leaf_keys
from nexus_uav._src.core.signals import as_env_ids

from ..scene import world
from ..scene.ingest import add_scene  # ingestion only: the handlers are the renderer's side
from ..scene.world import GRAVITY
from .outputs import Outputs

STABILIZE_VEL_THRESHOLD = 0.01  # m/s
STABILIZE_MIN_STEPS = 10
STABILIZE_MAX_STEPS = 10000


def _check_finite_vec(name: str, value: object, length: int) -> tuple[float, ...]:
    items = None if isinstance(value, (str, bytes)) or not isinstance(value, Iterable) else list(value)
    if items is None or len(items) != length or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real) or not math.isfinite(float(x)) for x in items):  # fmt: skip
        raise ValueError(f"{name} must be a {length}-element finite numeric sequence, got {value!r}")
    return tuple(float(x) for x in items)


@wp.kernel
def _apply_external_wrench_kernel(
    bodies: wp.array(dtype=wp.int32),
    wrench: wp.array(dtype=wp.spatial_vector),
    rem_ns: wp.array(dtype=wp.int64),
    substep_idx: wp.array(dtype=wp.int32),
    period_ns: wp.int64,
    substeps: int,
    body_f: wp.array(dtype=wp.spatial_vector),
):
    e = wp.tid()
    rem = rem_ns[e]
    if rem > wp.int64(0) and period_ns > wp.int64(0):
        if substeps > 1:
            sub = wp.int64(substeps)
            s = wp.int64(substep_idx[e]) % sub
            end_ns = wp.int64(wp.rint(wp.float64((s + wp.int64(1)) * period_ns) / wp.float64(sub)))
            start_ns = wp.int64(wp.rint(wp.float64(s * period_ns) / wp.float64(sub)))
            dt_ns = end_ns - start_ns
            substep_idx[e] = wp.int32((s + wp.int64(1)) % sub)
        else:
            dt_ns = period_ns
        if dt_ns > wp.int64(0):
            scale = wp.float32(1.0)
            if rem < dt_ns:
                scale = wp.float32(wp.float64(rem) / wp.float64(dt_ns))
            w = wrench[e]
            wp.atomic_add(
                body_f,
                bodies[e],
                wp.spatial_vector(w=wp.spatial_top(w) * scale, v=wp.spatial_bottom(w) * scale),
            )
            if rem > dt_ns:
                rem_ns[e] = rem - dt_ns
            else:
                rem_ns[e] = wp.int64(0)
                substep_idx[e] = wp.int32(0)
                wrench[e] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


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
    disable_contacts: bool = False,
    deterministic: wp.DeterministicMode | bool | str | None = None,
):
    """Construct a Newton solver by config name and report whether it needs Newton's collision pipeline.

    Returns:
        tuple[newton.solvers.SolverBase, bool]: ``(solver, needs_newton_contacts)``. For ``mujoco``, when
        ``use_mujoco_cpu`` is ``None`` it enables native float64 MuJoCo-C on CPU for single-world models
        when ``use_mujoco_contacts`` is ``True``, and uses ``mujoco-warp`` for multi-world models, when
        ``use_mujoco_contacts`` is ``False``, or on CUDA. ``deterministic`` configures Warp 1.20
        deterministic execution for ``mujoco-warp``
        (``wp.DeterministicMode.RUN_TO_RUN`` or ``None`` to inherit ``wp.config.deterministic``), and
        ``needs_newton_contacts`` is ``not use_mujoco_contacts``. ``semi_implicit`` and ``featherstone`` are the
        gradient-capable integrators used by the differentiable design-optimization rollout; all expose the same
        ``step`` signature.
    """
    name = (name or "mujoco").lower()
    if name == "mujoco":
        mujoco_contacts = bool(use_mujoco_contacts)
        if use_mujoco_cpu is None:
            cpu_backend = bool(model.device.is_cpu and getattr(model, "world_count", 1) <= 1) and mujoco_contacts
        else:
            if isinstance(use_mujoco_cpu, str):
                raise TypeError(f"use_mujoco_cpu must be a bool or None, got {type(use_mujoco_cpu).__name__}")
            cpu_backend = bool(use_mujoco_cpu)
            if cpu_backend and not model.device.is_cpu:
                raise ValueError("use_mujoco_cpu=True requires a CPU model")
            if cpu_backend and not mujoco_contacts:
                raise ValueError("use_mujoco_cpu=True requires use_mujoco_contacts=True")
            if cpu_backend and getattr(model, "world_count", 1) > 1:
                raise ValueError("use_mujoco_cpu=True requires a single-world model")
        det = _deterministic_mode(deterministic)
        solver = newton.solvers.SolverMuJoCo(
            model,
            njmax=njmax,
            use_mujoco_cpu=cpu_backend,
            use_mujoco_contacts=mujoco_contacts,
            disable_contacts=bool(disable_contacts),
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
        base_index: int = 0,
        initial_joint_qd: Mapping[int, float] | None = None,
        num_envs: int | None = None,
        env_spacing: Sequence[float] = (3.0, 3.0, 0.0),
    ):
        self.cfg = cfg
        phys = cfg["physics"]
        self.sim_dt = phys["dt"]
        self.vehicle_usd = vehicle_usd
        self.contacts_on = phys.get("contacts", True)
        self.spawn_cfg = phys.get("spawn")  # None → ground-settle; dict → free placement at spawn['pos']
        if self.spawn_cfg and "prespin" in self.spawn_cfg:
            raise ValueError(
                "physics.spawn['prespin'] is retired; pass initial_joint_qd=... or call set_initial_joint_qd(...)"
            )
        if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")

        if model is not None:
            # Pre-built model: a test that builds its own model hands it over.
            self.model = model
            raw_world_count = getattr(self.model, "world_count", None)
            world_count = None if raw_world_count is None else max(int(raw_world_count), 1)
            if num_envs is not None and world_count is not None and num_envs != world_count:
                raise ValueError(f"num_envs={num_envs} does not match model.world_count={world_count}")
        else:
            logger.info(f"Default warp device: {wp.get_device()}")
            builder = newton.ModelBuilder()
            # The world's values the scene's PhysicsScene authors, which the sensors read from the model:
            # declared before any add_usd, so the importer reads them, and derived after the last.
            world.declare(builder)
            builder.add_ground_plane()
            add_scene(builder, cfg)  # scene USD -> builder, exactly as for the vehicle USD
            if num_envs is not None and num_envs > 1:
                vehicle_builder = newton.ModelBuilder()
                vehicle_usd.build(vehicle_builder)
                vehicle_builder.gravity = (0.0, 0.0, -GRAVITY)
                spacing = tuple(float(v) for v in env_spacing)
                builder.replicate(vehicle_builder, num_envs, spacing=spacing)
            else:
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
            raw_world_count = getattr(self.model, "world_count", None)
            world_count = None if raw_world_count is None else max(int(raw_world_count), 1)

        self.num_envs = (1 if world_count is None else world_count) if num_envs is None else num_envs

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
            disable_contacts=not self.contacts_on,
            deterministic=self._deterministic,
        )
        self.state0 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state0)
        self.state1 = self.model.state()
        self.control = self.model.control() if self.model.joint_dof_count > 0 else None
        # The plant's outputs, a PoseTwist per body and a struct per joint, which the state stage writes.
        self.outputs = Outputs(self.model, self.state0, num_envs=self.num_envs)
        self.collision_pipeline = (
            newton.CollisionPipeline(self.model, deterministic=self._deterministic) if self._newton_collide else None
        )
        self.contacts = (
            self.collision_pipeline.contacts() if self.collision_pipeline is not None and self.contacts_on else None
        )
        if self.contacts is not None:
            self.collision_pipeline.collide(self.state0, self.contacts)
        self._body_keys = (
            list(self.outputs.body_keys)
            if self.outputs.body_keys
            else leaf_keys([str(k) for k in self.model.body_label])
        )
        self.base_index = 0
        self.base_body = ""
        self.set_base_index(base_index)
        dev = getattr(self.model, "device", None)
        self._ext_wrench_bodies = wp.array(np.asarray(self._base_indices(), dtype=np.int32), dtype=wp.int32, device=dev)
        self._ext_wrench = wp.zeros((self.num_envs,), dtype=wp.spatial_vector, device=dev)
        self._ext_wrench_rem_ns = wp.zeros((self.num_envs,), dtype=wp.int64, device=dev)
        self._ext_wrench_substep = wp.zeros((self.num_envs,), dtype=wp.int32, device=dev)
        logger.info(f"control dim {self.model.joint_dof_count}")

        # Optional initial joint velocities [rad/s or m/s] keyed by model velocity degree-of-freedom index,
        # applied by free-flight articulated spawns (for example equilibrium rotor spin-up).
        self._initial_joint_qd: dict[int, float] = {}
        if initial_joint_qd is not None:
            self.set_initial_joint_qd(initial_joint_qd)
        self._init_body_q: np.ndarray | None = None
        self._init_body_qd: np.ndarray | None = None
        self._init_joint_q: np.ndarray | None = None
        self._init_joint_qd: np.ndarray | None = None

    def set_base_index(self, index: int) -> None:
        """Select the per-environment base body slot and update ``base_body``."""
        limit = len(self._body_keys)
        if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < limit):
            raise ValueError(f"base_index {index!r} out of range for model with {limit} bodies")
        self.base_index = index
        self.base_body = self._body_keys[self.base_index]
        if hasattr(self, "_ext_wrench_bodies"):
            self._ext_wrench_bodies.assign(np.asarray(self._base_indices(), dtype=np.int32))

    @property
    def base_body_index(self) -> int:
        """Environment-0 model body index of the selected base body in ``state.body_q``."""
        return self._base_indices()[0]

    def set_initial_joint_qd(self, joint_qd: Mapping[int, float]) -> None:
        """Set per-degree-of-freedom initial joint velocities applied on articulated free-flight ``reset()``."""
        dof_count = int(self.model.joint_dof_count)
        validated: dict[int, float] = {}
        for dof, value in joint_qd.items():
            if isinstance(dof, bool) or not isinstance(dof, int) or not (0 <= dof < dof_count):
                raise ValueError(f"joint DOF {dof!r} out of range for model with {dof_count} joint DOFs")
            validated[dof] = float(value)
        self._initial_joint_qd = validated

    @property
    def articulated(self) -> bool:
        """Whether the selected vehicle's articulation has joints beyond its free root joints."""
        free_roots, vehicle_joints = self._vehicle_articulation_joints()
        return len(vehicle_joints) > len(free_roots)

    @property
    def current_state(self):
        """The live ``newton.State``, ``state0``, which ``step`` mutates in place: the uniform
        accessor the shared assembly and the renderer read.
        """
        return self.state0

    def reset(self):
        if self.spawn_cfg is None:
            if self.contacts_on:
                self._settle()  # production: step with zero forces until the body settles on the ground
            else:
                newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state0)
        elif self.articulated:
            self._spawn_articulated()
        else:
            self._spawn_single_body()
        self._clear_external_wrench()
        self._snapshot_initial_state()
        return self.state0

    def _clear_external_wrench(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._ext_wrench.zero_()
            self._ext_wrench_rem_ns.zero_()
            self._ext_wrench_substep.zero_()
        else:
            idxs = list(env_ids)
            w_h = self._ext_wrench.numpy().copy()
            rem_h = self._ext_wrench_rem_ns.numpy().copy()
            sub_h = self._ext_wrench_substep.numpy().copy()
            w_h[idxs] = 0.0
            rem_h[idxs] = 0
            sub_h[idxs] = 0
            self._ext_wrench.assign(w_h)
            self._ext_wrench_rem_ns.assign(rem_h)
            self._ext_wrench_substep.assign(sub_h)

    def _sync_env(self, env_id: int):
        if (
            isinstance(env_id, (bool, np.bool_))
            or not isinstance(env_id, (int, np.integer))
            or not (0 <= int(env_id) < self.num_envs)
        ):
            raise ValueError(f"env_id {env_id!r} out of range for num_envs={self.num_envs}")
        dev = getattr(self.model, "device", None)
        if dev is not None and dev.is_cuda:
            wp.synchronize_device(dev)
        return int(env_id), dev

    def _articulation_members(self, root_j: int, root_b: int) -> tuple[set[int], set[int]]:
        parents = self.model.joint_parent.numpy()
        children = self.model.joint_child.numpy()
        adj: dict[int, list[tuple[int, int]]] = {}
        for j in range(len(parents)):
            p = int(parents[j])
            if p >= 0:
                adj.setdefault(p, []).append((j, int(children[j])))
        bodies: set[int] = {root_b}
        joints: set[int] = {root_j}
        stack = [root_b]
        while stack:
            cur = stack.pop()
            for j, child in adj.get(cur, ()):
                joints.add(j)
                if child not in bodies:
                    bodies.add(child)
                    stack.append(child)
        return bodies, joints

    def set_base_pose_twist(
        self,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        env_id: int = 0,
    ) -> None:
        """Set world-frame pose and twist for ``env_id``'s base body (identity quaternion when ``orientation`` is ``None``)."""
        pos = _check_finite_vec("position", position, 3)
        lin = _check_finite_vec("linear_velocity", linear_velocity, 3)
        ang = _check_finite_vec("angular_velocity", angular_velocity, 3)
        q = (0.0, 0.0, 0.0, 1.0) if orientation is None else _check_finite_vec("orientation", orientation, 4)
        norm = math.sqrt(sum(c * c for c in q))
        if not math.isfinite(norm) or norm == 0.0:
            raise ValueError(f"orientation quaternion must have non-zero norm, got {orientation!r}")
        idx, dev = self._sync_env(env_id)
        quat = tuple(c / norm for c in q)
        base_b = self._base_indices()[idx]
        free_roots = self._base_free_joints()
        root_j = free_roots[idx] if len(free_roots) == self.num_envs else None
        bf = self.state0.body_f.numpy().copy()
        bf[base_b] = 0.0
        with wp.ScopedDevice(dev):
            if root_j is not None and getattr(self.state0, "joint_q", None) is not None:
                orig_bq = self.state0.body_q.numpy().copy()
                orig_bqd = self.state0.body_qd.numpy().copy()
                orig_jq = self.state0.joint_q.numpy().copy()
                orig_jqd = self.state0.joint_qd.numpy().copy()
                q_starts = self.model.joint_q_start.numpy()
                qd_starts = self.model.joint_qd_start.numpy()
                q0 = int(q_starts[root_j])
                qd0 = int(qd_starts[root_j])
                root_b = int(self.model.joint_child.numpy()[root_j])
                art_bodies, art_joints = self._articulation_members(root_j, root_b)
                semi_implicit = isinstance(self.solver, newton.solvers.SolverSemiImplicit)
                if semi_implicit:
                    newton.eval_ik(self.model, self.state0, self.state0.joint_q, self.state0.joint_qd)
                jq = self.state0.joint_q.numpy().copy()
                jqd = self.state0.joint_qd.numpy().copy()
                if semi_implicit and len(art_joints) < int(self.model.joint_count):
                    for j in range(int(self.model.joint_count)):
                        if j not in art_joints:
                            jq[int(q_starts[j]) : int(q_starts[j + 1])] = orig_jq[
                                int(q_starts[j]) : int(q_starts[j + 1])
                            ]
                            jqd[int(qd_starts[j]) : int(qd_starts[j + 1])] = orig_jqd[
                                int(qd_starts[j]) : int(qd_starts[j + 1])
                            ]
                bf[root_b] = 0.0
                if root_b != base_b:
                    if not semi_implicit:
                        newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)
                    bq = self.state0.body_q.numpy()
                    t_wr = wp.transform(bq[root_b, :3], wp.quat(*bq[root_b, 3:7]))
                    t_wb = wp.transform(bq[base_b, :3], wp.quat(*bq[base_b, 3:7]))
                    t_r = wp.transform_multiply(
                        wp.transform(pos, wp.quat(*quat)),
                        wp.transform_multiply(wp.transform_inverse(t_wb), t_wr),
                    )
                    jq[q0 : q0 + 7] = (*t_r.p, *wp.normalize(t_r.q))
                    jqd[qd0 : qd0 + 6] = 0.0
                    self.state0.joint_q.assign(jq)
                    self.state0.joint_qd.assign(jqd)
                    newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)
                    rel = self.state0.body_qd.numpy()[base_b].astype(np.float64)
                    com = self.model.body_com.numpy()
                    bq_new = self.state0.body_q.numpy()
                    r_off = np.asarray(
                        wp.quat_rotate(wp.quat(*bq_new[root_b, 3:7]), wp.vec3(*com[root_b])),
                        dtype=np.float64,
                    )
                    b_off = np.asarray(
                        wp.quat_rotate(wp.quat(*bq_new[base_b, 3:7]), wp.vec3(*com[base_b])),
                        dtype=np.float64,
                    )
                    p_r_com = bq_new[root_b, :3].astype(np.float64) + r_off
                    p_b_com = bq_new[base_b, :3].astype(np.float64) + b_off
                    w_r = np.asarray(ang, dtype=np.float64) - rel[3:6]
                    v_r = np.asarray(lin, dtype=np.float64) - rel[:3] - np.cross(w_r, p_b_com - p_r_com)
                    jqd[qd0 : qd0 + 6] = (*v_r, *w_r)
                else:
                    jq[q0 : q0 + 7] = (*pos, *quat)
                    jqd[qd0 : qd0 + 6] = (*lin, *ang)
                    self.state0.joint_q.assign(jq)
                self.state0.joint_qd.assign(jqd)
                newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)
                if len(art_bodies) < int(self.model.body_count):
                    new_bq = self.state0.body_q.numpy().copy()
                    new_bqd = self.state0.body_qd.numpy().copy()
                    for b_idx in range(int(self.model.body_count)):
                        if b_idx not in art_bodies:
                            new_bq[b_idx] = orig_bq[b_idx]
                            new_bqd[b_idx] = orig_bqd[b_idx]
                    self.state0.body_q.assign(new_bq)
                    self.state0.body_qd.assign(new_bqd)
            else:
                bq = self.state0.body_q.numpy().copy()
                bqd = self.state0.body_qd.numpy().copy()
                bq[base_b, 0:7] = (*pos, *quat)
                bqd[base_b, 0:6] = (*lin, *ang)
                self.state0.body_q.assign(bq)
                self.state0.body_qd.assign(bqd)
            self.state0.body_f.assign(bf)
            self._clear_external_wrench((idx,))
            self._refresh_wired_outputs()

    def apply_wrench(
        self,
        force: Sequence[float],
        torque: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        duration_s: float = 0.05,
        env_id: int = 0,
    ) -> None:
        """Apply a transient world-frame force and torque on ``env_id``'s base body for ``duration_s`` of sim time."""
        f_vec = _check_finite_vec("force", force, 3)
        t_vec = _check_finite_vec("torque", torque, 3)
        if (
            isinstance(duration_s, (bool, np.bool_))
            or not isinstance(duration_s, numbers.Real)
            or not math.isfinite(float(duration_s))
            or float(duration_s) <= 0.0
        ):
            raise ValueError(f"duration_s must be a finite positive number, got {duration_s!r}")
        idx, _ = self._sync_env(env_id)
        w_h = self._ext_wrench.numpy().copy()
        rem_h = self._ext_wrench_rem_ns.numpy().copy()
        sub_h = self._ext_wrench_substep.numpy().copy()
        w_h[idx] = (*f_vec, *t_vec)
        rem_h[idx] = max(1, round(float(duration_s) * 1.0e9))
        sub_h[idx] = 0
        self._ext_wrench.assign(w_h)
        self._ext_wrench_rem_ns.assign(rem_h)
        self._ext_wrench_substep.assign(sub_h)

    def _snapshot_initial_state(self) -> None:
        """Cache post-reset host copies of state buffers so ``on_reset`` can restore selected environments."""
        self._init_body_q = self.state0.body_q.numpy().copy()
        self._init_body_qd = self.state0.body_qd.numpy().copy()
        if getattr(self.state0, "joint_q", None) is not None:
            self._init_joint_q = self.state0.joint_q.numpy().copy()
            self._init_joint_qd = self.state0.joint_qd.numpy().copy()
        else:
            self._init_joint_q = None
            self._init_joint_qd = None

    def _refresh_wired_outputs(self) -> None:
        """Re-publish ``state0`` into wired output buffers without recording an extra row."""
        if self.outputs.signals and all(sig.buffer is not None for sig in self.outputs.signals):
            self.outputs.write(self.state0)

    def on_reset(self, env_ids=None) -> None:
        """Restore indexed environments in place on ``state0`` and refresh wired outputs."""
        ids = as_env_ids(env_ids, device="cpu", num_envs=self.num_envs)
        target_envs = list(range(self.num_envs)) if ids is None else ids.numpy().tolist()
        if not target_envs:
            return
        if self._init_body_q is None:
            if ids is not None:
                raise RuntimeError("NewtonPhysics.reset() must run before partial on_reset(env_ids)")
            self.reset()
            self._refresh_wired_outputs()
            return
        bq = self.state0.body_q.numpy().copy()
        bqd = self.state0.body_qd.numpy().copy()
        bf = self.state0.body_f.numpy().copy()
        for _, body_indices in self.outputs._bodies:
            idxs = body_indices.numpy()
            for e in target_envs:
                b = int(idxs[e])
                bq[b] = self._init_body_q[b]
                bqd[b] = self._init_body_qd[b]
                bf[b] = 0.0
        self.state0.body_q.assign(bq)
        self.state0.body_qd.assign(bqd)
        self.state0.body_f.assign(bf)
        if self._init_joint_q is not None and getattr(self.state0, "joint_q", None) is not None:
            jq = self.state0.joint_q.numpy().copy()
            jqd = self.state0.joint_qd.numpy().copy()
            jf = self.control.joint_f.numpy().copy() if self.control is not None else None
            for _, q_starts, nq, qd_starts, nqd in self.outputs._joints:
                qs = q_starts.numpy()
                qds = qd_starts.numpy()
                for e in target_envs:
                    q0, qd0 = int(qs[e]), int(qds[e])
                    jq[q0 : q0 + nq] = self._init_joint_q[q0 : q0 + nq]
                    jqd[qd0 : qd0 + nqd] = self._init_joint_qd[qd0 : qd0 + nqd]
                    if jf is not None:
                        jf[qd0 : qd0 + nqd] = 0.0
            self.state0.joint_q.assign(jq)
            self.state0.joint_qd.assign(jqd)
            if jf is not None and self.control is not None:
                self.control.joint_f.assign(jf)
        self._clear_external_wrench(None if ids is None else target_envs)
        self._refresh_wired_outputs()

    def clear_forces(self, state) -> None:
        """Zero the forces the substep's elements accumulate: the bodies' wrenches in ``state`` and the joints'
        efforts in the control, which the actuators add their torque into.
        """
        state.clear_forces()
        if self.control is not None:
            self.control.joint_f.zero_()

    def step(self, state, dt, *, period: float | None = None):
        """Step the solver, which consumes the actuators' ``joint_f`` and the force elements' ``body_f`` in one solve."""
        step_dt = float(dt)
        substeps = 1
        period_ns = wp.int64(round(step_dt * 1.0e9))
        if period is not None and period > 0.0 and step_dt > 0.0:
            n_sub = round(float(period) / step_dt)
            if n_sub >= 1 and math.isclose(float(period), n_sub * step_dt, rel_tol=1e-5, abs_tol=1e-9):
                substeps = n_sub
                period_ns = wp.int64(round(float(period) * 1.0e9))
        wp.launch(
            _apply_external_wrench_kernel,
            self.num_envs,
            (
                self._ext_wrench_bodies,
                self._ext_wrench,
                self._ext_wrench_rem_ns,
                self._ext_wrench_substep,
                period_ns,
                substeps,
            ),
            (state.body_f,),
            device=self._ext_wrench_bodies.device,
        )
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
            Stage(
                "step",
                "device",
                lambda tick: self.step(tick.state, tick.dt, period=tick.period if tick.period > 0.0 else None),
            ),
            Stage("state", "device", lambda tick: self.outputs.write(tick.state), writes=self.outputs.signals),
        ]

    def _base_indices(self) -> list[int]:
        """Return each environment's base body index in environment order."""
        if 0 <= self.base_index < len(self.outputs._bodies):
            return self.outputs._bodies[self.base_index][1].numpy().tolist()
        return [self.base_index]

    def _vehicle_articulation_joints(self) -> tuple[list[int], list[int]]:
        """Return ``(free_root_joints, articulation_joints)`` for each environment's selected base body.

        Walks up parent joints from each selected base body to find the articulation's root body and
        optional free root joint, then traverses downward to collect every joint in that articulation
        while leaving unrelated scene objects untouched.
        """
        if self.model.joint_count == 0:
            return [], []
        parents = self.model.joint_parent.numpy()
        children = self.model.joint_child.numpy()
        types = self.model.joint_type.numpy()
        free = int(newton.JointType.FREE)
        parent_joint: dict[int, int] = {}
        child_joints: dict[int, list[int]] = {}
        for j in range(len(parents)):
            p, c = int(parents[j]), int(children[j])
            parent_joint.setdefault(c, j)
            if p >= 0:
                child_joints.setdefault(p, []).append(j)
        free_roots: list[int] = []
        seen_roots: set[int] = set()
        articulation_joints: list[int] = []
        seen_joints: set[int] = set()
        for base_b in self._base_indices():
            cur = base_b
            root_j: int | None = None
            visited_up: set[int] = {cur}
            while cur in parent_joint:
                j = parent_joint[cur]
                p = int(parents[j])
                if p < 0:
                    root_j = j
                    break
                if p in visited_up:
                    break
                visited_up.add(p)
                cur = p
            if root_j is not None:
                if int(types[root_j]) == free and root_j not in seen_roots:
                    seen_roots.add(root_j)
                    free_roots.append(root_j)
                if root_j not in seen_joints:
                    seen_joints.add(root_j)
                    articulation_joints.append(root_j)
            stack = [cur]
            visited_down: set[int] = {cur}
            while stack:
                body = stack.pop()
                for j in child_joints.get(body, ()):
                    if j not in seen_joints:
                        seen_joints.add(j)
                        articulation_joints.append(j)
                    c = int(children[j])
                    if c not in visited_down:
                        visited_down.add(c)
                        stack.append(c)
        return free_roots, articulation_joints

    def _base_free_joints(self) -> list[int]:
        """Return each environment's free root joint driving its selected base body's articulation."""
        return self._vehicle_articulation_joints()[0]

    def _spawn_single_body(self) -> None:
        """Place single rigid bodies, in maximal coords, in free flight at ``spawn['pos']``, zero velocity.
        ``attitude`` ``'flip'`` applies the 180°-about-X, ``[1,0,0,0]`` as an x, y, z, w quaternion, that flips
        an FRD body, body +z down, upright in the world, so thrust along −body z goes to world +z: the
        standard framework placement for FRD vehicles. Synchronizes generalized coordinates when free root
        joints drive those bodies.
        """
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state0)
        bq = self.state0.body_q.numpy()
        target = np.asarray(self.spawn_cfg["pos"], dtype=bq.dtype)
        indices = self._base_indices()
        origin = bq[indices[0], 0:3].copy()
        flip = self.spawn_cfg.get("attitude", "flip") == "flip"
        for idx in indices:
            bq[idx, 0:3] = target + (bq[idx, 0:3] - origin)
            if flip:
                bq[idx, 3:7] = [1.0, 0.0, 0.0, 0.0]
        self.state0.body_q.assign(bq)
        bqd = self.state0.body_qd.numpy()
        for idx in indices:
            bqd[idx, :] = 0.0
        self.state0.body_qd.assign(bqd)
        free_roots = self._base_free_joints()
        if free_roots and getattr(self.state0, "joint_q", None) is not None:
            jq = self.model.joint_q.numpy().copy()
            jqd = self.model.joint_qd.numpy().copy()
            q_starts = self.model.joint_q_start.numpy()
            qd_starts = self.model.joint_qd_start.numpy()
            children = self.model.joint_child.numpy()
            for root in free_roots:
                child = int(children[root])
                q0, qd0 = int(q_starts[root]), int(qd_starts[root])
                jq[q0 : q0 + 7] = bq[child, 0:7]
                jqd[qd0 : qd0 + 6] = 0.0
            self.state0.joint_q.assign(jq)
            self.state0.joint_qd.assign(jqd)
            newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)

    def _spawn_articulated(self) -> None:
        """Place the articulated vehicle, in generalized coords, in free flight at ``spawn['pos']``, keeping
        the USD's authored FRD base orientation, with the rotors optionally pre-spun to hover. The native FRD
        orientation is a must: the propeller aero kernel's thrust-sign assumes body +z down, so
        re-spawning upright would drive the thrust into the ground.
        """
        jq = self.model.joint_q.numpy().copy()
        jqd = self.model.joint_qd.numpy().copy()
        free_roots, vehicle_joints = self._vehicle_articulation_joints()
        if free_roots:
            q_starts = self.model.joint_q_start.numpy()
            origin = jq[int(q_starts[free_roots[0]]) : int(q_starts[free_roots[0]]) + 3].copy()
            target = np.asarray(self.spawn_cfg["pos"], dtype=jq.dtype)
            for root in free_roots:
                q0 = int(q_starts[root])
                jq[q0 : q0 + 3] = target + (jq[q0 : q0 + 3] - origin)
        if vehicle_joints:
            qd_starts = self.model.joint_qd_start.numpy()
            for j in vehicle_joints:
                jqd[int(qd_starts[j]) : int(qd_starts[j + 1])] = 0.0
        for d, velocity in self._initial_joint_qd.items():
            jqd[d] = velocity
        self.state0.joint_q.assign(jq)
        self.state0.joint_qd.assign(jqd)
        newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)

    def _settle(self) -> None:
        """Step physics with zero forces until every environment's base body settles to rest at the
        start origin, so PX4 establishes lockstep / Global
        Positioning System (GPS) origin at the resting pose, not the start height.
        """
        if self.collision_pipeline is not None and self.contacts is None:
            self.contacts = self.collision_pipeline.contacts()
        base_indices = self._base_indices()
        linear_vel = float("inf")
        for i in range(STABILIZE_MAX_STEPS):
            self.state0.clear_forces()
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state0, self.contacts)
            self.solver.step(self.state0, self.state1, self.control, self.contacts, self.sim_dt)
            self.state0.assign(self.state1)
            wp.synchronize()
            body_qd = self.state0.body_qd.numpy()
            linear_vel = float(max(np.linalg.norm(body_qd[idx, :3]) for idx in base_indices))
            if i > STABILIZE_MIN_STEPS and linear_vel < STABILIZE_VEL_THRESHOLD:
                logger.info(f"Stabilized after {i + 1} steps (vel={linear_vel:.4f} m/s)")
                return
        logger.warning(f"Stabilization did not converge after {STABILIZE_MAX_STEPS} steps (vel={linear_vel:.4f} m/s)")
