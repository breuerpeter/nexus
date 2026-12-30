# Acronyms: Universal Scene Description (USD), Collective Thrust and Body Rates (CTBR).
"""GoTo task: fly the vehicle to a sampled goal position and hold it, on the plant every run flies.

Vehicle-agnostic: the robot and its frame come from the cfg, and a concrete vehicle config lives under
``config/``, for example ``config/astro_max.py``; the env reads the rotors and their values from the vehicle's
Universal Scene Description (USD) file.

The plant is the articulated vehicle: its rotor joints turn under the Newton motors the file authors, and each
rotor's propeller lifts its own body. Before each solver substep, Isaac Lab's state-force callback runs
:meth:`GoToEnv._step_rotors`, which steps the two halves a run steps around its solver, in the same order: the
controller's CTBR mixer turns the held action and the airframe's body rate into each rotor's command, then
:class:`~nexus_uav.RotorPropulsion` computes terminal voltage, steps each motor, adds each propeller's force,
and applies any declared airframe drag.
Isaac Lab's own Newton actuator path stays off: it steps the motors before the callback, a step before the command
reaches them.

Deploy parity: the policy example flies the same mixer kernel, with the same values, over the same propulsion
kernels on the same plant; ``tests/examples/test_rl_plant_parity.py`` gates that the two answer one command alike.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import warp as wp
from isaaclab.utils.configclass import configclass

from nexus_rl.curriculum import CurriculumCfg, CurriculumManager
from nexus_uav import RotorPropulsion
from nexus_uav.examples._lib import (  # the controller half and allocation builder a run flies
    build_allocation,  # the one allocation builder the deploy mixer builds from too
    ctbr_to_cmd_batched,  # the same CTBR mixer the deploy policy controller runs, with dim=N here
)
from nexus_uav.examples._lib.observation import (  # shared single source for train+deploy obs
    OBS_DIM,  # kinematic obs dim, 12
    POLICY_OBS_DIM,  # kinematic + last-action obs dim, 16
    observation_from_state,  # shared obs-from-state, the single source
)

from .quadcopter_newton import (
    DomainRandomizationCfg,
    QuadcopterNewtonEnv,
    QuadcopterNewtonEnvCfg,
)


@wp.kernel
def _airframe_attitude(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    bases: wp.array(dtype=wp.int32),  # (N,) each env's airframe body
    quat: wp.array(dtype=wp.quat),  # (N,) out: the airframe's attitude, x, y, z, w order
    omega_w: wp.array(dtype=wp.vec3),  # (N,) out: its world-frame angular velocity
):
    """Each env's airframe attitude and angular velocity, the CTBR mixer's state inputs, from the solver's state."""
    n = wp.tid()
    b = bases[n]
    quat[n] = wp.transform_get_rotation(body_q[b])
    omega_w[n] = wp.spatial_bottom(body_qd[b])


@wp.func
def _body_drag_world(
    q: wp.quat,
    v_w: wp.vec3,
    lin_c: wp.vec3,
    area_c: wp.vec3,
    air_density: float,
) -> wp.vec3:
    """World-frame linear and quadratic aerodynamic drag opposing a rigid body's velocity."""
    vb = wp.quat_rotate_inv(q, v_w)
    hr = 0.5 * air_density
    fb = wp.vec3(
        -lin_c[0] * vb[0] - hr * area_c[0] * wp.abs(vb[0]) * vb[0],
        -lin_c[1] * vb[1] - hr * area_c[1] * wp.abs(vb[1]) * vb[1],
        -lin_c[2] * vb[2] - hr * area_c[2] * wp.abs(vb[2]) * vb[2],
    )
    return wp.quat_rotate(q, fb)


@wp.kernel
def _add_disturbance_wrench(
    bases: wp.array(dtype=wp.int32),
    wind_force: wp.array(dtype=wp.vec3),
    disturbance_torque: wp.array(dtype=wp.vec3),
    airframe_drag_scale: wp.array(dtype=float),
    cfg_linear_drag: wp.vec3,
    cfg_drag_area: wp.vec3,
    air_density: float,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Add per-episode wind force, disturbance torque, and optional configured base drag."""
    n = wp.tid()
    b = bases[n]
    s = airframe_drag_scale[n]
    lin_c, area_c = s * cfg_linear_drag, s * cfg_drag_area
    force_w = wind_force[n]
    if wp.length_sq(lin_c) > 0.0 or wp.length_sq(area_c) > 0.0:
        force_w = force_w + _body_drag_world(
            wp.transform_get_rotation(body_q[b]), wp.spatial_top(body_qd[b]), lin_c, area_c, air_density
        )
    wp.atomic_add(body_f, b, wp.spatial_vector(w=force_w, v=disturbance_torque[n]))


@wp.kernel
def _add_scaled_usd_drag(
    bodies: wp.array(dtype=wp.int32),
    airframe_drag_scale: wp.array(dtype=float),
    linear_drag: wp.vec3,
    drag_area: wp.vec3,
    air_density: float,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    """Apply ``(scale - 1)`` airframe drag delta to a declared ``NexusDragAPI`` rigid body."""
    n = wp.tid()
    ds = airframe_drag_scale[n] - 1.0
    if ds == 0.0:
        return
    b = bodies[n]
    f_w = ds * _body_drag_world(
        wp.transform_get_rotation(body_q[b]), wp.spatial_top(body_qd[b]), linear_drag, drag_area, air_density
    )
    wp.atomic_add(body_f, b, wp.spatial_vector(w=f_w, v=wp.vec3(0.0, 0.0, 0.0)))


def _usd_drag_terms_from_chain(chain: RotorPropulsion) -> tuple[tuple[wp.array, wp.vec3, wp.vec3, float], ...]:
    """Build scaled-drag kernel inputs reusing ``RotorPropulsion``'s resolved per-environment body indices."""
    # Reuse AirframeDrag._bodies so scaling targets the exact rigid bodies RotorPropulsion steps.
    return tuple(
        (
            drag._bodies,
            wp.vec3(*(float(x) for x in drag.linear_drag)),
            wp.vec3(*(float(x) for x in drag.drag_area)),
            float(drag.air_density),
        )
        for drag in chain.drags
    )


def _validate_obs_dropout(prob: float, dist_scale: float) -> float:
    """Check observation dropout probability and its combined disturbance-scaled bound."""
    if (
        isinstance(prob, bool)
        or not isinstance(prob, (int, float))
        or not math.isfinite(prob)
        or not (0.0 <= float(prob) < 1.0)
    ):
        raise ValueError(f"obs_dropout_prob must lie in [0, 1), got {prob!r}")
    eff = float(prob) * float(dist_scale)
    if not math.isfinite(eff) or eff < 0.0 or eff >= 1.0:
        raise ValueError(
            f"obs_dropout_prob * disturbance_scale must lie in [0, 1), got {prob!r} * {dist_scale!r} = {eff!r}"
        )
    return eff


@configclass
class GoToEnvCfg(QuadcopterNewtonEnvCfg):
    """Generic GoTo task cfg, vehicle-agnostic. A concrete vehicle config, ``config/<vehicle>.py``, fills in
    ``robot`` + ``base_body`` + ``thrust_sign`` and registers the task. The trained-policy obs carries the last
    action, ``POLICY_OBS_DIM=16``, to observe the motors' lag behind it, and the MuJoCo-Warp constraint caps are
    larger, since ground contacts early in training overflow the stock 40/20.
    """

    prev_action_obs: bool = True  # append the last action to the obs, to observe the motors' lag
    njmax: int = 150  # MuJoCo-Warp per-world constraint cap; the stock 40 overflows on crashes early in training
    nconmax: int = 60  # matches the standalone deploy's njmax/nconmax

    def __post_init__(self):
        super().__post_init__()  # Newton MJWarp + kitless hygiene + CTBR params
        self.observation_space = POLICY_OBS_DIM if self.prev_action_obs else OBS_DIM
        priv = self.domain_randomization.privileged_extra_dim()
        self.state_space = int(self.observation_space) + priv if priv else 0
        self.sim.physics.solver_cfg.njmax = self.njmax
        self.sim.physics.solver_cfg.nconmax = self.nconmax


class GoToEnv(QuadcopterNewtonEnv):
    """The GoTo task on the articulated vehicle: CTBR action → inner rate loop → ``B⁻¹`` → each rotor's command →
    the rotor chain, before each solver step. Reuses the base env's CTBR params, obs including the last action,
    reward, NaN-robustness and start-state randomization. The env reads the rotors and each one's values, its
    channel, ct, cd, its ESC's duty map and its motor's constants, from the vehicle's USD file, so it carries no
    per-vehicle constants.
    """

    def __init__(self, cfg, render_mode=None, **kwargs):
        cfg.observation_space = POLICY_OBS_DIM if cfg.prev_action_obs else OBS_DIM
        super().__init__(cfg, render_mode, **kwargs)
        usd_path = self._robot.cfg.spawn.usd_path or cfg.scene.robot.spawn.usd_path
        pm = self.sim.backend_manager
        self._backend = pm.backend
        model = self._backend.model
        self._chain = RotorPropulsion(model, usd_path)
        declared = self._chain.rotors
        if self._chain.num_envs != self.num_envs:
            raise ValueError(f"the model holds {self._chain.num_envs} copies of the vehicle for {self.num_envs} envs")
        self._nr = self._chain.num_rotors
        if [rotor.channel for rotor in declared] != list(range(self._nr)):
            raise ValueError(
                f"GoToEnv expects consecutive rotor channels 0..{self._nr - 1}, got {[r.channel for r in declared]}"
            )
        # Each rotor's thrust = kf·Ω², with Ω in rad/s, and its command line, the command that holds a speed
        self._kf = wp.array(self._chain.kf.astype(np.float32), dtype=float, device=self.device)
        self._lines = wp.array(self._chain.command_lines.astype(np.float32), dtype=wp.vec3, device=self.device)
        # The mixer's B⁻¹, from the first env's rest-pose rotor geometry, through the one allocation builder the
        # deploy mixer builds from.
        body_q = self._backend.state_0.body_q.numpy()
        base, bodies = int(self._chain.rotor_bases[0, 0]), self._chain.rotor_bodies[0]
        kappa = np.array([rotor.propeller["cd"] for rotor in declared])
        _B, B_inv, _spins = build_allocation(body_q[:, :3], body_q[:, 3:7], base, bodies, kappa)
        self._B_inv = wp.array(B_inv.astype(np.float32), dtype=float, device=self.device)
        n = self.num_envs
        # The action the callback holds over a policy step, a persistent buffer the mixer reads through a view.
        self._held_action = torch.zeros((n, 4), device=self.device)
        self._held_action_wp = wp.from_torch(self._held_action, dtype=wp.vec4)
        self._dr = cfg.domain_randomization
        self._dr_enabled, self._privileged_critic = bool(self._dr.enabled), bool(self._dr.privileged_critic)
        self._extended_critic = bool(self._dr.has_extended_dynamics())
        self._delay_steps = int(cfg.action_delay_steps)
        if self._delay_steps < 0:
            raise ValueError(f"action_delay_steps must be non-negative, got {cfg.action_delay_steps!r}")
        self._extra_delay = int(self._dr.max_action_delay_steps) if self._dr_enabled else 0
        self._max_total_delay = self._delay_steps + self._extra_delay if self._extra_delay > 0 else 0
        self._ring_len = self._max_total_delay + 1 if self._extra_delay > 0 else 0
        self._action_ring = torch.zeros((n, self._ring_len, 4), device=self.device) if self._ring_len else None
        self._ring_ptr = torch.zeros(n, dtype=torch.long, device=self.device) if self._ring_len else None
        self._env_delay = torch.zeros(n, dtype=torch.long, device=self.device) if self._ring_len else None
        self._env_indices = torch.arange(n, dtype=torch.long, device=self.device) if self._ring_len else None
        use_q = self._ring_len == 0 and self._delay_steps > 0
        self._action_queue = torch.zeros((self._delay_steps, n, 4), device=self.device) if use_q else None
        self._wind_force = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self._wind_force_wp = wp.from_torch(self._wind_force, dtype=wp.vec3)
        self._disturbance_torque = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self._disturbance_torque_wp = wp.from_torch(self._disturbance_torque, dtype=wp.vec3)
        self._mass_scale = torch.ones((n, 1), dtype=torch.float32, device=self.device)
        self._inertia_scale = torch.ones((n, 1), dtype=torch.float32, device=self.device)
        self._airframe_drag_scale = torch.ones(n, dtype=torch.float32, device=self.device)
        self._airframe_drag_scale_wp = wp.from_torch(self._airframe_drag_scale, dtype=wp.float32)
        self._nominal_body_mass = self._robot.data.body_mass.torch.clone()
        self._nominal_body_inertia = self._robot.data.body_inertia.torch.reshape(n, -1, 9).clone()
        self._usd_drag_terms = _usd_drag_terms_from_chain(self._chain) if self._dr_enabled else ()
        self._cfg_linear_drag = wp.vec3(*(float(x) for x in self._dr.airframe_linear_drag))
        self._cfg_drag_area = wp.vec3(*(float(x) for x in self._dr.airframe_drag_area))
        self._env_disturbance_scale = torch.full(
            (n,), self._curriculum.disturbance_scale, dtype=torch.float32, device=self.device
        )
        init_drop_p = (
            _validate_obs_dropout(self._dr.obs_dropout_prob, self._curriculum.disturbance_scale)
            if self._dr_enabled
            else 0.0
        )
        self._env_obs_dropout_prob = torch.full((n,), init_drop_p, dtype=torch.float32, device=self.device)
        self._any_obs_dropout = init_drop_p > 0.0
        self._obs_hold = torch.zeros((n, OBS_DIM), dtype=torch.float32, device=self.device)
        self._obs_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._last_obs_drop = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._scale_views = tuple(wp.to_torch(b) for b in (self._chain.thrust_scale, self._chain.drag_scale, self._chain.torque_scale))  # fmt: skip
        self._quat = wp.zeros(n, dtype=wp.quat, device=self.device)
        self._omega_w = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self._cmd = wp.zeros((n, self._nr), dtype=float, device=self.device)  # each rotor's command, mixer → chain
        pm.register_state_force_callback(self._step_rotors)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._episode_steps += 1
        self._prev_actions.copy_(self._actions)
        self._actions = actions.clone().clamp(-1.0, 1.0)
        if self._action_ring is not None:
            self._action_ring[self._env_indices, self._ring_ptr] = self._actions
            read_idx = torch.remainder(self._ring_ptr - self._env_delay, self._ring_len)
            self._held_action.copy_(self._action_ring[self._env_indices, read_idx])
            self._ring_ptr = torch.remainder(self._ring_ptr + 1, self._ring_len)
        elif self._action_queue is None:
            self._held_action.copy_(self._actions)
        else:
            self._held_action.copy_(self._action_queue[0])
            if self._delay_steps > 1:
                self._action_queue[:-1].copy_(self._action_queue[1:].clone())
            self._action_queue[-1].copy_(self._actions)

    def _apply_action(self) -> None:
        """Nothing: the rotors lift the vehicle, through :meth:`_step_rotors` before each solver step."""

    def _step_rotors(self, state) -> None:
        """Before each solver substep, run the CTBR mixer, rotor propulsion chain, and optional disturbances."""
        control = self._backend.control
        n = self.num_envs
        wp.launch(
            _airframe_attitude,
            dim=n,
            inputs=(state.body_q, state.body_qd, self._chain.bases),
            outputs=(self._quat, self._omega_w),
        )
        wp.launch(
            ctbr_to_cmd_batched,
            dim=n,
            inputs=(
                self._held_action_wp,
                self._ctbr_params,
                self._quat,
                self._omega_w,
                self._B_inv,
                self._kf,
                self._lines,
                self._nr,
            ),
            outputs=(self._cmd,),
        )
        self._chain.step(state, control, self._cmd, self._backend.solver_dt)
        if self._dr_enabled:
            wp.launch(
                _add_disturbance_wrench,
                dim=n,
                inputs=(
                    self._chain.bases,
                    self._wind_force_wp,
                    self._disturbance_torque_wp,
                    self._airframe_drag_scale_wp,
                    self._cfg_linear_drag,
                    self._cfg_drag_area,
                    self._chain.air_density,
                    state.body_q,
                    state.body_qd,
                ),
                outputs=(state.body_f,),
            )
            for bodies_wp, lin_v, area_v, rho in self._usd_drag_terms:
                wp.launch(
                    _add_scaled_usd_drag,
                    dim=n,
                    inputs=(
                        bodies_wp,
                        self._airframe_drag_scale_wp,
                        lin_v,
                        area_v,
                        rho,
                        state.body_q,
                        state.body_qd,
                    ),
                    outputs=(state.body_f,),
                )

    def _get_observations(self) -> dict:
        d = self._robot.data
        clean = observation_from_state(
            d.root_pos_w.torch,
            d.root_quat_w.torch,
            d.root_lin_vel_w.torch,
            d.root_ang_vel_w.torch,
            self._desired_pos_w,
            prev_action=self._actions if self.cfg.prev_action_obs else None,
        )
        dr = self._dr
        dist = self._env_disturbance_scale.unsqueeze(-1)
        noise = (
            (0, 3, dr.obs_vel_noise_std),
            (3, 6, dr.obs_ang_vel_noise_std),
            (6, 9, dr.obs_gravity_noise_std),
            (9, 12, dr.obs_pos_noise_std),
        )
        has_noise = any(std > 0.0 for _, _, std in noise)
        has_drop = self._any_obs_dropout
        if self._dr_enabled and (has_noise or has_drop):
            policy = clean.clone()
            for lo, hi, std in noise:
                if std > 0.0:
                    policy[:, lo:hi].add_(torch.randn_like(policy[:, lo:hi]) * (std * dist))
            if dr.obs_gravity_noise_std > 0.0:
                g_norm = policy[:, 6:9].norm(dim=-1, keepdim=True).clamp_min(1e-6)
                policy[:, 6:9] = policy[:, 6:9] / g_norm
            if has_drop:
                drop = (torch.rand(self.num_envs, device=self.device) < self._env_obs_dropout_prob) & self._obs_valid
                self._last_obs_drop.copy_(drop)
                policy[:, :OBS_DIM] = torch.where(drop.unsqueeze(-1), self._obs_hold, policy[:, :OBS_DIM])
                self._obs_hold.copy_(torch.where(drop.unsqueeze(-1), self._obs_hold, policy[:, :OBS_DIM]))
                self._obs_valid.fill_(True)
            else:
                self._last_obs_drop.fill_(False)
        else:
            self._last_obs_drop.fill_(False)
            policy = clean
        if not self._privileged_critic:
            return {"policy": policy}
        delay = (
            (self._env_delay.float() / float(self._max_total_delay)).unsqueeze(-1)
            if self._env_delay is not None
            else torch.full((self.num_envs, 1), float(self._delay_steps > 0), device=self.device)
        )
        scales = [t.mean(dim=1, keepdim=True) for t in self._scale_views]
        parts = [clean, *scales, self._wind_force, delay]
        if self._extended_critic:
            parts.extend(
                [
                    self._mass_scale,
                    self._inertia_scale,
                    self._airframe_drag_scale.unsqueeze(-1),
                    self._disturbance_torque,
                ]
            )
        return {"policy": policy, "critic": torch.cat(parts, dim=-1)}

    def _reset_idx(self, env_ids) -> None:
        ids = wp.to_torch(self._robot._ALL_INDICES) if env_ids is None else env_ids
        idx = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if self._dr_enabled and idx.numel() > 0:
            self._dr.check()
            if self._curriculum.enabled:
                self._curriculum.cfg.check()
            max_dist = self._curriculum.cfg.disturbance_scale_range[1] if self._curriculum.enabled else 1.0
            _validate_obs_dropout(self._dr.obs_dropout_prob, max(self._curriculum.disturbance_scale, max_dist))
        super()._reset_idx(env_ids)  # base: stock reset, rotors at rest, + start-state randomization
        self._held_action[idx] = 0.0
        self._obs_valid[idx] = False
        self._obs_hold[idx] = 0.0
        self._last_obs_drop[idx] = False
        if self._action_ring is not None:
            self._action_ring[idx] = 0.0
            self._ring_ptr[idx] = 0
        elif self._action_queue is not None:
            self._action_queue[:, idx] = 0.0
        self._chain.on_reset(env_ids)
        if self._dr_enabled and idx.numel() > 0:
            m, dr = int(idx.numel()), self._dr
            dist_scale = self._curriculum.disturbance_scale
            self._env_disturbance_scale[idx] = dist_scale
            self._env_obs_dropout_prob[idx] = _validate_obs_dropout(dr.obs_dropout_prob, dist_scale)
            self._any_obs_dropout = bool((self._env_obs_dropout_prob > 0.0).any())
            t_s, d_s, m_s = (
                torch.empty(m, device=self.device).uniform_(*r)
                for r in (dr.thrust_scale_range, dr.drag_scale_range, dr.motor_scale_range)
            )
            self._chain.set_env_scales(idx, thrust_scale=t_s, drag_scale=d_s, torque_scale=m_s)
            if tuple(dr.mass_scale_range) != (1.0, 1.0):
                ms = torch.empty(m, device=self.device).uniform_(*dr.mass_scale_range)
                self._mass_scale[idx, 0] = ms
                self._robot.set_masses_index(
                    masses=self._nominal_body_mass[idx] * ms.unsqueeze(-1), env_ids=idx.to(torch.int32)
                )
            elif bool((self._mass_scale[idx, 0] != 1.0).any()):
                dirty = idx[self._mass_scale[idx, 0] != 1.0]
                self._mass_scale[dirty, 0] = 1.0
                self._robot.set_masses_index(masses=self._nominal_body_mass[dirty], env_ids=dirty.to(torch.int32))
            if tuple(dr.inertia_scale_range) != (1.0, 1.0):
                ins = torch.empty(m, device=self.device).uniform_(*dr.inertia_scale_range)
                self._inertia_scale[idx, 0] = ins
                base_inertias = self._nominal_body_inertia[idx][:, self._body_id] * ins.view(m, 1, 1)
                self._robot.set_inertias_index(
                    inertias=base_inertias, body_ids=self._body_id, env_ids=idx.to(torch.int32)
                )
            elif bool((self._inertia_scale[idx, 0] != 1.0).any()):
                dirty = idx[self._inertia_scale[idx, 0] != 1.0]
                self._inertia_scale[dirty, 0] = 1.0
                self._robot.set_inertias_index(
                    inertias=self._nominal_body_inertia[dirty][:, self._body_id],
                    body_ids=self._body_id,
                    env_ids=dirty.to(torch.int32),
                )
            if tuple(dr.airframe_drag_scale_range) != (1.0, 1.0):
                self._airframe_drag_scale[idx] = torch.empty(m, device=self.device).uniform_(
                    *dr.airframe_drag_scale_range
                )
            else:
                self._airframe_drag_scale[idx] = 1.0
            w_lo, w_hi = dr.wind_force_range[0] * dist_scale, dr.wind_force_range[1] * dist_scale
            self._wind_force[idx, :2] = torch.empty((m, 2), device=self.device).uniform_(w_lo, w_hi)
            wz_lo, wz_hi = dr.wind_z_force_range[0] * dist_scale, dr.wind_z_force_range[1] * dist_scale
            self._wind_force[idx, 2] = torch.empty(m, device=self.device).uniform_(wz_lo, wz_hi)
            dt_lo, dt_hi = dr.disturbance_torque_range[0] * dist_scale, dr.disturbance_torque_range[1] * dist_scale
            self._disturbance_torque[idx] = torch.empty((m, 3), device=self.device).uniform_(dt_lo, dt_hi)
            if self._env_delay is not None:
                self._env_delay[idx] = self._delay_steps + torch.randint(0, self._extra_delay + 1, (m,), device=self.device)  # fmt: skip


__all__ = ["CurriculumCfg", "CurriculumManager", "DomainRandomizationCfg", "GoToEnv", "GoToEnvCfg"]
