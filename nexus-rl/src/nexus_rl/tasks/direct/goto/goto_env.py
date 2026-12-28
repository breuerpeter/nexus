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

import numpy as np
import torch
import warp as wp
from isaaclab.utils.configclass import configclass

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
    PRIVILEGED_OBS_EXTRA_DIM,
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


@wp.kernel
def _add_wind_wrench(
    bases: wp.array(dtype=wp.int32),  # (N,) each env's airframe body
    wind_force: wp.array(dtype=wp.vec3),  # (N,) constant per-episode world-frame wind force [N]
    body_f: wp.array(dtype=wp.spatial_vector),  # world per-body wrench: force top, torque bottom
):
    """Add each environment's constant world-frame wind force to its airframe body wrench."""
    n = wp.tid()
    wp.atomic_add(body_f, bases[n], wp.spatial_vector(w=wind_force[n], v=wp.vec3(0.0, 0.0, 0.0)))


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
        self.state_space = (
            self.observation_space + PRIVILEGED_OBS_EXTRA_DIM if self.domain_randomization.privileged_critic else 0
        )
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
        self._scale_views = tuple(wp.to_torch(b) for b in (self._chain.thrust_scale, self._chain.drag_scale, self._chain.torque_scale))  # fmt: skip
        self._quat = wp.zeros(n, dtype=wp.quat, device=self.device)
        self._omega_w = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self._cmd = wp.zeros((n, self._nr), dtype=float, device=self.device)  # each rotor's command, mixer → chain
        pm.register_state_force_callback(self._step_rotors)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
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
        """Before each solver substep, as a run steps them: the CTBR mixer, from the held action and each
        airframe's body rate, then the rotor chain, from the mixer's commands.
        """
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
            wp.launch(_add_wind_wrench, dim=n, inputs=(self._chain.bases, self._wind_force_wp), outputs=(state.body_f,))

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
        noise = ((0, 3, dr.obs_vel_noise_std), (3, 6, dr.obs_ang_vel_noise_std), (9, 12, dr.obs_pos_noise_std))
        if self._dr_enabled and any(std > 0.0 for _, _, std in noise):
            policy = clean.clone()
            for lo, hi, std in noise:
                if std > 0.0:
                    policy[:, lo:hi].add_(torch.randn_like(policy[:, lo:hi]) * std)
        else:
            policy = clean
        if not self._privileged_critic:
            return {"policy": policy}
        delay = (
            (self._env_delay.float() / float(self._max_total_delay)).unsqueeze(-1)
            if self._env_delay is not None
            else torch.full((self.num_envs, 1), float(self._delay_steps > 0), device=self.device)
        )
        scales = [t.mean(dim=1, keepdim=True) for t in self._scale_views]
        return {"policy": policy, "critic": torch.cat([clean, *scales, self._wind_force, delay], dim=-1)}

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)  # base: stock reset, rotors at rest, + start-state randomization
        idx: torch.Tensor | None = None
        if self._action_ring is not None or self._action_queue is not None or self._dr_enabled:
            ids = wp.to_torch(self._robot._ALL_INDICES) if env_ids is None else env_ids
            idx = torch.as_tensor(ids, dtype=torch.long, device=self.device)
            if self._action_ring is not None:
                self._action_ring[idx] = 0.0
                self._ring_ptr[idx] = 0
            elif self._action_queue is not None:
                self._action_queue[:, idx] = 0.0
        self._chain.on_reset(env_ids)
        if self._dr_enabled and idx is not None and idx.numel() > 0:
            m, dr = int(idx.numel()), self._dr
            t_s, d_s, m_s = (
                torch.empty(m, device=self.device).uniform_(*r)
                for r in (dr.thrust_scale_range, dr.drag_scale_range, dr.motor_scale_range)
            )
            self._chain.set_env_scales(idx, thrust_scale=t_s, drag_scale=d_s, torque_scale=m_s)
            self._wind_force[idx, :2] = torch.empty((m, 2), device=self.device).uniform_(*dr.wind_force_range)
            self._wind_force[idx, 2] = 0.0
            if self._env_delay is not None:
                self._env_delay[idx] = self._delay_steps + torch.randint(0, self._extra_delay + 1, (m,), device=self.device)  # fmt: skip


__all__ = ["DomainRandomizationCfg", "GoToEnv", "GoToEnvCfg"]
