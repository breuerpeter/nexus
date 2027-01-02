"""Reusable Newton-backend base for multirotor Direct RL tasks: the shared scaffolding the registered GoTo task,
``goto_env.GoToEnv``, inherits. Subclasses ``isaaclab.envs.DirectRLEnv`` directly on Isaac Lab 3.1 so the
multirotor RL task trains kitless on standalone Newton, with no Isaac Sim and no PhysX.

This base carries the Newton MJWarp physics setup, scene/terrain setup, Collective Thrust and Body Rates (CTBR)
params, hover reward/success tracking, NaN/reset robustness, and start-state randomization; ``GoToEnv`` supplies
the **actuation**, ``_pre_physics_step`` and ``_apply_action``. It's **vehicle-agnostic**: the robot and frame,
``cfg.scene.robot`` / ``base_body`` / ``thrust_sign``, come from the cfg, set by a concrete vehicle config,
``config/<vehicle>.py``.
"""

from __future__ import annotations

import math
from dataclasses import MISSING, dataclass

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
import warp as wp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialBaseCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from nexus_rl.action_adapters import ActionModeCfg
from nexus_rl.curriculum import CurriculumCfg, CurriculumManager
from nexus_uav.examples._lib import CtbrParams  # CTBR params struct for the subclass's mixer
from nexus_uav.examples._lib.observation import (  # shared single source for train+deploy
    OBS_DIM,
    observation_from_state,  # shared obs-from-state, the single source
)

PHYSICS_DT = 0.004  # [s] one physics step, one solver step: the core's tick
DECIMATION = 5  # physics steps per policy step: the policy acts at 50 Hz, as the deploy controller does
PRIVILEGED_OBS_EXTRA_DIM = 7  # thrust, drag, motor scale means (3) + wind force xyz (3) + normalized delay (1)
EXTENDED_PRIVILEGED_OBS_EXTRA_DIM = 6  # mass, inertia, airframe drag scales (3) + disturbance torque xyz (3)


def _check_range(name: str, bounds: tuple[float, float], *, positive: bool) -> None:
    """Check a ``(low, high)`` randomization range."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) pair, got {bounds!r}")
    lo, hi = bounds
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (lo, hi)):
        raise ValueError(f"{name} bounds must be finite numbers, got {bounds!r}")
    if (positive and lo <= 0.0) or lo > hi:
        raise ValueError(f"{name} must satisfy {'0 < ' if positive else ''}low <= high, got {bounds!r}")


def _check_nonneg_vec3(name: str, vec: tuple[float, float, float]) -> None:
    """Check a 3-element finite non-negative vector."""
    if not isinstance(vec, (tuple, list)) or len(vec) != 3:
        raise ValueError(f"{name} must be a 3-element vector, got {vec!r}")
    for v in vec:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"{name} entries must be finite and non-negative, got {vec!r}")


@dataclass(frozen=True)
class _FrozenDomainRandomizationCfg:
    """Immutable runtime snapshot of :class:`DomainRandomizationCfg` captured at environment construction."""

    enabled: bool
    thrust_scale_range: tuple[float, float]
    drag_scale_range: tuple[float, float]
    motor_scale_range: tuple[float, float]
    mass_scale_range: tuple[float, float]
    inertia_scale_range: tuple[float, float]
    airframe_drag_scale_range: tuple[float, float]
    airframe_linear_drag: tuple[float, float, float]
    airframe_drag_area: tuple[float, float, float]
    wind_force_range: tuple[float, float]
    wind_z_force_range: tuple[float, float]
    disturbance_torque_range: tuple[float, float]
    obs_pos_noise_std: float
    obs_vel_noise_std: float
    obs_ang_vel_noise_std: float
    obs_gravity_noise_std: float
    obs_dropout_prob: float
    max_action_delay_steps: int
    privileged_critic: bool

    def has_extended_dynamics(self) -> bool:
        """Whether active randomization uses mass, inertia, airframe drag, or disturbance torque."""
        return self.enabled and (
            self.mass_scale_range != (1.0, 1.0)
            or self.inertia_scale_range != (1.0, 1.0)
            or self.airframe_drag_scale_range != (1.0, 1.0)
            or self.disturbance_torque_range != (0.0, 0.0)
        )


@configclass
class DomainRandomizationCfg:
    """Per-episode domain randomization and asymmetric critic settings for multirotor tasks."""

    enabled: bool = False
    thrust_scale_range: tuple[float, float] = (0.85, 1.15)
    drag_scale_range: tuple[float, float] = (0.85, 1.15)
    motor_scale_range: tuple[float, float] = (0.90, 1.10)
    mass_scale_range: tuple[float, float] = (1.0, 1.0)
    inertia_scale_range: tuple[float, float] = (1.0, 1.0)
    airframe_drag_scale_range: tuple[float, float] = (1.0, 1.0)
    airframe_linear_drag: tuple[float, float, float] = (0.0, 0.0, 0.0)
    airframe_drag_area: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_force_range: tuple[float, float] = (-0.5, 0.5)
    wind_z_force_range: tuple[float, float] = (0.0, 0.0)
    disturbance_torque_range: tuple[float, float] = (0.0, 0.0)
    obs_pos_noise_std: float = 0.0
    obs_vel_noise_std: float = 0.0
    obs_ang_vel_noise_std: float = 0.0
    obs_gravity_noise_std: float = 0.0
    obs_dropout_prob: float = 0.0
    max_action_delay_steps: int = 0
    privileged_critic: bool = False

    def __post_init__(self) -> None:
        self.check()

    def has_extended_dynamics(self) -> bool:
        """Whether active randomization uses mass, inertia, airframe drag, or disturbance torque."""
        return self.enabled and (
            tuple(self.mass_scale_range) != (1.0, 1.0)
            or tuple(self.inertia_scale_range) != (1.0, 1.0)
            or tuple(self.airframe_drag_scale_range) != (1.0, 1.0)
            or tuple(self.disturbance_torque_range) != (0.0, 0.0)
        )

    def privileged_extra_dim(self) -> int:
        """Number of privileged scalars appended to the critic observation."""
        if not self.privileged_critic:
            return 0
        extra = EXTENDED_PRIVILEGED_OBS_EXTRA_DIM if self.has_extended_dynamics() else 0
        return PRIVILEGED_OBS_EXTRA_DIM + extra

    def check(self) -> None:
        """Check all randomization ranges, noise standard deviations, dropout, and delay bounds."""
        for k in (
            "thrust_scale_range",
            "drag_scale_range",
            "motor_scale_range",
            "mass_scale_range",
            "inertia_scale_range",
            "airframe_drag_scale_range",
        ):
            _check_range(k, getattr(self, k), positive=True)
        for k in ("wind_force_range", "wind_z_force_range", "disturbance_torque_range"):
            _check_range(k, getattr(self, k), positive=False)
        _check_nonneg_vec3("airframe_linear_drag", self.airframe_linear_drag)
        _check_nonneg_vec3("airframe_drag_area", self.airframe_drag_area)
        for k in ("obs_pos_noise_std", "obs_vel_noise_std", "obs_ang_vel_noise_std", "obs_gravity_noise_std"):
            v = getattr(self, k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{k} must be finite and non-negative, got {v!r}")
        p = self.obs_dropout_prob
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not (math.isfinite(p) and 0.0 <= p < 1.0):
            raise ValueError(f"obs_dropout_prob must be in [0.0, 1.0), got {p!r}")
        d = self.max_action_delay_steps
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"max_action_delay_steps must be a non-negative integer, got {d!r}")

    def freeze(self) -> _FrozenDomainRandomizationCfg:
        """Check bounds and return an immutable snapshot for runtime use."""
        self.check()

        def _p(pair: tuple[float, float]) -> tuple[float, float]:
            return (float(pair[0]), float(pair[1]))

        def _v3(vec: tuple[float, float, float]) -> tuple[float, float, float]:
            return (float(vec[0]), float(vec[1]), float(vec[2]))

        return _FrozenDomainRandomizationCfg(
            enabled=bool(self.enabled),
            thrust_scale_range=_p(self.thrust_scale_range),
            drag_scale_range=_p(self.drag_scale_range),
            motor_scale_range=_p(self.motor_scale_range),
            mass_scale_range=_p(self.mass_scale_range),
            inertia_scale_range=_p(self.inertia_scale_range),
            airframe_drag_scale_range=_p(self.airframe_drag_scale_range),
            airframe_linear_drag=_v3(self.airframe_linear_drag),
            airframe_drag_area=_v3(self.airframe_drag_area),
            wind_force_range=_p(self.wind_force_range),
            wind_z_force_range=_p(self.wind_z_force_range),
            disturbance_torque_range=_p(self.disturbance_torque_range),
            obs_pos_noise_std=float(self.obs_pos_noise_std),
            obs_vel_noise_std=float(self.obs_vel_noise_std),
            obs_ang_vel_noise_std=float(self.obs_ang_vel_noise_std),
            obs_gravity_noise_std=float(self.obs_gravity_noise_std),
            obs_dropout_prob=float(self.obs_dropout_prob),
            max_action_delay_steps=int(self.max_action_delay_steps),
            privileged_critic=bool(self.privileged_critic),
        )


@configclass
class QuadcopterSceneCfg(InteractiveSceneCfg):
    """Scene assets constructed and cloned together by ``InteractiveScene``."""

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=RigidBodyMaterialBaseCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = MISSING
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class QuadcopterNewtonEnvCfg(DirectRLEnvCfg):
    """Multirotor cfg on the Newton MJWarp backend, configured for kitless training."""

    # env
    episode_length_s: float = 10.0
    decimation: int = DECIMATION
    action_space: int = 4
    observation_space: int = OBS_DIM
    state_space: int = 0
    ui_window_class_type: type | str | None = None

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=DECIMATION,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=40,
                nconmax=20,
                cone="pyramidal",
                integrator="implicitfast",
                impratio=1,
            ),
            num_substeps=1,
        ),
        physics_material=RigidBodyMaterialBaseCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    # scene
    scene: QuadcopterSceneCfg = QuadcopterSceneCfg(num_envs=4096, env_spacing=2.5)

    # CTBR action interface: collective thrust + body rates tracked by an inner proportional rate loop.
    thrust_to_weight: float = 1.9
    omega_max: float = 6.0  # max commanded body rate, rad/s
    rate_gain: float = 3.0  # inner rate-loop bandwidth, 1/s
    gyro_ff: bool = False  # ω×(Iω) gyroscopic feedforward, opt-in
    action_delay_steps: int = 0  # policy-step command transport lag (0 preserves zero-delay baseline)

    # reward scales and hover success criteria
    lin_vel_reward_scale: float = -0.05
    ang_vel_reward_scale: float = -0.01
    distance_to_goal_reward_scale: float = 15.0
    # Optional action and yaw regularization (0.0 preserves the Astro Max baseline unchanged).
    action_rate_reward_scale: float = 0.0
    rate_action_reward_scale: float = 0.0
    yaw_rate_reward_scale: float = 0.0
    success_distance_threshold: float = 0.5  # [m]
    success_step_ratio: float = 0.25

    # Start-state randomization, the reliability fix; see _reset_idx. Modest magnitudes; the z jitter
    # stays well over the z<0.1 ground-death band.
    init_randomize: bool = True
    init_pos_xy: float = 0.5  # m, ± around the default start
    init_pos_z: float = 0.3  # m, ± around the default height
    init_lin_vel: float = 0.5  # m/s, ± per world axis
    init_ang_vel: float = 0.5  # rad/s, ± per body axis

    # Per-episode physics and observation randomization plus optional asymmetric critic observations.
    domain_randomization: DomainRandomizationCfg = DomainRandomizationCfg()
    # Optional success-driven difficulty curriculum and selectable policy-to-rotor action interface.
    curriculum: CurriculumCfg = CurriculumCfg()
    action_mode: ActionModeCfg = ActionModeCfg()

    # Vehicle frame: supplied by the concrete vehicle config, config/<vehicle>.py, together with
    # scene.robot; the env reads the thrust map from its Universal Scene Description (USD) file.
    base_body: str = MISSING  # base link the lumped thrust+moment applies to
    # which body-z is "up" toward the rotors: +z for Forward Left Up (FLU), -z for Forward Right Down (FRD)
    thrust_sign: float = MISSING

    def __post_init__(self):  # configclass runs this after field init
        self.domain_randomization.check()
        self.curriculum.check()
        self.action_mode.check()
        if (
            self.domain_randomization.enabled
            and self.curriculum.enabled
            and self.domain_randomization.obs_dropout_prob * self.curriculum.disturbance_scale_range[1] >= 1.0
        ):
            raise ValueError("obs_dropout_prob * curriculum.disturbance_scale_range[1] must be < 1.0")
        priv = self.domain_randomization.privileged_extra_dim()
        self.state_space = int(self.observation_space) + priv if priv else 0
        self.sim.render_interval = self.decimation
        self.sim.visualizer_cfgs = []  # headless: nothing for initialize_visualizers() to resolve


class QuadcopterNewtonEnv(DirectRLEnv):
    """Multirotor env on standalone Newton. Vehicle-agnostic: the base link and thrust sign come from the cfg,
    ``base_body`` / ``thrust_sign``, and the robot from ``cfg.scene.robot``, so a new vehicle is a new config, not
    a new env class.
    """

    cfg: QuadcopterNewtonEnvCfg

    def __init__(self, cfg: QuadcopterNewtonEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.domain_randomization.check()
        cfg.curriculum.check()
        self._action_mode = cfg.action_mode.freeze()
        if isinstance(cfg.action_space, bool) or not isinstance(cfg.action_space, int) or cfg.action_space < 1:
            raise ValueError(f"action_space must be an integer >= 1, got {cfg.action_space!r}")
        if (
            cfg.domain_randomization.enabled
            and cfg.curriculum.enabled
            and cfg.domain_randomization.obs_dropout_prob * cfg.curriculum.disturbance_scale_range[1] >= 1.0
        ):
            raise ValueError("obs_dropout_prob * curriculum.disturbance_scale_range[1] must be < 1.0")
        priv = cfg.domain_randomization.privileged_extra_dim()
        cfg.state_space = int(cfg.observation_space) + priv if priv else 0
        super().__init__(cfg, render_mode, **kwargs)
        self._curriculum = CurriculumManager(cfg.curriculum)
        self._episode_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Unbiased per-generation cohort tracking: pre-reserves lowest-count envs across the full pool independently of reset order.
        self._cohort_target = min(self.num_envs, self._curriculum.cfg.min_episodes) if self._curriculum.enabled else 0
        self._cohort_reserved = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._in_cohort = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cohort_done_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cohort_completed_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._cohort_done = 0
        self._cohort_success = 0
        if self._cohort_target > 0:
            self._reserve_cohort()
        self._robot = self.scene["robot"]
        self._terrain = self.scene.terrain
        n, dev = self.num_envs, self.device
        n_actions = gym.spaces.flatdim(self.single_action_space)
        self._actions = torch.zeros((n, n_actions), device=dev)
        self._prev_actions = torch.zeros((n, n_actions), device=dev)
        self._desired_pos_w = torch.zeros((n, 3), device=dev)  # goal
        self._success_step_count = torch.zeros(n, dtype=torch.int64, device=dev)
        reward_keys = ["lin_vel", "ang_vel", "distance_to_goal"]
        if self.cfg.action_rate_reward_scale != 0.0:
            reward_keys.append("action_rate")
        if self.cfg.rate_action_reward_scale != 0.0 and self._action_mode.mode == "ctbr":
            reward_keys.append("rate_action")
        if self.cfg.yaw_rate_reward_scale != 0.0:
            reward_keys.append("yaw_rate")
        self._episode_sums = {name: torch.zeros(n, device=dev) for name in reward_keys}
        self._body_id = self._robot.find_bodies(self.cfg.base_body)[0]
        self._robot_mass = self._robot.data.body_mass.torch[0].sum()
        self._gravity_magnitude = torch.linalg.vector_norm(torch.tensor(self.sim.cfg.gravity, device=dev))
        self._robot_weight = float(self._robot_mass * self._gravity_magnitude)
        # Base-body principal inertia, the diag of the 3x3, for the CTBR inner rate loop, torque = I*accel.
        # Reading it from the model makes the rate-loop gain inertia-independent, so it transfers across airframes.
        inertia = self._robot.data.body_inertia.torch[0, self._body_id].reshape(-1, 9)[0]
        self._body_inertia_diag = inertia[[0, 4, 8]].to(self.device).view(1, 3)
        # CTBR params for the subclass's mixer, ctbr_to_cmd_batched: the same mixer, with the same values, the
        # deploy policy controller runs, so training and deploy meet the same dynamics, with no torch
        # reimplementation.
        idiag = self._body_inertia_diag.flatten().tolist()
        self._ctbr_params = CtbrParams()
        self._ctbr_params.thrust_to_weight = float(self.cfg.thrust_to_weight)
        self._ctbr_params.weight = float(self._robot_weight)
        self._ctbr_params.thrust_sign = float(self.cfg.thrust_sign)
        self._ctbr_params.omega_max = float(self.cfg.omega_max)
        self._ctbr_params.rate_gain = float(self.cfg.rate_gain)
        self._ctbr_params.inertia = wp.vec3(float(idiag[0]), float(idiag[1]), float(idiag[2]))
        self._ctbr_params.gyro_ff = 1.0 if self.cfg.gyro_ff else 0.0  # Layer 1, opt-in, default off

    def _get_observations(self) -> dict:
        # Reuse the single shared obs-from-state builder, nexus_uav.examples._lib.observation, the same
        # code the deploy controller/sensor calls, so the policy trains on observations that match those
        # it gets in the standalone runtime, bit for bit.
        # root_quat_w is native Newton, in x, y, z, w order, the convention observation_from_state expects.
        d = self._robot.data
        obs = observation_from_state(
            d.root_pos_w.torch,
            d.root_quat_w.torch,
            d.root_lin_vel_w.torch,
            d.root_ang_vel_w.torch,
            self._desired_pos_w,
        )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        # _get_rewards runs BEFORE the diverged env resets, since the DirectRLEnv step order is dones ->
        # rewards -> reset -> obs, so a transient solver NaN on a crash step would reach rsl_rl's
        # check_nan as a NaN reward. The finite check in _get_dones terminates those envs, and they
        # reset this same step, so sanitizing their about-to-be-discarded reward to finite is
        # correct, not masking: early training inevitably crashes drones into the ground.
        d = self._robot.data
        lin_vel = torch.sum(torch.square(d.root_lin_vel_b.torch), dim=1)
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b.torch), dim=1)
        distance_to_goal = torch.linalg.norm(self._desired_pos_w - d.root_pos_w.torch, dim=1)
        distance_to_goal_mapped = 1.0 - torch.tanh(distance_to_goal / 0.8)
        rewards = {
            "lin_vel": lin_vel * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel * self.cfg.ang_vel_reward_scale * self.step_dt,
            "distance_to_goal": distance_to_goal_mapped * self.cfg.distance_to_goal_reward_scale * self.step_dt,
        }
        if self.cfg.action_rate_reward_scale != 0.0:
            action_delta = torch.sum(torch.square(self._actions - self._prev_actions), dim=1)
            rewards["action_rate"] = action_delta * self.cfg.action_rate_reward_scale * self.step_dt
        if self.cfg.rate_action_reward_scale != 0.0 and self._action_mode.mode == "ctbr":
            rate_cmd = torch.sum(torch.square(self._actions[:, 1:4]), dim=1)
            rewards["rate_action"] = rate_cmd * self.cfg.rate_action_reward_scale * self.step_dt
        if self.cfg.yaw_rate_reward_scale != 0.0:
            yaw_rate_sq = torch.square(d.root_ang_vel_b.torch[:, 2])
            rewards["yaw_rate"] = yaw_rate_sq * self.cfg.yaw_rate_reward_scale * self.step_dt
        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        self._success_step_count += (distance_to_goal < self.cfg.success_distance_threshold).long()
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        d = self._robot.data
        died = torch.logical_or(d.root_pos_w.torch[:, 2] < 0.1, d.root_pos_w.torch[:, 2] > 2.0)
        # NaN backstop: NaN<0.1 and NaN>2.0 are both False, so a diverged env would never reset before
        # _get_observations() builds its NaN obs and rsl_rl's check_nan crashes.
        diverged = (
            ~torch.isfinite(d.root_pos_w.torch).all(dim=1)
            | ~torch.isfinite(d.root_lin_vel_w.torch).all(dim=1)
            | ~torch.isfinite(d.root_ang_vel_w.torch).all(dim=1)
            | ~torch.isfinite(d.root_quat_w.torch).all(dim=1)
        )
        return died | diverged, time_out

    def _reserve_cohort(self) -> None:
        """Reserve ``_cohort_target`` distinct environments randomly from the lowest completed-count tier."""
        self._cohort_reserved.fill_(False)
        self._in_cohort.fill_(False)
        self._cohort_done_mask.fill_(False)
        self._cohort_done = self._cohort_success = 0
        rem = self._cohort_target
        while rem > 0:
            pool = torch.nonzero(~self._cohort_reserved, as_tuple=False).squeeze(-1)
            if int(pool.numel()) == 0:
                break
            min_c = self._cohort_completed_counts[pool].amin()
            tier = pool[self._cohort_completed_counts[pool] == min_c]
            perm = torch.randperm(int(tier.numel()), device=self.device)
            chosen = tier[perm[:rem]]
            self._cohort_reserved[chosen] = True
            rem -= int(chosen.numel())

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = wp.to_torch(self._robot._ALL_INDICES)

        # Episode logging
        final_distance_to_goal = torch.linalg.norm(
            self._desired_pos_w[env_ids] - self._robot.data.root_pos_w.torch[env_ids], dim=1
        ).mean()
        extras = {}
        for key in self._episode_sums:
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = dict(extras)
        success_step_threshold = int(self.max_episode_length * self.cfg.success_step_ratio)
        batch_success_rate = (self._success_step_count[env_ids] >= success_step_threshold).float().mean().item()
        self.extras["log"].update(
            {
                "Episode_Termination/died": torch.count_nonzero(self.reset_terminated[env_ids]).item(),
                "Episode_Termination/time_out": torch.count_nonzero(self.reset_time_outs[env_ids]).item(),
                "Metrics/final_distance_to_goal": final_distance_to_goal.item(),
                "Metrics/success_rate": batch_success_rate,
            }
        )
        completed = (self._episode_steps[env_ids] > 0) & (
            self.reset_terminated[env_ids] | self.reset_time_outs[env_ids]
        )
        if self._curriculum.enabled:
            # Timeouts trigger at max_episode_length - 1; require at least 1 goal step for any positive ratio.
            attainable = max(1, int(self.max_episode_length) - 1)
            curriculum_threshold = (
                max(1, int(attainable * self.cfg.success_step_ratio)) if self.cfg.success_step_ratio > 0.0 else 0
            )
            # Score only completed full-horizon episodes enrolled in the active pre-reserved cohort.
            in_c = self._in_cohort[env_ids]
            if bool(in_c.any()):
                c_ids = env_ids[in_c]
                c_comp = completed[in_c]
                if bool(c_comp.any()):
                    s_ids = c_ids[c_comp]
                    # Termination takes precedence: crashed episodes count as failures regardless of step count.
                    succ = (~self.reset_terminated[s_ids]) & (self._success_step_count[s_ids] >= curriculum_threshold)
                    self._cohort_done_mask[s_ids] = True
                    self._cohort_done += int(s_ids.numel())
                    self._cohort_success += int(torch.count_nonzero(succ).item())
                self._in_cohort[c_ids] = False
            if self._cohort_target > 0 and self._cohort_done == self._cohort_target:
                self._cohort_completed_counts[self._cohort_reserved] += 1
                self._curriculum.update(self._cohort_success / self._cohort_done, self._cohort_done)
                self._reserve_cohort()
            self.extras["log"].update(self._curriculum.metrics())
        self._episode_steps[env_ids] = 0
        self._success_step_count[env_ids] = 0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if self.cfg.init_randomize and self.num_envs > 1 and len(env_ids) == self.num_envs and not bool(completed.any()):  # fmt: skip
            # Spread out initial resets across many environments; automatic episode resets start at step 0.
            self.episode_length_buf = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        if self._curriculum.enabled and self._cohort_target > 0:
            # Enroll pre-reserved environments on their next full-horizon reset (episode_length_buf == 0).
            enroll = env_ids[
                (self.episode_length_buf[env_ids] == 0)
                & self._cohort_reserved[env_ids]
                & (~self._in_cohort[env_ids])
                & (~self._cohort_done_mask[env_ids])
            ]
            if int(enroll.numel()) > 0:
                self._in_cohort[enroll] = True

        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        # Sample new goals, scaled by curriculum target distance when enabled.
        goal_xy_lim = 2.0 * self._curriculum.target_distance_scale
        self._desired_pos_w[env_ids, :2] = torch.zeros_like(self._desired_pos_w[env_ids, :2]).uniform_(
            -goal_xy_lim, goal_xy_lim
        )
        self._desired_pos_w[env_ids, :2] += self._terrain.env_origins[env_ids, :2]
        self._desired_pos_w[env_ids, 2] = torch.zeros_like(self._desired_pos_w[env_ids, 2]).uniform_(0.5, 1.5)

        # Reset robot state, plus start-state randomization when enabled
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        joint_vel = self._robot.data.default_joint_vel.torch[env_ids].clone()
        pose = self._robot.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += self._terrain.env_origins[env_ids]
        vel = self._robot.data.default_root_vel.torch[env_ids].clone()
        if self.cfg.init_randomize:
            n, dev = len(env_ids), self.device
            pose[:, 0] += torch.empty(n, device=dev).uniform_(-self.cfg.init_pos_xy, self.cfg.init_pos_xy)
            pose[:, 1] += torch.empty(n, device=dev).uniform_(-self.cfg.init_pos_xy, self.cfg.init_pos_xy)
            pose[:, 2] += torch.empty(n, device=dev).uniform_(-self.cfg.init_pos_z, self.cfg.init_pos_z)
            vel[:, 0:3].uniform_(-self.cfg.init_lin_vel, self.cfg.init_lin_vel)
            vel[:, 3:6].uniform_(-self.cfg.init_ang_vel, self.cfg.init_ang_vel)
        self._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
