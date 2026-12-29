"""GPU integration tests for extended domain randomization and curriculum progression."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import torch

pytestmark = pytest.mark.gpu
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


def test_extended_dr_mass_inertia_drag_torque_and_obs_dropout(monkeypatch):
    """Mass, inertia, airframe drag, disturbance torque, gravity noise, and obs dropout stay CUDA-graph safe."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from nexus_rl.tasks.direct.goto.goto_env import DomainRandomizationCfg

    for k, v in (
        ("mass_scale_range", (0.0, 1.1)), ("inertia_scale_range", (1.2, 0.8)),
        ("airframe_drag_scale_range", (-0.1, 1.0)), ("airframe_linear_drag", (-0.1, 0.0, 0.0)),
        ("airframe_drag_area", (0.0, float("nan"), 0.0)), ("wind_z_force_range", (1.0, -1.0)),
        ("disturbance_torque_range", (0.5, -0.5)), ("obs_gravity_noise_std", -0.01), ("obs_dropout_prob", 1.0),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            DomainRandomizationCfg(**{k: v})

    cfg = load_cfg_from_registry("Nexus-AstroMax-GoTo-Direct-v0", "env_cfg_entry_point")
    cfg.init_randomize, cfg.scene.num_envs, cfg.sim.device = False, 4, "cuda:0"
    dr = cfg.domain_randomization
    dr.enabled = dr.privileged_critic = True
    dr.mass_scale_range, dr.inertia_scale_range = (0.75, 1.25), (0.80, 1.20)
    dr.airframe_drag_scale_range = (0.5, 2.0)
    dr.wind_z_force_range, dr.disturbance_torque_range = (-0.5, 0.5), (-0.2, 0.2)
    dr.obs_gravity_noise_std, dr.obs_dropout_prob = 0.05, 0.5
    validate_launch(cfg, LAUNCHER)
    with launch_simulation(cfg, LAUNCHER):
        env = gym.make("Nexus-AstroMax-GoTo-Direct-v0", cfg=cfg, render_mode=None)
        try:
            u, dev = env.unwrapped, env.unwrapped.device
            assert u.single_observation_space["policy"].shape == (16,)
            assert u.single_observation_space["critic"].shape == (29,)
            obs, _ = env.reset()
            pol, crit = obs["policy"], obs["critic"]
            assert pol.shape == (4, 16) and crit.shape == (4, 29)
            assert torch.isfinite(pol).all() and torch.isfinite(crit).all()
            torch.testing.assert_close(pol[:, 6:9].norm(dim=-1), torch.ones(4, device=dev), atol=1e-5, rtol=0.0)
            # Base-body inertia updated while rotor inertias stayed nominal.
            base_i = u._robot.data.body_inertia.torch.reshape(4, -1, 9)[:, u._body_id]
            torch.testing.assert_close(
                base_i, u._nominal_body_inertia[:, u._body_id] * u._inertia_scale.view(4, 1, 1), atol=1e-5, rtol=1e-5
            )
            # Controlled mass ordering: lighter env 0 climbs faster than heavier env 2 under the same thrust.
            u._chain.reset_env_scales()
            u._wind_force.zero_()
            u._disturbance_torque.zero_()
            u._airframe_drag_scale.fill_(1.0)
            idx_all = torch.arange(4, dtype=torch.int32, device=dev)
            ms = torch.tensor([0.7, 1.0, 1.4, 1.0], device=dev)
            u._robot.set_masses_index(masses=u._nominal_body_mass * ms.unsqueeze(-1), env_ids=idx_all)
            act = torch.tensor([[0.6, 0.0, 0.0, 0.0]] * 4, device=dev)
            for _ in range(12):
                env.step(act)
            vz = u._robot.data.root_lin_vel_w.torch[:, 2]
            assert float(vz[0]) > float(vz[1]) > float(vz[2])
            # Controlled airframe drag scaling + disturbance torque: higher drag slows vx, torque spins env 3.
            u._robot.set_masses_index(masses=u._nominal_body_mass, env_ids=idx_all)
            vel = torch.zeros((4, 6), device=dev)
            vel[:, 0] = 6.0
            u._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=idx_all)
            u._airframe_drag_scale[:] = torch.tensor([0.2, 3.0, 1.0, 1.0], device=dev)
            u._disturbance_torque[3, 2] = 0.8
            for _ in range(8):
                env.step(act)
            vx = u._robot.data.root_lin_vel_w.torch[:, 0]
            wz = u._robot.data.root_ang_vel_w.torch[:, 2]
            assert float(vx[0]) > float(vx[1]) + 0.05
            assert abs(float(wz[3])) > abs(float(wz[2])) + 0.1
            # Observation dropout sample-and-hold: dropped env 0 holds prior kinematic obs while updating prev_action.
            prev_hold = u._obs_hold[0].clone()
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.tensor([0.0, 0.9, 0.9, 0.9], device=dev))
                dropped_obs = u._get_observations()["policy"]
            torch.testing.assert_close(dropped_obs[0, :12], prev_hold, atol=0.0, rtol=0.0)
            # Partial reset of env 1 updates only env 1, clears its obs_valid flag, and stays CUDA-graph safe.
            before_m = u._mass_scale.clone()
            u._reset_idx(torch.tensor([1], dtype=torch.int32, device=dev))
            assert not bool(u._obs_valid[1]) and bool(u._obs_valid[0])
            assert not torch.allclose(u._mass_scale[1], before_m[1])
            torch.testing.assert_close(u._mass_scale[[0, 2, 3]], before_m[[0, 2, 3]], atol=0.0, rtol=0.0)
            step_obs, rew, _, _, _ = env.step(act)
            assert torch.isfinite(step_obs["policy"]).all() and torch.isfinite(rew).all()
        finally:
            env.close()


def test_goto_and_forest_curriculum_progression_on_gpu():
    """Curriculum ignores initial zero-step reset, scales GoTo goals, and grows active Forest obstacles."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    gcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    gcfg.scene.num_envs, gcfg.init_randomize, gcfg.sim.device = 2, False, "cuda:0"
    gcfg.curriculum.enabled, gcfg.curriculum.initial_level = True, 0.5
    gcfg.curriculum.min_episodes, gcfg.curriculum.step_size = 2, 0.5
    gcfg.curriculum.target_distance_scale_range = (0.2, 1.0)
    validate_launch(gcfg, LAUNCHER)
    with launch_simulation(gcfg, LAUNCHER):
        genv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=gcfg, render_mode=None)
        try:
            genv.reset()
            gu = genv.unwrapped
            # Initial reset must not demote initial_level=0.5 or initialize success_ema.
            assert gu._curriculum.level == pytest.approx(0.5) and gu._curriculum.success_ema is None
            goals_xy = (gu._desired_pos_w - gu._terrain.env_origins)[:, :2].abs()
            assert float(goals_xy.max().item()) <= 2.0 * 0.6 + 1e-5
        finally:
            genv.close()

    fcfg = load_cfg_from_registry("Nexus-Quad-Forest-Direct-v0", "env_cfg_entry_point")
    fcfg.scene.num_envs, fcfg.num_trees, fcfg.init_randomize, fcfg.sim.device = 2, 6, False, "cuda:0"
    fcfg.use_depth_obs = False
    fcfg.curriculum.enabled, fcfg.curriculum.initial_level = True, 0.0
    fcfg.curriculum.step_size, fcfg.curriculum.min_episodes = 0.5, 2
    fcfg.curriculum.obstacle_density_range = (0.3, 1.0)
    validate_launch(fcfg, LAUNCHER)
    with launch_simulation(fcfg, LAUNCHER):
        fenv = gym.make("Nexus-Quad-Forest-Direct-v0", cfg=fcfg, render_mode=None)
        try:
            fenv.reset()
            fu = fenv.unwrapped
            assert fu._active_trees == 2
            assert float(fu._oracle.centers_xy[:, 2:, :].abs().min().item()) > 1e3
            fu.episode_length_buf[:] = 20
            fu._success_step_count[:] = fu.max_episode_length
            fu._reset_idx(torch.tensor([0, 1], dtype=torch.int32, device=fu.device))
            assert fu._curriculum.level == pytest.approx(0.5) and fu._active_trees == 4
            assert float(fu.extras["log"]["Curriculum/active_trees"]) == 4.0
            assert float(fu._oracle.centers_xy[:, 3, :].abs().max().item()) < 50.0
            assert float(fu._oracle.centers_xy[:, 4:, :].abs().min().item()) > 1e3
        finally:
            fenv.close()
