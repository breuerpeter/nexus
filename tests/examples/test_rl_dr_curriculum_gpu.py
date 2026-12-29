"""GPU integration tests for extended domain randomization and curriculum progression."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import numpy as np
import torch
import warp as wp

pytestmark = pytest.mark.gpu
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


def test_extended_dr_mass_inertia_drag_torque_and_obs_dropout(monkeypatch):
    """Mass, inertia, airframe drag, disturbance torque, gravity noise, and obs dropout stay CUDA-graph safe."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from nexus_rl.tasks.direct.goto.goto_env import DomainRandomizationCfg, _add_scaled_usd_drag

    for k, v in (
        ("mass_scale_range", (0.0, 1.1)), ("inertia_scale_range", (1.2, 0.8)),
        ("airframe_drag_scale_range", (-0.1, 1.0)), ("airframe_linear_drag", (-0.1, 0.0, 0.0)),
        ("airframe_drag_area", (0.0, float("nan"), 0.0)), ("wind_z_force_range", (1.0, -1.0)),
        ("disturbance_torque_range", (0.5, -0.5)), ("obs_gravity_noise_std", -0.01), ("obs_dropout_prob", 1.0),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            DomainRandomizationCfg(**{k: v})

    # Combined obs_dropout_prob * max disturbance scale >= 1.0 fails validation eagerly.
    bad_cfg = load_cfg_from_registry("Nexus-AstroMax-GoTo-Direct-v0", "env_cfg_entry_point")
    bad_cfg.domain_randomization.enabled, bad_cfg.domain_randomization.obs_dropout_prob = True, 0.5
    bad_cfg.curriculum.enabled, bad_cfg.curriculum.disturbance_scale_range = True, (0.0, 2.0)
    with pytest.raises(ValueError, match="obs_dropout_prob"):
        bad_cfg.__post_init__()

    # Multi-body NexusDragAPI helper scales a non-base pod body using that body's own twist and pose.
    pod_bodies = wp.array([1], dtype=wp.int32, device="cuda:0")
    scales = wp.array([2.0], dtype=wp.float32, device="cuda:0")
    bq = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device="cuda:0")
    bqd = wp.array([wp.spatial_vector(), wp.spatial_vector(6.0, 0.0, 0.0, 0.0, 0.0, 0.0)], dtype=wp.spatial_vector, device="cuda:0")  # fmt: skip
    bf = wp.zeros(2, dtype=wp.spatial_vector, device="cuda:0")
    wp.launch(
        _add_scaled_usd_drag, dim=1,
        inputs=(pod_bodies, scales, wp.vec3(0.5, 0.0, 0.0), wp.vec3(), 1.225, bq, bqd), outputs=(bf,), device="cuda:0",
    )  # fmt: skip
    np.testing.assert_allclose(bf.numpy()[1, :3], [-3.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(bf.numpy()[0], np.zeros(6), atol=1e-6)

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
            base_i = u._robot.data.body_inertia.torch.reshape(4, -1, 9)[:, u._body_id]
            torch.testing.assert_close(
                base_i, u._nominal_body_inertia[:, u._body_id] * u._inertia_scale.view(4, 1, 1), atol=1e-5, rtol=1e-5
            )

            def _reset_nominal() -> None:
                u._chain.reset_env_scales()
                u._wind_force.zero_()
                u._disturbance_torque.zero_()
                u._airframe_drag_scale.fill_(1.0)
                u._robot.set_masses_index(masses=u._nominal_body_mass, env_ids=idx_all)
                u._robot.set_inertias_index(
                    inertias=u._nominal_body_inertia[:, u._body_id], body_ids=u._body_id, env_ids=idx_all
                )

            # Capture CUDA graph at nominal mass, then verify partial reset replays new mass, inertia, and torque.
            idx_all = torch.arange(4, dtype=torch.int32, device=dev)
            _reset_nominal()
            act = torch.tensor([[0.6, 0.0, 0.0, 0.0]] * 4, device=dev)
            for _ in range(5):
                env.step(act)
            env.reset()
            _reset_nominal()
            idx1 = torch.tensor([1], dtype=torch.int32, device=dev)
            u._robot.set_masses_index(masses=u._nominal_body_mass[1:2] * 1.5, env_ids=idx1)
            u._robot.set_inertias_index(
                inertias=u._nominal_body_inertia[1:2, u._body_id] * 1.5, body_ids=u._body_id, env_ids=idx1
            )
            u._disturbance_torque[1, 2] = 0.8
            for _ in range(10):
                env.step(act)
            vz, wz = u._robot.data.root_lin_vel_w.torch[:, 2], u._robot.data.root_ang_vel_w.torch[:, 2]
            assert float(vz[0] - vz[1]) > 0.5 and abs(float(wz[1])) > abs(float(wz[0])) + 0.1
            assert abs(float(vz[0] - vz[2])) < 1e-5 and abs(float(vz[0] - vz[3])) < 1e-5
            # Airframe drag scaling slows higher-drag env 1 relative to low-drag env 0.
            _reset_nominal()
            vel = torch.zeros((4, 6), device=dev)
            vel[:, 0] = 6.0
            u._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=idx_all)
            u._airframe_drag_scale[:] = torch.tensor([0.2, 3.0, 1.0, 1.0], device=dev)
            for _ in range(8):
                env.step(act)
            assert float(u._robot.data.root_lin_vel_w.torch[0, 0] - u._robot.data.root_lin_vel_w.torch[1, 0]) > 0.05
            # Observation dropout sample-and-hold updates _obs_hold even when per-env disturbance_scale is 0.
            prev_hold = u._obs_hold[0].clone()
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.tensor([0.0, 0.9, 0.9, 0.9], device=dev))
                dropped_obs = u._get_observations()["policy"]
            torch.testing.assert_close(dropped_obs[0, :12], prev_hold, atol=0.0, rtol=0.0)
            u._reset_idx(idx1)
            assert not bool(u._obs_valid[1]) and bool(u._obs_valid[0])
        finally:
            env.close()


def test_goto_and_forest_curriculum_progression_and_isolation_on_gpu():
    """Curriculum ignores zero-step resets, gates on current-level episodes, and scopes forest updates per env."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    gcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    gcfg.scene.num_envs, gcfg.init_randomize, gcfg.sim.device = 4, True, "cuda:0"
    gcfg.curriculum.enabled, gcfg.curriculum.initial_level = True, 0.5
    gcfg.curriculum.min_episodes, gcfg.curriculum.step_size = 2, 0.25
    gcfg.curriculum.target_distance_scale_range = (0.2, 1.0)
    validate_launch(gcfg, LAUNCHER)
    with launch_simulation(gcfg, LAUNCHER):
        genv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=gcfg, render_mode=None)
        try:
            # Consecutive zero-step resets with init_randomize=True must not demote level or start the Exponential Moving Average (EMA).
            genv.reset()
            genv.reset()
            gu = genv.unwrapped
            assert gu._curriculum.level == pytest.approx(0.5) and gu._curriculum.success_ema is None
            goals_xy = (gu._desired_pos_w - gu._terrain.env_origins)[:, :2].abs()
            assert float(goals_xy.max().item()) <= 2.0 * 0.6 + 1e-5
            # Promote on envs [0, 1]; stale high-success finishes on [2, 3] (started at 0.5) must not promote again.
            gu._episode_steps[:] = 10
            gu._success_step_count[:] = gu.max_episode_length
            gu._reset_idx(torch.tensor([0, 1], dtype=torch.int32, device=gu.device))
            assert gu._curriculum.level == pytest.approx(0.75) and gu._curriculum.success_ema is None
            gu._reset_idx(torch.tensor([2, 3], dtype=torch.int32, device=gu.device))
            assert gu._curriculum.level == pytest.approx(0.75) and gu._curriculum.success_ema is None
        finally:
            genv.close()

    fcfg = load_cfg_from_registry("Nexus-Quad-Forest-Direct-v0", "env_cfg_entry_point")
    fcfg.scene.num_envs, fcfg.num_trees, fcfg.init_randomize, fcfg.sim.device = 2, 6, False, "cuda:0"
    fcfg.use_depth_obs = False
    fcfg.curriculum.enabled, fcfg.curriculum.initial_level = True, 0.0
    fcfg.curriculum.step_size, fcfg.curriculum.min_episodes = 0.5, 1
    fcfg.curriculum.obstacle_density_range = (0.3, 1.0)
    validate_launch(fcfg, LAUNCHER)
    with launch_simulation(fcfg, LAUNCHER):
        fenv = gym.make("Nexus-Quad-Forest-Direct-v0", cfg=fcfg, render_mode=None)
        try:
            obs, _ = fenv.reset()
            fu, dev = fenv.unwrapped, fenv.unwrapped.device
            assert fu._env_active_trees.tolist() == [2, 2]
            # Critic with 2 active trees and k=4 pads slots 2..3 with (0, 0, 100), never ~1e4 sentinels.
            near = obs["critic"][:, 16:].reshape(2, 4, 3)
            torch.testing.assert_close(near[:, 2:, :2], torch.zeros((2, 2, 2), device=dev), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(near[:, 2:, 2], torch.full((2, 2), 100.0, device=dev), atol=1e-5, rtol=0.0)
            # Custom set_forest_layout persists across curriculum promotion; partial reset updates only env 0.
            custom_c = torch.tensor([[[3.0 + i, 0.0] for i in range(6)]] * 2, device=dev)
            fu.set_forest_layout(custom_c, torch.full((2, 6), 0.25, device=dev), torch.full((2, 6), 5.0, device=dev))
            fu._episode_steps[0] = 20
            fu._success_step_count[0] = fu.max_episode_length
            fu._reset_idx(torch.tensor([0], dtype=torch.int32, device=dev))
            assert fu._curriculum.level == pytest.approx(0.5) and fu._env_active_trees.tolist() == [4, 2]
            assert fu._oracle.active_mask[0].tolist() == [True, True, True, True, False, False]
            assert fu._oracle.active_mask[1].tolist() == [True, True, False, False, False, False]
            torch.testing.assert_close(fu._oracle.centers_xy[0, 3], custom_c[0, 3], atol=1e-5, rtol=0.0)
        finally:
            fenv.close()
