"""GPU integration tests for the ``Nexus-Quad-Forest-Direct-v0`` avoidance task."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import torch

import nexus_uav as nx

pytestmark = pytest.mark.gpu
TASK = "Nexus-Quad-Forest-Direct-v0"
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


def _cfg(*, use_depth: bool = True):
    import nexus_rl  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs, cfg.num_trees, cfg.init_randomize, cfg.sim.device = 2, 4, False, "cuda:0"
    cfg.use_depth_obs = use_depth
    cfg.__post_init__()
    return cfg


def test_forest_task_registers_defers_fetch_and_is_kitless(monkeypatch):
    """Task registers, loads configs without catalog fetch, and requires zero Kit sources."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    assert gym.spec(TASK).id == TASK
    with monkeypatch.context() as mp:
        mp.setattr(nx.Catalog, "fetch_vehicle", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
        import nexus_rl.tasks.direct.forest.config.quad as quad_forest_mod

        importlib.reload(quad_forest_mod)
        cfg, ppo = load_cfg_from_registry(TASK, "env_cfg_entry_point"), load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")  # fmt: skip
        assert cfg.scene.robot.spawn.usd_path == "" and (cfg.base_body, cfg.thrust_sign) == ("body_frd", -1.0)
        assert cfg.use_depth_obs and cfg.observation_space == 16 + cfg.depth_height * cfg.depth_width
        assert cfg.state_space == 16 + 3 * cfg.privileged_nearest_k and ppo.max_iterations > 0
        assert validate_launch(cfg, LAUNCHER)[1] == ()


def test_forest_env_depth_obs_stepping_swept_collision_and_toggle():
    """Forest env renders analytical batched depth, steps cleanly, terminates on swept collision, and toggles depth."""
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch

    cfg = _cfg(use_depth=True)
    validate_launch(cfg, LAUNCHER)
    with launch_simulation(cfg, LAUNCHER):
        env = gym.make(TASK, cfg=cfg, render_mode=None)
        try:
            obs, _ = env.reset()
            u, dev = env.unwrapped, env.unwrapped.device
            assert obs["policy"].shape == (2, 16 + cfg.depth_height * cfg.depth_width)
            assert obs["critic"].shape == (2, 16 + 3 * cfg.privileged_nearest_k)
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
            assert 0.0 <= float(obs["policy"][:, 16:].min()) <= float(obs["policy"][:, 16:].max()) <= 1.0

            far = [[50.0, 50.0], [50.0, -50.0], [-50.0, 50.0]]
            centers = torch.tensor([[[3.0, 0.0], *far], [[6.0, 0.0], *far]], device=dev)
            radii = torch.tensor([[0.30, 0.2, 0.2, 0.2], [0.50, 0.2, 0.2, 0.2]], device=dev)
            u.set_forest_layout(centers, radii, torch.full((2, 4), 5.0, device=dev))
            grid = u._get_observations()["policy"][:, 16:].reshape(2, cfg.depth_height, cfg.depth_width)
            cr, cc = cfg.depth_height // 2, cfg.depth_width // 2
            assert float(grid[0, cr, cc]) == pytest.approx((3.0 - cfg.depth_cam_offset_x - 0.30) / cfg.depth_max_range_m, abs=0.03)  # fmt: skip
            assert float(grid[1, cr, cc]) == pytest.approx((6.0 - cfg.depth_cam_offset_x - 0.50) / cfg.depth_max_range_m, abs=0.03)  # fmt: skip
            assert float(grid[0, 0, 0]) == pytest.approx(1.0, abs=1e-5)

            act = torch.tensor([[0.2, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0]], device=dev)
            for _ in range(10):
                step_obs, rew, _, _, _ = env.step(act)
                assert torch.isfinite(step_obs["policy"]).all() and torch.isfinite(rew).all()

            pose = u._robot.data.root_pose_w.torch.clone()
            pose[:, :3] = u.scene.env_origins + torch.tensor([[4.5, 0.0, 1.2], [0.5, 0.0, 1.2]], device=dev)
            u._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=torch.tensor([0, 1], device=dev))
            u.sim.forward()
            u._prev_pos_local[:] = torch.tensor([[1.5, 0.0, 1.2], [0.5, 0.0, 1.2]], device=dev)
            terminated, _ = u._get_dones()
            rew = u._get_rewards()
            assert bool(terminated[0]) and bool(u._last_collision[0]) and not bool(u._last_collision[1])
            assert float(rew[0]) < cfg.collision_penalty * 0.5
        finally:
            env.close()

    cfg_plain = _cfg(use_depth=False)
    assert cfg_plain.observation_space == 16
    with launch_simulation(cfg_plain, LAUNCHER):
        env_plain = gym.make(TASK, cfg=cfg_plain, render_mode=None)
        try:
            obs_plain, _ = env_plain.reset()
            assert obs_plain["policy"].shape == (2, 16) and env_plain.unwrapped._depth_cam is None
        finally:
            env_plain.close()
