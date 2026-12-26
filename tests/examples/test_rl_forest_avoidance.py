"""GPU integration tests for the ``Nexus-Quad-Forest-Direct-v0`` avoidance task."""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import newton
import torch

import nexus_uav as nx

pytestmark = pytest.mark.gpu
TASK = "Nexus-Quad-Forest-Direct-v0"
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


def _cfg(*, use_depth: bool = True, nearest_k: int = 4):
    import nexus_rl  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    # Mutate fields directly after registry load (without calling __post_init__) as train.py does.
    cfg.scene.num_envs, cfg.num_trees, cfg.init_randomize, cfg.sim.device = 2, 4, False, "cuda:0"
    cfg.use_depth_obs, cfg.privileged_nearest_k = use_depth, nearest_k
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
    """Forest env renders analytical batched depth, steps through swept collisions, and honors overrides."""
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch

    cfg = _cfg(use_depth=True, nearest_k=4)
    validate_launch(cfg, LAUNCHER)
    with launch_simulation(cfg, LAUNCHER):
        env = gym.make(TASK, cfg=cfg, render_mode=None)
        try:
            obs, _ = env.reset()
            u, dev = env.unwrapped, env.unwrapped.device
            assert u._tree_shape_indices.shape == (2, 4)
            assert (u._backend.model.shape_flags.numpy()[u._tree_shape_indices] == int(newton.ShapeFlags.VISIBLE)).all()
            assert u.single_observation_space["policy"].shape == (16 + cfg.depth_height * cfg.depth_width,)
            assert u.single_observation_space["critic"].shape == (16 + 3 * cfg.privileged_nearest_k,)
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
            exp0 = (3.0 - cfg.depth_cam_offset_x - 0.30) / cfg.depth_max_range_m
            exp1 = (6.0 - cfg.depth_cam_offset_x - 0.50) / cfg.depth_max_range_m
            assert float(grid[0, cr, cc]) == pytest.approx(exp0, abs=0.03)
            assert float(grid[1, cr, cc]) == pytest.approx(exp1, abs=0.03)
            assert float(grid[0, 0, 0]) == pytest.approx(1.0, abs=1e-5)

            act = torch.tensor([[0.2, 0.0, 0.0, 0.0], [0.2, 0.0, 0.0, 0.0]], device=dev)
            for _ in range(10):
                step_obs, rew, _, _, _ = env.step(act)
                assert torch.isfinite(step_obs["policy"]).all() and torch.isfinite(rew).all()

            # Tunnel env 0 across its trunk at x=3.0 via real env.step while env 1 times out clear (mixed reset batch).
            pose = u._robot.data.default_root_pose.torch.clone()
            pose[:, :3] = u.scene.env_origins + torch.tensor([[1.9, 0.0, 1.2], [0.0, 0.0, 1.2]], device=dev)
            vel = torch.zeros((2, 6), device=dev)
            vel[0, 0] = 110.0
            ids = torch.tensor([0, 1], device=dev)
            u._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            u._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
            u.sim.forward()
            u.episode_length_buf[1] = u.max_episode_length - 2
            start_clear0 = float(u._oracle.signed_clearance(u._local_pos())[0])
            seen_clearances: list[torch.Tensor] = []
            orig_clearance = u._oracle.signed_clearance

            def _record_clearance(pos):
                val = orig_clearance(pos)
                seen_clearances.append(val.detach().clone())
                return val

            u._oracle.signed_clearance = _record_clearance
            try:
                step_obs, rew, term, trunc, extras = env.step(act)
            finally:
                u._oracle.signed_clearance = orig_clearance
            assert start_clear0 > 0.2 and float(seen_clearances[0][0]) > 0.2
            assert (
                bool(term[0]) and not bool(term[1]) and bool(trunc[1]) and float(rew[0]) < cfg.collision_penalty * 0.5
            )
            assert extras["log"]["Episode_Termination/collision"] == 1
            assert extras["log"]["Metrics/min_clearance"] <= 0.0
            # Post-reset observation renders start pose (x=0 -> trunk at 3.0), and next step stays clear.
            reset_grid = step_obs["policy"][0, 16:].reshape(cfg.depth_height, cfg.depth_width)
            assert float(reset_grid[cr, cc]) == pytest.approx(exp0, abs=0.03)
            _, _, term_next, _, _ = env.step(act)
            assert not bool(term_next[0])
        finally:
            env.close()

    # Post-load overrides without __post_init__: use_depth_obs=False and privileged_nearest_k=0 stay runner-compatible.
    cfg_plain = _cfg(use_depth=False, nearest_k=0)
    with launch_simulation(cfg_plain, LAUNCHER):
        env_plain = gym.make(TASK, cfg=cfg_plain, render_mode=None)
        try:
            obs_plain, _ = env_plain.reset()
            assert env_plain.unwrapped.cfg.observation_space == 16 and env_plain.unwrapped.cfg.state_space == 16
            assert obs_plain["policy"].shape == (2, 16) and obs_plain["critic"].shape == (2, 16)
            assert env_plain.unwrapped._depth_cam is None
        finally:
            env_plain.close()
