"""GPU integration tests for selectable multirotor action modes in GoToEnv."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import torch

pytestmark = pytest.mark.gpu
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


@pytest.mark.parametrize(
    ("mode", "climb_action"),
    [
        ("srt", [0.4, 0.4, 0.4, 0.4]),
        ("force_torque", [0.6, 0.0, 0.0, 0.0]),
        ("velocity", [0.0, 0.0, 0.8, 0.0]),
    ],
)
def test_quad_goto_selectable_action_modes_climb_and_respond_physically(mode: str, climb_action: list[float]):
    """Single-Rotor Thrust (SRT), force_torque, and velocity modes lift the quadrotor cleanly on Newton."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    cfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    cfg.init_randomize, cfg.scene.num_envs, cfg.sim.device, cfg.action_delay_steps = False, 2, "cuda:0", 0
    cfg.action_mode.mode = mode
    validate_launch(cfg, LAUNCHER)
    with launch_simulation(cfg, LAUNCHER):
        env = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=cfg, render_mode=None)
        try:
            obs, _ = env.reset()
            u = env.unwrapped
            if mode == "srt":
                # Action -1.0 cuts motor voltage to 0 V even with the shipped quad's nonzero idle duty.
                env.step(torch.full((2, 4), -1.0, dtype=torch.float32, device=u.device))
                assert float(abs(u._chain.voltage.numpy()).max()) == 0.0
                env.reset()
            z0 = float(u._robot.data.root_pos_w.torch[0, 2].item())
            act = torch.tensor([climb_action, climb_action], dtype=torch.float32, device=u.device)
            for _ in range(25):
                obs, rew, _, _, _ = env.step(act)
                assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all()
            z1 = float(u._robot.data.root_pos_w.torch[0, 2].item())
            assert z1 > z0 + 0.10, f"mode={mode}: z0={z0:.3f}, z1={z1:.3f}"
            assert "rate_action" not in u._episode_sums
        finally:
            env.close()


def test_velocity_forward_flight_and_force_torque_roll_on_quad():
    """Velocity mode accelerates forward along +X and force_torque mode produces body roll rate."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    vcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    vcfg.init_randomize, vcfg.scene.num_envs, vcfg.sim.device, vcfg.action_delay_steps = False, 1, "cuda:0", 0
    vcfg.action_mode.mode = "velocity"
    validate_launch(vcfg, LAUNCHER)
    with launch_simulation(vcfg, LAUNCHER):
        env = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=vcfg, render_mode=None)
        try:
            env.reset()
            u = env.unwrapped
            act = torch.tensor([[0.8, 0.0, 0.2, 0.0]], dtype=torch.float32, device=u.device)
            for _ in range(25):
                env.step(act)
            assert float(u._robot.data.root_lin_vel_w.torch[0, 0].item()) > 0.3
            # Mutating cfg.action_mode after construction leaves runtime mode and rewards intact.
            vcfg.action_mode.mode = "ctbr"
            assert u._action_mode.mode == "velocity" and u._action_adapter.mode == "velocity"
            _, rew_after, _, _, _ = env.step(act)
            assert torch.isfinite(rew_after).all()
        finally:
            env.close()

    # Mismatched action_space for the selected mode fails loudly at construction, and sync_derived updates 6-action spaces.
    gcfg6 = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    gcfg6.action_mode.mode, gcfg6.action_space = "srt", 6
    gcfg6.domain_randomization.enabled = gcfg6.domain_randomization.privileged_critic = True
    gcfg6.sync_derived()
    assert gcfg6.observation_space == 18 and gcfg6.state_space == 25
    forest_cfg6 = load_cfg_from_registry("Nexus-Quad-Forest-Direct-v0", "env_cfg_entry_point")
    forest_cfg6.action_mode.mode, forest_cfg6.action_space = "srt", 6
    forest_cfg6.domain_randomization.enabled = forest_cfg6.domain_randomization.privileged_critic = True
    forest_cfg6.sync_derived()
    assert forest_cfg6.observation_space == 18 + forest_cfg6.depth_width * forest_cfg6.depth_height
    assert forest_cfg6.state_space == 18 + 7 + 3 * forest_cfg6.privileged_nearest_k

    bad_cfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    bad_cfg.init_randomize, bad_cfg.scene.num_envs, bad_cfg.sim.device = False, 1, "cuda:0"
    bad_cfg.action_mode.mode, bad_cfg.action_space = "ctbr", 6
    validate_launch(bad_cfg, LAUNCHER)
    with launch_simulation(bad_cfg, LAUNCHER):
        with pytest.raises(ValueError, match="action_space"):
            gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=bad_cfg, render_mode=None)

    # GoToEnv rejects non-Forward Right Down (FRD) thrust_sign=+1.0 because RotorPropulsion thrusts along -body_z.
    flu_cfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    flu_cfg.init_randomize, flu_cfg.scene.num_envs, flu_cfg.sim.device = False, 1, "cuda:0"
    flu_cfg.action_mode.mode, flu_cfg.thrust_sign = "velocity", 1.0
    validate_launch(flu_cfg, LAUNCHER)
    with launch_simulation(flu_cfg, LAUNCHER):
        with pytest.raises(ValueError, match="thrust_sign"):
            gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=flu_cfg, render_mode=None)

    fcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    fcfg.init_randomize, fcfg.scene.num_envs, fcfg.sim.device, fcfg.action_delay_steps = False, 1, "cuda:0", 0
    fcfg.action_mode.mode = "force_torque"
    validate_launch(fcfg, LAUNCHER)
    with launch_simulation(fcfg, LAUNCHER):
        env = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=fcfg, render_mode=None)
        try:
            env.reset()
            u = env.unwrapped
            act = torch.tensor([[0.5, 0.6, 0.0, 0.0]], dtype=torch.float32, device=u.device)
            for _ in range(15):
                env.step(act)
            assert float(u._robot.data.root_ang_vel_b.torch[0, 0].item()) > 0.2
        finally:
            env.close()
