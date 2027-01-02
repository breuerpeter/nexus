"""RL training trains on the plant the core flies: from mid-air with the rotors at rest, the RL task and the
policy example's run answer one constant command alike. Needs Isaac Lab, which only the `nexus-rl` project
installs, and a CUDA device: the RL leg runs it under `nexus-rl`'s environment.
"""

import numpy as np
import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import torch

import nexus_uav as nx
from nexus_uav._src.build.launch import resolve_vehicle_usd
from nexus_uav._src.config import LaunchConfig
from nexus_uav.examples.controllers.policy.assembly import build_policy_loop
from nexus_uav.examples.controllers.policy.goto.geofence import GeofenceGuidance
from tests.conftest import sim_from_loop
from tests.usd import sensor_vehicle as sv

pytestmark = pytest.mark.gpu

TASK = "Nexus-AstroMax-GoTo-Direct-v0"
# One constant Collective Thrust and Body Rates (CTBR) action: a collective over the middle and a body rate
# about each axis, yaw included.
ACTION = (0.3, 0.2, -0.3, 0.6)
STEPS = 19  # the RL task's 20 ms steps: 0.38 s
TICKS_PER_STEP = 5  # the core's 4 ms ticks in one of them


class _Constant(torch.nn.Module):
    """A policy that answers every observation with `ACTION`."""

    def __init__(self):
        super().__init__()
        self.register_buffer("action", torch.tensor([ACTION], dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.action.expand(obs.shape[0], 4)


def _body_frame(rows) -> np.ndarray:
    """Each row's angular then linear velocity in the base body's frame, from its world-frame twist."""
    out = []
    for row in rows:
        x, y, z, w = (float(v) for v in row["orientation"])
        r = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        out.append(np.r_[r.T @ np.asarray(row["angular_velocity"]), r.T @ np.asarray(row["linear_velocity"])])
    return np.array(out)


def _core(tmp_path) -> np.ndarray:
    """The policy example's run of `ACTION` from 1 m up with the rotors at rest, each 20 ms."""
    path = tmp_path / "constant.pt"
    torch.jit.script(_Constant()).save(str(path))
    cfg = sv.scenario()
    cfg["physics"]["spawn"] = {"pos": (0.0, 0.0, 1.0), "attitude": "native"}
    vb, _ = resolve_vehicle_usd(LaunchConfig().set_vehicle("astro_max_base").set_scene("empty"))
    loop = build_policy_loop(cfg, policy_path=str(path), vehicle_usd=vb, max_steps=STEPS * TICKS_PER_STEP)
    guidance = GeofenceGuidance(bounds=((-50.0, -50.0, -50.0), (50.0, 50.0, 50.0)))
    with sim_from_loop(loop, guidance=guidance) as sim:
        guidance.set_mission([(0.0, 0.0, 1.0)])
        sim.run()
    rows = sim[f"vehicle/body/{sim.base_body}"].history()
    ticks = np.rint(rows["t"] / cfg["physics"]["dt"]).astype(int)
    return _body_frame(rows[(ticks > 0) & (ticks % TICKS_PER_STEP == 0)][:STEPS])


def _trained() -> np.ndarray:
    """The RL task's answer to `ACTION` from its start with no randomization, after each 20 ms step."""
    import gymnasium as gym
    import nexus_rl  # noqa: F401  registers the task
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.init_randomize = False
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    launcher = {"headless": True, "device": "cuda:0", "enable_cameras": False}
    validate_launch(cfg, launcher)
    out = []
    with launch_simulation(cfg, launcher):
        env = gym.make(TASK, cfg=cfg, render_mode=None)
        env.reset()
        robot = env.unwrapped.scene["robot"]
        action = torch.tensor([ACTION], device=env.unwrapped.device)
        for _ in range(STEPS):
            env.step(action)
            d = robot.data
            out.append(np.r_[d.root_ang_vel_b.torch[0].cpu().numpy(), d.root_lin_vel_b.torch[0].cpu().numpy()])
        env.close()
    return np.array(out)


def test_rl_training_trains_on_the_plant_the_core_flies(tmp_path):
    """RL training trains on the plant the core flies.

    Given the RL task and the core's articulated vehicle, when both take one constant command from mid-air with
    the rotors at rest, then their body rates and velocities agree to 1e-3 over 0.4 s.
    """
    core = _core(tmp_path)
    trained = _trained()

    assert np.abs(core - trained).max() < 1e-3


def test_astro_max_config_defers_catalog_fetch_until_spawn(monkeypatch):
    """Importing the Astro Max config and loading its registry cfg fetches no catalog asset until robot creation."""
    import importlib

    from isaaclab_tasks.utils import load_cfg_from_registry

    def _forbid(*args, **kwargs):
        raise AssertionError("Catalog.fetch_vehicle must not run at config import or load time")

    monkeypatch.setattr(nx.Catalog, "fetch_vehicle", _forbid)
    import nexus_rl.tasks.direct.goto.config.astro_max as astro_mod

    importlib.reload(astro_mod)
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    assert cfg.scene.robot.spawn.usd_path == ""
    assert cfg.rate_gain == 3.0 and cfg.action_delay_steps == 0
    assert (cfg.action_rate_reward_scale, cfg.rate_action_reward_scale, cfg.yaw_rate_reward_scale) == (0.0, 0.0, 0.0)


def test_quad_goto_task_registers_defers_fetch_and_moves_under_command(monkeypatch):
    """``Nexus-Quad-GoTo-Direct-v0`` registers, resolves both configs without fetching, disables root_joint, and flies."""
    import importlib

    import gymnasium as gym
    import nexus_rl  # noqa: F401  registers tasks
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    quad_task = "Nexus-Quad-GoTo-Direct-v0"
    spec = gym.spec(quad_task)
    assert spec.id == quad_task

    def _forbid(*args, **kwargs):
        raise AssertionError("Catalog.fetch_vehicle must not run at config import or load time")

    with monkeypatch.context() as mp:
        mp.setattr(nx.Catalog, "fetch_vehicle", _forbid)
        import nexus_rl.tasks.direct.goto.config.quad as quad_mod

        importlib.reload(quad_mod)
        cfg = load_cfg_from_registry(quad_task, "env_cfg_entry_point")
        ppo_cfg = load_cfg_from_registry(quad_task, "rsl_rl_cfg_entry_point")
        assert cfg.scene.robot.spawn.usd_path == ""
        assert cfg.base_body == "body_frd"
        assert cfg.thrust_sign == -1.0
        assert cfg.rate_gain == 20.0 and cfg.action_delay_steps == 1
        assert cfg.action_rate_reward_scale < 0.0
        assert cfg.rate_action_reward_scale < 0.0
        assert cfg.yaw_rate_reward_scale < 0.0
        assert ppo_cfg.max_iterations > 0

    cfg.init_randomize = False
    cfg.scene.num_envs = 1
    cfg.sim.device = "cuda:0"
    launcher = {"headless": True, "device": "cuda:0", "enable_cameras": False}
    validate_launch(cfg, launcher)
    with launch_simulation(cfg, launcher):
        env = gym.make(quad_task, cfg=cfg, render_mode=None)
        try:
            env.reset()
            unwrapped = env.unwrapped
            robot = unwrapped.scene["robot"]
            pos_init = robot.data.root_pos_w.torch[0].cpu().numpy().copy()
            climb_action = torch.tensor([(0.8, 0.2, -0.15, 0.3)], device=unwrapped.device)
            # With action_delay_steps=1, step 0 holds zeros and step 1 applies step 0's action.
            env.step(climb_action)
            held_step0 = unwrapped._held_action[0].cpu().numpy().copy()
            env.step(climb_action)
            held_step1 = unwrapped._held_action[0].cpu().numpy().copy()
            for _ in range(23):
                env.step(climb_action)
            pos_end = robot.data.root_pos_w.torch[0].cpu().numpy()
            lin_vel = robot.data.root_lin_vel_b.torch[0].cpu().numpy()
            ang_vel = robot.data.root_ang_vel_b.torch[0].cpu().numpy()
            reg_sums = {
                k: float(unwrapped._episode_sums[k][0].item()) for k in ("action_rate", "rate_action", "yaw_rate")
            }
            env.reset()
            reset_zeros = (
                float(unwrapped._prev_actions.abs().max().item()),
                float(unwrapped._action_queue.abs().max().item()),
            )
        finally:
            env.close()

    np.testing.assert_allclose(held_step0, np.zeros(4), atol=1e-6)
    np.testing.assert_allclose(held_step1, [0.8, 0.2, -0.15, 0.3], atol=1e-6)
    assert all(val < 0.0 for val in reg_sums.values()), reg_sums
    assert reset_zeros == (0.0, 0.0)
    assert np.all(np.isfinite(pos_end)) and np.all(np.isfinite(lin_vel)) and np.all(np.isfinite(ang_vel))
    assert float(pos_end[2] - pos_init[2]) > 0.10
    assert float(np.linalg.norm(lin_vel)) > 0.2
    assert float(np.linalg.norm(ang_vel)) > 0.1


def test_goto_domain_randomization_and_privileged_critic(monkeypatch):
    """Domain randomization samples per-env scales, wind, delay, and asymmetric critic observations."""
    import gymnasium as gym
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry
    from nexus_rl.tasks.direct.goto.goto_env import DomainRandomizationCfg
    from rsl_rl.runners import OnPolicyRunner

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    dr = cfg.domain_randomization
    assert not dr.enabled and not dr.privileged_critic and cfg.state_space == 0
    bad = (("thrust_scale_range", (0.0, 1.1)), ("drag_scale_range", (1.2, 0.8)), ("wind_force_range", (0.5, -0.5)), ("obs_pos_noise_std", -0.01), ("max_action_delay_steps", -1))  # fmt: skip
    for k, v in bad:
        with pytest.raises(ValueError):
            DomainRandomizationCfg(**{k: v})
    cfg.init_randomize, cfg.scene.num_envs, cfg.sim.device = False, 4, "cuda:0"
    dr.enabled = dr.privileged_critic = True
    dr.obs_pos_noise_std = dr.obs_vel_noise_std = dr.obs_ang_vel_noise_std = 0.05
    dr.max_action_delay_steps = 2
    launcher = {"headless": True, "device": "cuda:0", "enable_cameras": False}
    validate_launch(cfg, launcher)
    with launch_simulation(cfg, launcher):
        env = gym.make(TASK, cfg=cfg, render_mode=None)
        try:
            u = env.unwrapped
            assert u.single_observation_space["policy"].shape == (16,)
            assert u.single_observation_space["critic"].shape == (23,)
            obs, _ = env.reset()
            pol, crit = obs["policy"], obs["critic"]
            assert set(obs) == {"policy", "critic"} and pol.shape == (4, 16) and crit.shape == (4, 23)
            assert torch.isfinite(pol).all() and torch.isfinite(crit).all()
            assert not torch.allclose(pol[:, :6], crit[:, :6]) and not torch.allclose(pol[:, 9:12], crit[:, 9:12])
            torch.testing.assert_close(pol[:, 6:9], crit[:, 6:9], atol=0.0, rtol=0.0)
            torch.testing.assert_close(pol[:, 12:16], crit[:, 12:16], atol=0.0, rtol=0.0)
            means = [t.mean(1, keepdim=True) for t in u._scale_views]
            torch.testing.assert_close(crit[:, 16:22], torch.cat([*means, u._wind_force], dim=-1), atol=1e-6, rtol=0.0)
            torch.testing.assert_close(crit[:, 22], u._env_delay.float() / 2.0, atol=1e-6, rtol=0.0)
            assert not torch.allclose(crit[:, 16], torch.ones(4, device=u.device))
            assert torch.all(u._wind_force[:, 2] == 0.0) and torch.any(u._wind_force[:, :2] != 0.0)
            assert torch.all((crit[:, 16] >= 0.85) & (crit[:, 16] <= 1.15))
            # Partial reset re-samples env 1 only and preserves untouched envs.
            before_priv = crit[:, 16:22].clone()
            u._reset_idx(torch.tensor([1], dtype=torch.int32, device=u.device))
            after_priv = torch.cat([*[t.mean(1, keepdim=True) for t in u._scale_views], u._wind_force], dim=-1)
            assert not torch.allclose(after_priv[1], before_priv[1])
            torch.testing.assert_close(after_priv[[0, 2, 3]], before_priv[[0, 2, 3]], atol=0.0, rtol=0.0)
            # Controlled wind acceleration (env 0 +6 N +x against env 1 zero wind, equal delay=0) and ring delay.
            u._chain.reset_env_scales()
            u._wind_force.zero_()
            u._wind_force[0, 0] = 6.0
            u._env_delay[:] = torch.tensor([0, 0, 1, 2], dtype=torch.long, device=u.device)
            u._action_ring.zero_()
            u._ring_ptr.zero_()
            a0, a1, a2 = (torch.full((4, 4), v, device=u.device) for v in (0.25, 0.50, 0.75))
            z = torch.zeros(4, device=u.device)
            for act, checks in ((a0, [(0, a0[0]), (2, z)]), (a1, [(2, a0[2]), (3, z)]), (a2, [(3, a0[3])])):
                env.step(act)
                for env_i, exp in checks:
                    torch.testing.assert_close(u._held_action[env_i], exp)
            vx = u._robot.data.root_lin_vel_w.torch[:, 0]
            assert float(vx[0] - vx[1]) > 0.02, (vx[0].item(), vx[1].item())
            agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
            agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
            vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            acts = OnPolicyRunner(vec, agent_cfg.to_dict(), log_dir=None, device=u.device).alg.act(vec.get_observations())  # fmt: skip
            assert acts.shape == (4, 4) and torch.isfinite(acts).all()
        finally:
            env.close()

    # Mutating prev_action_obs=False and composing Quad's fixed action_delay_steps=1 with randomized extra delay.
    qcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    qcfg.init_randomize, qcfg.scene.num_envs, qcfg.sim.device, qcfg.prev_action_obs = False, 2, "cuda:0", False
    qcfg.domain_randomization.enabled = qcfg.domain_randomization.privileged_critic = True
    qcfg.domain_randomization.max_action_delay_steps = 2
    validate_launch(qcfg, launcher)
    with launch_simulation(qcfg, launcher):
        qenv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=qcfg, render_mode=None)
        try:
            qu = qenv.unwrapped
            assert qu.single_observation_space["policy"].shape == (12,)
            assert qu.single_observation_space["critic"].shape == (19,)
            # Control extra-delay draws: reset yields delays [1+2, 1+0] = [3, 1], then partial reset of env 1 yields 1+1 = 2.
            draws = iter(([2, 0], [1]))
            with monkeypatch.context() as mp:
                mp.setattr(torch, "randint", lambda lo, hi, size, device=None, **kw: torch.tensor(next(draws), dtype=torch.long, device=device))  # fmt: skip
                qobs, _ = qenv.reset()
                assert qobs["policy"].shape == (2, 12) and qobs["critic"].shape == (2, 19)
                assert qu._env_delay.tolist() == [3, 1]
                torch.testing.assert_close(qobs["critic"][:, 18], torch.tensor([1.0, 1.0 / 3.0], device=qu.device))
                acts = [torch.full((2, 4), 0.1 * (i + 1), device=qu.device) for i in range(8)]
                z2 = torch.zeros(4, device=qu.device)
                # Steps 0..4 exercise delay 3 and ring wraparound (ring_len = 4).
                expected_0_4 = ((z2, z2), (z2, acts[0][1]), (z2, acts[1][1]), (acts[0][0], acts[2][1]), (acts[1][0], acts[3][1]))  # fmt: skip
                for step_i, (exp0, exp1) in enumerate(expected_0_4):
                    qenv.step(acts[step_i])
                    torch.testing.assert_close(qu._held_action[0], exp0)
                    torch.testing.assert_close(qu._held_action[1], exp1)
                # Partial reset of env 1 clears its ring and draws delay 2 while env 0 retains queued actions and delay 3.
                qu._reset_idx(torch.tensor([1], dtype=torch.int32, device=qu.device))
                assert qu._env_delay.tolist() == [3, 2]
                for step_i, (exp0, exp1) in zip((5, 6, 7), ((acts[2][0], z2), (acts[3][0], z2), (acts[4][0], acts[5][1])), strict=True):  # fmt: skip
                    qenv.step(acts[step_i])
                    torch.testing.assert_close(qu._held_action[0], exp0)
                    torch.testing.assert_close(qu._held_action[1], exp1)
        finally:
            qenv.close()
