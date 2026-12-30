"""GPU integration tests for extended domain randomization and curriculum progression."""

from __future__ import annotations

import pytest

pytest.importorskip("isaaclab")
pytest.importorskip("torch")

import gymnasium as gym
import newton
import numpy as np
import torch
import warp as wp

import nexus_uav as nx

pytestmark = pytest.mark.gpu
LAUNCHER = {"headless": True, "device": "cuda:0", "enable_cameras": False}


def _write_multi_body_drag_usd(path) -> None:
    """Author a minimal 1-rotor Universal Scene Description (USD) file with ``NexusDragAPI`` on base and pod."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/astro_max")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/astro_max/Geometry")
    UsdGeom.Xform.Define(stage, "/astro_max/Physics")
    for name, lin, area in (("base", (1.5, 0.0, 0.0), (0.2, 0.0, 0.0)), ("pod", (0.5, 0.0, 0.0), (0.0, 0.0, 0.0))):
        p = UsdGeom.Xform.Define(stage, f"/astro_max/Geometry/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(p)
        p.ApplyAPI("NexusDragAPI")
        p.GetAttribute("nexus:linearDrag").Set(Gf.Vec3f(*lin))
        p.GetAttribute("nexus:dragArea").Set(Gf.Vec3f(*area))
    rb = UsdGeom.Xform.Define(stage, "/astro_max/Geometry/rotor_0").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(rb)
    for api, attrs in (
        ("NexusPropellerAPI", {"nexus:ct": 1.0e-5, "nexus:cd": 0.02}),
        ("NexusEscAPI", {"nexus:channel": 0, "nexus:idleDuty": 0.05, "nexus:maxDuty": 1.0, "nexus:busVoltage": 24.0}),
        ("NexusMotorAPI", {"nexus:kv": 500.0, "nexus:resistance": 0.2, "nexus:currentLimit": 20.0}),
    ):
        rb.ApplyAPI(api)
        for k, v in attrs.items():
            rb.GetAttribute(k).Set(v)
    j = UsdPhysics.RevoluteJoint.Define(stage, "/astro_max/Physics/rotor_0_j")
    j.CreateBody0Rel().SetTargets(["/astro_max/Geometry/base"])
    j.CreateBody1Rel().SetTargets(["/astro_max/Geometry/rotor_0"])
    j.CreateAxisAttr().Set("Z")
    stage.GetRootLayer().Save()


def test_extended_dr_mass_inertia_drag_torque_and_obs_dropout(tmp_path, monkeypatch):
    """Mass, inertia, multi-body drag, disturbance torque, gravity noise, and obs dropout replay cleanly."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry
    from nexus_rl.tasks.direct.goto.goto_env import (
        DomainRandomizationCfg,
        _add_scaled_usd_drag,
        _usd_drag_terms_from_chain,
    )

    for k, v in (
        ("mass_scale_range", (0.0, 1.1)), ("inertia_scale_range", (1.2, 0.8)),
        ("airframe_drag_scale_range", (-0.1, 1.0)), ("airframe_linear_drag", (-0.1, 0.0, 0.0)),
        ("airframe_drag_area", (0.0, float("nan"), 0.0)), ("wind_z_force_range", (1.0, -1.0)),
        ("disturbance_torque_range", (0.5, -0.5)), ("obs_gravity_noise_std", -0.01), ("obs_dropout_prob", 1.0),
    ):  # fmt: skip
        with pytest.raises(ValueError):
            DomainRandomizationCfg(**{k: v})

    # Inactive randomization preserves the 7-D base privileged layout even when extended ranges differ from unity.
    assert DomainRandomizationCfg(enabled=False, privileged_critic=True, mass_scale_range=(0.8, 1.2)).privileged_extra_dim() == 7  # fmt: skip
    assert DomainRandomizationCfg(enabled=True, privileged_critic=True, mass_scale_range=(0.8, 1.2)).privileged_extra_dim() == 13  # fmt: skip

    bad_cfg = load_cfg_from_registry("Nexus-AstroMax-GoTo-Direct-v0", "env_cfg_entry_point")
    bad_cfg.domain_randomization.enabled, bad_cfg.domain_randomization.obs_dropout_prob = True, 0.5
    bad_cfg.curriculum.enabled, bad_cfg.curriculum.disturbance_scale_range = True, (0.0, 2.0)
    with pytest.raises(ValueError, match="obs_dropout_prob"):
        bad_cfg.__post_init__()

    # Repeated-label multi-articulation drag scaling reuses RotorPropulsion's resolved indices per articulation.
    drag_usd = tmp_path / "dup_drag.usda"
    _write_multi_body_drag_usd(drag_usd)
    mb, eye, no_mass = newton.ModelBuilder(), np.eye(3, dtype=np.float32) * 0.05, newton.ModelBuilder.ShapeConfig(density=0.0)  # fmt: skip
    bystander = mb.add_link(label="/World/Crate/Geometry/pod", mass=1.0, inertia=eye)
    mb.add_shape_box(bystander, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
    mb.add_articulation([mb.add_joint_fixed(parent=-1, child=bystander, label="/World/Crate/fix")])
    pods: list[int] = []
    for _ in range(2):
        base = mb.add_link(label="/astro_max/Geometry/base", mass=1.0, inertia=eye)
        mb.add_shape_box(base, hx=0.1, hy=0.1, hz=0.05, cfg=no_mass)
        j_fix = mb.add_joint_fixed(parent=-1, child=base, label="/astro_max/Physics/fix")
        r_body = mb.add_link(label="/astro_max/Geometry/rotor_0", mass=0.05, inertia=eye)
        mb.add_shape_cylinder(r_body, radius=0.05, half_height=0.01, cfg=no_mass)
        j_rev = mb.add_joint_revolute(parent=base, child=r_body, axis=(0.0, 0.0, 1.0), label="/astro_max/Physics/rotor_0_j")  # fmt: skip
        pod = mb.add_link(label="/astro_max/Geometry/pod", mass=0.2, inertia=eye)
        mb.add_shape_box(pod, hx=0.05, hy=0.05, hz=0.05, cfg=no_mass)
        j_pod = mb.add_joint_fixed(parent=base, child=pod, label="/astro_max/Physics/pod_fix")
        mb.add_articulation([j_fix, j_rev, j_pod])
        pods.append(pod)
    dup_model = mb.finalize(device="cuda:0")
    dup_prop = nx.RotorPropulsion(dup_model, drag_usd)
    d_state, d_ctrl = dup_model.state(), dup_model.control()
    bqd = np.zeros((dup_model.body_count, 6), dtype=np.float32)
    bqd[bystander, 0] = 6.0
    for i, (bi, pi) in enumerate(zip(dup_prop.bases.numpy(), pods, strict=True)):
        bqd[int(bi), 0], bqd[pi, 0] = 3.0 * (i + 1), 2.0 * (i + 1)
    d_state.body_qd.assign(bqd)
    d_state.clear_forces()
    dup_prop.step(d_state, d_ctrl, wp.zeros((2, 1), dtype=float, device="cuda:0"), 0.004)
    scales_wp = wp.array([2.0, 0.5], dtype=wp.float32, device="cuda:0")
    for bodies_wp, lin_v, area_v, rho in _usd_drag_terms_from_chain(dup_prop):
        wp.launch(
            _add_scaled_usd_drag, dim=2,
            inputs=(bodies_wp, scales_wp, lin_v, area_v, rho, d_state.body_q, d_state.body_qd),
            outputs=(d_state.body_f,), device="cuda:0",
        )  # fmt: skip
    bf = d_state.body_f.numpy()
    np.testing.assert_array_equal(bf[bystander], np.zeros(6))
    np.testing.assert_allclose(bf[pods, 0], [-0.5 * 2.0 * 2.0, -0.5 * 4.0 * 0.5], rtol=1e-5)
    np.testing.assert_allclose(
        bf[dup_prop.bases.numpy(), 0],
        [2.0 * (-1.5 * 3.0 - 0.5 * 1.225 * 0.2 * 9.0), 0.5 * (-1.5 * 6.0 - 0.5 * 1.225 * 0.2 * 36.0)],
        rtol=1e-5,
    )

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
            assert len(u._usd_drag_terms) == len(u._chain.drags) >= 1
            assert u._usd_drag_terms[0][0] is u._chain.drags[0]._bodies
            obs, _ = env.reset()
            pol, crit = obs["policy"], obs["critic"]
            assert pol.shape == (4, 16) and crit.shape == (4, 29) and torch.isfinite(pol).all() and torch.isfinite(crit).all()  # fmt: skip
            torch.testing.assert_close(pol[:, 6:9].norm(dim=-1), torch.ones(4, device=dev), atol=1e-5, rtol=0.0)
            idx_all = torch.arange(4, dtype=torch.int32, device=dev)

            def _set_fixed_dr(mass_s: float = 1.0, inertia_s: float = 1.0) -> None:
                for attr in (
                    "thrust_scale_range",
                    "drag_scale_range",
                    "motor_scale_range",
                    "airframe_drag_scale_range",
                ):
                    setattr(u._dr, attr, (1.0, 1.0))
                for attr in ("wind_force_range", "wind_z_force_range", "disturbance_torque_range"):
                    setattr(u._dr, attr, (0.0, 0.0))
                u._dr.mass_scale_range, u._dr.inertia_scale_range = (mass_s, mass_s), (inertia_s, inertia_s)

            # Capture the CUDA graph on nominal 1.0x physics first.
            _set_fixed_dr(1.0, 1.0)
            u._reset_idx(idx_all)
            u._robot.set_masses_index(masses=u._nominal_body_mass, env_ids=idx_all)
            u._robot.set_inertias_index(
                inertias=u._nominal_body_inertia[:, u._body_id], body_ids=u._body_id, env_ids=idx_all
            )
            u._mass_scale.fill_(1.0)
            u._inertia_scale.fill_(1.0)
            act = torch.tensor([[0.6, 0.0, 0.0, 0.0]] * 4, device=dev)
            for _ in range(5):
                env.step(act)
            assert u._backend.graphs  # confirm CUDA graph capture before partial resets

            # Exercise actual post-capture partial resets via GoToEnv._reset_idx: env 1 = 1.8x mass, env 2 = 2.0x inertia.
            idx1 = torch.tensor([1], dtype=torch.int32, device=dev)
            idx2 = torch.tensor([2], dtype=torch.int32, device=dev)
            _set_fixed_dr(mass_s=1.8, inertia_s=1.0)
            u._reset_idx(idx1)
            _set_fixed_dr(mass_s=1.0, inertia_s=2.0)
            u._reset_idx(idx2)
            assert u._mass_scale[:, 0].tolist() == pytest.approx([1.0, 1.8, 1.0, 1.0], rel=1e-5)
            assert u._inertia_scale[:, 0].tolist() == pytest.approx([1.0, 1.0, 2.0, 1.0], rel=1e-5)
            # Re-align kinematics across all 4 envs without touching mass or inertia, apply equal torque on envs 0..2.
            pose = u._robot.data.default_root_pose.torch.clone()
            pose[:, :3] += u._terrain.env_origins
            u._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=idx_all)
            u._robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((4, 6), device=dev), env_ids=idx_all)
            u._robot.write_joint_position_to_sim_index(position=u._robot.data.default_joint_pos.torch, env_ids=idx_all)
            u._robot.write_joint_velocity_to_sim_index(velocity=u._robot.data.default_joint_vel.torch, env_ids=idx_all)
            u._chain.on_reset(None)
            u._disturbance_torque.zero_()
            u._disturbance_torque[:3, 2] = 0.8
            for _ in range(6):
                env.step(act)
            vz, wz = u._robot.data.root_lin_vel_w.torch[:, 2], u._robot.data.root_ang_vel_w.torch[:, 2]
            assert abs(float(vz[0] - vz[3])) < 1e-4 and abs(float(wz[0])) > 0.15 and abs(float(wz[3])) < 1e-2
            assert float(vz[0] - vz[1]) > 0.5  # heavier partial-reset env 1 climbs slower than untouched env 0
            assert abs(float(vz[2] - vz[0])) < 0.05  # env 2 kept nominal mass
            assert (
                abs(float(wz[0])) > abs(float(wz[2])) * 1.25
            )  # 2x base inertia on env 2 spins slower under same torque
            # Airframe drag scaling slows higher-drag env 1 relative to low-drag env 0.
            vel = torch.zeros((4, 6), device=dev)
            vel[:, 0] = 6.0
            u._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=idx_all)
            u._disturbance_torque.zero_()
            u._airframe_drag_scale[:] = torch.tensor([0.2, 3.0, 1.0, 1.0], device=dev)
            for _ in range(8):
                env.step(act)
            assert float(u._robot.data.root_lin_vel_w.torch[0, 0] - u._robot.data.root_lin_vel_w.torch[1, 0]) > 0.05
        finally:
            env.close()


def test_goto_and_forest_curriculum_progression_and_isolation_on_gpu(monkeypatch):
    """Curriculum gates by visit generation, isolates per-episode disturbances, and scales clear forest goals."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    gcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    gcfg.scene.num_envs, gcfg.init_randomize, gcfg.sim.device = 4, True, "cuda:0"
    gcfg.domain_randomization.enabled = gcfg.domain_randomization.privileged_critic = True
    gcfg.domain_randomization.wind_force_range = (2.0, 2.0)
    gcfg.domain_randomization.obs_vel_noise_std, gcfg.domain_randomization.obs_dropout_prob = 0.25, 0.9
    gcfg.curriculum.enabled, gcfg.curriculum.initial_level = True, 0.0
    gcfg.curriculum.min_episodes, gcfg.curriculum.step_size = 1, 0.5
    gcfg.curriculum.target_distance_scale_range = (0.2, 1.0)
    gcfg.curriculum.disturbance_scale_range = (0.0, 1.0)
    validate_launch(gcfg, LAUNCHER)
    with launch_simulation(gcfg, LAUNCHER):
        genv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=gcfg, render_mode=None)
        try:
            genv.reset()
            genv.reset()
            gu, dev = genv.unwrapped, genv.unwrapped.device
            assert gu._usd_drag_terms == ()
            # Zero-step resets at level 0 leave the Exponential Moving Average (EMA) empty and disturbance_scale at 0.0.
            assert gu._curriculum.level == 0.0 and gu._curriculum.success_ema is None
            assert float((gu._desired_pos_w - gu._terrain.env_origins)[:, :2].abs().max().item()) <= 2.0 * 0.2 + 1e-5
            assert torch.allclose(gu._env_disturbance_scale, torch.zeros(4, device=dev))
            assert torch.allclose(gu._wind_force[:, :2], torch.zeros((4, 2), device=dev))
            # Truncated init_randomize timeouts (< success_step_threshold) don't count as failures or enter the EMA.
            gu._episode_steps[0] = 5
            gu._success_step_count[0] = 0
            gu.reset_time_outs[0] = True
            gu._reset_idx(torch.tensor([0], dtype=torch.int32, device=dev))
            assert gu._curriculum.level == 0.0 and gu._curriculum.success_ema is None
            gu.reset_time_outs[0] = False
            # Promote via partial reset on env 1: continuing env 0 keeps disturbance_scale=0 (clean obs, no dropout),
            # while reset env 1 receives disturbance_scale=0.5 (nonzero wind, noisy obs, and sample-and-hold dropout).
            gu._get_observations()
            gu._episode_steps[1] = 20
            gu._success_step_count[1] = gu.max_episode_length
            gu._reset_idx(torch.tensor([1], dtype=torch.int32, device=dev))
            assert gu._curriculum.level == pytest.approx(0.5) and gu._curriculum.generation == 1
            assert float(gu._env_disturbance_scale[0]) == 0.0 and float(gu._env_disturbance_scale[1]) == pytest.approx(0.5)  # fmt: skip
            assert float(gu._wind_force[0, 0]) == 0.0 and float(gu._wind_force[1, 0]) == pytest.approx(1.0)
            o1 = gu._get_observations()
            torch.testing.assert_close(o1["policy"][0, :12], o1["critic"][0, :12], atol=1e-6, rtol=0.0)
            hold1 = gu._obs_hold[1].clone()
            # Move env 0 and env 1, then force rand=0.0 so env 1 drops (holds hold1) while env 0 (drop_p=0) updates.
            v_new = torch.zeros((4, 6), device=dev)
            v_new[:, 0] = 3.0
            gu._robot.write_root_velocity_to_sim_index(root_velocity=v_new, env_ids=torch.arange(4, dtype=torch.int32, device=dev))  # fmt: skip
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(4, device=dev))
                o2 = gu._get_observations()
            torch.testing.assert_close(o2["policy"][0, :12], o2["critic"][0, :12], atol=1e-6, rtol=0.0)
            assert not torch.allclose(o2["policy"][0, :3], o1["policy"][0, :3])
            torch.testing.assert_close(o2["policy"][1, :12], hold1, atol=0.0, rtol=0.0)
            # Demote env 1 back to level 0 (generation=2); stale env 2 from generation 0 must not re-promote.
            gu._episode_steps[1], gu._success_step_count[1] = 20, 0
            gu._reset_idx(torch.tensor([1], dtype=torch.int32, device=dev))
            assert gu._curriculum.level == 0.0 and gu._curriculum.generation == 2
            gu._episode_steps[2], gu._success_step_count[2] = 20, gu.max_episode_length
            gu._reset_idx(torch.tensor([2], dtype=torch.int32, device=dev))
            assert gu._curriculum.level == 0.0 and gu._curriculum.generation == 2 and gu._curriculum.success_ema is None
        finally:
            genv.close()

    fcfg = load_cfg_from_registry("Nexus-Quad-Forest-Direct-v0", "env_cfg_entry_point")
    fcfg.scene.num_envs, fcfg.num_trees, fcfg.init_randomize, fcfg.sim.device = 2, 6, False, "cuda:0"
    fcfg.use_depth_obs = False
    fcfg.curriculum.enabled, fcfg.curriculum.initial_level = True, 0.0
    fcfg.curriculum.step_size, fcfg.curriculum.min_episodes = 0.5, 1
    fcfg.curriculum.obstacle_density_range = (0.3, 1.0)
    fcfg.curriculum.target_distance_scale_range = (0.4, 1.0)
    validate_launch(fcfg, LAUNCHER)
    with launch_simulation(fcfg, LAUNCHER):
        fenv = gym.make("Nexus-Quad-Forest-Direct-v0", cfg=fcfg, render_mode=None)
        try:
            obs, _ = fenv.reset()
            fu, dev = fenv.unwrapped, fenv.unwrapped.device
            # Level 0 scales forest goals to [4.6, 5.2] and masks any tree overlapping the scaled goal clear zone.
            g0 = fu._desired_pos_w - fu._terrain.env_origins
            assert float(g0[:, 0].min()) >= 4.6 - 1e-5 and float(g0[:, 0].max()) <= 5.2 + 1e-5
            assert float(fu._oracle.signed_clearance(g0).min()) >= fcfg.clear_radius - fcfg.airframe_radius - 1e-4
            # Critic pads inactive obstacle slots with (0, 0, 100), never ~1e4 sentinels.
            near = obs["critic"][:, 16:].reshape(2, 4, 3)
            torch.testing.assert_close(near[:, 2:, :2], torch.zeros((2, 2, 2), device=dev), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(near[:, 2:, 2], torch.full((2, 2), 100.0, device=dev), atol=1e-5, rtol=0.0)
            # Custom layout: tree 0 sits at (4.9, 0) inside level-0 scaled goal; masked at level 0, active at level 1.
            custom_c = torch.tensor([[[4.9, 0.0], [2.5, 0.0], [7.5, 0.0], [8.5, 0.0], [9.2, 0.0], [9.6, 0.0]]] * 2, device=dev)  # fmt: skip
            fu.set_forest_layout(custom_c, torch.full((2, 6), 0.25, device=dev), torch.full((2, 6), 5.0, device=dev))
            fu._reset_idx(torch.tensor([0, 1], dtype=torch.int32, device=dev))
            assert not bool(fu._oracle.active_mask[0, 0]) and int(fu._env_active_trees[0]) == 2
            # Promote env 0 to level 0.5 then 1.0: env 0's goal reaches [11.5, 13.0] and tree 0 activates; env 1 stays at level 0.
            for lvl_step in range(2):
                fu._episode_steps[0], fu._success_step_count[0] = 20, fu.max_episode_length
                fu._reset_idx(torch.tensor([0], dtype=torch.int32, device=dev))
                assert fu._curriculum.level == pytest.approx(0.5 * (lvl_step + 1))
            g_after = fu._desired_pos_w - fu._terrain.env_origins
            assert float(g_after[0, 0]) >= 11.5 - 1e-5 and float(g_after[0, 0]) <= 13.0 + 1e-5
            assert bool(fu._oracle.active_mask[0, 0]) and int(fu._env_active_trees[0]) == 6
            assert not bool(fu._oracle.active_mask[1, 0]) and int(fu._env_active_trees[1]) == 2
        finally:
            fenv.close()
