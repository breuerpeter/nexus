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


def test_extended_dr_mass_inertia_drag_torque_and_obs_dropout(tmp_path):
    """Mass, inertia, multi-body drag, wind, torque, gravity noise, and fixed critic width replay cleanly."""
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
            # Gravity noise stays unit-norm while measurably perturbing the clean critic gravity vector.
            torch.testing.assert_close(pol[:, 6:9].norm(dim=-1), torch.ones(4, device=dev), atol=1e-5, rtol=0.0)
            assert float((pol[:, 6:9] - crit[:, 6:9]).abs().max()) > 1e-3
            idx_all = torch.arange(4, dtype=torch.int32, device=dev)

            def _set_fixed_dr(mass_s: float = 1.0, inertia_s: float = 1.0, torque: float = 0.0, wind_z: float = 0.0) -> None:  # fmt: skip
                for attr in (
                    "thrust_scale_range",
                    "drag_scale_range",
                    "motor_scale_range",
                    "airframe_drag_scale_range",
                ):
                    setattr(u._dr, attr, (1.0, 1.0))
                u._dr.wind_force_range = (0.0, 0.0)
                u._dr.wind_z_force_range, u._dr.disturbance_torque_range = (wind_z, wind_z), (torque, torque)
                u._dr.mass_scale_range, u._dr.inertia_scale_range = (mass_s, mass_s), (inertia_s, inertia_s)

            # Returning all ranges to nominal restores nominal mass/inertia automatically and keeps critic 29-D.
            _set_fixed_dr()
            u._reset_idx(idx_all)
            assert u._mass_scale[:, 0].tolist() == pytest.approx([1.0] * 4)
            assert u._inertia_scale[:, 0].tolist() == pytest.approx([1.0] * 4)
            torch.testing.assert_close(u._robot.data.body_mass.torch, u._nominal_body_mass, atol=1e-6, rtol=0.0)
            assert u._get_observations()["critic"].shape == (4, 29)

            act = torch.tensor([[0.6, 0.0, 0.0, 0.0]] * 4, device=dev)
            for _ in range(5):
                env.step(act)
            assert u._backend.graphs  # confirm CUDA graph capture before partial resets

            # Post-capture partial resets independently isolate mass, inertia, disturbance torque, and vertical wind.
            idx0 = torch.tensor([0], dtype=torch.int32, device=dev)
            idx1 = torch.tensor([1], dtype=torch.int32, device=dev)
            idx2 = torch.tensor([2], dtype=torch.int32, device=dev)
            idx3 = torch.tensor([3], dtype=torch.int32, device=dev)
            _set_fixed_dr(mass_s=1.0, inertia_s=1.0, torque=0.8, wind_z=0.0)
            u._reset_idx(idx0)
            _set_fixed_dr(mass_s=1.8, inertia_s=1.0, torque=0.8, wind_z=0.0)
            u._reset_idx(idx1)
            _set_fixed_dr(mass_s=1.0, inertia_s=2.0, torque=0.8, wind_z=0.0)
            u._reset_idx(idx2)
            # Untouched env 3 keeps nominal mass, inertia, zero torque, and zero vertical wind.
            assert u._mass_scale[:, 0].tolist() == pytest.approx([1.0, 1.8, 1.0, 1.0], rel=1e-5)
            assert u._inertia_scale[:, 0].tolist() == pytest.approx([1.0, 1.0, 2.0, 1.0], rel=1e-5)
            assert u._disturbance_torque[:, 2].tolist() == pytest.approx([0.8, 0.8, 0.8, 0.0], abs=1e-6)
            assert u._wind_force[:, 2].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-6)

            def _sync_kinematics() -> None:
                pose = u._robot.data.default_root_pose.torch.clone()
                pose[:, :3] += u._terrain.env_origins
                u._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=idx_all)
                u._robot.write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros((4, 6), device=dev), env_ids=idx_all
                )
                u._robot.write_joint_position_to_sim_index(
                    position=u._robot.data.default_joint_pos.torch, env_ids=idx_all
                )
                u._robot.write_joint_velocity_to_sim_index(
                    velocity=u._robot.data.default_joint_vel.torch, env_ids=idx_all
                )
                u._chain.on_reset(None)

            _sync_kinematics()
            for _ in range(6):
                env.step(act)
            vz, wz = u._robot.data.root_lin_vel_w.torch[:, 2], u._robot.data.root_ang_vel_w.torch[:, 2]
            assert abs(float(vz[0] - vz[3])) < 5e-3 and abs(float(wz[0])) > 0.15 and abs(float(wz[3])) < 1e-2
            assert float(vz[0] - vz[1]) > 0.5  # isolated 1.8x mass sampled via _reset_idx
            assert abs(float(vz[2] - vz[0])) < 0.05  # env 2 kept nominal mass
            assert (
                abs(float(wz[0])) > abs(float(wz[2])) * 1.25
            )  # isolated 2x base inertia spins slower under same torque
            # Isolate vertical wind_z: partial-reset env 3 with nominal mass and -8 N vertical wind compared to env 0.
            _set_fixed_dr(mass_s=1.0, inertia_s=1.0, torque=0.0, wind_z=-8.0)
            u._reset_idx(idx3)
            _set_fixed_dr(mass_s=1.0, inertia_s=1.0, torque=0.0, wind_z=0.0)
            u._reset_idx(idx0)
            _sync_kinematics()
            for _ in range(6):
                env.step(act)
            vz_w = u._robot.data.root_lin_vel_w.torch[:, 2]
            assert float(vz_w[0] - vz_w[3]) > 0.15  # pure downward wind_z slowdown at nominal mass
            # Identity-range partial reset restores mass and base inertia in the model while leaving env 3 intact.
            _set_fixed_dr(mass_s=1.0, inertia_s=1.5)
            u._reset_idx(idx3)
            _set_fixed_dr()
            u._reset_idx(idx1)
            u._reset_idx(idx2)
            assert float(u._mass_scale[1, 0]) == 1.0 and float(u._inertia_scale[2, 0]) == 1.0
            torch.testing.assert_close(u._robot.data.body_mass.torch[1], u._nominal_body_mass[1], atol=1e-6, rtol=0.0)
            bi = u._robot.data.body_inertia.torch.reshape(4, -1, 9)[:, u._body_id]
            torch.testing.assert_close(bi[2], u._nominal_body_inertia[2, u._body_id], atol=1e-6, rtol=0.0)
            torch.testing.assert_close(bi[3], u._nominal_body_inertia[3, u._body_id] * 1.5, atol=1e-5, rtol=1e-5)
            # Airframe drag scaling sampled through _reset_idx slows higher-drag env 1 relative to low-drag env 0.
            _set_fixed_dr()
            u._dr.airframe_drag_scale_range = (0.2, 0.2)
            u._reset_idx(idx0)
            u._dr.airframe_drag_scale_range = (3.0, 3.0)
            u._reset_idx(idx1)
            _sync_kinematics()
            vel = torch.zeros((4, 6), device=dev)
            vel[:, 0] = 6.0
            u._robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=idx_all)
            for _ in range(8):
                env.step(act)
            assert float(u._robot.data.root_lin_vel_w.torch[0, 0] - u._robot.data.root_lin_vel_w.torch[1, 0]) > 0.05
        finally:
            env.close()


def test_goto_and_forest_curriculum_progression_and_isolation_on_gpu(monkeypatch):
    """Unbiased curriculum cohorts hold promotions through early crashes, isolate disturbances, and update forest masks."""
    import nexus_rl  # noqa: F401
    from isaaclab.app.sim_launcher import launch_simulation, validate_launch
    from isaaclab_tasks.utils import load_cfg_from_registry

    # 1. Real multi-step rollout across a level promotion: success_step_ratio=1.0 is attainable and early crashes don't demote.
    rcfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    rcfg.scene.num_envs, rcfg.init_randomize, rcfg.sim.device = 6, False, "cuda:0"
    rcfg.episode_length_s, rcfg.success_step_ratio = 0.4, 1.0  # 20 steps configured -> 19 attainable full-horizon steps
    rcfg.curriculum.enabled, rcfg.curriculum.initial_level = True, 0.0
    rcfg.curriculum.step_size, rcfg.curriculum.min_episodes = 0.5, 3
    rcfg.curriculum.promote_threshold, rcfg.curriculum.demote_threshold = 0.6, 0.3
    validate_launch(rcfg, LAUNCHER)
    with launch_simulation(rcfg, LAUNCHER):
        renv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=rcfg, render_mode=None)
        try:
            renv.reset()
            ru, dev = renv.unwrapped, renv.unwrapped.device
            hover = torch.tensor([[0.0, 0.0, 0.0, 0.0]] * 6, device=dev)
            # Manual mid-episode reset after 3 non-terminal steps must not enter the Exponential Moving Average (EMA).
            for _ in range(3):
                renv.step(hover)
            renv.reset()
            c1 = ru._in_cohort.clone()
            assert int(c1.sum()) == 3 and ru._curriculum.level == 0.0 and ru._curriculum.success_ema is None
            # Roll real episodes at level 0 with goals right at start pose -> Cohort 1 attains all 19/19 steps -> promote.
            ru._desired_pos_w.copy_(ru._robot.data.root_pos_w.torch)
            for _ in range(ru.max_episode_length - 1):
                ru._desired_pos_w.copy_(ru._robot.data.root_pos_w.torch)
                renv.step(hover)
            assert ru._curriculum.level == pytest.approx(0.5) and ru._curriculum.generation == 1
            # Cohort 2 rotated to the exact 3 unseen envs.
            assert torch.equal(ru._in_cohort, ~c1)
            c2_ids = torch.nonzero(ru._in_cohort, as_tuple=False).squeeze(-1)
            non_c2 = torch.nonzero(~ru._in_cohort, as_tuple=False).squeeze(-1)
            # Crash 1 cohort env and all 3 non-cohort envs early while the other 2 cohort envs fly to timeout.
            crash_ids = torch.cat([c2_ids[:1], non_c2]).to(torch.int32)
            crash_pose = ru._robot.data.root_pose_w.torch[crash_ids].clone()
            crash_pose[:, 2] = 0.01  # triggers real out-of-bounds termination (reset_terminated=True)
            ru._robot.write_root_pose_to_sim_index(root_pose=crash_pose, env_ids=crash_ids)
            ru._success_step_count[c2_ids[0]] = ru.max_episode_length  # termination must still count as failure
            ru._desired_pos_w.copy_(ru._robot.data.root_pos_w.torch)
            renv.step(hover)
            # Even after 4 early crashes (> min_episodes=3), cohort waits for the remaining 2 envs and never demotes.
            assert ru._curriculum.level == pytest.approx(0.5) and ru._cohort_done == 1 and ru._cohort_success == 0
            for _ in range(ru.max_episode_length - 1):
                ru._desired_pos_w.copy_(ru._robot.data.root_pos_w.torch)
                renv.step(hover)
            # Unbiased cohort rate is 2/3 >= 0.6 -> holds or promotes from 0.5, never demotes back to 0.0.
            assert ru._curriculum.level >= 0.5
            # Positive small success_step_ratio (19 * 0.05 < 1) still requires >= 1 goal step: 0-step timeouts demote.
            lvl_before = ru._curriculum.level
            ru.cfg.success_step_ratio = 0.05
            ru._episode_steps[:] = ru.max_episode_length - 1
            ru._success_step_count[:] = 0
            ru.reset_terminated[:], ru.reset_time_outs[:] = False, True
            ru._reset_idx(torch.arange(6, dtype=torch.int32, device=dev))
            assert ru._curriculum.level < lvl_before
            # Multi-env simultaneous automatic timeout with init_randomize=True never re-staggers episode_length_buf.
            ru.cfg.init_randomize = True
            ru._episode_steps[:] = ru.max_episode_length - 1
            ru.reset_terminated[:], ru.reset_time_outs[:] = False, True
            ru._reset_idx(torch.arange(6, dtype=torch.int32, device=dev))
            assert torch.equal(ru.episode_length_buf, torch.zeros(6, dtype=ru.episode_length_buf.dtype, device=dev))
        finally:
            renv.close()

    # 2. Single-env init_randomize=True starts full-horizon episodes and configured base drag scales cleanly.
    scfg = load_cfg_from_registry("Nexus-Quad-GoTo-Direct-v0", "env_cfg_entry_point")
    scfg.scene.num_envs, scfg.init_randomize, scfg.sim.device = 1, True, "cuda:0"
    scfg.episode_length_s = 0.1
    scfg.curriculum.enabled, scfg.curriculum.min_episodes = True, 1
    scfg.domain_randomization.enabled = True
    scfg.domain_randomization.airframe_linear_drag = (3.0, 0.0, 0.0)
    validate_launch(scfg, LAUNCHER)
    with launch_simulation(scfg, LAUNCHER):
        senv = gym.make("Nexus-Quad-GoTo-Direct-v0", cfg=scfg, render_mode=None)
        try:
            senv.reset()
            su, dev = senv.unwrapped, senv.unwrapped.device
            assert int(su.episode_length_buf[0]) == 0 and bool(su._in_cohort[0])
            # Automatic timeout reset on num_envs=1 restarts at step 0 and re-enrolls without re-staggering.
            for _ in range(su.max_episode_length - 1):
                _, _, _, trunc, _ = senv.step(torch.zeros((1, 4), device=dev))
            assert bool(trunc[0]) and int(su.episode_length_buf[0]) == 0 and bool(su._in_cohort[0])
            # Configured base linear drag sampled through _reset_idx scales cleanly on quad (no USD drag).
            for attr in ("thrust_scale_range", "drag_scale_range", "motor_scale_range"):
                setattr(su._dr, attr, (1.0, 1.0))
            su._dr.wind_force_range = (0.0, 0.0)
            vels = []
            idx0 = torch.tensor([0], dtype=torch.int32, device=dev)
            for scale in (0.2, 3.0):
                su._dr.airframe_drag_scale_range = (scale, scale)
                senv.reset()
                assert float(su._airframe_drag_scale[0]) == pytest.approx(scale)
                pose0 = su._robot.data.default_root_pose.torch.clone()
                pose0[:, :3] += su._terrain.env_origins
                su._robot.write_root_pose_to_sim_index(root_pose=pose0, env_ids=idx0)
                su._robot.write_root_velocity_to_sim_index(
                    root_velocity=torch.tensor([[6.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=dev), env_ids=idx0
                )
                for _ in range(3):
                    _, _, term, trunc, _ = senv.step(torch.zeros((1, 4), device=dev))
                    assert not bool(term[0]) and not bool(trunc[0])
                vels.append(float(su._robot.data.root_lin_vel_w.torch[0, 0]))
            assert vels[0] - vels[1] > 0.2 and vels[1] < 5.0
        finally:
            senv.close()

    # 3. Per-episode disturbance isolation, first-obs post-reset dropout isolation, and fair cohort rotation.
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
            gu, dev = genv.unwrapped, genv.unwrapped.device
            assert gu._curriculum.level == 0.0 and gu._curriculum.success_ema is None
            assert float((gu._desired_pos_w - gu._terrain.env_origins)[:, :2].abs().max().item()) <= 2.0 * 0.2 + 1e-5
            assert torch.allclose(gu._env_disturbance_scale, torch.zeros(4, device=dev))
            assert torch.allclose(gu._wind_force[:, :2], torch.zeros((4, 2), device=dev))
            # Staggered init_randomize starts aren't enrolled even when reserved, and enroll on their next full-horizon reset.
            with monkeypatch.context() as mp:
                mp.setattr(torch, "randperm", lambda n, device=None, **k: torch.arange(n, dtype=torch.long, device=device))  # fmt: skip
                mp.setattr(torch, "randint_like", lambda t, **k: torch.full_like(t, 5))
                gu._cohort_completed_counts.zero_()
                gu._reserve_cohort()
                gu._episode_steps[:] = 0
                gu.reset_terminated[:], gu.reset_time_outs[:] = False, False
                gu._reset_idx(torch.arange(4, dtype=torch.int32, device=dev))
            assert bool(gu._cohort_reserved[0]) and not bool(gu._in_cohort[0]) and int(gu.episode_length_buf[0]) == 5
            idx0 = torch.tensor([0], dtype=torch.int32, device=dev)
            gu._episode_steps[0], gu._success_step_count[0] = 5, 0
            gu.reset_terminated[0], gu.reset_time_outs[0] = False, True
            gu._reset_idx(idx0)
            assert gu._curriculum.level == 0.0 and gu._curriculum.success_ema is None
            assert bool(gu._in_cohort[0]) and int(gu.episode_length_buf[0]) == 0
            # Complete env 1 with timeout success -> promotes 0.0 -> 0.5; env 0 keeps disturbance_scale=0.0.
            idx1 = torch.tensor([1], dtype=torch.int32, device=dev)
            gu._cohort_reserved.fill_(False)
            gu._in_cohort.fill_(False)
            gu._cohort_done_mask.fill_(False)
            gu._cohort_completed_counts.zero_()
            gu._cohort_reserved[1] = gu._in_cohort[1] = True
            gu._cohort_done = gu._cohort_success = 0
            gu._episode_steps[1], gu._success_step_count[1] = 20, gu.max_episode_length
            gu.reset_terminated[1], gu.reset_time_outs[1] = False, True
            gu._reset_idx(idx1)
            assert gu._curriculum.level == pytest.approx(0.5) and gu._curriculum.generation == 1
            assert not bool(gu._in_cohort[1]) and not bool(gu._cohort_reserved[1])
            assert float(gu._env_disturbance_scale[0]) == 0.0 and float(gu._env_disturbance_scale[1]) == pytest.approx(0.5)  # fmt: skip
            assert float(gu._wind_force[0, 0]) == 0.0 and float(gu._wind_force[1, 0]) == pytest.approx(1.0)
            # Populate env 1's active dropout hold with v=5.0, then verify forced dropout holds it while env 0 (drop_p=0) updates live.
            v_stale = torch.zeros((4, 6), device=dev)
            v_stale[1, 0] = 5.0
            gu._robot.write_root_velocity_to_sim_index(root_velocity=v_stale, env_ids=torch.arange(4, dtype=torch.int32, device=dev))  # fmt: skip
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(4, device=dev))
                o1 = gu._get_observations()
            old_hold1 = gu._obs_hold[1].clone()
            torch.testing.assert_close(old_hold1, o1["policy"][1, :12], atol=0.0, rtol=0.0)
            assert float(old_hold1[:3].norm()) > 3.0
            v_new = torch.zeros((4, 6), device=dev)
            v_new[:, 0] = 3.0
            gu._robot.write_root_velocity_to_sim_index(root_velocity=v_new, env_ids=torch.arange(4, dtype=torch.int32, device=dev))  # fmt: skip
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(4, device=dev))
                o2 = gu._get_observations()
            torch.testing.assert_close(o2["policy"][0, :12], o2["critic"][0, :12], atol=1e-6, rtol=0.0)
            assert not torch.allclose(o2["policy"][0, :3], o1["policy"][0, :3])
            torch.testing.assert_close(o2["policy"][1, :12], old_hold1, atol=0.0, rtol=0.0)
            # Partial reset of env 1 must clear old_hold1 so even a forced dropout on the first obs delivers live post-reset state.
            gu._episode_steps[1] = 0
            gu.reset_terminated[1], gu.reset_time_outs[1] = False, False
            gu._reset_idx(idx1)
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(4, device=dev))
                o3 = gu._get_observations()
            assert not torch.allclose(o3["policy"][1, :3], old_hold1[:3], atol=0.5)
            torch.testing.assert_close(gu._obs_hold[1], o3["policy"][1, :12], atol=0.0, rtol=0.0)
            # Resetting the pre-reserved unseen env enrolls it; crashing it demotes 0.5 -> 0.0.
            nxt = int(torch.nonzero(gu._cohort_reserved, as_tuple=False).item())
            assert nxt != 1
            idx_nxt = torch.tensor([nxt], dtype=torch.int32, device=dev)
            gu._episode_steps[nxt] = 0
            gu._reset_idx(idx_nxt)
            assert bool(gu._in_cohort[nxt])
            gu._episode_steps[nxt], gu._success_step_count[nxt] = 20, 0
            gu.reset_terminated[nxt], gu.reset_time_outs[nxt] = True, False
            gu._reset_idx(idx_nxt)
            assert gu._curriculum.level == 0.0 and gu._curriculum.generation == 2
            # Manual full reset preserves reserved cohort [2, 3] and any completed outcomes inside that cohort.
            gu.cfg.init_randomize = False
            gu._cohort_target = 2
            gu._cohort_completed_counts[:] = torch.tensor([1, 1, 0, 0], dtype=torch.long, device=dev)
            gu._reserve_cohort()
            gu._episode_steps[:] = 0
            all4 = torch.arange(4, dtype=torch.int32, device=dev)
            gu._reset_idx(all4)
            assert gu._in_cohort.tolist() == [False, False, True, True]
            # Env 2 crashes, then manual full reset runs while env 3 is still flying: env 2 stays done and can't retry.
            gu._episode_steps[2], gu._success_step_count[2] = 5, 0
            gu.reset_terminated[2], gu.reset_time_outs[2] = True, False
            gu._reset_idx(torch.tensor([2], dtype=torch.int32, device=dev))
            assert gu._cohort_done == 1 and gu._cohort_success == 0 and bool(gu._cohort_done_mask[2])
            gu._episode_steps[:] = 1
            gu.reset_terminated[:], gu.reset_time_outs[:] = False, False
            gu._reset_idx(all4)
            assert gu._in_cohort.tolist() == [False, False, False, True]
            assert gu._cohort_done == 1 and bool(gu._cohort_done_mask[2])
            # Next full successes for both 2 and 3 score only env 3 (1/2 = 50%), so curriculum level stays at 0.0.
            gen_before = gu._curriculum.generation
            gu._episode_steps[:] = 20
            gu._success_step_count[:] = gu.max_episode_length
            gu.reset_terminated[:], gu.reset_time_outs[:] = False, True
            gu._reset_idx(all4)
            assert gu._cohort_completed_counts.tolist() == [1, 1, 1, 1]
            assert gu._curriculum.generation == gen_before and gu._curriculum.level == 0.0
            assert gu._curriculum.metrics()["Curriculum/success_ema"] == pytest.approx(0.5)
            # Async offset-pair regression: [0, 1] and [2, 3] time out on alternating ticks while cohorts mix and rotate.
            pair_a = torch.tensor([0, 1], dtype=torch.int32, device=dev)
            pair_b = torch.tensor([2, 3], dtype=torch.int32, device=dev)
            draws = iter([[0, 2, 1, 3], [0, 1], [0, 3, 1, 2], [0, 1], [0, 1, 2, 3]])
            with monkeypatch.context() as mp:
                mp.setattr(torch, "randperm", lambda n, device=None, **k: torch.tensor(next(draws), dtype=torch.long, device=device))  # fmt: skip
                gu._cohort_completed_counts.zero_()
                gu._reserve_cohort()
                for pair in (pair_a, pair_b):
                    gu._episode_steps[pair] = 0
                    gu.reset_terminated[pair], gu.reset_time_outs[pair] = False, False
                    gu._reset_idx(pair)
                seen_cohorts: list[list[int]] = [
                    torch.nonzero(gu._cohort_reserved, as_tuple=False).squeeze(-1).tolist()
                ]
                seen_counts: list[list[int]] = []
                for tick in range(11):
                    pair = pair_a if tick % 2 == 0 else pair_b
                    prev_counts = gu._cohort_completed_counts.tolist()
                    gu._episode_steps[pair] = 20
                    gu._success_step_count[pair] = gu.max_episode_length
                    gu.reset_terminated[pair], gu.reset_time_outs[pair] = False, True
                    gu._reset_idx(pair)
                    now_counts = gu._cohort_completed_counts.tolist()
                    if now_counts != prev_counts:
                        seen_counts.append(now_counts)
                        if len(seen_counts) < 4:
                            seen_cohorts.append(torch.nonzero(gu._cohort_reserved, as_tuple=False).squeeze(-1).tolist())
                assert seen_cohorts == [[0, 2], [1, 3], [0, 3], [1, 2]]
                assert seen_counts == [[1, 0, 1, 0], [1, 1, 1, 1], [2, 1, 1, 2], [2, 2, 2, 2]]
        finally:
            genv.close()

    # 4. Forest scaled goals stay clear of active trees, depth obs drops masked trunks and honors dropout, and rotation holds.
    fcfg = load_cfg_from_registry("Nexus-Quad-Forest-Direct-v0", "env_cfg_entry_point")
    fcfg.scene.num_envs, fcfg.num_trees, fcfg.init_randomize, fcfg.sim.device = 3, 6, False, "cuda:0"
    fcfg.use_depth_obs = True
    fcfg.depth_width, fcfg.depth_height = 9, 9
    fcfg.domain_randomization.enabled = True
    fcfg.domain_randomization.obs_dropout_prob = 0.9
    fcfg.curriculum.enabled, fcfg.curriculum.initial_level = True, 0.0
    fcfg.curriculum.step_size, fcfg.curriculum.min_episodes = 0.5, 1
    fcfg.curriculum.obstacle_density_range = (0.3, 1.0)
    fcfg.curriculum.target_distance_scale_range = (0.4, 1.0)
    fcfg.curriculum.disturbance_scale_range = (1.0, 1.0)
    validate_launch(fcfg, LAUNCHER)
    with launch_simulation(fcfg, LAUNCHER):
        fenv = gym.make("Nexus-Quad-Forest-Direct-v0", cfg=fcfg, render_mode=None)
        try:
            obs, _ = fenv.reset()
            fu, dev = fenv.unwrapped, fenv.unwrapped.device
            g0 = fu._desired_pos_w - fu._terrain.env_origins
            assert float(g0[:, 0].min()) >= 4.6 - 1e-5 and float(g0[:, 0].max()) <= 5.2 + 1e-5
            assert float(fu._oracle.signed_clearance(g0).min()) >= fcfg.clear_radius - fcfg.airframe_radius - 1e-4
            near = obs["critic"][:, 16:].reshape(3, 4, 3)
            torch.testing.assert_close(near[:, 2:, :2], torch.zeros((3, 2, 2), device=dev), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(near[:, 2:, 2], torch.full((3, 2), 100.0, device=dev), atol=1e-5, rtol=0.0)
            # Rotating cohorts: initial reserved env e0 promotes 0.0 -> 0.5, next reserved unseen e2 promotes 0.5 -> 1.0;
            # e0 then resets at level 1.0 while the third env e1 stays untouched at level 0.0.
            e0 = int(torch.nonzero(fu._in_cohort, as_tuple=False).item())
            fu._episode_steps[e0], fu._success_step_count[e0] = 20, fu.max_episode_length
            fu.reset_terminated[e0], fu.reset_time_outs[e0] = False, True
            fu._reset_idx(torch.tensor([e0], dtype=torch.int32, device=dev))
            assert fu._curriculum.level == pytest.approx(0.5) and not bool(fu._in_cohort[e0])
            e2 = int(torch.nonzero(fu._cohort_reserved, as_tuple=False).item())
            e1 = next(i for i in range(3) if i not in (e0, e2))
            fu._episode_steps[e2] = 0
            fu._reset_idx(torch.tensor([e2], dtype=torch.int32, device=dev))
            assert bool(fu._in_cohort[e2])
            fu._episode_steps[e2], fu._success_step_count[e2] = 20, fu.max_episode_length
            fu.reset_terminated[e2], fu.reset_time_outs[e2] = False, True
            fu._reset_idx(torch.tensor([e2], dtype=torch.int32, device=dev))
            assert fu._curriculum.level == pytest.approx(1.0)
            fu._episode_steps[e0] = 0
            fu._reset_idx(torch.tensor([e0], dtype=torch.int32, device=dev))
            g_after = fu._desired_pos_w - fu._terrain.env_origins
            assert float(g_after[e0, 0]) >= 11.5 - 1e-5 and float(g_after[e0, 0]) <= 13.0 + 1e-5
            # set_forest_layout immediately recomputes active_mask per env's current level and refreshes the depth view:
            # tree 0 at (4.9, 0) sits inside e1's level-0 goal (masked -> depth 1.0) yet active in e0 (depth < 0.5).
            custom_c = torch.tensor([[[4.9, 0.0], [2.5, 4.0], [7.5, 4.0], [8.5, 4.0], [9.2, 4.0], [9.6, 4.0]]] * 3, device=dev)  # fmt: skip
            fu.set_forest_layout(custom_c, torch.full((3, 6), 0.35, device=dev), torch.full((3, 6), 5.0, device=dev))
            assert bool(fu._oracle.active_mask[e0, 0]) and int(fu._env_active_trees[e0]) == 6
            assert not bool(fu._oracle.active_mask[e1, 0]) and int(fu._env_active_trees[e1]) == 2
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.ones(3, device=dev))  # live (no dropout)
                depth_obs = fu._get_observations()["policy"][:, 16:].reshape(3, 9, 9)
            assert float(depth_obs[e0, 4, 4]) < 0.5 and float(depth_obs[e1, 4, 4]) > 0.99
            # Depth frame dropout holds the earlier frame when dropped, and partial reset releases only resetting envs.
            pose_close = fu._robot.data.default_root_pose.torch.clone()
            pose_close[:, :3] += fu._terrain.env_origins
            pose_close[e0, 0] += 2.0  # move e0 2 m closer to trunk at 4.9 m
            fu._robot.write_root_pose_to_sim_index(root_pose=pose_close, env_ids=torch.arange(3, dtype=torch.int32, device=dev))  # fmt: skip
            fu.sim.forward()
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(3, device=dev))  # force dropout
                depth_drop = fu._get_observations()["policy"][:, 16:].reshape(3, 9, 9)
            torch.testing.assert_close(depth_drop[e0], depth_obs[e0], atol=1e-6, rtol=0.0)
            # Partial reset of e1 activates tree 0 and releases e1's held frame while e0 still holds its dropped frame.
            # Lowering obs_dropout_prob before resetting e1 applies only to e1; untouched e0 keeps its 0.9 dropout probability.
            fu._dr.obs_dropout_prob = 0.1
            fu._episode_steps[e1] = 0
            fu._reset_idx(torch.tensor([e1], dtype=torch.int32, device=dev))
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.full((3,), 0.5, device=dev))
                depth_after = fu._get_observations()["policy"][:, 16:].reshape(3, 9, 9)
            assert bool(fu._last_obs_drop[e0]) and not bool(fu._last_obs_drop[e1])
            assert bool(fu._oracle.active_mask[e1, 0]) and float(depth_after[e1, 4, 4]) < 0.5
            torch.testing.assert_close(depth_after[e0], depth_obs[e0], atol=1e-6, rtol=0.0)
            # Second observation after e1's reset exercises e1's stored 0.1 dropout probability: draw 0.5 stays live while 0.05 drops.
            pose_e1 = fu._robot.data.root_pose_w.torch[e1 : e1 + 1].clone()
            pose_e1[0, 0] += 1.0
            fu._robot.write_root_pose_to_sim_index(root_pose=pose_e1, env_ids=torch.tensor([e1], dtype=torch.int32, device=dev))  # fmt: skip
            fu.sim.forward()
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.full((3,), 0.5, device=dev))
                depth_e1_second = fu._get_observations()["policy"][:, 16:].reshape(3, 9, 9)
            assert bool(fu._last_obs_drop[e0]) and not bool(fu._last_obs_drop[e1])
            assert float(depth_e1_second[e1, 4, 4]) < float(depth_after[e1, 4, 4]) - 0.05
            torch.testing.assert_close(depth_e1_second[e0], depth_obs[e0], atol=1e-6, rtol=0.0)
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.full((3,), 0.05, device=dev))
                depth_e1_drop = fu._get_observations()["policy"][:, 16:].reshape(3, 9, 9)
            assert bool(fu._last_obs_drop[e0]) and bool(fu._last_obs_drop[e1])
            torch.testing.assert_close(depth_e1_drop[e1], depth_e1_second[e1], atol=1e-6, rtol=0.0)
            # Mutating obs_dropout_prob or dynamics ranges to invalid bounds fails before changing reset state.
            saved_probs = fu._env_obs_dropout_prob.clone()
            saved_valid = fu._obs_valid.clone()
            saved_drag = fu._airframe_drag_scale.clone()
            saved_inertia = fu._inertia_scale.clone()
            fu._curriculum.cfg.disturbance_scale_range = (2.0, 2.0)
            fu._dr.obs_dropout_prob = 0.5
            with pytest.raises(ValueError, match="obs_dropout_prob"):
                fu._reset_idx(torch.tensor([e1], dtype=torch.int32, device=dev))
            fu._curriculum.cfg.disturbance_scale_range = (1.0, 1.0)
            fu._dr.obs_dropout_prob = 0.1
            fu._dr.airframe_drag_scale_range = (-0.2, -0.2)
            with pytest.raises(ValueError, match="airframe_drag_scale_range"):
                fu._reset_idx(torch.tensor([e1], dtype=torch.int32, device=dev))
            fu._dr.airframe_drag_scale_range = (1.0, 1.0)
            fu._dr.inertia_scale_range = (1.5, 0.5)
            with pytest.raises(ValueError, match="inertia_scale_range"):
                fu._reset_idx(torch.tensor([e1], dtype=torch.int32, device=dev))
            fu._dr.inertia_scale_range = (1.0, 1.0)
            torch.testing.assert_close(fu._env_obs_dropout_prob, saved_probs)
            torch.testing.assert_close(fu._airframe_drag_scale, saved_drag)
            torch.testing.assert_close(fu._inertia_scale, saved_inertia)
            assert torch.equal(fu._obs_valid, saved_valid)
            # Disabling dropout for e1 keeps e1 live even on draw 0.0 while untouched e0 keeps holding its dropped frame.
            fu._dr.obs_dropout_prob = 0.0
            fu._episode_steps[e1] = 0
            fu._reset_idx(torch.tensor([e1], dtype=torch.int32, device=dev))
            with monkeypatch.context() as mp:
                mp.setattr(torch, "rand", lambda *a, **k: torch.zeros(3, device=dev))
                obs_zero = fu._get_observations()["policy"]
            assert bool(fu._last_obs_drop[e0]) and not bool(fu._last_obs_drop[e1])
            assert float(obs_zero[e1, 16:].reshape(9, 9)[4, 4]) < 0.5
            torch.testing.assert_close(obs_zero[e0, 16:].reshape(9, 9), depth_obs[e0], atol=1e-6, rtol=0.0)
            fu._dr.obs_dropout_prob = 0.9
            # Non-divisible cohort rotation (3 envs, cohort_target=2): every env enrolls equally across 3 cohorts,
            # manual reset across a wrap keeps env 2 queued, and async crash can't count env 2 twice in one cohort.
            fu._cohort_target = 2
            fu._cohort_completed_counts.zero_()
            fu._reserve_cohort()
            fu._episode_steps[:] = 0
            all3 = torch.arange(3, dtype=torch.int32, device=dev)
            counts = [0, 0, 0]
            fu._reset_idx(all3)
            for _ in range(3):
                enrolled = torch.nonzero(fu._in_cohort, as_tuple=False).squeeze(-1).tolist()
                assert len(enrolled) == 2
                for e in enrolled:
                    counts[e] += 1
                fu._episode_steps[:] = 20
                fu._success_step_count[:] = fu.max_episode_length
                fu.reset_terminated[:], fu.reset_time_outs[:] = False, True
                fu._reset_idx(all3)
            assert counts == [2, 2, 2]
            # Wrap + manual full reset: after [0, 1] finishes (counts=[1, 1, 0]), reservation selects env 2; interrupting keeps it.
            fu._cohort_completed_counts[:] = torch.tensor([1, 1, 0], dtype=torch.long, device=dev)
            fu._reserve_cohort()
            fu._episode_steps[:] = 0
            fu._reset_idx(all3)
            assert bool(fu._in_cohort[2]) and int(fu._in_cohort.sum()) == 2
            fu._episode_steps[:] = 1
            fu.reset_terminated[:], fu.reset_time_outs[:] = False, False
            fu._reset_idx(all3)
            assert bool(fu._in_cohort[2]) and int(fu._in_cohort.sum()) == 2
            # Async wrap check: after [0, 1] finishes, env 2 resets alone and crashes twice; must not double-count.
            fu._cohort_completed_counts[:] = torch.tensor([1, 1, 0], dtype=torch.long, device=dev)
            fu._reserve_cohort()
            idx2 = torch.tensor([2], dtype=torch.int32, device=dev)
            fu._episode_steps[2] = 0
            fu._reset_idx(idx2)
            assert bool(fu._in_cohort[2]) and fu._cohort_done == 0
            for _ in range(2):
                fu._episode_steps[2], fu._success_step_count[2] = 10, 0
                fu.reset_terminated[2], fu.reset_time_outs[2] = True, False
                fu._reset_idx(idx2)
            assert fu._cohort_done == 1 and bool(fu._cohort_done_mask[2]) and not bool(fu._in_cohort[2])
            # Mask enforces positive airframe clearance even when clear_radius < airframe_radius.
            fu.cfg.clear_radius = 0.2
            fu._env_forest_level[1] = 0.0
            near_c = custom_c.clone()
            near_c[1, 0] = torch.tensor([5.7, 0.0], device=dev)  # 0.5 m from level-0 goal edge 5.2 (r+airframe=0.65)
            fu.set_forest_layout(near_c, torch.full((3, 6), 0.25, device=dev), torch.full((3, 6), 5.0, device=dev))
            assert not bool(fu._oracle.active_mask[1, 0])
        finally:
            fenv.close()
