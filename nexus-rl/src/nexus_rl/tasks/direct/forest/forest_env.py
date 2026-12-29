"""Forest canopy avoidance environment on standalone Newton with batched Warp depth sensing."""

from __future__ import annotations

import isaaclab.sim as sim_utils
import newton
import numpy as np
import torch
import warp as wp
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.configclass import configclass
from isaaclab_newton.physics.newton_manager import PhysicsEvent

from nexus_uav import SimTime, WarpCameraSensor
from nexus_uav.examples._lib.observation import OBS_DIM

from ..goto.goto_env import GoToEnv, GoToEnvCfg
from ..goto.quadcopter_newton import QuadcopterSceneCfg
from .contact_oracle import ContactOracle, sample_forest_layout


def _clean(t: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def _spawn_forest_cylinders(prim_path: str, cfg: TreesSpawnerCfg, translation=None, orientation=None):
    """Author ``cfg.num_trees`` template Universal Scene Description (USD) cylinders under ``prim_path``."""
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = sim_utils.get_current_stage()
    root = UsdGeom.Xform.Define(stage, prim_path)
    for j in range(cfg.num_trees):
        cyl = UsdGeom.Cylinder.Define(stage, f"{prim_path}/tree_{j}")
        cyl.GetAxisAttr().Set("Z")
        cyl.GetRadiusAttr().Set(0.25)
        cyl.GetHeightAttr().Set(4.0)
        cyl.AddTranslateOp().Set(Gf.Vec3d(3.0 + j, 0.0, 2.0))
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return root.GetPrim()


@configclass
class TreesSpawnerCfg(sim_utils.SpawnerCfg):
    func = _spawn_forest_cylinders
    num_trees: int = 10


@configclass
class ForestSceneCfg(QuadcopterSceneCfg):
    forest: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Forest", spawn=TreesSpawnerCfg())


@configclass
class ForestAvoidanceEnvCfg(GoToEnvCfg):
    """Vehicle-agnostic forest canopy avoidance task configuration."""

    episode_length_s: float = 15.0
    scene: ForestSceneCfg = ForestSceneCfg(num_envs=1024, env_spacing=16.0)
    num_trees: int = 10
    x_range: tuple[float, float] = (2.0, 10.0)
    y_range: tuple[float, float] = (-3.5, 3.5)
    radius_range: tuple[float, float] = (0.15, 0.35)
    height_range: tuple[float, float] = (4.0, 6.0)
    min_spacing: float = 0.8
    clear_radius: float = 1.5
    forest_seed: int = 0
    goal_bounds: tuple[tuple[float, float], ...] = ((11.5, 13.0), (-2.0, 2.0), (1.0, 2.2))
    altitude_bounds: tuple[float, float] = (0.1, 4.0)
    corridor_y_limit: float = 3.5
    airframe_radius: float = 0.40
    airframe_half_height: float = 0.15
    collision_penalty: float = -10.0
    clearance_margin_m: float = 0.6
    clearance_reward_scale: float = -4.0
    progress_reward_scale: float = 4.0
    privileged_nearest_k: int = 4
    use_depth_obs: bool = True
    depth_width: int = 24
    depth_height: int = 16
    depth_max_range_m: float = 12.0
    depth_cam_offset_x: float = 0.18

    def sync_derived(self) -> None:
        """Recompute spawner tree count and observation spaces after config mutations."""
        if self.num_trees < 0 or self.privileged_nearest_k < 0:
            raise ValueError("num_trees and privileged_nearest_k must be non-negative")
        if self.use_depth_obs and (self.depth_width < 1 or self.depth_height < 1 or self.depth_max_range_m <= 0.0):
            raise ValueError("depth_width, depth_height, and depth_max_range_m must be positive")
        self.scene.forest.spawn.num_trees = self.num_trees
        base_dim = OBS_DIM + int(self.action_space) if self.prev_action_obs else OBS_DIM
        dr_extra = self.domain_randomization.privileged_extra_dim()
        self.observation_space = base_dim + (self.depth_height * self.depth_width if self.use_depth_obs else 0)
        self.state_space = base_dim + dr_extra + 3 * self.privileged_nearest_k

    def __post_init__(self):
        super().__post_init__()
        self.sync_derived()


class ForestAvoidanceEnv(GoToEnv):
    """Forest canopy avoidance task with swept-volume collision termination and batched Warp depth."""

    cfg: ForestAvoidanceEnvCfg

    def _setup_scene(self) -> None:
        super()._setup_scene()

        def _visible_only(_payload=None) -> None:
            builder, flag = self.sim.backend_manager.builder, int(newton.ShapeFlags.VISIBLE)
            for idx, label in enumerate(builder.shape_label):
                if "/Forest/tree_" in str(label):
                    builder.shape_flags[idx] = flag

        self.sim.backend_manager.register_callback(_visible_only, PhysicsEvent.MODEL_INIT, wrap_weak_ref=False)

    def _configure_gym_env_spaces(self) -> None:
        self.cfg.sync_derived()
        super()._configure_gym_env_spaces()

    def __init__(self, cfg: ForestAvoidanceEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.sync_derived()
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        for key in ("progress", "clearance", "collision"):
            self._episode_sums[key] = torch.zeros(n, device=dev)
        self._tree_shape_indices = self._find_tree_shape_indices()
        sx, sy = cfg.scene.robot.init_state.pos[:2]
        pad = cfg.init_pos_xy if cfg.init_randomize else 0.0
        gx_lo, gx_hi = cfg.goal_bounds[0]
        gy_lo, gy_hi = cfg.goal_bounds[1]
        zones = (
            (sx - pad, sx + pad, sy - pad, sy + pad, cfg.clear_radius),
            (gx_lo, gx_hi, gy_lo, gy_hi, cfg.clear_radius),
        )
        gen = torch.Generator().manual_seed(int(cfg.forest_seed))
        centers, radii, heights = sample_forest_layout(
            n, cfg.num_trees, cfg.x_range, cfg.y_range, cfg.radius_range, cfg.height_range,
            min_spacing=cfg.min_spacing, clear_zones=zones, generator=gen, device=dev,
        )  # fmt: skip
        self._oracle = ContactOracle(centers, radii, heights, cfg.airframe_radius, cfg.airframe_half_height)
        self._full_centers = centers.clone()
        self._full_radii = radii.clone()
        self._full_heights = heights.clone()
        self._env_active_trees = torch.full((n,), cfg.num_trees, dtype=torch.long, device=dev)
        self._env_forest_level = torch.full((n,), self._curriculum.level, dtype=torch.float64, device=dev)
        self._depth_cam: WarpCameraSensor | None = None
        self._depth_torch: torch.Tensor | None = None
        self._depth_hold = (
            torch.ones((n, cfg.depth_height * cfg.depth_width), device=dev) if cfg.use_depth_obs else None
        )
        self._depth_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self._render_tick = 0
        self.set_forest_layout(centers, radii, heights)
        if self._curriculum.enabled:
            self._apply_obstacle_curriculum(torch.arange(n, dtype=torch.long, device=dev))
        self._prev_pos_local = self._local_pos().clone()
        self._last_clearance = torch.full((n,), float("inf"), device=dev)
        self._last_collision = torch.zeros(n, dtype=torch.bool, device=dev)
        self._min_clearance = torch.full((n,), float("inf"), device=dev)
        if cfg.use_depth_obs:
            self._depth_cam, self._depth_torch = self._build_depth_camera()

    def _find_tree_shape_indices(self) -> np.ndarray:
        model, m = self._backend.model, self.cfg.num_trees
        table = np.full((self.num_envs, m), -1, dtype=np.int64)
        for si, (label, world) in enumerate(zip(model.shape_label, model.shape_world.numpy(), strict=True)):
            if "/Forest/tree_" in str(label):
                ti = int(str(label).rsplit("/Forest/tree_", 1)[1].split("/", 1)[0])
                if 0 <= int(world) < self.num_envs and 0 <= ti < m:
                    table[int(world), ti] = si
        if m > 0 and (table < 0).any():
            raise RuntimeError("Failed to locate all forest tree cylinder shapes in the Newton model")
        return table

    def _build_depth_camera(self) -> tuple[WarpCameraSensor, torch.Tensor]:
        from pxr import Gf, Usd, UsdGeom

        model = self._backend.model
        base = str(model.body_label[int(self._chain.bases.numpy()[0])])
        parent = "/Robot/" + base.split("/Robot/", 1)[1] if "/Robot/" in base else base
        cam_path, stage = f"{parent}/DepthCam", Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage, parent)
        prim = UsdGeom.Camera.Define(stage, cam_path)
        prim.GetFocalLengthAttr().Set(18.0)
        prim.GetHorizontalApertureAttr().Set(36.0)
        # Forward Right Down (FRD) uses thrust_sign < 0 (up is -Z, right is +Y); Forward Left Up (FLU) flips both.
        s = 1.0 if self.cfg.thrust_sign < 0.0 else -1.0
        prim.AddTransformOp().Set(Gf.Matrix4d(0, s, 0, 0, 0, 0, -s, 0, -1, 0, 0, 0, self.cfg.depth_cam_offset_x, 0, 0, 1))  # fmt: skip
        cam = WarpCameraSensor(
            model, cam_path, stage=stage, num_envs=self.num_envs, width=self.cfg.depth_width,
            height=self.cfg.depth_height, rate=0.0, backend="warp",
            device_output=True, output_color=False, output_depth=True,
        )  # fmt: skip
        assert cam.out_depth is not None
        cam.out_depth.buffer = wp.zeros(cam.out_depth.shape, dtype=cam.out_depth.type, device=model.device)
        return cam, wp.to_torch(cam.out_depth.buffer)

    def _sync_forest_shapes(self, env_ids: torch.Tensor | None = None) -> None:
        """Write Newton cylinder transforms and scales from ``_full_*`` respecting ``_oracle.active_mask``."""
        if self.cfg.num_trees == 0:
            return
        model, origins = self._backend.model, self.scene.env_origins.cpu().numpy()
        active_np = self._oracle.active_mask.cpu().numpy()
        c_np = self._full_centers.cpu().numpy().copy()
        c_np[~active_np] = 1.0e4
        r_np, half_h = self._full_radii.cpu().numpy(), 0.5 * self._full_heights.cpu().numpy()
        xfs, scs = model.shape_transform.numpy().copy(), model.shape_scale.numpy().copy()
        if env_ids is None:
            idx = self._tree_shape_indices.ravel()
            xfs[idx, :3] = (origins[:, None, :] + np.concatenate([c_np, half_h[..., None]], axis=-1)).reshape(-1, 3)
            xfs[idx, 3:6], xfs[idx, 6] = 0.0, 1.0
            scs[idx, 0], scs[idx, 1], scs[idx, 2] = r_np.ravel(), half_h.ravel(), 0.0
        else:
            e_np = env_ids.detach().cpu().numpy().astype(np.int64)
            idx = self._tree_shape_indices[e_np].ravel()
            pos3 = origins[e_np, None, :] + np.concatenate([c_np[e_np], half_h[e_np, ..., None]], axis=-1)
            xfs[idx, :3] = pos3.reshape(-1, 3)
            xfs[idx, 3:6], xfs[idx, 6] = 0.0, 1.0
            scs[idx, 0], scs[idx, 1], scs[idx, 2] = r_np[e_np].ravel(), half_h[e_np].ravel(), 0.0
        model.shape_transform.assign(xfs)
        model.shape_scale.assign(scs)
        if self._depth_cam is not None:
            self._depth_cam.on_reset(env_ids)

    def _compute_active_mask(self, idx: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
        """Compute per-environment active obstacle masks from each environment's episode difficulty level."""
        sx = float(self.cfg.scene.robot.init_state.pos[0])
        lo_x, hi_x = self.cfg.goal_bounds[0]
        gy_lo, gy_hi = self.cfg.goal_bounds[1]
        c, r = self._full_centers[idx], self._full_radii[idx]
        lvl_list = levels.detach().cpu().tolist()
        t_scales = torch.tensor(
            [self._curriculum.target_distance_scale_at(lv) for lv in lvl_list], dtype=c.dtype, device=self.device
        )
        k_env = torch.tensor(
            [self._curriculum.active_count_at(self.cfg.num_trees, lv) for lv in lvl_list],
            dtype=torch.long,
            device=self.device,
        )
        gx_lo = (sx + (lo_x - sx) * t_scales).unsqueeze(-1)
        gx_hi = (sx + (hi_x - sx) * t_scales).unsqueeze(-1)
        dx = (gx_lo - c[..., 0]).clamp_min(0.0) + (c[..., 0] - gx_hi).clamp_min(0.0)
        dy = (gy_lo - c[..., 1]).clamp_min(0.0) + (c[..., 1] - gy_hi).clamp_min(0.0)
        min_clear = max(float(self.cfg.clear_radius), float(self.cfg.airframe_radius) + 1.0e-3)
        clear_of_goal = torch.hypot(dx, dy) >= (r + min_clear)
        rank = torch.cumsum(clear_of_goal.to(torch.long), dim=1)
        return clear_of_goal & (rank <= k_env.unsqueeze(-1))

    def set_forest_layout(self, centers_xy: torch.Tensor, radii: torch.Tensor, heights: torch.Tensor) -> None:
        """Update both :class:`ContactOracle` and Newton cylinder shapes to match a per-environment layout."""
        self._oracle.update(centers_xy, radii, heights)
        self._full_centers.copy_(self._oracle.centers_xy)
        self._full_radii.copy_(self._oracle.radii)
        self._full_heights.copy_(self._oracle.heights)
        if self._curriculum.enabled and self.cfg.num_trees > 0:
            all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
            mask = self._compute_active_mask(all_ids, self._env_forest_level)
            self._env_active_trees.copy_(mask.sum(dim=1))
            self._oracle.set_active_mask(mask)
        self._sync_forest_shapes(None)

    def _scaled_goal_x_range(self) -> tuple[float, float]:
        """Goal X bounds scaled from the start X position by the active curriculum target distance scale."""
        sx = float(self.cfg.scene.robot.init_state.pos[0])
        lo, hi = self.cfg.goal_bounds[0]
        scale = self._curriculum.target_distance_scale if self._curriculum.enabled else 1.0
        return (sx + (lo - sx) * scale, sx + (hi - sx) * scale)

    def _apply_obstacle_curriculum(self, env_ids: torch.Tensor) -> None:
        """Apply the curriculum active obstacle mask to resetting environments while keeping the scaled goal clear."""
        idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if idx.numel() == 0 or self.cfg.num_trees == 0:
            return
        self._env_forest_level[idx] = self._curriculum.level
        new_mask = self._compute_active_mask(idx, self._env_forest_level[idx])
        mask = self._oracle.active_mask.clone()
        changed = (new_mask != mask[idx]).any(dim=1)
        if not bool(changed.any()):
            return
        upd = idx[changed]
        mask[upd] = new_mask[changed]
        self._env_active_trees[upd] = mask[upd].sum(dim=1)
        self._oracle.set_active_mask(mask)
        self._sync_forest_shapes(upd)

    def _local_pos(self) -> torch.Tensor:
        return self._robot.data.root_pos_w.torch - self._terrain.env_origins

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._prev_pos_local.copy_(self._local_pos())
        super()._pre_physics_step(actions)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        d, pos = self._robot.data, self._local_pos()
        clear = self._oracle.signed_clearance(pos)
        self._last_clearance = clear
        self._last_collision = self._oracle.swept_collision(self._prev_pos_local, pos) | (clear <= 0.0)
        eff = torch.where(self._last_collision, torch.minimum(clear, torch.zeros_like(clear)), clear)
        self._min_clearance = torch.where(torch.isfinite(eff), torch.minimum(self._min_clearance, eff), self._min_clearance)  # fmt: skip
        lo_z, hi_z = self.cfg.altitude_bounds
        oob = (pos[:, 2] < lo_z) | (pos[:, 2] > hi_z) | (pos[:, 1].abs() > self.cfg.corridor_y_limit)
        states = (d.root_pos_w.torch, d.root_lin_vel_w.torch, d.root_ang_vel_w.torch, d.root_quat_w.torch)
        diverged = torch.stack([~torch.isfinite(t).all(dim=1) for t in states]).any(dim=0)
        return self._last_collision | oob | diverged, time_out

    def _get_rewards(self) -> torch.Tensor:
        base_rew = super()._get_rewards()
        pos, goal = self._local_pos(), self._desired_pos_w - self._terrain.env_origins
        prev_d, curr_d = torch.linalg.vector_norm(goal - self._prev_pos_local, dim=1), torch.linalg.vector_norm(goal - pos, dim=1)  # fmt: skip
        progress = _clean((prev_d - curr_d).clamp(-1.0, 1.0) * self.cfg.progress_reward_scale)
        m = self.cfg.clearance_margin_m
        clear = torch.zeros_like(base_rew)
        if m > 0.0:
            clear = _clean(((m - self._last_clearance).clamp(0.0, m) / m).square() * self.cfg.clearance_reward_scale * self.step_dt)  # fmt: skip
        coll = self._last_collision.float() * self.cfg.collision_penalty
        self._episode_sums["progress"] += progress
        self._episode_sums["clearance"] += clear
        self._episode_sums["collision"] += coll
        return _clean(base_rew + progress + clear + coll)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        parent_obs = super()._get_observations()
        base = parent_obs["policy"]
        critic_base = parent_obs.get("critic", base)
        policy = base
        if self._depth_cam is not None and self._depth_torch is not None:
            self._render_tick += 1
            t = SimTime(time_ns=self._render_tick * 1_000_000, step_index=self._render_tick)
            self._depth_cam.sample(self._backend.state_0, t)
            raw = self._depth_torch
            norm = (raw / self.cfg.depth_max_range_m).clamp(0.0, 1.0)
            depth = torch.where(torch.isfinite(raw) & (raw > 0.0), norm, torch.ones_like(raw))
            flat_depth = depth.reshape(self.num_envs, -1)
            if self._depth_hold is not None:
                drop_d = self._last_obs_drop & self._depth_valid
                flat_depth = torch.where(drop_d.unsqueeze(-1), self._depth_hold, flat_depth)
                self._depth_hold.copy_(flat_depth)
                self._depth_valid.fill_(True)
            policy = torch.cat([base, flat_depth], dim=-1)
        if self.cfg.privileged_nearest_k > 0:
            near = self._oracle.nearest_obstacles(self._local_pos(), self.cfg.privileged_nearest_k)
            critic = torch.cat([critic_base, near.reshape(self.num_envs, -1)], dim=-1)
        else:
            critic = critic_base
        return {"policy": policy, "critic": critic}

    def _reset_idx(self, env_ids) -> None:
        ids = wp.to_torch(self._robot._ALL_INDICES) if env_ids is None else env_ids
        coll_count = int(torch.count_nonzero(self._last_collision[ids]).item())
        finite_clear = self._min_clearance[ids][torch.isfinite(self._min_clearance[ids])]
        super()._reset_idx(ids)
        if self._curriculum.enabled:
            self._apply_obstacle_curriculum(ids)
            self.extras["log"]["Curriculum/active_trees"] = float(self._env_active_trees.float().mean().item())
        self.extras["log"]["Episode_Termination/collision"] = coll_count
        if finite_clear.numel() > 0:
            self.extras["log"]["Metrics/min_clearance"] = float(finite_clear.amin().item())
        gx_lo, gx_hi = self._scaled_goal_x_range()
        goal = torch.empty((len(ids), 3), device=self.device)
        goal[:, 0].uniform_(gx_lo, gx_hi)
        goal[:, 1].uniform_(*self.cfg.goal_bounds[1])
        goal[:, 2].uniform_(*self.cfg.goal_bounds[2])
        self._desired_pos_w[ids] = goal + self._terrain.env_origins[ids]
        self._prev_pos_local[ids] = self._local_pos()[ids]
        self._last_collision[ids] = False
        self._last_clearance[ids] = float("inf")
        self._min_clearance[ids] = float("inf")
        self._depth_valid[ids] = False
        if self._depth_hold is not None:
            self._depth_hold[ids] = 1.0
        if self._depth_cam is not None:
            self._depth_cam.on_reset(ids)
