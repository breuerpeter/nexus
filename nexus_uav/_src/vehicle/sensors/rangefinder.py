"""Single-beam raycast rangefinder sensor backed by Newton's shape Bounding Volume Hierarchy (BVH).

Fires one ray along the mount's bore axis (default downward ``-Z`` in body Forward Left Up (FLU)
axes, MAVLink ``MAV_SENSOR_ROTATION_PITCH_270 = 25``) against the live Newton model on CPU or CUDA
via ``SensorCamera`` (Warp backend), skipping shapes on the sensor's parent body and intersecting
ground-plane shapes analytically so visible and collision-only planes return exact altitude.

Out-of-range encoding matches MAVLink ``DISTANCE_SENSOR`` and PX4's rangefinder checks: hits below
``min_range`` report ``0.0`` m, misses or hits past ``max_range`` report ``max_range + 1.0`` m, and
valid hits clamp noisy readings into ``[min_range, max_range]``.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
import warp as wp
from newton import GeoType, ShapeFlags
from scipy.spatial.transform import Rotation

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import RangeSample
from nexus_uav._src.core.signals import Signal, as_env_ids

from . import rate as due_rule
from ._warp_bvh import invalidate_model_bvh, match_parent_bodies, sync_model_bvh
from .sensors import site_indices

_MAX_SELF_HOPS, _SELF_STEP_EPS, _PLANE_TOL = 4, 1.0e-4, 1.0e-6


def _check_vec(value: Any, n: int, name: str, where: str, *, norm: bool = False) -> tuple[float, ...]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {name} must be {n} finite numbers, got {value!r}") from exc
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{where}: {name} must be {n} finite numbers, got {value!r}")
    if norm:
        if (mag := float(np.linalg.norm(arr))) <= 0.0:
            raise ValueError(f"{where}: {name} must be non-zero, got {value!r}")
        arr = arr / mag
    return tuple(float(v) for v in arr)


@wp.kernel
def _rangefinder_world_xform(
    body_q: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
    body_index: int,
    mount_xform: wp.transform,
    out_xform: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
):
    out_xform[0] = wp.transform_multiply(body_q[body_index], mount_xform)


class RangefinderSensor(Component):
    """Single-beam raycast rangefinder emitting :class:`~nexus_uav._src.core.schema.RangeSample`."""

    KIND = "rangefinder"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the rangefinder from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, stage=ctx.stage, seed=ctx.seed, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        stage: Any = None,
        offset: tuple[float, float, float] | None = None,
        quat: tuple[float, float, float, float] | None = None,
        bore_axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
        rate: float = 50.0,
        min_range: float = 0.2,
        max_range: float = 50.0,
        noise: float = 0.0,
        seed: int = 0,
        orientation: int = 25,
    ) -> None:
        from newton.sensors import SensorCamera

        if model is None:
            raise ValueError(f"{path}: RangefinderSensor requires a finalized Newton model")
        self.path, self.rate = str(path), due_rule.checked_rate(rate, str(path))
        if not math.isfinite(self.rate):
            raise ValueError(f"{self.path}: rate must be finite, got {rate!r}")
        for k, v in (("min_range", min_range), ("max_range", max_range), ("noise", noise)):
            if isinstance(v, (bool, np.bool_)) or not math.isfinite(float(v)):
                raise ValueError(f"{self.path}: {k} must be finite, got {v!r}")
        self.min_range, self.max_range, self.noise = float(min_range), float(max_range), float(noise)
        if not (0.0 <= self.min_range < self.max_range) or self.noise < 0.0:
            raise ValueError(f"{self.path}: invalid range [{self.min_range}, {self.max_range}] or noise={self.noise}")
        ori_ok = not isinstance(orientation, (bool, np.bool_)) and isinstance(orientation, numbers.Integral)
        if not ori_ok or not 0 <= int(orientation) <= 255:
            raise ValueError(f"{self.path}: orientation must be an int in 0..255, got {orientation!r}")
        self.orientation, self.seed = int(orientation), int(seed)
        self.bore_axis = _check_vec(bore_axis, 3, "bore_axis", self.path, norm=True)
        self._bore_arr = np.asarray(self.bore_axis, dtype=np.float64)
        self.offset, self.quat, self.body, self._world = self._resolve_mount(model, stage, offset, quat)
        self._mount_xform = wp.transform(wp.vec3(*self.offset), wp.quat(*self.quat))
        self.model, self.name = model, self.path.rsplit("/", 1)[-1].lower() or "rangefinder"
        self.out = Signal("rangefinder", RangeSample, shape=(1,))
        dev, sc = getattr(model, "device", None), int(getattr(model, "shape_count", 0))
        self._has_bvh = sc > 0
        self._shape_body = model.shape_body.numpy().copy() if sc > 0 else np.empty(0, dtype=np.int32)
        self._planes = self._collect_planes(model, sc)
        rays = np.zeros((1, 1, 1, 2, 3), dtype=np.float32)
        rays[0, 0, 0, 1, :] = self.bore_axis
        self._rays, self._xform_wp = wp.array(rays, wp.vec3f, device=dev), wp.zeros(1, wp.transformf, device=dev)
        self._world_wp = wp.array([self._world], dtype=wp.int32, device=dev)
        clear = SensorCamera.ClearData(clear_depth=-1.0)
        self._renderer = SensorCamera(model, load_textures=False, backend="warp", default_clear_data=clear)
        order = self._renderer.default_render_config.render_order
        self._render_config = SensorCamera.RenderConfig(max_distance=self.max_range, render_order=order)
        self._depth = self._renderer.allocate_image_depth(1, 1, 1)
        self._shape_idx = self._renderer.allocate_image_shape_index(1, 1, 1)
        self._start_ns, self._taken, self._rng = None, 0, np.random.default_rng(self.seed)
        logger.info(f"RangefinderSensor: {self.path} [{self.min_range:g}, {self.max_range:g}] m @{self.rate:g}Hz")

    def _collect_planes(self, model: Any, sc: int) -> list[tuple[int, np.ndarray, np.ndarray, tuple[float, float]]]:
        if sc <= 0:
            return []
        st, sf = model.shape_type.numpy(), model.shape_flags.numpy()
        sx, ss = model.shape_transform.numpy(), model.shape_scale.numpy()
        sw = model.shape_world.numpy() if getattr(model, "shape_world", None) is not None else None
        out = []
        for i in range(sc):
            if (sf[i] & ShapeFlags.SITE) or int(st[i]) != int(GeoType.PLANE):
                continue
            if sw is not None and 0 <= int(sw[i]) != self._world:
                continue
            xf, ext = sx[i], (float(ss[i][0]) * 0.5, float(ss[i][1]) * 0.5)
            p, r = np.asarray(xf[:3], np.float64), Rotation.from_quat(xf[3:7]).as_matrix()
            out.append((int(self._shape_body[i]), p, r, ext))
        return out

    def _resolve_mount(self, model: Any, stage: Any, offset: Any, quat: Any):
        mt: tuple[float, ...] = (0.0, 0.0, 0.0)
        mq: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0)
        body_idx: int | None = None
        if stage is not None:
            if not (prim := stage.GetPrimAtPath(self.path)):
                raise ValueError(f"{self.path}: prim not found on stage")
            from pxr import UsdGeom

            loc = UsdGeom.Xformable(prim).GetLocalTransformation()
            tr, rq = loc.ExtractTranslation(), loc.ExtractRotationQuat()
            mt = (float(tr[0]), float(tr[1]), float(tr[2]))
            mq = _check_vec((*rq.GetImaginary(), rq.GetReal()), 4, "quat", self.path, norm=True)
        elif getattr(model, "shape_label", None) is not None and self.path in [str(s) for s in model.shape_label]:
            try:
                sites, bodies = site_indices(model, self.path)
            except ValueError:
                sites = bodies = None
            if sites is not None and bodies is not None:
                xf = model.shape_transform.numpy()[int(sites[0])]
                mt, mq = tuple(float(v) for v in xf[:3]), _check_vec(xf[3:7], 4, "quat", self.path, norm=True)
                body_idx = int(bodies[0])
        mt = _check_vec(offset, 3, "offset", self.path) if offset is not None else mt
        mq = _check_vec(quat, 4, "quat", self.path, norm=True) if quat is not None else mq
        if body_idx is None:
            bodies, worlds = match_parent_bodies(model, self.path)
            return mt, mq, int(bodies[0]), int(worlds[0])
        bw = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
        return mt, mq, body_idx, (0 if bw is None else max(int(bw[body_idx]), 0))

    def _trace(self, state: Any, *, time_ns: int | None = None, apply_noise: bool = True) -> float:
        args = (state.body_q, self.body, self._mount_xform)
        wp.launch(_rangefinder_world_xform, dim=1, inputs=args, outputs=(self._xform_wp,), device=self.model.device)
        xf = self._xform_wp.numpy()[0]
        orig = np.asarray(xf[:3], np.float64)
        direction = Rotation.from_quat(xf[3:7]).as_matrix() @ self._bore_arr
        direction /= float(np.linalg.norm(direction))
        best = math.inf
        if self._has_bvh:
            sync_model_bvh(self.model, state, backend="warp", time_ns=time_ns)
            cur, t_acc = orig, 0.0
            rkw = {"depth_image": self._depth, "shape_index_image": self._shape_idx, "world_indices": self._world_wp}
            for _ in range(_MAX_SELF_HOPS + 1):
                self._renderer.update(state, self._xform_wp, self._rays, render_config=self._render_config, **rkw)
                d, sid = float(self._depth.numpy()[0, 0, 0]), int(self._shape_idx.numpy()[0, 0, 0])
                if d >= 0.0 and 0 <= sid < len(self._shape_body) and int(self._shape_body[sid]) == self.body:
                    step = d + _SELF_STEP_EPS
                    t_acc, cur = t_acc + step, cur + step * direction
                    self._xform_wp.assign(np.array([[*cur, *xf[3:7]]], dtype=np.float32))
                    continue
                if d >= 0.0:
                    best = t_acc + d
                break
        for sb, p_pos, p_rot, (hw, hl) in self._planes:
            pos, rot = p_pos, p_rot
            if sb >= 0:
                bq = state.body_q.numpy()[sb]
                b_rot = Rotation.from_quat(bq[3:7]).as_matrix()
                pos, rot = np.asarray(bq[:3], np.float64) + b_rot @ p_pos, b_rot @ p_rot
            o_loc, d_loc = rot.T @ (orig - pos), rot.T @ direction
            if abs(float(d_loc[2])) >= _PLANE_TOL and 0.0 <= (tp := float(-o_loc[2] / d_loc[2])) < best:
                in_w = hw <= 0.0 or abs(float(o_loc[0] + tp * d_loc[0])) <= hw
                in_l = hl <= 0.0 or abs(float(o_loc[1] + tp * d_loc[1])) <= hl
                if in_w and in_l:
                    best = tp
        if best > self.max_range:
            return self.max_range + 1.0
        if best < self.min_range:
            return 0.0
        if apply_noise and self.noise > 0.0:
            best = float(np.clip(best + float(self._rng.normal(0.0, self.noise)), self.min_range, self.max_range))
        return float(best)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset rate counters, noise generator, and BVH stamp when env 0 resets."""
        invalidate_model_bvh(self.model, "warp")
        ids = as_env_ids(env_ids, device="cpu")
        if ids is None or 0 in ids.numpy().tolist():
            self._start_ns, self._taken, self._rng = None, 0, np.random.default_rng(self.seed)

    def sample(self, state: Any, t: Any) -> None:
        """Cast one rate-decimated ray and write ``RangeSample`` into ``self.out`` when due."""
        now_ns = int(t.time_ns)
        if not due_rule.is_due(0 if self._start_ns is None else now_ns - self._start_ns, self._taken, self.rate):
            return
        self._start_ns = now_ns if self._start_ns is None else self._start_ns
        self._taken += 1
        if self.out.buffer is not None:
            d = self._trace(state, time_ns=now_ns, apply_noise=True)
            self.out.write([(float(t.sim_time), d, self.min_range, self.max_range, self.orientation)])

    def measure(self, state: Any, *, apply_noise: bool = False) -> float:
        """Trace one immediate range reading at ``state`` without advancing rate counters."""
        return self._trace(state, time_ns=None, apply_noise=apply_noise)

    def stages(self) -> list[Stage]:
        """Return one host stage writing :class:`~nexus_uav._src.core.schema.RangeSample` to ``rangefinder``."""
        return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=(self.out,))]


__all__ = ["RangefinderSensor"]
