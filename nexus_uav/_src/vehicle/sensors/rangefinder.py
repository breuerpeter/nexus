"""Single-beam raycast rangefinder backed by Newton's shape Bounding Volume Hierarchy (BVH).

Casts one ray along the mount bore axis (default ``-Z`` in body Forward Left Up (FLU) axes, MAVLink
``MAV_SENSOR_ROTATION_PITCH_270 = 25``) via Newton 1.9's ``SensorCamera`` (Warp backend), stepping past
parent shapes. Intersects external planes directly; maps ``< min_range`` to ``0.0`` and misses to ``max_range + 1.0``.
"""

from __future__ import annotations

import contextlib
import math
import numbers
from typing import Any

import numpy as np
import warp as wp
from newton import GeoType, ShapeFlags
from scipy.spatial.transform import Rotation

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import RangeSample
from nexus_uav._src.core.signals import Signal, as_env_ids

from . import rate as due_rule
from ._warp_bvh import invalidate_model_bvh, match_enclosing_bodies_with_path, sync_model_bvh
from .declared import relative_mount_transform
from .sensors import site_index

_SELF_STEP_EPS, _PLANE_TOL = 1.0e-5, 1.0e-6


def _check_vec(value: Any, n: int, name: str, where: str, *, norm: bool = False) -> tuple[float, ...]:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {name} must be {n} finite numbers, got {value!r}") from exc
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{where}: {name} must be {n} finite numbers, got {value!r}")
    if norm and (mag := float(np.linalg.norm(arr))) <= 0.0:
        raise ValueError(f"{where}: {name} must be non-zero, got {value!r}")
    return tuple(float(v) for v in (arr / mag if norm else arr))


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

    role = "sensor"
    KIND = "rangefinder"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the rangefinder from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, stage=ctx.stage, seed=ctx.seed, **attrs)

    def __init__(
        self, model: Any, path: str, *, stage: Any = None, offset: Any = None, quat: Any = None,
        bore_axis: tuple[float, float, float] = (0.0, 0.0, -1.0), rate: float = 50.0, min_range: float = 0.2,
        max_range: float = 50.0, noise: float = 0.0, seed: int = 0, orientation: int = 25,
    ) -> None:  # fmt: skip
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
        ori_bad = isinstance(orientation, (bool, np.bool_)) or not isinstance(orientation, numbers.Integral)
        if ori_bad or not 0 <= int(orientation) <= 255:
            raise ValueError(f"{self.path}: orientation must be an int in 0..255, got {orientation!r}")
        self.orientation, self.seed = int(orientation), int(seed)
        self.bore_axis = _check_vec(bore_axis, 3, "bore_axis", self.path, norm=True)
        self._bore_arr = np.asarray(self.bore_axis, dtype=np.float64)
        self.offset, self.quat, self.body, self._world = self._resolve_mount(model, stage, offset, quat)
        self._mount_xform = wp.transform(wp.vec3(*self.offset), wp.quat(*self.quat))
        self.model, self.name = model, self.path.rsplit("/", 1)[-1].lower() or "rangefinder"
        self.out = Signal("rangefinder", RangeSample, shape=(1,))
        dev, sc = getattr(model, "device", None), int(getattr(model, "shape_count", 0))
        self._shape_body = model.shape_body.numpy().copy() if sc > 0 else np.empty(0, dtype=np.int32)
        self._planes = self._collect_planes(model, sc)
        rays = np.array([[[[(0.0, 0.0, 0.0), self.bore_axis]]]], dtype=np.float32)
        self._rays, self._xform_wp = wp.array(rays, wp.vec3f, device=dev), wp.zeros(1, wp.transformf, device=dev)
        self._world_wp = wp.array([self._world], dtype=wp.int32, device=dev)
        self._lo_f32, self._hi_f32 = np.float32(self.min_range), np.float32(self.max_range)
        self._render_max = max(self.max_range, float(self._hi_f32)) + max(1e-6, 4.0 * float(np.spacing(self._hi_f32)))
        clr = SensorCamera.ClearData(clear_depth=-1.0)
        self._renderer = r = SensorCamera(model, load_textures=False, backend="warp", default_clear_data=clr)
        ro = r.default_render_config.render_order
        self._render_config = SensorCamera.RenderConfig(max_distance=self._render_max, render_order=ro)
        self._depth, self._shape_idx, self._norm = (
            r.allocate_image_depth(1, 1, 1), r.allocate_image_shape_index(1, 1, 1), r.allocate_image_normal(1, 1, 1),
        )  # fmt: skip
        self._start_ns, self._taken, self._rng = None, 0, np.random.default_rng(self.seed)

    def _collect_planes(self, model: Any, sc: int):
        if sc <= 0:
            return []
        st, sf, sx, ss = model.shape_type.numpy(), model.shape_flags.numpy(), model.shape_transform.numpy(), model.shape_scale.numpy()  # fmt: skip
        sw = model.shape_world.numpy() if getattr(model, "shape_world", None) is not None else None
        out = []
        for i in range(sc):
            sb = int(self._shape_body[i])
            if (sf[i] & ShapeFlags.SITE) or int(st[i]) != int(GeoType.PLANE) or sb == self.body:
                continue
            if sw is not None and 0 <= int(sw[i]) != self._world:
                continue
            xf, ext = sx[i], (float(ss[i][0]) * 0.5, float(ss[i][1]) * 0.5)
            out.append((sb, np.asarray(xf[:3], np.float64), Rotation.from_quat(xf[3:7]).as_matrix(), ext))
        return out

    def _resolve_mount(self, model: Any, stage: Any, offset: Any, quat: Any):
        mt, mq, body_idx = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), None
        par = (self.path.rsplit("/", 1)[0] if "/" in self.path else "") or ("/" if self.path.startswith("/") else "")
        exact = [i for i, b in enumerate(model.body_label) if str(b) == par]
        if stage is not None:
            if not stage.GetPrimAtPath(self.path):
                raise ValueError(f"{self.path}: prim not found on stage")
            body_path = par
            if len(exact) != 1:
                body_path, bodies, worlds = match_enclosing_bodies_with_path(model, self.path)
                body_idx = int(bodies[0])
                world_idx = int(worlds[0])
            else:
                body_idx = exact[0]
                bw = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
                world_idx = 0 if bw is None else max(int(bw[body_idx]), 0)
            loc = relative_mount_transform(stage, self.path, body_path=body_path)
            tr, rq = loc.ExtractTranslation(), loc.ExtractRotationQuat()
            mt, mq = (float(tr[0]), float(tr[1]), float(tr[2])), _check_vec((*rq.GetImaginary(), rq.GetReal()), 4, "quat", self.path, norm=True)  # fmt: skip
            mt = _check_vec(offset, 3, "offset", self.path) if offset is not None else mt
            mq = _check_vec(quat, 4, "quat", self.path, norm=True) if quat is not None else mq
            return mt, mq, body_idx, world_idx
        elif getattr(model, "shape_label", None) is not None:
            with contextlib.suppress(ValueError):
                idx = site_index(model, self.path)
                sb = int(model.shape_body.numpy()[idx])
                if str(model.shape_label[idx]) == self.path or len(exact) != 1 or sb == exact[0]:
                    xf = model.shape_transform.numpy()[idx]
                    mt, mq, body_idx = tuple(float(v) for v in xf[:3]), _check_vec(xf[3:7], 4, "quat", self.path, norm=True), sb  # fmt: skip
        mt = _check_vec(offset, 3, "offset", self.path) if offset is not None else mt
        mq = _check_vec(quat, 4, "quat", self.path, norm=True) if quat is not None else mq
        if body_idx is None:
            if len(exact) != 1:
                _, bodies, worlds = match_enclosing_bodies_with_path(model, self.path)
                return mt, mq, int(bodies[0]), int(worlds[0])
            body_idx = exact[0]
        bw = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
        return mt, mq, body_idx, (0 if bw is None else max(int(bw[body_idx]), 0))

    def _trace(self, state: Any, *, time_ns: int | None = None, apply_noise: bool = True) -> float:
        args = (state.body_q, self.body, self._mount_xform)
        wp.launch(_rangefinder_world_xform, dim=1, inputs=args, outputs=(self._xform_wp,), device=self.model.device)
        xf = self._xform_wp.numpy()[0]
        orig, direction = np.asarray(xf[:3], np.float64), Rotation.from_quat(xf[3:7]).as_matrix() @ self._bore_arr
        direction /= float(np.linalg.norm(direction))
        best = math.inf
        if len(self._shape_body):
            sync_model_bvh(self.model, state, backend="warp", time_ns=time_ns)
            cur_f32, t_acc, last_sid, scale = np.asarray(xf[:3], np.float32), 0.0, -1, 1.0
            axes = [a for a in range(3) if abs(float(direction[a])) > 1e-6]
            rkw = {"depth_image": self._depth, "shape_index_image": self._shape_idx, "normal_image": self._norm, "world_indices": self._world_wp}  # fmt: skip
            while t_acc <= self._render_max:
                self._renderer.update(state, self._xform_wp, self._rays, render_config=self._render_config, **rkw)
                d, sid = float(self._depth.numpy()[0, 0, 0]), int(self._shape_idx.numpy()[0, 0, 0])
                if d < 0.0:
                    break
                nrm, err = np.asarray(self._norm.numpy()[0, 0, 0], np.float64), cur_f32.astype(np.float64) - (orig + t_acc * direction)  # fmt: skip
                dn = float(np.dot(direction, nrm))
                d_corr = d + (float(np.dot(err, nrm)) / dn if abs(dn) > 1e-3 else 0.0)
                if 0 <= sid < len(self._shape_body) and int(self._shape_body[sid]) == self.body:
                    t_hit = max(t_acc, t_acc + d_corr)
                    hit = orig + t_hit * direction
                    eps = max(_SELF_STEP_EPS, min(abs(float(np.nextafter(np.float32(hit[a]), np.float32(math.copysign(math.inf, direction[a])))) - float(np.float32(hit[a]))) / abs(float(direction[a])) for a in axes))  # fmt: skip
                    scale, last_sid = (scale * 2.0 if sid == last_sid and d_corr <= eps else 1.0), sid
                    while True:
                        t_next = t_hit + eps * scale
                        nxt = np.asarray(orig + t_next * direction, dtype=np.float32)
                        if not math.isfinite(t_next) or not np.array_equal(nxt, cur_f32):
                            break
                        scale *= 2.0
                    cur_f32, t_acc = nxt, t_next
                    self._xform_wp.assign(np.array([[*nxt, *xf[3:7]]], dtype=np.float32))
                    continue
                best = max(0.0, t_acc + d_corr)
                break
        for sb, p_pos, p_rot, (hw, hl) in self._planes:
            pos, rot = p_pos, p_rot
            if sb >= 0:
                bq = state.body_q.numpy()[sb]
                br = Rotation.from_quat(bq[3:7]).as_matrix()
                pos, rot = np.asarray(bq[:3], np.float64) + br @ p_pos, br @ p_rot
            ol, dl = rot.T @ (orig - pos), rot.T @ direction
            if abs(float(dl[2])) >= _PLANE_TOL and 0.0 <= (tp := float(-ol[2] / dl[2])) < best:
                ok_w = hw <= 0 or abs(float(ol[0] + tp * dl[0])) <= hw
                if ok_w and (hl <= 0 or abs(float(ol[1] + tp * dl[1])) <= hl):
                    best = tp
        if best > self._render_max or np.float32(best) > self._hi_f32:
            return self.max_range + 1.0
        if np.float32(best) < self._lo_f32:
            return 0.0
        if apply_noise and self.noise > 0.0:
            best += float(self._rng.normal(0.0, self.noise))
        return float(np.clip(best, self.min_range, self.max_range))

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
        self._start_ns, self._taken = (now_ns if self._start_ns is None else self._start_ns), self._taken + 1
        if self.out.buffer is not None:
            d = self._trace(state, time_ns=now_ns)
            self.out.write([(float(t.sim_time), d, self.min_range, self.max_range, self.orientation)])

    def measure(self, state: Any, *, apply_noise: bool = False) -> float:
        """Trace one immediate range reading at ``state`` without advancing rate counters."""
        return self._trace(state, time_ns=None, apply_noise=apply_noise)

    def stages(self) -> list[Stage]:
        """Return one host stage writing :class:`~nexus_uav._src.core.schema.RangeSample` to ``rangefinder``."""
        return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=(self.out,))]


__all__ = ["RangefinderSensor"]
