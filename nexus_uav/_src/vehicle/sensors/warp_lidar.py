"""Newton ``SensorCamera`` lidar adapter in the sensor role for ``NexusLidarAPI``.

Ray-traces the live Newton physics model on CPU or CUDA via Newton's built-in ``SensorCamera``
with ``backend="warp"`` or ``backend="optix"``, requiring no ``ovrtx`` render stage or Rerun
installation. Models a spinning multi-beam lidar (defaulting to an Ouster OS1-64 geometry) with
optional acquisition-time rolling sweeps across control ticks so motion distortion matches real
spinning hardware.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import PointCloud
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import _match_labels

from . import rate as due_rule

_BACKENDS = ("warp", "optix")


def _parent_path(path: str) -> str:
    """Return the parent prim path for ``path`` without requiring OpenUSD."""
    parent = path.rsplit("/", 1)[0] if "/" in path else ""
    return parent or ("/" if path.startswith("/") else "")


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert a ``(x, y, z, w)`` unit quaternion into a 3x3 float32 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _beam_directions(channels: int, azimuth_steps: int, fov_v: tuple[float, float]) -> np.ndarray:
    """Return unit ray directions ``(channels, azimuth_steps, 3)`` in sensor Forward-Left-Up (FLU) axes."""
    elev_lo, elev_hi = float(fov_v[0]), float(fov_v[1])
    el = np.deg2rad(
        np.array([(elev_lo + elev_hi) * 0.5], dtype=np.float32)
        if channels == 1
        else np.linspace(elev_lo, elev_hi, channels, dtype=np.float32)
    )
    az = np.linspace(0.0, 2.0 * np.pi, azimuth_steps, endpoint=False, dtype=np.float32)
    el_grid, az_grid = np.meshgrid(el, az, indexing="ij")
    cos_el = np.cos(el_grid)
    return np.stack([cos_el * np.cos(az_grid), cos_el * np.sin(az_grid), np.sin(el_grid)], axis=-1).astype(np.float32)


@wp.kernel
def _lidar_world_xform(
    body_q: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
    body_index: int,
    mount_xform: wp.transform,
    out_xform: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
):
    out_xform[0] = wp.transform_multiply(body_q[body_index], mount_xform)


class WarpLidarSensor(Component):
    """Spinning multi-beam lidar backed by Newton's ``SensorCamera`` (``warp`` or ``optix``).

    Casts custom spherical rays against the live Newton model on CPU or CUDA without ``ovrtx`` or
    ``ovstage``, emitting world-frame :class:`~nexus_uav.PointCloud` scans on the ``lidar`` signal.
    When ``acquisition_time`` is ``True`` (the default), each control tick traces only the azimuth
    slice covered during that tick at the vehicle's live pose, producing realistic rolling-shutter
    motion distortion and emitting a full scan once a 360-degree revolution completes.

    Args:
        model: Finalized Newton model whose ``body_label`` lists vehicle rigid bodies.
        path: Universal Scene Description (USD) path of the lidar prim.
        stage: Optional open ``Usd.Stage`` used to read the authored mount transform.
        seed: Random seed for optional Gaussian range noise.
        rate: Full-scan revolution rate in hertz on simulation time; ``0`` emits a full scan every tick.
        channels: Number of vertical elevation channels (default ``64`` for an Ouster OS1-64).
        azimuth_steps: Number of horizontal azimuth columns per revolution (default ``1024``).
        fov_v: Vertical field of view ``(min_deg, max_deg)`` in degrees (default ``(-22.5, 22.5)``).
        min_range: Shortest accepted hit distance in meters (default ``0.3``).
        max_range: Longest ray-trace distance in meters (default ``120.0``).
        acquisition_time: Trace azimuth slices tick-by-tick across each revolution when ``True``,
            or shoot an instantaneous 360-degree snapshot on each due tick when ``False``.
        range_noise_sigma: Standard deviation of additive Gaussian range noise in meters (``0.0`` disables noise).
        backend: Newton ``SensorCamera`` backend, ``"warp"`` (CPU or CUDA) or ``"optix"``
            (requires ``newton[optix]``).

    Raises:
        ValueError: ``model`` is ``None``, geometry or range bounds are invalid, ``rate`` is
            invalid, ``backend`` isn't ``"warp"`` or ``"optix"``, ``stage`` lacks ``path``, or
            ``model`` has no rigid body matching the parent of ``path``.
    """

    KIND = "lidar"
    requires: tuple[str, ...] = ()

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the Warp lidar sensor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, stage=ctx.stage, seed=ctx.seed, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        stage: Any = None,
        seed: int = 0,
        rate: float = 10.0,
        channels: int = 64,
        azimuth_steps: int = 1024,
        fov_v: tuple[float, float] = (-22.5, 22.5),
        min_range: float = 0.3,
        max_range: float = 120.0,
        acquisition_time: bool = True,
        range_noise_sigma: float = 0.0,
        backend: Literal["warp", "optix"] = "warp",
    ):
        from newton.sensors import SensorCamera

        if model is None:
            raise ValueError(f"{path}: WarpLidarSensor requires a finalized Newton model")
        self.path = str(path)
        self.channels = int(channels)
        self.azimuth_steps = int(azimuth_steps)
        if self.channels < 1 or self.azimuth_steps < 1:
            raise ValueError(
                f"{self.path}: channels and azimuth_steps must be positive, got {self.channels}x{self.azimuth_steps}"
            )
        if len(fov_v) != 2:
            raise ValueError(f"{self.path}: fov_v must be (min_deg, max_deg) with min <= max, got {fov_v!r}")
        fov_lo, fov_hi = float(fov_v[0]), float(fov_v[1])
        if not (math.isfinite(fov_lo) and math.isfinite(fov_hi) and fov_lo <= fov_hi):
            raise ValueError(f"{self.path}: fov_v must be finite (min_deg, max_deg) with min <= max, got {fov_v!r}")
        self.fov_v = (fov_lo, fov_hi)
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        if not (
            math.isfinite(self.min_range) and math.isfinite(self.max_range) and 0.0 <= self.min_range < self.max_range
        ):
            raise ValueError(
                f"{self.path}: require finite 0 <= min_range < max_range, got [{self.min_range}, {self.max_range}]"
            )
        self.range_noise_sigma = float(range_noise_sigma)
        if not (math.isfinite(self.range_noise_sigma) and self.range_noise_sigma >= 0.0):
            raise ValueError(
                f"{self.path}: range_noise_sigma must be finite and non-negative, got {self.range_noise_sigma}"
            )
        self.rate = due_rule.checked_rate(rate, self.path)
        if not math.isfinite(self.rate):
            raise ValueError(f"{self.path}: rate must be finite, got {rate!r}")
        if backend not in _BACKENDS:
            raise ValueError(f"{self.path}: backend must be one of {_BACKENDS}, got {backend!r}")

        bodies = [str(label) for label in model.body_label]
        parent = _parent_path(self.path)
        if parent in bodies:
            self.body = bodies.index(parent)
        else:
            matched = _match_labels(bodies, parent)
            if not matched:
                raise ValueError(
                    f"{self.path}: the prim's parent {parent} isn't a rigid body of the vehicle; "
                    "put the sensor prim under the body it rides"
                )
            self.body = matched[0]
        self.model = model
        self.seed = int(seed)
        self.backend = backend
        self.acquisition_time = bool(acquisition_time)
        self.name = self.path.rsplit("/", 1)[-1].lower()
        self.out = Signal("lidar", PointCloud)

        self._mount_xform = wp.transform_identity()
        if stage is not None:
            prim = stage.GetPrimAtPath(self.path)
            if not prim:
                raise ValueError(f"{self.path}: prim not found on stage")
            from pxr import UsdGeom

            local = UsdGeom.Xformable(prim).GetLocalTransformation()
            trans = local.ExtractTranslation()
            quat = local.ExtractRotationQuat()
            imag = quat.GetImaginary()
            self._mount_xform = wp.transform(
                wp.vec3(float(trans[0]), float(trans[1]), float(trans[2])),
                wp.quat(float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())),
            )

        self._dirs = _beam_directions(self.channels, self.azimuth_steps, self.fov_v)
        self._rays_host = np.zeros((self.channels, self.azimuth_steps, 1, 2, 3), dtype=np.float32)
        self._rays_host[:, :, 0, 1, :] = self._dirs
        self._renderer = SensorCamera(
            model,
            load_textures=False,
            backend=backend,
            default_clear_data=SensorCamera.ClearData(clear_depth=-1.0),
        )
        self._render_config = SensorCamera.RenderConfig(
            max_distance=self.max_range,
            render_order=self._renderer.default_render_config.render_order,
        )
        self._cam_xform = wp.zeros(1, dtype=wp.transformf, device=model.device)
        self._slice_cache: dict[int, tuple[wp.array, wp.array]] = {}
        self._rng = np.random.default_rng(self.seed)

        rate_frac = Fraction(str(self.rate)) if self.rate > 0.0 else Fraction(0)
        self._col_num = rate_frac.numerator * self.azimuth_steps
        self._col_den = rate_frac.denominator * 1_000_000_000
        self._sweep_origin_ns: int | None = None
        self._total_col = 0
        self._chunks: list[np.ndarray] = []
        self._snap_start_ns: int | None = None
        self._snap_taken = 0
        logger.info(
            f"WarpLidarSensor({backend}): {self.path} {self.channels}x{self.azimuth_steps} "
            f"@{self.rate:.0f}Hz -> sensors/{self.name} (body[{self.body}])"
        )

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset sweep accumulation, held scan value, rate counters, and noise generator when env 0 resets."""
        ids = as_env_ids(env_ids, device="cpu")
        if ids is None or 0 in ids.numpy().tolist():
            self._sweep_origin_ns = None
            self._total_col = 0
            self._chunks.clear()
            self._snap_start_ns = None
            self._snap_taken = 0
            self._rng = np.random.default_rng(self.seed)
            if self.out.buffer is not None:
                self.out.buffer.value = None

    def _sync_bvh(self, state: Any) -> None:
        """Build or refit Newton's shape bounding volume hierarchy for ``state`` before tracing."""
        if getattr(self.model, "shape_count", 0) <= 0:
            return
        bvh_attr = "optix_shapes" if self.backend == "optix" else "bvh_shapes"
        if getattr(self.model, bvh_attr, None) is None:
            self.model.bvh_build_shapes(state, backend=self.backend)
        else:
            self.model.bvh_refit_shapes(state, backend=self.backend)

    def _slice_buffers(self, width: int) -> tuple[wp.array, wp.array]:
        cached = self._slice_cache.get(width)
        if cached is not None:
            return cached
        rays_wp = wp.empty((self.channels, width, 1, 2), dtype=wp.vec3f, device=self.model.device)
        depth_wp = self._renderer.allocate_image_depth(1, width, self.channels)
        cached = (rays_wp, depth_wp)
        self._slice_cache[width] = cached
        return cached

    def _trace_columns(self, state: Any, col0: int, col1: int) -> np.ndarray:
        """Trace azimuth columns ``[col0, col1)`` at ``state`` and return ``(N, 3)`` world-frame hits."""
        width = col1 - col0
        if width <= 0:
            return np.empty((0, 3), dtype=np.float32)
        self._sync_bvh(state)
        wp.launch(
            _lidar_world_xform,
            dim=1,
            inputs=[state.body_q, self.body, self._mount_xform],
            outputs=[self._cam_xform],
            device=self.model.device,
        )
        rays_wp, depth_wp = self._slice_buffers(width)
        rays_wp.assign(np.ascontiguousarray(self._rays_host[:, col0:col1]))
        self._renderer.update(
            state,
            self._cam_xform,
            rays_wp,
            depth_image=depth_wp,
            render_config=self._render_config,
        )
        depth = depth_wp.numpy()[0]  # (channels, width)
        valid = (depth >= self.min_range) & (depth <= self.max_range)
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32)
        ranges = depth[valid].astype(np.float32, copy=True)
        if self.range_noise_sigma > 0.0:
            ranges = np.clip(
                ranges + self._rng.normal(0.0, self.range_noise_sigma, size=ranges.shape).astype(np.float32),
                self.min_range,
                self.max_range,
            )
        dirs = self._dirs[:, col0:col1][valid]
        pts_sensor = dirs * ranges[:, None]
        xform = self._cam_xform.numpy()[0]
        pos = np.asarray(xform[:3], dtype=np.float32)
        rot = _quat_to_rot(xform[3:7])
        return (pts_sensor @ rot.T + pos).astype(np.float32, copy=False)

    def scan_snapshot(self, state: Any) -> np.ndarray:
        """Trace an instantaneous full 360-degree scan at ``state`` and return ``(N, 3)`` world points."""
        return self._trace_columns(state, 0, self.azimuth_steps)

    def recording_metadata(self) -> dict[str, Any]:
        """Return static lidar metadata for recording sinks."""
        return {"kind": self.KIND, "name": self.name, "source": type(self).__name__}

    def stages(self) -> list[Stage]:
        """Return one host stage writing :class:`~nexus_uav.PointCloud` scans to ``lidar``."""
        return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=(self.out,))]

    def sample(self, state: Any, t: Any) -> None:
        """Advance the rolling sweep or shoot a due snapshot, emitting ``PointCloud`` on completion."""
        now_ns = int(t.time_ns)
        if not self.acquisition_time or self.rate == 0.0:
            elapsed = 0 if self._snap_start_ns is None else now_ns - self._snap_start_ns
            if not due_rule.is_due(elapsed, self._snap_taken, self.rate):
                return
            if self._snap_start_ns is None:
                self._snap_start_ns = now_ns
            self._snap_taken += 1
            self.out.write(PointCloud(float(t.sim_time), self.scan_snapshot(state)))
            return

        if self._sweep_origin_ns is None:
            self._sweep_origin_ns = now_ns
            self._total_col = 0
            self._chunks.clear()
            return
        elapsed = now_ns - self._sweep_origin_ns
        if elapsed <= 0:
            return
        target_total = (elapsed * self._col_num) // self._col_den
        if target_total <= self._total_col:
            return
        n_cols = self.azimuth_steps
        prev_rev, prev_col = divmod(self._total_col, n_cols)
        new_rev, new_col = divmod(target_total, n_cols)
        if new_rev == prev_rev:
            pts = self._trace_columns(state, prev_col, new_col)
            if pts.size > 0:
                self._chunks.append(pts)
        else:
            if new_rev > prev_rev + 1:
                cloud = self._trace_columns(state, 0, n_cols)
            else:
                tail = self._trace_columns(state, prev_col, n_cols)
                if tail.size > 0:
                    self._chunks.append(tail)
                cloud = np.concatenate(self._chunks, axis=0) if self._chunks else np.empty((0, 3), dtype=np.float32)
            self.out.write(PointCloud(float(t.sim_time), cloud))
            self._chunks.clear()
            if new_col > 0:
                head = self._trace_columns(state, 0, new_col)
                if head.size > 0:
                    self._chunks.append(head)
        self._total_col = target_total


__all__ = ["WarpLidarSensor"]
