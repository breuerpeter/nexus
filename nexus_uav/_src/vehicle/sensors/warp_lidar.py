"""Newton ``SensorCamera`` lidar adapter in the sensor role for ``NexusLidarAPI``.

Ray-traces the live Newton physics model on CPU or CUDA via Newton's built-in ``SensorCamera``
with ``backend="warp"`` or ``backend="optix"``, requiring no ``ovrtx`` render stage or Rerun
installation. Models a spinning multi-beam lidar (defaulting to an Ouster OS1-64 geometry) with
optional acquisition-time rolling sweeps across control ticks so motion distortion matches real
spinning hardware.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from fractions import Fraction
from typing import Any, ClassVar, Literal

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import LidarScan, PointCloud
from nexus_uav._src.core.signals import Signal, as_env_ids

from . import rate as due_rule
from ._warp_bvh import DEFAULT_OPTIX_EXTENT, checked_optix_extent, invalidate_model_bvh, sync_model_bvh
from .declared import relative_mount_transform, resolve_enclosing_body

_BACKENDS = ("warp", "optix")
_DEFAULT_CHANNELS = 64
_DEFAULT_AZIMUTH_STEPS = 1024
_DEFAULT_FOV_V = (-22.5, 22.5)
_DEFAULT_MIN_RANGE = 0.3
_DEFAULT_MAX_RANGE = 120.0
_MAX_SLICE_CACHE = 4
_EMITTER_STATE_RE = re.compile(r"^omni:sensor:Core:emitterState:([^:]+):")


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


def _beam_directions(
    channels: int,
    azimuth_steps: int,
    fov_v: tuple[float, float],
    *,
    elevation_deg: np.ndarray | None = None,
    azimuth_offset_deg: np.ndarray | None = None,
    start_azimuth_deg: float = 0.0,
    clockwise: bool = False,
) -> np.ndarray:
    """Return unit ray directions ``(channels, azimuth_steps, 3)`` in sensor Forward-Left-Up (FLU) axes."""
    if elevation_deg is not None:
        el = np.deg2rad(np.asarray(elevation_deg, dtype=np.float32))
    else:
        elev_lo, elev_hi = float(fov_v[0]), float(fov_v[1])
        el = np.deg2rad(
            np.array([(elev_lo + elev_hi) * 0.5], dtype=np.float32)
            if channels == 1
            else np.linspace(elev_lo, elev_hi, channels, dtype=np.float32)
        )
    sign = -1.0 if clockwise else 1.0
    az = np.deg2rad(float(start_azimuth_deg)) + sign * np.linspace(
        0.0, 2.0 * np.pi, azimuth_steps, endpoint=False, dtype=np.float32
    )
    el_grid, az_grid = np.meshgrid(el, az, indexing="ij")
    if azimuth_offset_deg is not None:
        az_grid = az_grid + np.deg2rad(np.asarray(azimuth_offset_deg, dtype=np.float32))[:, None]
    cos_el = np.cos(el_grid)
    return np.stack([cos_el * np.cos(az_grid), cos_el * np.sin(az_grid), np.sin(el_grid)], axis=-1).astype(np.float32)


def _authored_attr(prim: Any, name: str) -> Any:
    """Return the authored value of attribute ``name`` on ``prim``, or ``None`` if unset."""
    attr = prim.GetAttribute(name)
    if not attr or not attr.HasAuthoredValueOpinion():
        return None
    return attr.Get()


def _read_omni_lidar_pattern(prim: Any, path: str, *, sensor_name: str = "WarpLidarSensor") -> dict[str, Any]:
    """Read supported ``OmniSensorGenericLidarCoreAPI`` attributes and reject unsupported explicit patterns."""
    emitter_states: set[str] = set()
    for attr in prim.GetAttributes():
        if not attr.HasAuthoredValueOpinion():
            continue
        match = _EMITTER_STATE_RE.match(attr.GetName())
        if match is not None:
            emitter_states.add(match.group(1))
    extra_states = sorted(emitter_states - {"s001"})
    if extra_states:
        raise ValueError(
            f"{path}: OmniLidar authors multiple emitter states ({extra_states}); "
            f"{sensor_name} supports single-state rotary patterns (s001) only"
        )

    scan_type = _authored_attr(prim, "omni:sensor:Core:scanType")
    if scan_type is not None and str(scan_type).upper() != "ROTARY":
        raise ValueError(f"{path}: unsupported OmniLidar scanType {scan_type!r}; {sensor_name} supports 'ROTARY' only")

    valid_start = _authored_attr(prim, "omni:sensor:Core:validStartAzimuthDeg")
    valid_end = _authored_attr(prim, "omni:sensor:Core:validEndAzimuthDeg")
    if valid_start is not None or valid_end is not None:
        s_deg = 0.0 if valid_start is None else float(valid_start)
        e_deg = 360.0 if valid_end is None else float(valid_end)
        if not (math.isfinite(s_deg) and math.isfinite(e_deg) and math.isclose(e_deg - s_deg, 360.0, abs_tol=1e-3)):
            raise ValueError(
                f"{path}: partial OmniLidar azimuth window [{s_deg}, {e_deg}] deg isn't supported; "
                f"{sensor_name} sweeps a full 360-degree revolution"
            )

    rot_dir = _authored_attr(prim, "omni:sensor:Core:rotationDirection")
    clockwise = False
    if rot_dir is not None:
        token = str(rot_dir).upper()
        if token not in ("CW", "CCW"):
            raise ValueError(f"{path}: unsupported OmniLidar rotationDirection {rot_dir!r}; expected 'CW' or 'CCW'")
        clockwise = token == "CW"

    start_az = _authored_attr(prim, "omni:sensor:Core:startAzimuthOffsetDeg")
    start_azimuth_deg = 0.0 if start_az is None else float(start_az)
    if not math.isfinite(start_azimuth_deg):
        raise ValueError(f"{path}: omni:sensor:Core:startAzimuthOffsetDeg must be finite, got {start_az!r}")

    n_channels_raw = _authored_attr(prim, "omni:sensor:Core:numberOfChannels")
    n_channels = None if n_channels_raw is None else int(n_channels_raw)

    el_raw = _authored_attr(prim, "omni:sensor:Core:emitterState:s001:elevationDeg")
    elevation_deg: np.ndarray | None = None
    if el_raw is not None:
        elevation_deg = np.asarray(el_raw, dtype=np.float32).reshape(-1)
        if elevation_deg.size == 0 or not np.all(np.isfinite(elevation_deg)):
            raise ValueError(f"{path}: omni:sensor:Core:emitterState:s001:elevationDeg must be non-empty and finite")
        if n_channels is not None and n_channels != int(elevation_deg.size):
            raise ValueError(
                f"{path}: OmniLidar numberOfChannels ({n_channels}) disagrees with elevationDeg length "
                f"({int(elevation_deg.size)})"
            )
        n_channels = int(elevation_deg.size)

    az_raw = _authored_attr(prim, "omni:sensor:Core:emitterState:s001:azimuthDeg")
    azimuth_offset_deg: np.ndarray | None = None
    if az_raw is not None:
        azimuth_offset_deg = np.asarray(az_raw, dtype=np.float32).reshape(-1)
        if azimuth_offset_deg.size == 0 or not np.all(np.isfinite(azimuth_offset_deg)):
            raise ValueError(f"{path}: omni:sensor:Core:emitterState:s001:azimuthDeg must be non-empty and finite")
        if n_channels is not None and int(azimuth_offset_deg.size) != n_channels:
            raise ValueError(
                f"{path}: OmniLidar azimuthDeg length ({int(azimuth_offset_deg.size)}) disagrees with "
                f"channel count ({n_channels})"
            )
        n_channels = int(azimuth_offset_deg.size)

    azimuth_steps: int | None = None
    report_hz = _authored_attr(prim, "omni:sensor:Core:reportRateBaseHz")
    scan_hz = _authored_attr(prim, "omni:sensor:Core:scanRateBaseHz")
    if report_hz is not None and scan_hz is not None:
        r_hz, s_hz = float(report_hz), float(scan_hz)
        if not (math.isfinite(r_hz) and math.isfinite(s_hz) and r_hz > 0.0 and s_hz > 0.0):
            raise ValueError(
                f"{path}: OmniLidar reportRateBaseHz ({report_hz!r}) and scanRateBaseHz ({scan_hz!r}) "
                "must be positive and finite"
            )
        azimuth_steps = max(1, round(r_hz / s_hz))

    near_m = _authored_attr(prim, "omni:sensor:Core:nearRangeM")
    far_m = _authored_attr(prim, "omni:sensor:Core:farRangeM")
    return {
        "channels": n_channels,
        "elevation_deg": elevation_deg,
        "azimuth_offset_deg": azimuth_offset_deg,
        "azimuth_steps": azimuth_steps,
        "min_range": None if near_m is None else float(near_m),
        "max_range": None if far_m is None else float(far_m),
        "start_azimuth_deg": start_azimuth_deg,
        "clockwise": clockwise,
    }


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
        stage: Optional open ``Usd.Stage`` used to read the authored mount transform and supported
            ``OmniSensorGenericLidarCoreAPI`` scan geometry.
        seed: Random seed for optional Gaussian range noise.
        rate: Full-scan revolution rate in hertz on simulation time; ``0`` emits a full scan every tick.
        channels: Number of vertical elevation channels, defaulting to the prim's authored channel
            count or ``64`` (Ouster OS1-64) when unset.
        azimuth_steps: Number of horizontal azimuth columns per revolution, defaulting to the prim's
            authored ``reportRateBaseHz / scanRateBaseHz`` or ``1024`` when unset.
        fov_v: Vertical field of view ``(min_deg, max_deg)`` in degrees, defaulting to the prim's
            authored elevation table or ``(-22.5, 22.5)`` when unset.
        min_range: Shortest accepted hit distance in meters, defaulting to the prim's authored
            ``nearRangeM`` or ``0.3`` when unset.
        max_range: Longest ray-trace distance in meters, defaulting to the prim's authored
            ``farRangeM`` or ``120.0`` when unset.
        acquisition_time: Trace azimuth slices tick-by-tick across each revolution when ``True``,
            or shoot an instantaneous 360-degree snapshot on each due tick when ``False``.
        range_noise_sigma: Standard deviation of additive Gaussian range noise in meters (``0.0`` disables noise).
        backend: Newton ``SensorCamera`` backend, ``"warp"`` (CPU or CUDA) or ``"optix"``
            (requires ``nexus-uav[optix]``). Defaults to ``_DEFAULT_BACKEND``.
        optix_extent: Half-width in meters of each OptiX world cell passed to ``bvh_build_shapes``.

    Raises:
        ValueError: ``model`` is ``None``, geometry or range bounds are invalid, ``rate`` is
            invalid, ``backend`` isn't ``"warp"`` or ``"optix"``, ``stage`` lacks ``path`` or
            authors an unsupported ``OmniLidar`` scan pattern, or ``model`` has no rigid body
            matching the parent of ``path``.
    """

    role = "sensor"
    KIND = "lidar"
    requires: tuple[str, ...] = ()
    _DEFAULT_BACKEND: ClassVar[Literal["warp", "optix"]] = "warp"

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
        prod_line: str = "",
        prod_sn: str = "",
        channels: int | None = None,
        azimuth_steps: int | None = None,
        fov_v: tuple[float, float] | None = None,
        min_range: float | None = None,
        max_range: float | None = None,
        acquisition_time: bool = True,
        range_noise_sigma: float = 0.0,
        backend: Literal["warp", "optix"] | None = None,
        optix_extent: float = DEFAULT_OPTIX_EXTENT,
    ):
        from newton.sensors import SensorCamera

        if model is None:
            raise ValueError(f"{path}: {type(self).__name__} requires a finalized Newton model")
        self.path = str(path)
        self.prod_line = str(prod_line or "")
        self.prod_sn = str(prod_sn or "")
        self._local = None
        self._mount_xform = wp.transform_identity()
        usd_pattern: dict[str, Any] = {}
        bodies = [str(label) for label in model.body_label]
        body_path, matched_bodies = resolve_enclosing_body(self.path, bodies)
        if stage is not None:
            prim = stage.GetPrimAtPath(self.path)
            if not prim:
                raise ValueError(f"{self.path}: prim not found on stage")

            self._local = relative_mount_transform(stage, self.path, body_path)
            trans = self._local.ExtractTranslation()
            quat = self._local.ExtractRotationQuat()
            imag = quat.GetImaginary()
            self._mount_xform = wp.transform(
                wp.vec3(float(trans[0]), float(trans[1]), float(trans[2])),
                wp.quat(float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())),
            )
            usd_pattern = _read_omni_lidar_pattern(prim, self.path, sensor_name=type(self).__name__)

        use_usd_elev = channels is None and fov_v is None and usd_pattern.get("elevation_deg") is not None
        elevation_deg = usd_pattern["elevation_deg"] if use_usd_elev else None
        azimuth_offset_deg = usd_pattern.get("azimuth_offset_deg") if channels is None else None
        eff_channels = (
            channels
            if channels is not None
            else (usd_pattern["channels"] if usd_pattern.get("channels") is not None else _DEFAULT_CHANNELS)
        )
        eff_az_steps = (
            azimuth_steps
            if azimuth_steps is not None
            else (
                usd_pattern["azimuth_steps"] if usd_pattern.get("azimuth_steps") is not None else _DEFAULT_AZIMUTH_STEPS
            )
        )
        eff_fov_v = (
            fov_v
            if fov_v is not None
            else (
                (float(elevation_deg.min()), float(elevation_deg.max()))
                if elevation_deg is not None
                else _DEFAULT_FOV_V
            )
        )
        eff_min_range = (
            min_range
            if min_range is not None
            else (usd_pattern["min_range"] if usd_pattern.get("min_range") is not None else _DEFAULT_MIN_RANGE)
        )
        eff_max_range = (
            max_range
            if max_range is not None
            else (usd_pattern["max_range"] if usd_pattern.get("max_range") is not None else _DEFAULT_MAX_RANGE)
        )

        self.channels = int(eff_channels)
        self.azimuth_steps = int(eff_az_steps)
        if self.channels < 1 or self.azimuth_steps < 1:
            raise ValueError(
                f"{self.path}: channels and azimuth_steps must be positive, got {self.channels}x{self.azimuth_steps}"
            )
        if len(eff_fov_v) != 2:
            raise ValueError(f"{self.path}: fov_v must be (min_deg, max_deg) with min <= max, got {eff_fov_v!r}")
        fov_lo, fov_hi = float(eff_fov_v[0]), float(eff_fov_v[1])
        if not (math.isfinite(fov_lo) and math.isfinite(fov_hi) and fov_lo <= fov_hi):
            raise ValueError(f"{self.path}: fov_v must be finite (min_deg, max_deg) with min <= max, got {eff_fov_v!r}")
        self.fov_v = (fov_lo, fov_hi)
        self.min_range = float(eff_min_range)
        self.max_range = float(eff_max_range)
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
        backend = self._DEFAULT_BACKEND if backend is None else backend
        if backend not in _BACKENDS:
            raise ValueError(f"{self.path}: backend must be one of {_BACKENDS}, got {backend!r}")
        self.optix_extent = checked_optix_extent(optix_extent, self.path)

        if body_path is None or not matched_bodies:
            parent = _parent_path(self.path)
            raise ValueError(
                f"{self.path}: the prim's parent {parent} isn't a rigid body of the vehicle; "
                "put the sensor prim under the body it rides"
            )
        self.body = matched_bodies[0]
        self.model = model
        self.seed = int(seed)
        self.backend = backend
        self.acquisition_time = bool(acquisition_time)
        self.name = self.path.rsplit("/", 1)[-1].lower()
        self.out = Signal("lidar", PointCloud)

        self._elevation_deg = (
            np.asarray(elevation_deg, dtype=np.float32).copy()
            if elevation_deg is not None
            else (
                np.array([(fov_lo + fov_hi) * 0.5], dtype=np.float32)
                if self.channels == 1
                else np.linspace(fov_lo, fov_hi, self.channels, dtype=np.float32)
            )
        )
        self._elevation_deg.setflags(write=False)
        clockwise = bool(usd_pattern.get("clockwise", False))
        start_az = float(usd_pattern.get("start_azimuth_deg", 0.0))
        sign = -1.0 if clockwise else 1.0
        self._azimuth_deg = (
            start_az + sign * np.linspace(0.0, 360.0, self.azimuth_steps, endpoint=False, dtype=np.float32)
        ).astype(np.float32)
        self._azimuth_deg.setflags(write=False)
        self._azimuth_offset_deg: np.ndarray | None = (
            None if azimuth_offset_deg is None else np.asarray(azimuth_offset_deg, dtype=np.float32).copy()
        )
        if self._azimuth_offset_deg is not None:
            self._azimuth_offset_deg.setflags(write=False)

        self._dirs = _beam_directions(
            self.channels,
            self.azimuth_steps,
            self.fov_v,
            elevation_deg=elevation_deg,
            azimuth_offset_deg=azimuth_offset_deg,
            start_azimuth_deg=start_az,
            clockwise=clockwise,
        )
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
        self._slice_cache: OrderedDict[int, tuple[wp.array, wp.array]] = OrderedDict()
        self._rng = np.random.default_rng(self.seed)

        rate_frac = Fraction(str(self.rate)) if self.rate > 0.0 else Fraction(0)
        self._col_num = rate_frac.numerator * self.azimuth_steps
        self._col_den = rate_frac.denominator * 1_000_000_000
        self._sweep_origin_ns: int | None = None
        self._total_col = 0
        self._chunks: list[np.ndarray] = []
        self._sweep_ranges = np.zeros((self.channels, self.azimuth_steps), dtype=np.float32)
        self._sweep_col_ts = np.zeros(self.azimuth_steps, dtype=np.int64)
        self._snap_start_ns: int | None = None
        self._snap_taken = 0
        logger.info(
            f"{type(self).__name__}({backend}): {self.path} {self.channels}x{self.azimuth_steps} "
            f"@{self.rate:.0f}Hz -> sensors/{self.name} (body[{self.body}])"
        )

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset sweep accumulation, held scan value, rate counters, and noise generator when env 0 resets."""
        invalidate_model_bvh(self.model, self.backend)
        ids = as_env_ids(env_ids, device="cpu")
        if ids is None or 0 in ids.numpy().tolist():
            self._sweep_origin_ns = None
            self._total_col = 0
            self._chunks.clear()
            self._sweep_ranges.fill(0.0)
            self._sweep_col_ts.fill(0)
            self._snap_start_ns = None
            self._snap_taken = 0
            self._rng = np.random.default_rng(self.seed)
            if self.out.buffer is not None:
                self.out.buffer.value = None

    def _sync_bvh(self, state: Any, *, time_ns: int | None = None) -> None:
        """Build or refit Newton's shape Bounding Volume Hierarchy (BVH) for ``state`` before tracing."""
        sync_model_bvh(self.model, state, backend=self.backend, optix_extent=self.optix_extent, time_ns=time_ns)

    def _slice_buffers(self, width: int) -> tuple[wp.array, wp.array]:
        cached = self._slice_cache.get(width)
        if cached is not None:
            self._slice_cache.move_to_end(width)
            return cached
        if len(self._slice_cache) >= _MAX_SLICE_CACHE:
            self._slice_cache.popitem(last=False)
        rays_wp = wp.empty((self.channels, width, 1, 2), dtype=wp.vec3f, device=self.model.device)
        depth_wp = self._renderer.allocate_image_depth(1, width, self.channels)
        cached = (rays_wp, depth_wp)
        self._slice_cache[width] = cached
        return cached

    def _trace_slice(
        self, state: Any, col0: int, col1: int, *, time_ns: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trace azimuth columns ``[col0, col1)`` and return ``(world_pts, ranges_m)``."""
        width = col1 - col0
        if width <= 0:
            return np.empty((0, 3), dtype=np.float32), np.zeros((self.channels, 0), dtype=np.float32)
        self._sync_bvh(state, time_ns=time_ns)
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
        slice_ranges = np.zeros((self.channels, width), dtype=np.float32)
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32), slice_ranges
        ranges = depth[valid].astype(np.float32, copy=True)
        if self.range_noise_sigma > 0.0:
            ranges = np.clip(
                ranges + self._rng.normal(0.0, self.range_noise_sigma, size=ranges.shape).astype(np.float32),
                self.min_range,
                self.max_range,
            )
        slice_ranges[valid] = ranges
        dirs = self._dirs[:, col0:col1][valid]
        pts_sensor = dirs * ranges[:, None]
        xform = self._cam_xform.numpy()[0]
        pos = np.asarray(xform[:3], dtype=np.float32)
        rot = _quat_to_rot(xform[3:7])
        return (pts_sensor @ rot.T + pos).astype(np.float32, copy=False), slice_ranges

    def _trace_columns(self, state: Any, col0: int, col1: int, *, time_ns: int | None = None) -> np.ndarray:
        """Trace azimuth columns ``[col0, col1)`` at ``state`` and return ``(N, 3)`` world-frame hits."""
        return self._trace_slice(state, col0, col1, time_ns=time_ns)[0]

    def _make_scan(self, ranges_m: np.ndarray, col_timestamps_ns: np.ndarray) -> LidarScan:
        """Wrap sensor-frame ranges and column timestamps into a :class:`~nexus_uav.LidarScan`."""
        return LidarScan(
            ranges_m=ranges_m,
            elevation_deg=self._elevation_deg,
            azimuth_deg=self._azimuth_deg,
            col_timestamps_ns=col_timestamps_ns,
            azimuth_offset_deg=self._azimuth_offset_deg,
        )

    def scan_snapshot(self, state: Any) -> np.ndarray:
        """Trace an instantaneous full 360-degree scan at ``state`` and return ``(N, 3)`` world points."""
        return self._trace_columns(state, 0, self.azimuth_steps)

    def recording_metadata(self) -> dict[str, Any]:
        """Return static mount and lidar metadata for recording sinks."""
        meta: dict[str, Any] = {"kind": self.KIND, "name": self.name, "source": type(self).__name__}
        if self._local is not None:
            loc, q = self._local, self._local.ExtractRotationQuat()
            meta["local_translation"] = list(loc.ExtractTranslation())
            meta["local_quat_xyzw"] = [*q.GetImaginary(), q.GetReal()]
            meta["local_mat3_rows"] = [[loc[i][j] for j in range(3)] for i in range(3)]
        return meta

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
            pts, ranges_m = self._trace_slice(state, 0, self.azimuth_steps, time_ns=now_ns)
            col_ts = np.full(self.azimuth_steps, now_ns, dtype=np.int64)
            self.out.write(PointCloud(float(t.sim_time), pts, scan=self._make_scan(ranges_m, col_ts)))
            return

        if self._sweep_origin_ns is None:
            self._sweep_origin_ns = now_ns
            self._total_col = 0
            self._chunks.clear()
            self._sweep_ranges.fill(0.0)
            self._sweep_col_ts.fill(0)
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
            pts, sr = self._trace_slice(state, prev_col, new_col, time_ns=now_ns)
            self._sweep_ranges[:, prev_col:new_col] = sr
            self._sweep_col_ts[prev_col:new_col] = now_ns
            if pts.size > 0:
                self._chunks.append(pts)
        else:
            if new_rev > prev_rev + 1:
                cloud, ranges_m = self._trace_slice(state, 0, n_cols, time_ns=now_ns)
                col_ts = np.full(n_cols, now_ns, dtype=np.int64)
            else:
                tail, sr = self._trace_slice(state, prev_col, n_cols, time_ns=now_ns)
                self._sweep_ranges[:, prev_col:n_cols] = sr
                self._sweep_col_ts[prev_col:n_cols] = now_ns
                if tail.size > 0:
                    self._chunks.append(tail)
                cloud = np.concatenate(self._chunks, axis=0) if self._chunks else np.empty((0, 3), dtype=np.float32)
                ranges_m = self._sweep_ranges.copy()
                col_ts = self._sweep_col_ts.copy()
            self.out.write(PointCloud(float(t.sim_time), cloud, scan=self._make_scan(ranges_m, col_ts)))
            self._chunks.clear()
            self._sweep_ranges.fill(0.0)
            self._sweep_col_ts.fill(0)
            if new_col > 0:
                head, hr = self._trace_slice(state, 0, new_col, time_ns=now_ns)
                self._sweep_ranges[:, 0:new_col] = hr
                self._sweep_col_ts[0:new_col] = now_ns
                if head.size > 0:
                    self._chunks.append(head)
        self._total_col = target_total


class OptixLidarSensor(WarpLidarSensor):
    """OptiX-backed :class:`WarpLidarSensor` subclass defaulting to ``backend="optix"``.

    Map ``NexusLidarAPI`` to :class:`OptixLidarSensor` in a :class:`~nexus_uav.Registry` to select
    Newton's OptiX backend with standard class registration and receipt serialization. Requires the
    ``nexus-uav[optix]`` extra and a CUDA device.
    """

    _DEFAULT_BACKEND: ClassVar[Literal["warp", "optix"]] = "optix"


__all__ = ["OptixLidarSensor", "WarpLidarSensor"]
