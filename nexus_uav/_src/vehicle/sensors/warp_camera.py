"""Newton ``SensorCamera`` adapter in the sensor role for ``NexusCameraAPI``.

Ray-traces the live Newton physics model on CPU or CUDA via Newton's built-in ``SensorCamera``
with ``backend="warp"`` or ``backend="optix"``, requiring no ``ovrtx`` render stage or Rerun
installation. Map ``NexusCameraAPI`` to :class:`WarpCameraSensor` in a :class:`~nexus_uav.Registry`
to render real scene geometry on CPU or GPU.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import Image
from nexus_uav._src.core.signals import Signal, as_env_ids

from . import rate as due_rule
from ._warp_bvh import (
    DEFAULT_OPTIX_EXTENT,
    checked_optix_extent,
    invalidate_model_bvh,
    match_enclosing_bodies_with_path,
    sync_model_bvh,
)
from .declared import relative_mount_transform
from .sensors import _reset_rate_state

_BACKENDS = ("warp", "optix")
_DEFAULT_SKY_RGB = (135, 206, 235)


def _pack_rgba_u32(rgb: tuple[int, int, int]) -> int:
    """Pack an 8-bit Red Green Blue (RGB) triple with opaque alpha into Newton's little-endian ``uint32`` color."""
    if len(rgb) != 3 or not all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in rgb):
        raise ValueError(f"clear_color must be three integers in 0..255, got {rgb!r}")
    r, g, b = rgb
    return r | (g << 8) | (b << 16) | (0xFF << 24)


@wp.kernel
def _camera_world_xform(
    body_q: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
    bodies: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    mount_xform: wp.transform,
    out_xform: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
):
    env = wp.tid()
    out_xform[env] = wp.transform_multiply(body_q[bodies[env]], mount_xform)


@wp.kernel
def _camera_step_prep(
    body_q: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
    bodies: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    base_world_indices: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    mount_xform: wp.transform,
    sim_time: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
    time_ns: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
    rate: wp.float64,
    disable_preserve: int,
    start: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
    taken: wp.array(dtype=int),  # ty: ignore[invalid-type-form]
    out_xform: wp.array(dtype=wp.transform),  # ty: ignore[invalid-type-form]
    out_world_indices: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    out_time: wp.array(dtype=wp.float64),  # ty: ignore[invalid-type-form]
):
    env = wp.tid()
    out_xform[env] = wp.transform_multiply(body_q[bodies[env]], mount_xform)
    k = taken[env]
    now = time_ns[0]
    if due_rule.due(now - start[env], k, rate):
        if k == 0:
            start[env] = now
        taken[env] = k + 1
        out_world_indices[env] = base_world_indices[env]
        out_time[env] = sim_time[0]
    else:
        out_world_indices[env] = wp.int32(disable_preserve)


class WarpCameraSensor(Component):
    """Ray-traced camera sensor backed by Newton's ``SensorCamera`` (``warp`` or ``optix``).

    Emits ``uint8`` ``(height, width, 3)`` Red Green Blue (RGB) host frames on ``camera`` for single-view
    runs (``device_output=False``), or unrecorded packed ``wp.uint32`` ``(num_envs, height, width)`` device
    buffers on ``camera_rgba`` paired with per-environment timestamps on ``camera_time`` (``device_output=True``,
    CUDA-graph-safe on ``backend="warp"``). When ``output_depth=True``, also emits an unrecorded ``wp.float32``
    ``(num_envs, height, width)`` device buffer on ``camera_depth`` holding Euclidean ray-hit distance in meters
    from the camera origin (``0.0`` for sky or rays that miss within Newton's 1000 m clip distance). Setting
    ``output_color=False`` with ``output_depth=True`` skips color allocation and shading. Runs on CPU and CUDA
    without ``ovrtx`` or ``ovstage``.

    Args:
        model: Finalized Newton model whose ``body_label`` lists vehicle rigid bodies.
        path: Universal Scene Description (USD) path of the camera prim.
        stage: Optional open ``Usd.Stage`` used to read authored camera intrinsics and mount pose.
        seed: Unused sensor seed kept for ``from_usd`` parity with other sensors.
        num_envs: Expected number of parallel environments, or ``None`` to infer from ``model``.
        width: Image width in pixels; must be positive.
        height: Image height in pixels; must be positive.
        rate: Frame rate in hertz on simulation time; ``0`` emits every tick.
        backend: Newton ``SensorCamera`` backend, ``"warp"`` (CPU or CUDA) or ``"optix"``
            (requires ``nexus-uav[optix]``). Defaults to ``_DEFAULT_BACKEND``.
        clear_color: Background sky Red Green Blue (RGB) color as three integers in ``0..255``.
        device_output: Emit device-decimated buffers with ``camera_time`` when ``True``, or use
            single-environment (``num_envs == 1``) host rate decimation and host ``Image`` output on
            ``camera`` when ``False``. Defaults to ``num_envs > 1``; multi-environment runs require
            ``device_output=True`` even when ``output_color=False``.
        output_color: Render color output (``camera`` or ``camera_rgba``) when ``True``. Set ``False``
            with ``output_depth=True`` for depth-only rendering with no color buffer allocation.
        output_depth: Render ray-hit distance in meters (``0.0`` on misses) to the unrecorded
            ``wp.float32`` ``(num_envs, height, width)`` device signal ``camera_depth`` when ``True``.
        enable_textures: Load mesh textures in Newton's ``SensorCamera`` when ``True``.
        optix_extent: Half-width in meters of each OptiX world cell passed to ``bvh_build_shapes``.

    Raises:
        ValueError: ``model`` is ``None``, ``width`` or ``height`` isn't positive, ``rate`` is
            invalid, ``backend`` isn't ``"warp"`` or ``"optix"``, ``clear_color`` isn't a valid
            RGB triple, both ``output_color`` and ``output_depth`` are ``False``, ``device_output``
            is ``False`` with ``num_envs > 1``, or ``model`` has no rigid body matching the parent
            of ``path``.
    """

    KIND = "cameras"
    requires: tuple[str, ...] = ()
    _DEFAULT_BACKEND: ClassVar[Literal["warp", "optix"]] = "warp"

    role = "sensor"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the Warp camera sensor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, stage=ctx.stage, seed=ctx.seed, num_envs=ctx.num_envs, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        stage: Any = None,
        seed: int = 0,
        num_envs: int | None = None,
        width: int = 1280,
        height: int = 720,
        rate: float = 24.0,
        backend: Literal["warp", "optix"] | None = None,
        clear_color: tuple[int, int, int] = _DEFAULT_SKY_RGB,
        device_output: bool | None = None,
        output_color: bool = True,
        output_depth: bool = False,
        enable_textures: bool = False,
        optix_extent: float = DEFAULT_OPTIX_EXTENT,
    ):
        from newton.sensors import SensorCamera

        if model is None:
            raise ValueError(f"{path}: {type(self).__name__} requires a finalized Newton model")
        self.path = str(path)
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError(f"{self.path}: width and height must be positive, got {self.width}x{self.height}")
        self.rate = due_rule.checked_rate(rate, self.path)
        if not math.isfinite(self.rate):
            raise ValueError(f"{self.path}: rate must be finite, got {rate!r}")
        backend = self._DEFAULT_BACKEND if backend is None else backend
        if backend not in _BACKENDS:
            raise ValueError(f"{self.path}: backend must be one of {_BACKENDS}, got {backend!r}")
        self.optix_extent = checked_optix_extent(optix_extent, self.path)
        self.output_color = bool(output_color)
        self.output_depth = bool(output_depth)
        if not self.output_color and not self.output_depth:
            raise ValueError(f"{self.path}: at least one of output_color or output_depth must be True")
        self.enable_textures = bool(enable_textures)
        packed_clear = _pack_rgba_u32(clear_color)

        body_path, body_indices, world_indices = match_enclosing_bodies_with_path(model, self.path, num_envs=num_envs)
        self.num_envs = len(body_indices)
        self.body = int(body_indices[0])
        self.device_output = (self.num_envs > 1) if device_output is None else bool(device_output)
        if not self.device_output and self.num_envs > 1:
            raise ValueError(f"{self.path}: device_output=False requires num_envs == 1, got num_envs={self.num_envs}")
        self.model = model
        self.seed = int(seed)
        self.backend: Literal["warp", "optix"] = backend
        self.name = self.path.rsplit("/", 1)[-1].lower()
        self.time: Signal | None = Signal("time", wp.float64, shape=(1,)) if self.device_output else None
        self.time_ns: Signal | None = Signal("time_ns", wp.int64, shape=(1,)) if self.device_output else None
        self.out_time: Signal | None = (
            Signal("camera_time", wp.float64, shape=(self.num_envs,)) if self.device_output else None
        )
        self.out: Signal | None = (
            (
                Signal(
                    "camera_rgba",
                    wp.uint32,
                    shape=(self.num_envs, self.height, self.width),
                    record=False,
                    time_signal=self.out_time,
                )
                if self.device_output
                else Signal("camera", Image)
            )
            if self.output_color
            else None
        )
        self.out_depth: Signal | None = (
            Signal(
                "camera_depth",
                wp.float32,
                shape=(self.num_envs, self.height, self.width),
                record=False,
                time_signal=self.out_time if (self.device_output and not self.output_color) else None,
            )
            if self.output_depth
            else None
        )

        self._local = None
        self._focal_mm = 12.0
        self._h_aperture_mm = 36.0
        self._v_aperture_mm: float | None = None
        self._h_offset_mm = 0.0
        self._v_offset_mm = 0.0
        self._mount_xform = wp.transform_identity()
        if stage is not None:
            prim = stage.GetPrimAtPath(self.path)
            if prim:
                from pxr import UsdGeom

                self._local = relative_mount_transform(stage, self.path, body_path)
                trans = self._local.ExtractTranslation()
                quat = self._local.ExtractRotationQuat()
                imag = quat.GetImaginary()
                self._mount_xform = wp.transform(
                    wp.vec3(float(trans[0]), float(trans[1]), float(trans[2])),
                    wp.quat(float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())),
                )
                if prim.IsA(UsdGeom.Camera):
                    proj_attr = prim.GetAttribute("projection")
                    proj = proj_attr.Get() if proj_attr else None
                    if proj is not None and str(proj) != "perspective":
                        raise ValueError(
                            f"{self.path}: unsupported camera projection {proj!r}; "
                            f"{type(self).__name__} supports 'perspective' only"
                        )
                    focal_attr = prim.GetAttribute("focalLength")
                    h_ap_attr = prim.GetAttribute("horizontalAperture")
                    v_ap_attr = prim.GetAttribute("verticalAperture")
                    focal_val = focal_attr.Get() if focal_attr else None
                    if focal_val is not None:
                        self._focal_mm = float(focal_val)
                    h_ap_val = h_ap_attr.Get() if h_ap_attr else None
                    if h_ap_val is not None:
                        self._h_aperture_mm = float(h_ap_val)
                    if v_ap_attr and v_ap_attr.HasAuthoredValueOpinion():
                        v_ap_val = v_ap_attr.Get()
                        if v_ap_val is not None:
                            self._v_aperture_mm = float(v_ap_val)
                    if not (math.isfinite(self._focal_mm) and self._focal_mm > 0.0):
                        raise ValueError(f"{self.path}: focalLength must be finite and positive, got {self._focal_mm}")
                    if not (math.isfinite(self._h_aperture_mm) and self._h_aperture_mm > 0.0):
                        raise ValueError(
                            f"{self.path}: horizontalAperture must be finite and positive, got {self._h_aperture_mm}"
                        )
                    if self._v_aperture_mm is not None and not (
                        math.isfinite(self._v_aperture_mm) and self._v_aperture_mm > 0.0
                    ):
                        raise ValueError(
                            f"{self.path}: verticalAperture must be finite and positive, got {self._v_aperture_mm}"
                        )
                    for off_name, target in (
                        ("horizontalApertureOffset", "_h_offset_mm"),
                        ("verticalApertureOffset", "_v_offset_mm"),
                    ):
                        off_attr = prim.GetAttribute(off_name)
                        off_val = off_attr.Get() if off_attr else None
                        if off_val is not None:
                            fval = float(off_val)
                            if not math.isfinite(fval):
                                raise ValueError(f"{self.path}: {off_name} must be finite, got {fval}")
                            setattr(self, target, fval)

        self._renderer = SensorCamera(
            model,
            load_textures=self.enable_textures,
            backend=backend,
            default_clear_data=SensorCamera.ClearData(clear_color=packed_clear, clear_depth=0.0),
        )
        self._renderer.create_default_light()
        self._disable_preserve = int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)
        v_ap = (
            self._v_aperture_mm if self._v_aperture_mm is not None else (self._h_aperture_mm * self.height / self.width)
        )
        self._rays = SensorCamera.compute_camera_rays_pinhole(
            self.width,
            self.height,
            focal_length=self._focal_mm,
            horizontal_aperture=self._h_aperture_mm,
            vertical_aperture=v_ap,
            horizontal_aperture_offset=self._h_offset_mm,
            vertical_aperture_offset=self._v_offset_mm,
            device=model.device,
        )
        self._bodies = wp.array(body_indices, dtype=wp.int32, device=model.device)
        self._base_world_indices = wp.array(world_indices, dtype=wp.int32, device=model.device)
        self._active_world_indices = wp.array(world_indices, dtype=wp.int32, device=model.device)
        self._cam_xform = wp.zeros(self.num_envs, dtype=wp.transformf, device=model.device)
        self._snap_xform: wp.array | None = None
        self._color: wp.array | None = (
            self._renderer.allocate_image_color(self.num_envs, self.width, self.height)
            if (self.output_color and not self.device_output)
            else None
        )
        self._depth: wp.array | None = None
        self._start: int | None = None
        self._taken = 0
        if self.device_output:
            self._start_dev = wp.zeros(self.num_envs, dtype=wp.int64, device=model.device)
            self._taken_dev = wp.zeros(self.num_envs, dtype=int, device=model.device)
            self._scratch_time = wp.zeros(1, dtype=wp.float64, device=model.device)
            self._scratch_time_ns = wp.zeros(1, dtype=wp.int64, device=model.device)
            self._scratch_out_time = wp.zeros(self.num_envs, dtype=wp.float64, device=model.device)
            if (
                self.backend == "warp"
                and wp.get_device(model.device).is_cuda
                and callable(getattr(model, "state", None))
            ):
                self._warm_up_device()
        logger.info(
            f"{type(self).__name__}({backend}): {self.path} @{self.rate:.0f}Hz -> "
            f"sensors/{self.name} (envs={self.num_envs}, body[0]={self.body})"
        )

    def _launch_step_prep(
        self, body_q: Any, time_buf: Any, time_ns_buf: Any, start: Any, taken: Any, out_time: Any
    ) -> None:
        inputs = [
            body_q, self._bodies, self._base_world_indices, self._mount_xform,
            time_buf, time_ns_buf, wp.float64(self.rate), self._disable_preserve, start, taken,
        ]  # fmt: skip
        wp.launch(
            _camera_step_prep,
            dim=self.num_envs,
            inputs=inputs,
            outputs=[self._cam_xform, self._active_world_indices, out_time],
            device=self.model.device,
        )

    def _warm_up_device(self) -> None:
        """Compile Bounding Volume Hierarchy (BVH) refit and render kernels on CUDA before capture."""
        st, dev = self.model.state(), self.model.device
        warm_color = (
            self._renderer.allocate_image_color(self.num_envs, self.width, self.height) if self.output_color else None
        )
        warm_depth = (
            self._renderer.allocate_image_depth(self.num_envs, self.width, self.height) if self.output_depth else None
        )
        self._launch_step_prep(
            st.body_q,
            self._scratch_time,
            self._scratch_time_ns,
            wp.zeros(self.num_envs, dtype=wp.int64, device=dev),
            wp.zeros(self.num_envs, dtype=int, device=dev),
            self._scratch_out_time,
        )
        self._sync_bvh(st, time_ns_dev=self._scratch_time_ns)
        self._renderer.update(
            st,
            self._cam_xform,
            self._rays,
            color_image=warm_color,
            depth_image=warm_depth,
            world_indices=self._active_world_indices,
        )
        wp.synchronize_device(dev)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset rate-decimation counters for reset environments."""
        invalidate_model_bvh(self.model, self.backend)
        if self.device_output:
            ids = as_env_ids(env_ids, device=self._taken_dev.device, num_envs=self.num_envs)
            if ids is None:
                self._start_dev.zero_()
                self._taken_dev.zero_()
            elif len(ids) > 0:
                wp.launch(
                    _reset_rate_state,
                    dim=len(ids),
                    inputs=(ids,),
                    outputs=(self._start_dev, self._taken_dev),
                    device=self._taken_dev.device,
                )
            return
        ids = as_env_ids(env_ids, device="cpu")
        if ids is None or 0 in ids.numpy().tolist():
            self._start = None
            self._taken = 0

    def _sync_bvh(self, state: Any, *, time_ns: int | None = None, time_ns_dev: wp.array | None = None) -> None:
        """Build or refit Newton's shape Bounding Volume Hierarchy (BVH) for ``state`` before tracing."""
        sync_model_bvh(
            self.model,
            state,
            backend=self.backend,
            optix_extent=self.optix_extent,
            time_ns=time_ns,
            time_ns_dev=time_ns_dev,
        )

    def due(self, now_ns: int) -> bool:
        """Return whether a host-output frame is due at ``now_ns`` nanoseconds and advance the sample count.

        Raises:
            RuntimeError: Called on a ``device_output=True`` camera, whose per-environment rate
                decimation runs on device inside :meth:`sample`.
        """
        if self.device_output:
            raise RuntimeError(f"{self.path}: due() is only supported when device_output=False")
        elapsed = 0 if self._start is None else now_ns - self._start
        if not due_rule.is_due(elapsed, self._taken, self.rate):
            return False
        if self._start is None:
            self._start = now_ns
        self._taken += 1
        return True

    def _scratch_color_buffer(self) -> wp.array:
        if self._color is None:
            self._color = self._renderer.allocate_image_color(self.num_envs, self.width, self.height)
        return self._color

    def _scratch_depth_buffer(self) -> wp.array:
        if self._depth is None:
            self._depth = self._renderer.allocate_image_depth(self.num_envs, self.width, self.height)
        return self._depth

    def _slice_env(self, arr: np.ndarray, env: int | None) -> np.ndarray:
        if env is not None:
            if isinstance(env, bool) or not isinstance(env, int) or not (0 <= env < self.num_envs):
                raise IndexError(f"env index {env!r} out of range for num_envs={self.num_envs}")
            return arr[env].copy()
        return arr[0].copy() if self.num_envs == 1 else arr.copy()

    def _target_depth_buffer(self) -> wp.array | None:
        if self.out_depth is None:
            return None
        return self.out_depth.buffer if self.out_depth.buffer is not None else self._scratch_depth_buffer()

    def _render_host(
        self, state: Any, *, time_ns: int | None = None, want_color: bool = False, depth_buf: wp.array | None = None
    ) -> wp.array | None:
        self._sync_bvh(state, time_ns=time_ns)
        if self.device_output:
            if self._snap_xform is None:
                self._snap_xform = wp.zeros(self.num_envs, dtype=wp.transformf, device=self.model.device)
            xform_buf = self._snap_xform
        else:
            xform_buf = self._cam_xform
        wp.launch(
            _camera_world_xform,
            dim=self.num_envs,
            inputs=[state.body_q, self._bodies, self._mount_xform],
            outputs=[xform_buf],
            device=self.model.device,
        )
        color = self._scratch_color_buffer() if want_color else None
        self._renderer.update(
            state,
            xform_buf,
            self._rays,
            color_image=color,
            depth_image=depth_buf,
            world_indices=self._base_world_indices,
        )
        return color

    def render_frame(self, state: Any, *, env: int | None = None) -> np.ndarray:
        """Render the current ``state`` and return ``uint8`` RGB output of shape ``(H, W, 3)`` or ``(N, H, W, 3)``."""
        color = self._render_host(state, want_color=True)
        assert color is not None
        rgba = color.numpy().view(np.uint8).reshape(self.num_envs, self.height, self.width, 4)
        return self._slice_env(rgba[:, :, :, :3], env)

    def render_depth(self, state: Any, *, env: int | None = None) -> np.ndarray:
        """Render ray-hit distance in meters (``0.0`` on misses) as ``float32`` of shape ``(H, W)`` or ``(N, H, W)``."""
        depth = self._scratch_depth_buffer()
        self._render_host(state, depth_buf=depth)
        return self._slice_env(depth.numpy(), env)

    def recording_metadata(self) -> dict[str, Any]:
        """Return static mount and pinhole optics metadata for recording sinks."""
        meta: dict[str, Any] = {
            "kind": self.KIND,
            "name": self.name,
            "source": type(self).__name__,
            "width": self.width,
            "height": self.height,
            "focal_length_mm": self._focal_mm,
            "h_aperture_mm": self._h_aperture_mm,
            "v_aperture_mm": self._v_aperture_mm,
            "h_aperture_offset_mm": self._h_offset_mm,
            "v_aperture_offset_mm": self._v_offset_mm,
            "defer_frustum": False,
            "image_feed": self.output_color and not self.device_output,
        }
        if self._local is not None:
            loc, q = self._local, self._local.ExtractRotationQuat()
            meta["local_translation"] = list(loc.ExtractTranslation())
            meta["local_quat_xyzw"] = [*q.GetImaginary(), q.GetReal()]
            meta["local_mat3_rows"] = [[loc[i][j] for j in range(3)] for i in range(3)]
        return meta

    def stages(self) -> list[Stage]:
        """Return the camera stage: device stage for batched Warp output, host stage otherwise."""
        if not self.device_output:
            writes = tuple(s for s in (self.out, self.out_depth) if s is not None)
            return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=writes)]
        assert self.time is not None and self.time_ns is not None and self.out_time is not None
        kind: Literal["device", "host"] = "device" if self.backend == "warp" else "host"
        writes = tuple(s for s in (self.out, self.out_depth, self.out_time) if s is not None)
        return [
            Stage(
                self.name,
                kind,
                lambda tick: self.sample(tick.state, tick.t),
                reads=(self.time, self.time_ns),
                writes=writes,
            )
        ]

    def sample(self, state: Any, t: Any) -> None:
        """Render due environments to enabled color and depth signals."""
        now_ns = int(t.time_ns)
        if not self.device_output:
            if self.due(now_ns):
                color = self._render_host(
                    state, time_ns=now_ns, want_color=self.output_color, depth_buf=self._target_depth_buffer()
                )
                if self.out is not None:
                    assert color is not None
                    rgba = color.numpy().view(np.uint8).reshape(self.num_envs, self.height, self.width, 4)
                    self.out.write(Image(float(t.sim_time), rgba[0, :, :, :3].copy()))
            return
        time_buf = self.time.buffer if (self.time is not None and self.time.buffer is not None) else None
        if time_buf is None:
            self._scratch_time.assign(np.array([float(t.sim_time)], dtype=np.float64))
            time_buf = self._scratch_time
        time_ns_buf = self.time_ns.buffer if (self.time_ns is not None and self.time_ns.buffer is not None) else None
        if time_ns_buf is None:
            self._scratch_time_ns.assign(np.array([now_ns], dtype=np.int64))
            time_ns_buf = self._scratch_time_ns
        out_time_buf = (
            self.out_time.buffer
            if (self.out_time is not None and self.out_time.buffer is not None)
            else self._scratch_out_time
        )
        self._launch_step_prep(state.body_q, time_buf, time_ns_buf, self._start_dev, self._taken_dev, out_time_buf)
        if (self.backend == "optix" or not wp.get_device(self.model.device).is_cuda) and not np.any(
            self._active_world_indices.numpy() >= 0
        ):
            return
        self._sync_bvh(state, time_ns=now_ns, time_ns_dev=time_ns_buf if self.backend == "warp" else None)
        color_buf = (
            (self.out.buffer if self.out.buffer is not None else self._scratch_color_buffer())
            if self.out is not None
            else None
        )
        self._renderer.update(
            state,
            self._cam_xform,
            self._rays,
            color_image=color_buf,
            depth_image=self._target_depth_buffer(),
            world_indices=self._active_world_indices,
        )


class OptixCameraSensor(WarpCameraSensor):
    """OptiX-backed :class:`WarpCameraSensor` subclass defaulting to ``backend="optix"``.

    Map ``NexusCameraAPI`` to :class:`OptixCameraSensor` in a :class:`~nexus_uav.Registry` to
    select Newton's OptiX backend with standard class registration and receipt serialization.
    Requires the ``nexus-uav[optix]`` extra and a CUDA device.
    """

    _DEFAULT_BACKEND: ClassVar[Literal["warp", "optix"]] = "optix"


__all__ = ["OptixCameraSensor", "WarpCameraSensor"]
