"""Newton ``SensorCamera`` adapter in the sensor role for ``NexusCameraAPI``.

Ray-traces the live Newton physics model on CPU or CUDA via Newton's built-in ``SensorCamera``
with ``backend="warp"`` or ``backend="optix"``, requiring no ``ovrtx`` render stage or Rerun
installation. Map ``NexusCameraAPI`` to :class:`WarpCameraSensor` in a :class:`~nexus_uav.Registry`
to render real scene geometry on CPU or GPU.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import Image
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import _match_labels

from . import rate as due_rule

_BACKENDS = ("warp", "optix")
_DEFAULT_SKY_RGB = (135, 206, 235)


def _parent_path(path: str) -> str:
    """Return the parent prim path for ``path`` without requiring OpenUSD."""
    parent = path.rsplit("/", 1)[0] if "/" in path else ""
    return parent or ("/" if path.startswith("/") else "")


def _pack_rgba_u32(rgb: tuple[int, int, int]) -> int:
    """Pack an 8-bit Red Green Blue (RGB) triple with opaque alpha into Newton's little-endian ``uint32`` color."""
    if len(rgb) != 3 or not all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in rgb):
        raise ValueError(f"clear_color must be three integers in 0..255, got {rgb!r}")
    r, g, b = rgb
    return r | (g << 8) | (b << 16) | (0xFF << 24)


@wp.kernel
def _camera_world_xform(
    body_q: wp.array(dtype=wp.transform),
    body_index: int,
    mount_xform: wp.transform,
    out_xform: wp.array(dtype=wp.transform),
):
    out_xform[0] = wp.transform_multiply(body_q[body_index], mount_xform)


class WarpCameraSensor(Component):
    """Ray-traced camera sensor backed by Newton's ``SensorCamera`` (``warp`` or ``optix``).

    Renders live scene geometry from ``model`` into ``uint8`` ``(height, width, 3)`` Red Green
    Blue (RGB) frames on a host stage at ``rate`` hertz, writing each frame to the ``camera``
    :class:`~nexus_uav.Image` signal. Runs on both CPU and CUDA without ``ovrtx`` or ``ovstage``.

    Args:
        model: Finalized Newton model whose ``body_label`` lists vehicle rigid bodies.
        path: Universal Scene Description (USD) path of the camera prim.
        stage: Optional open ``Usd.Stage`` used to read authored camera intrinsics and mount pose.
        seed: Unused sensor seed kept for ``from_usd`` parity with other sensors.
        width: Image width in pixels; must be positive.
        height: Image height in pixels; must be positive.
        rate: Frame rate in hertz on simulation time; ``0`` emits every tick.
        backend: Newton ``SensorCamera`` backend, ``"warp"`` (CPU or CUDA) or ``"optix"``
            (requires ``newton[optix]``).
        clear_color: Background sky Red Green Blue (RGB) color as three integers in ``0..255``.

    Raises:
        ValueError: ``model`` is ``None``, ``width`` or ``height`` isn't positive, ``rate`` is
            invalid, ``backend`` isn't ``"warp"`` or ``"optix"``, ``clear_color`` isn't a valid
            RGB triple, or ``model`` has no rigid body matching the parent of ``path``.
    """

    KIND = "cameras"
    requires: tuple[str, ...] = ()

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the Warp camera sensor from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, stage=ctx.stage, seed=ctx.seed, **attrs)

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        stage: Any = None,
        seed: int = 0,
        width: int = 1280,
        height: int = 720,
        rate: float = 24.0,
        backend: Literal["warp", "optix"] = "warp",
        clear_color: tuple[int, int, int] = _DEFAULT_SKY_RGB,
    ):
        from newton.sensors import SensorCamera

        if model is None:
            raise ValueError(f"{path}: WarpCameraSensor requires a finalized Newton model")
        self.path = str(path)
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError(f"{self.path}: width and height must be positive, got {self.width}x{self.height}")
        self.rate = due_rule.checked_rate(rate, self.path)
        if not math.isfinite(self.rate):
            raise ValueError(f"{self.path}: rate must be finite, got {rate!r}")
        if backend not in _BACKENDS:
            raise ValueError(f"{self.path}: backend must be one of {_BACKENDS}, got {backend!r}")
        packed_clear = _pack_rgba_u32(clear_color)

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
        self.name = self.path.rsplit("/", 1)[-1].lower()
        self.out = Signal("camera", Image)

        self._local = None
        self._focal_mm = 12.0
        self._h_aperture_mm = 36.0
        self._v_aperture_mm: float | None = None
        self._mount_xform = wp.transform_identity()
        if stage is not None:
            prim = stage.GetPrimAtPath(self.path)
            if prim:
                from pxr import UsdGeom

                self._local = UsdGeom.Xformable(prim).GetLocalTransformation()
                trans = self._local.ExtractTranslation()
                quat = self._local.ExtractRotationQuat()
                imag = quat.GetImaginary()
                self._mount_xform = wp.transform(
                    wp.vec3(float(trans[0]), float(trans[1]), float(trans[2])),
                    wp.quat(float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())),
                )
                if prim.IsA(UsdGeom.Camera):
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

        self._renderer = SensorCamera(
            model,
            backend=backend,
            default_clear_data=SensorCamera.ClearData(clear_color=packed_clear),
        )
        self._renderer.create_default_light()
        v_ap = (
            self._v_aperture_mm if self._v_aperture_mm is not None else (self._h_aperture_mm * self.height / self.width)
        )
        self._rays = SensorCamera.compute_camera_rays_pinhole(
            self.width,
            self.height,
            focal_length=self._focal_mm,
            horizontal_aperture=self._h_aperture_mm,
            vertical_aperture=v_ap,
            device=model.device,
        )
        self._color = self._renderer.allocate_image_color(1, self.width, self.height)
        self._cam_xform = wp.zeros(1, dtype=wp.transformf, device=model.device)
        self._start: int | None = None
        self._taken = 0
        logger.info(
            f"WarpCameraSensor({backend}): {self.path} @{self.rate:.0f}Hz -> sensors/{self.name} (body[{self.body}])"
        )

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset rate-decimation counters when environment 0 resets."""
        ids = as_env_ids(env_ids, device="cpu")
        if ids is None or 0 in ids.numpy().tolist():
            self._start = None
            self._taken = 0

    def _sync_bvh(self, state: Any) -> None:
        """Build or refit Newton's shape bounding volume hierarchy for ``state`` before tracing."""
        if getattr(self.model, "shape_count", 0) <= 0:
            return
        bvh_attr = "optix_shapes" if self.backend == "optix" else "bvh_shapes"
        if getattr(self.model, bvh_attr, None) is None:
            self.model.bvh_build_shapes(state, backend=self.backend)
        else:
            self.model.bvh_refit_shapes(state, backend=self.backend)

    def due(self, now_ns: int) -> bool:
        """Return whether a frame is due at ``now_ns`` nanoseconds and advance the sample count."""
        elapsed = 0 if self._start is None else now_ns - self._start
        if not due_rule.is_due(elapsed, self._taken, self.rate):
            return False
        if self._start is None:
            self._start = now_ns
        self._taken += 1
        return True

    def render_frame(self, state: Any) -> np.ndarray:
        """Render the current ``state`` and return a ``(height, width, 3)`` ``uint8`` RGB frame."""
        self._sync_bvh(state)
        wp.launch(
            _camera_world_xform,
            dim=1,
            inputs=[state.body_q, self.body, self._mount_xform],
            outputs=[self._cam_xform],
            device=self.model.device,
        )
        self._renderer.update(state, self._cam_xform, self._rays, color_image=self._color)
        rgba = self._color.numpy().view(np.uint8).reshape(1, self.height, self.width, 4)
        return rgba[0, :, :, :3].copy()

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
            "defer_frustum": False,
        }
        if self._local is not None:
            loc, q = self._local, self._local.ExtractRotationQuat()
            meta["local_translation"] = list(loc.ExtractTranslation())
            meta["local_quat_xyzw"] = [*q.GetImaginary(), q.GetReal()]
            meta["local_mat3_rows"] = [[loc[i][j] for j in range(3)] for i in range(3)]
        return meta

    def stages(self) -> list[Stage]:
        """Return one host stage rendering frames to the ``camera`` signal."""
        return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=(self.out,))]

    def sample(self, state: Any, t: Any) -> None:
        """Render and write an :class:`~nexus_uav.Image` when ``t`` is a due tick."""
        if self.due(int(t.time_ns)):
            self.out.write(Image(float(t.sim_time), self.render_frame(state)))


__all__ = ["WarpCameraSensor"]
