"""Pure-CPU synthetic camera stand-in in the sensor role for ``NexusCameraAPI``.

Generates deterministic Red Green Blue (RGB) test-pattern frames on CPU, needing no render stage,
GPU, CUDA context, or Rerun installation. Map ``NexusCameraAPI`` to :class:`TestCameraSensor` in a
:class:`~nexus_uav.Registry` to run protocol, streaming, and recording-sink tests on CPU runners.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import Image
from nexus_uav._src.core.signals import Signal

from . import rate as due_rule
from .declared import resolve_enclosing_body

# Eight vertical color bars (white, yellow, cyan, green, magenta, red, blue, black).
_COLOR_BARS = np.array(
    ((235, 235, 235), (235, 235, 16), (16, 235, 235), (16, 235, 16),
     (235, 16, 235), (235, 16, 16), (16, 16, 235), (16, 16, 16)),
    dtype=np.uint8,
)  # fmt: skip


def _parent_path(path: str) -> str:
    """Return the parent prim path for ``path`` without requiring OpenUSD."""
    parent = path.rsplit("/", 1)[0] if "/" in path else ""
    return parent or ("/" if path.startswith("/") else "")


class TestCameraSensor(Component):
    """CPU synthetic camera stand-in in the sensor role matching ``NexusCameraAPI``.

    Produces deterministic ``uint8`` ``(height, width, 3)`` Red Green Blue (RGB) frames on a
    host stage at ``rate`` hertz, writing each frame to the ``camera`` :class:`~nexus_uav.Image`
    signal. Requires no ``ovrtx`` render stage, GPU, or Rerun backend.

    Args:
        model: Newton model whose ``body_label`` lists vehicle rigid bodies, or ``None`` for
            standalone unit use.
        path: Universal Scene Description (USD) path of the camera prim.
        seed: Deterministic seed controlling the color-bar shift and marker tint.
        width: Image width in pixels; must be positive.
        height: Image height in pixels; must be positive.
        rate: Frame rate in hertz on simulation time; ``0`` emits every tick.

    Raises:
        ValueError: ``width`` or ``height`` isn't positive, ``rate`` is negative or not a number,
            or ``model`` has no rigid body matching the parent of ``path``.
    """

    __test__ = False
    KIND = "cameras"
    requires: tuple[str, ...] = ()

    role = "sensor"

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the CPU test camera from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(ctx.model, ctx.prim_path, seed=ctx.seed, **attrs)

    def __init__(
        self, model: Any, path: str, *, seed: int = 0, width: int = 1280, height: int = 720, rate: float = 24.0
    ):
        self.path = str(path)
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError(f"{self.path}: width and height must be positive, got {self.width}x{self.height}")
        self.rate = due_rule.checked_rate(rate, self.path)
        self.body: int | None = None
        if model is not None:
            bodies = [str(label) for label in model.body_label]
            body_path, matched = resolve_enclosing_body(self.path, bodies)
            if body_path is None or not matched:
                parent = _parent_path(self.path)
                raise ValueError(
                    f"{self.path}: the prim's parent {parent} isn't a rigid body of the vehicle; "
                    "put the sensor prim under the body it rides"
                )
            self.body = matched[0]
        self.model = model
        self.seed = int(seed)
        self.name = self.path.rsplit("/", 1)[-1].lower()
        self.out = Signal("camera", Image)
        self._focal_mm, self._h_aperture_mm, self._v_aperture_mm = 12.0, 36.0, None
        self._start: int | None = None
        self._taken = 0
        rng = np.random.default_rng(self.seed)
        bars = np.roll(_COLOR_BARS, int(rng.integers(0, len(_COLOR_BARS))), axis=0) if self.seed else _COLOR_BARS
        cols = (np.arange(self.width, dtype=np.int64) * len(_COLOR_BARS)) // self.width
        self._base = np.broadcast_to(bars[cols], (self.height, self.width, 3)).copy()
        self._seed_rgb = rng.integers(32, 224, size=3, dtype=np.uint8)
        logger.info(f"TestCameraSensor: {self.path} @{self.rate:.0f}Hz -> sensors/{self.name}")

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive test camera parameters for ``TestedConfig`` receipts."""
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "rate": self.rate,
            "seed": self.seed,
        }

    def due(self, now_ns: int) -> bool:
        """Return whether a frame is due at ``now_ns`` nanoseconds and advance the sample count."""
        elapsed = 0 if self._start is None else now_ns - self._start
        if not due_rule.is_due(elapsed, self._taken, self.rate):
            return False
        if self._start is None:
            self._start = now_ns
        self._taken += 1
        return True

    def render_frame(self, time_ns: int) -> np.ndarray:
        """Return a deterministic ``(height, width, 3)`` ``uint8`` RGB frame for ``time_ns``."""
        frame = self._base.copy()
        bar_h = max(1, self.height // 16)
        row = (int(time_ns) // 1_000_000) % self.height
        us = int(time_ns) // 1_000
        r0, g0, b0 = (int(c) for c in self._seed_rgb)
        marker = np.array(
            ((r0 + ((us ^ (us >> 24)) & 0xFF)) & 0xFF, (g0 + ((us >> 8) & 0xFF)) & 0xFF, (b0 + ((us >> 16) & 0xFF)) & 0xFF),
            dtype=np.uint8,
        )  # fmt: skip
        end = min(row + bar_h, self.height)
        frame[row:end, :] = marker
        if row + bar_h > self.height:
            frame[: row + bar_h - self.height, :] = marker
        return frame

    def recording_metadata(self) -> dict[str, Any]:
        """Return static pinhole camera metadata for recording sinks."""
        return {
            "kind": self.KIND, "name": self.name, "source": type(self).__name__,
            "width": self.width, "height": self.height, "focal_length_mm": self._focal_mm,
            "h_aperture_mm": self._h_aperture_mm, "v_aperture_mm": self._v_aperture_mm, "defer_frustum": False,
        }  # fmt: skip

    def stages(self) -> list[Stage]:
        """Return one host stage writing synthetic frames to the ``camera`` signal."""
        return [Stage(self.name, "host", lambda tick: self.sample(tick.state, tick.t), writes=(self.out,))]

    def sample(self, state: Any, t: Any) -> None:
        """Write a synthetic :class:`~nexus_uav.Image` when ``t`` is a due tick."""
        del state
        if self.due(time_ns := int(t.time_ns)):
            self.out.write(Image(float(t.sim_time), self.render_frame(time_ns)))


__all__ = ["TestCameraSensor"]
