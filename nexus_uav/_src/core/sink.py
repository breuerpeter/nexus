"""Recording sink contract: how the loop streams histories and sensor frames to an output backend.

The loop depends only on :class:`RecordingSink`, never on Rerun or any concrete recording format.
When a run disables logging and supplies no custom sink, no recording backend imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .schema import Image, PointCloud


@runtime_checkable
class RecordingSink(Protocol):
    """Contract for a simulation recording sink.

    The loop drives a sink through :meth:`on_start` once components connect, :meth:`write_block`
    when the Recorder drains device-signal histories, :meth:`log_frame` when a sensor writes an
    :class:`~nexus_uav.Image` or :class:`~nexus_uav.PointCloud`, and :meth:`on_stop` at teardown
    after the final block flushes. Sinks that render live overlays can also define ``scoped``,
    ``set_time``, and ``log_rtf``.
    """

    def on_start(self, *, settings: Mapping[str, Any] | None = None, sensors: Sequence[Mapping[str, Any]] = ()) -> None:
        """Initialize recording metadata once components connect.

        Args:
            settings: Effective run configuration mapping, or ``None``.
            sensors: Static sensor descriptors such as camera intrinsics and body mounts.
        """
        ...

    def write_block(self, histories: Mapping[str, Any], start: int, stop: int | None = None) -> None:
        """Write rows ``[start, stop)`` of the Recorder's ``histories`` (``None`` writes to end)."""
        ...

    def log_frame(self, path: str, frame: Image | PointCloud, *, metadata: Mapping[str, Any] | None = None) -> None:
        """Record one :class:`~nexus_uav.Image` or :class:`~nexus_uav.PointCloud` at ``path``."""
        ...

    def on_stop(self, *, stats: Mapping[str, Any] | None = None, sim_time: float | None = None) -> None:
        """Finish and close the recording after the final history block flushes."""
        ...

    def artifacts(self) -> dict[str, Any]:
        """Return artifact paths produced by this sink, such as ``{"rrd": path}``."""
        ...


__all__ = ["RecordingSink"]
