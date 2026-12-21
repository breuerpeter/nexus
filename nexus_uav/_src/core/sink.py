"""Recording sink contract and ``nexus.sinks`` entry-point discovery.

The loop depends only on :class:`RecordingSink`, never on Rerun or any concrete recording format.
When a run turns off logging and supplies no custom sink, no recording backend imports. External
packages register custom recording sinks through the ``nexus.sinks`` entry-point group, and scripts
can register sinks in process via :func:`register_sink`.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from functools import cache
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .schema import Image, PointCloud

SINK_ENTRY_POINT_GROUP = "nexus.sinks"
SinkTarget = type | str | EntryPoint

_SINKS_LOCK = threading.Lock()
_CUSTOM_SINKS: dict[str, type | str] = {}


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


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"sink name must be a non-empty string, got {name!r}")
    return name.strip()


def _is_dotted_ident(text: str) -> bool:
    return bool(text) and all(part.isidentifier() for part in text.split("."))


def _check_target(target: type | str) -> None:
    if isinstance(target, type):
        return
    if isinstance(target, str):
        mod, sep, attr = target.partition(":")
        if sep and _is_dotted_ident(mod) and _is_dotted_ident(attr):
            return
        raise ValueError(f"sink import path must look like 'module:Class', got {target!r}")
    raise TypeError(f"sink target must be a class or 'module:Class' string, got {type(target).__name__}")


@cache
def _entry_point_sinks() -> dict[str, EntryPoint]:
    """Installed ``nexus.sinks`` entry points, read lazily on first lookup."""
    table: dict[str, EntryPoint] = {}
    for entry in entry_points(group=SINK_ENTRY_POINT_GROUP):
        existing = table.get(entry.name)
        if existing is not None and existing.value != entry.value:
            raise ValueError(
                f"duplicate {SINK_ENTRY_POINT_GROUP!r} entry point {entry.name!r}: "
                f"{existing.value!r} and {entry.value!r}"
            )
        table[entry.name] = entry
    return table


def list_sinks() -> list[str]:
    """Return sorted names of installed and registered recording sinks without importing their backends."""
    installed = _entry_point_sinks()
    with _SINKS_LOCK:
        names = set(installed) | set(_CUSTOM_SINKS)
    return sorted(names)


def register_sink(name: str, target: type | str) -> None:
    """Register recording sink ``target`` (a class or ``module:Class`` import path) under ``name``.

    Args:
        name: Non-empty sink name.
        target: A recording sink class or ``module:Class`` import string.

    Raises:
        ValueError: ``name`` is blank or ``target`` isn't a valid ``module:Class`` import string.
        TypeError: ``target`` is neither a class nor a string.
    """
    clean = _normalize_name(name)
    _check_target(target)
    with _SINKS_LOCK:
        _CUSTOM_SINKS[clean] = target


def resolve_sink(name: str) -> type:
    """Resolve and load recording sink ``name`` from :func:`register_sink` or ``nexus.sinks``.

    Args:
        name: Registered sink name, such as ``"rerun"``.

    Returns:
        The recording sink class.

    Raises:
        KeyError: No sink claims ``name``.
        TypeError: The registered target didn't resolve to a class.
    """
    if not isinstance(name, str) or not name.strip():
        raise KeyError(f"unknown recording sink {name!r}")
    clean = name.strip()
    with _SINKS_LOCK:
        target: SinkTarget | None = _CUSTOM_SINKS.get(clean)
    if target is None:
        target = _entry_point_sinks().get(clean)
    if target is None:
        known = ", ".join(list_sinks()) or "none"
        raise KeyError(f"unknown recording sink {name!r}; registered sinks: {known}")
    if isinstance(target, str):
        target = EntryPoint(name=clean, value=target, group=SINK_ENTRY_POINT_GROUP)
    loaded = target.load() if isinstance(target, EntryPoint) else target
    if not isinstance(loaded, type):
        raise TypeError(f"recording sink {clean!r} resolved to {loaded!r}, expected a class")
    return loaded


__all__ = ["SINK_ENTRY_POINT_GROUP", "RecordingSink", "list_sinks", "register_sink", "resolve_sink"]
