"""Companion peer public exports: the host companion runner and its in-process test fake.

:class:`Companion` runs the host MAVLink router, Real Time Streaming Protocol (RTSP) server, MAVLink camera
advertiser, and Hypertext Transfer Protocol (HTTP) definition and capture server. :class:`CompanionFake` stands
in for :class:`Companion` during tests without external binaries. Exports resolve lazily per Python Enhancement
Proposal (PEP) 562 so importing :class:`CompanionFake` works without the ``nexus-uav[companion]`` extra.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Companion": ("nexus_uav._src.peers.companion.runner", "Companion"),
    "CompanionFake": ("nexus_uav._src.peers.companion.fake", "CompanionFake"),
}
__all__ = ["Companion", "CompanionFake"]

if TYPE_CHECKING:
    from nexus_uav._src.peers.companion.fake import CompanionFake
    from nexus_uav._src.peers.companion.runner import Companion


def __getattr__(name: str) -> Any:
    """Resolve exported companion peer classes lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    """Return the curated public names exported by ``nexus_uav.companion``."""
    return __all__
