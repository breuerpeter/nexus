"""Companion peer public exports: host companion and ARM64 QEMU peers plus in-process test fakes.

:class:`Companion` runs the host MAVLink router, Real Time Streaming Protocol (RTSP) server, MAVLink camera
advertiser, and Hypertext Transfer Protocol (HTTP) definition and capture server. :class:`CompanionFake` stands
in for :class:`Companion` during tests without external binaries. :class:`QemuArm64Peer` boots a generic ARM64
Quick Emulator (QEMU) guest wired to the flight controller over a serial link, and :class:`QemuArm64Fake`
provides an in-process test stand-in with Universal Asynchronous Receiver-Transmitter (UART) loopback. Exports
resolve lazily per Python Enhancement Proposal (PEP) 562 so importing :class:`CompanionFake`,
:class:`QemuArm64Peer`, or :class:`QemuArm64Fake` works without the ``nexus-uav[companion]`` extra.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Companion": ("nexus_uav._src.peers.companion.runner", "Companion"),
    "CompanionFake": ("nexus_uav._src.peers.companion.fake", "CompanionFake"),
    "QemuArm64Fake": ("nexus_uav._src.peers.qemu_arm64.fake", "QemuArm64Fake"),
    "QemuArm64Peer": ("nexus_uav._src.peers.qemu_arm64.runner", "QemuArm64Peer"),
}
__all__ = ["Companion", "CompanionFake", "QemuArm64Fake", "QemuArm64Peer"]

if TYPE_CHECKING:
    from nexus_uav._src.peers.companion.fake import CompanionFake
    from nexus_uav._src.peers.companion.runner import Companion
    from nexus_uav._src.peers.qemu_arm64.fake import QemuArm64Fake
    from nexus_uav._src.peers.qemu_arm64.runner import QemuArm64Peer


def __getattr__(name: str) -> Any:
    """Resolve exported companion peer classes lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    """Return the curated public names exported by ``nexus_uav.companion``."""
    return __all__
