"""Ouster User Datagram Protocol (UDP) peer public exports: the runner and its in-process test fake.

:class:`OusterUdpPeer` streams Ouster OS1 Firmware 3.x lidar and Inertial Measurement Unit (IMU)
UDP packets and serves sensor metadata and runtime configuration over Hypertext Transfer Protocol
(HTTP) and optional legacy Transmission Control Protocol (TCP). :class:`OusterUdpFake` stands in for
:class:`OusterUdpPeer` during tests without binding sockets. Exports resolve lazily per Python
Enhancement Proposal (PEP) 562.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "OusterUdpFake": ("nexus_uav._src.peers.ouster_udp.fake", "OusterUdpFake"),
    "OusterUdpPeer": ("nexus_uav._src.peers.ouster_udp.runner", "OusterUdpPeer"),
}
__all__ = ["OusterUdpFake", "OusterUdpPeer"]

if TYPE_CHECKING:
    from nexus_uav._src.peers.ouster_udp.fake import OusterUdpFake
    from nexus_uav._src.peers.ouster_udp.runner import OusterUdpPeer


def __getattr__(name: str) -> Any:
    """Resolve exported Ouster UDP peer classes lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    return __all__
