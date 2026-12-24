"""Serial bridge peer public exports: the pure-Python serial bridge and its in-process test fake.

:class:`SerialBridge` forwards bytes bidirectionally between one wired serial line and connected Transmission
Control Protocol (TCP) clients using only the Python standard library. :class:`SerialBridgeFake` stands in for
:class:`SerialBridge` during tests without opening sockets or pseudo-terminals. Exports resolve lazily per
Python Enhancement Proposal (PEP) 562.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SerialBridge": ("nexus_uav._src.peers.serial_bridge.runner", "SerialBridge"),
    "SerialBridgeFake": ("nexus_uav._src.peers.serial_bridge.fake", "SerialBridgeFake"),
}
__all__ = ["SerialBridge", "SerialBridgeFake"]

if TYPE_CHECKING:
    from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake
    from nexus_uav._src.peers.serial_bridge.runner import SerialBridge


def __getattr__(name: str) -> Any:
    """Resolve exported serial bridge peer classes lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    """Return the curated public names exported by ``nexus_uav.serial_bridge``."""
    return __all__
