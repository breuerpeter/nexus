"""Pure-Python serial bridge peer: a non-forwarding bridge between one serial line and TCP clients."""

from __future__ import annotations

from .fake import SerialBridgeFake
from .runner import DEFAULT_PORT, DEFAULT_PORT_NAME, HOST, NAME, RESERVED_PORT_NAMES, SerialBridge

__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_PORT_NAME",
    "HOST",
    "NAME",
    "RESERVED_PORT_NAMES",
    "SerialBridge",
    "SerialBridgeFake",
]
