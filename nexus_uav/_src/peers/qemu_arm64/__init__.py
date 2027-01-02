"""Generic ARM64 Quick Emulator (QEMU) companion peer: boot Yocto or Linux guest images over a serial link.

:mod:`.runner` launches ``qemu-system-aarch64`` on the public :class:`~nexus_uav.sdk.ProcessPeer` contract using
standard Yocto ``qemuboot.conf`` parameters, a throwaway ``snapshot=on`` root filesystem overlay, a Peripheral
Component Interconnect (PCI) serial Universal Asynchronous Receiver-Transmitter (UART) wired to the flight
controller peer, configurable Transmission Control Protocol (TCP) host port forwards, and a Secure Shell (SSH)
readiness probe. :mod:`.fake` provides :class:`QemuArm64Fake`, an in-process stand-in with UART loopback on the
same peer contract for fast CPU tests without launching QEMU.
"""

from __future__ import annotations

from .fake import QemuArm64Fake
from .runner import (
    BOOT_TIMEOUT,
    DEFAULT_MEM,
    DEFAULT_SMP,
    EMULATOR,
    FETCH_TIMEOUT,
    LINE,
    NAME,
    RESERVED_PORT_NAMES,
    SSH_PORT,
    PortForward,
    QemuArm64Peer,
    cache_dir,
    check_pin,
    command,
    forwards,
    image,
    knobs,
    parse_forwards,
    prepare,
)

__all__ = [
    "BOOT_TIMEOUT",
    "DEFAULT_MEM",
    "DEFAULT_SMP",
    "EMULATOR",
    "FETCH_TIMEOUT",
    "LINE",
    "NAME",
    "RESERVED_PORT_NAMES",
    "SSH_PORT",
    "PortForward",
    "QemuArm64Fake",
    "QemuArm64Peer",
    "cache_dir",
    "check_pin",
    "command",
    "forwards",
    "image",
    "knobs",
    "parse_forwards",
    "prepare",
]
