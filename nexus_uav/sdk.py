"""Public peer and artifact Software Development Kit (SDK) for external nexus packages.

External projects build custom peers, fetch content-addressed artifacts, resolve multi-artifact pin files,
claim machine-wide instances, inject link faults, discover recording sinks, and inspect run receipts using
only ``nexus_uav`` and ``nexus_uav.sdk``, with zero imports from ``nexus_uav._src``.

Every export resolves lazily per Python Enhancement Proposal (PEP) 562, keeping ``import nexus_uav.sdk``
import-light and free of Docker, Amazon Web Services (AWS), physics, rendering, and recording dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ContainerPeer": ("nexus_uav._src.peers.containers", "ContainerPeer"),
    "InstanceClaim": ("nexus_uav._src.peers.instance", "InstanceClaim"),
    "LinkFaultRelay": ("nexus_uav._src.peers.relay", "LinkFaultRelay"),
    "NexusPlugin": ("nexus_uav._src.core.plugins", "NexusPlugin"),
    "Peer": ("nexus_uav._src.peers", "Peer"),
    "PeerPin": ("nexus_uav._src.peers.pins", "PeerPin"),
    "ProcessPeer": ("nexus_uav._src.peers.process", "ProcessPeer"),
    "RecordingSink": ("nexus_uav._src.core.sink", "RecordingSink"),
    "RunError": ("nexus_uav._src.core.errors", "RunError"),
    "SerialLink": ("nexus_uav._src.peers.serial", "SerialLink"),
    "TestedConfig": ("nexus_uav._src.config.receipt", "TestedConfig"),
    "cache_root": ("nexus_uav._src.core.cache_root", "cache_root"),
    "claim_instance": ("nexus_uav._src.peers.instance", "claim_instance"),
    "ensure_image": ("nexus_uav._src.peers.containers", "ensure_image"),
    "fetch_artifact": ("nexus_uav._src.assets.resolver", "fetch"),
    "list_sinks": ("nexus_uav._src.core.sink", "list_sinks"),
    "port_free": ("nexus_uav._src.peers.instance", "port_free"),
    "register_sink": ("nexus_uav._src.core.sink", "register_sink"),
    "resolve_pin": ("nexus_uav._src.peers.pins", "resolve"),
    "resolve_sink": ("nexus_uav._src.core.sink", "resolve_sink"),
}

__all__ = [
    "ContainerPeer",
    "InstanceClaim",
    "LinkFaultRelay",
    "NexusPlugin",
    "Peer",
    "PeerPin",
    "ProcessPeer",
    "RecordingSink",
    "RunError",
    "SerialLink",
    "TestedConfig",
    "cache_root",
    "claim_instance",
    "ensure_image",
    "fetch_artifact",
    "list_sinks",
    "port_free",
    "register_sink",
    "resolve_pin",
    "resolve_sink",
]

if TYPE_CHECKING:
    from nexus_uav._src.assets.resolver import fetch as fetch_artifact
    from nexus_uav._src.config.receipt import TestedConfig
    from nexus_uav._src.core.cache_root import cache_root
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.plugins import NexusPlugin
    from nexus_uav._src.core.sink import RecordingSink, list_sinks, register_sink, resolve_sink
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers.containers import ContainerPeer, ensure_image
    from nexus_uav._src.peers.instance import InstanceClaim, claim_instance, port_free
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.pins import resolve as resolve_pin
    from nexus_uav._src.peers.process import ProcessPeer
    from nexus_uav._src.peers.relay import LinkFaultRelay
    from nexus_uav._src.peers.serial import SerialLink


def __getattr__(name: str):
    try:
        module, attr = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    return getattr(importlib.import_module(module), attr)


def __dir__():
    return __all__
