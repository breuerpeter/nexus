"""App container peer public exports: the container runner and its in-process test fake.

:class:`AppContainerPeer` runs an app container on host networking beside sibling peers and receives
their discovered ports as environment variables. :class:`AppContainerFake` stands in for
:class:`AppContainerPeer` during tests without Docker or wall-clock pacing. Exports resolve lazily per
Python Enhancement Proposal (PEP) 562.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AppContainerFake": ("nexus_uav._src.peers.app_container.fake", "AppContainerFake"),
    "AppContainerPeer": ("nexus_uav._src.peers.app_container.runner", "AppContainerPeer"),
}
__all__ = ["AppContainerFake", "AppContainerPeer"]

if TYPE_CHECKING:
    from nexus_uav._src.peers.app_container.fake import AppContainerFake
    from nexus_uav._src.peers.app_container.runner import AppContainerPeer


def __getattr__(name: str) -> Any:
    """Resolve exported app container peer classes lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    return __all__
