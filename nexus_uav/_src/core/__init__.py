"""The nexus core: the component contract, the loop, the signal types, the clock and the registry.

Core runs on Warp: its schema declares the device signals' types as Warp structs. It imports no physics
backend, so ``newton`` stays out of it. The transform between the world frame and the
North East Down (NED) and Forward Right Down (FRD) frames lives in ``nexus_uav._src.transform``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "BuildContext": ("nexus_uav._src.core.context", "BuildContext"),
    "Clock": ("nexus_uav._src.core.clock", "Clock"),
    "Component": ("nexus_uav._src.core.interfaces", "Component"),
    "Loop": ("nexus_uav._src.core.loop", "Loop"),
    "PositionGoal": ("nexus_uav._src.core.schema", "PositionGoal"),
    "ReferenceTrajectory": ("nexus_uav._src.core.schema", "ReferenceTrajectory"),
    "Registry": ("nexus_uav._src.core.registry", "Registry"),
    "SeedTree": ("nexus_uav._src.core.seedtree", "SeedTree"),
    "SessionRunner": ("nexus_uav._src.core.loop", "SessionRunner"),
    "Setpoint": ("nexus_uav._src.core.schema", "Setpoint"),
    "SimTime": ("nexus_uav._src.core.schema", "SimTime"),
    "TickEngine": ("nexus_uav._src.core.engine", "TickEngine"),
    "Waypoints": ("nexus_uav._src.core.schema", "Waypoints"),
    "deep_merge": ("nexus_uav._src.core.config", "deep_merge"),
    "interfaces": ("nexus_uav._src.core.interfaces", None),
    "logger": ("nexus_uav._src.core.logging", "logger"),
    "register": ("nexus_uav._src.core.registry", "register"),
}

__all__ = [
    "BuildContext",
    "Clock",
    "Component",
    "Loop",
    "PositionGoal",
    "ReferenceTrajectory",
    "Registry",
    "SeedTree",
    "SessionRunner",
    "Setpoint",
    "SimTime",
    "TickEngine",
    "Waypoints",
    "deep_merge",
    "interfaces",
    "logger",
    "register",
]

if TYPE_CHECKING:
    from . import interfaces
    from .clock import Clock
    from .config import deep_merge
    from .context import BuildContext
    from .engine import TickEngine
    from .interfaces import Component
    from .logging import logger
    from .loop import Loop, SessionRunner
    from .registry import Registry, register
    from .schema import (
        PositionGoal,
        ReferenceTrajectory,
        Setpoint,
        SimTime,
        Waypoints,
    )
    from .seedtree import SeedTree


def __getattr__(name: str):
    try:
        module_name, attr = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    module = importlib.import_module(module_name)
    return module if attr is None else getattr(module, attr)


def __dir__():
    return __all__
