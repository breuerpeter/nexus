"""The nexus core: the component contract, the loop, the signal types, the clock and the registry.

Core runs on Warp: its schema declares the device signals' types as Warp structs. It imports no physics
backend, so ``newton`` stays out of it. The transform between the world frame and the
North East Down (NED) and Forward Right Down (FRD) frames lives in ``nexus_uav._src.transform``.
"""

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
