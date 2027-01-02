"""The Rerun recording stack and Newton scene-geometry extraction.

Lazy re-exports, per Python Enhancement Proposal (PEP) 562, keep ``rerun`` out of processes that
only import :mod:`.scene` or inspect the package without starting a Rerun recording.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_LAZY = {
    "APP_ID": "nexus_uav._src.logging.rerun_logging",
    "GRPC_PORT": "nexus_uav._src.logging.rerun_logging",
    "RECORDING_ID": "nexus_uav._src.logging.rerun_logging",
    "SERVER_URI": "nexus_uav._src.logging.rerun_logging",
    "RerunRecordingSink": "nexus_uav._src.logging.rerun_logging",
    "ScopedLogger": "nexus_uav._src.logging.rerun_logging",
    "attach_log_handler": "nexus_uav._src.logging.rerun_logging",
    "build_rerun_sink": "nexus_uav._src.logging.rerun_logging",
    "recording_path": "nexus_uav._src.logging.rerun_logging",
    "require_rerun": "nexus_uav._src.logging.rerun_logging",
    "scene_only_blueprint": "nexus_uav._src.logging.rerun_logging",
    "write_scalar_series_rrd": "nexus_uav._src.logging.rerun_logging",
    "SceneMesh": "nexus_uav._src.logging.scene",
    "ShapeBatch": "nexus_uav._src.logging.scene",
    "extract_scene": "nexus_uav._src.logging.scene",
}

__all__ = [
    "APP_ID",
    "GRPC_PORT",
    "RECORDING_ID",
    "SERVER_URI",
    "RerunRecordingSink",
    "SceneMesh",
    "ScopedLogger",
    "ShapeBatch",
    "attach_log_handler",
    "build_rerun_sink",
    "extract_scene",
    "recording_path",
    "require_rerun",
    "scene_only_blueprint",
    "write_scalar_series_rrd",
]

if TYPE_CHECKING:
    from .rerun_logging import (
        APP_ID,
        GRPC_PORT,
        RECORDING_ID,
        SERVER_URI,
        RerunRecordingSink,
        ScopedLogger,
        attach_log_handler,
        build_rerun_sink,
        recording_path,
        require_rerun,
        scene_only_blueprint,
        write_scalar_series_rrd,
    )
    from .scene import SceneMesh, ShapeBatch, extract_scene


def __getattr__(name: str):
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(importlib.import_module(module), name)
