"""Flight stack simulation with Newton.

Built on Newton, Warp and OpenUSD, nexus lets you develop drone subsystems and test them as part of the full flight
stack.
"""

from typing import TYPE_CHECKING

from nexus_uav._src.usd import register_plugins as _register_plugins

# The one eager step: OpenUSD builds its schema registry once, on first use, and a plugin registered
# after that never shows in it, so the schema plugins register here, before a caller can open a stage.
_register_plugins()

# Lazy re-exports, per Python Enhancement Proposal (PEP) 562. `import nexus_uav` stays import-light:
# the physics stack imports `newton` and `warp` at module load, which takes seconds, and the
# command-line tool parses its arguments before the run needs either. Each public name resolves on
# first attribute access instead, so `from nexus_uav import Sim` and `nexus_uav.Sim` stay the same
# for callers, and that holds for every name.
_LAZY_EXPORTS = {
    # The run: its one entry, open-loop batched rollouts, the argument parser and artifacts helper.
    "Sim": "nexus_uav._src.api",
    "RolloutState": "nexus_uav._src.api",
    "RolloutResult": "nexus_uav._src.api",
    "rollout_open_loop": "nexus_uav._src.api",
    "sim_argparser": "nexus_uav._src.api",
    "save_run_artifacts": "nexus_uav._src.api",
    # The error a run raises when it has no verdict: it never started, or it lost a peer.
    "RunError": "nexus_uav._src.core.errors",
    # Configuration: the vehicle, layer, scene, and preset catalog, and the launch config.
    "Catalog": "nexus_uav._src.config",
    "LaunchConfig": "nexus_uav._src.config",
    "LayerSpec": "nexus_uav._src.config",
    "PresetSpec": "nexus_uav._src.config",
    # Plugin discovery contract for downstream packages.
    "NexusPlugin": "nexus_uav._src.core.plugins",
    # The component contract and the types its stages speak.
    "BuildContext": "nexus_uav._src.core.context",
    "Component": "nexus_uav._src.core.interfaces",
    "Stage": "nexus_uav._src.core.interfaces",
    "Tick": "nexus_uav._src.core.interfaces",
    "Signal": "nexus_uav._src.core.signals",
    # The registry, a value a run takes, and its registration call.
    "Registry": "nexus_uav._src.core.registry",
    "register": "nexus_uav._src.core.registry",
    # The peer contract, the container peer a project's container peer subclasses, and the image a peer
    # builds from a folder.
    "Peer": "nexus_uav._src.peers",
    "ContainerPeer": "nexus_uav._src.peers.containers",
    "ensure_image": "nexus_uav._src.peers.containers",
    # Recording sink contract and the built-in Rerun sink.
    "RecordingSink": "nexus_uav._src.core.sink",
    "RerunRecordingSink": "nexus_uav._src.logging",
    # CPU synthetic camera stand-in and Newton SensorCamera ray-traced adapters in the sensor role.
    "TestCameraSensor": "nexus_uav._src.vehicle.sensors.test_camera",
    "OptixCameraSensor": "nexus_uav._src.vehicle.sensors.warp_camera",
    "OptixLidarSensor": "nexus_uav._src.vehicle.sensors.warp_lidar",
    "WarpCameraSensor": "nexus_uav._src.vehicle.sensors.warp_camera",
    "WarpLidarSensor": "nexus_uav._src.vehicle.sensors.warp_lidar",
    # Unified batched multirotor propulsion (ESC + motor + propeller).
    "RotorPropulsion": "nexus_uav._src.vehicle.propulsion",
    # The signal value types a component reads or writes: the tick's time, the estimate, the setpoints
    # and each shipped sensor's sample.
    "SimTime": "nexus_uav._src.core.schema",
    "PoseTwist": "nexus_uav._src.core.schema",
    "PositionGoal": "nexus_uav._src.core.schema",
    "Waypoints": "nexus_uav._src.core.schema",
    "ReferenceTrajectory": "nexus_uav._src.core.schema",
    "ImuSample": "nexus_uav._src.core.schema",
    "MagSample": "nexus_uav._src.core.schema",
    "BaroSample": "nexus_uav._src.core.schema",
    "GpsSample": "nexus_uav._src.core.schema",
    "Image": "nexus_uav._src.core.schema",
    "LidarScan": "nexus_uav._src.core.schema",
    "PointCloud": "nexus_uav._src.core.schema",
    # The framework logger. Examples report results through it, with no bare prints: always the
    # console on stderr, plus the recording's Logs pane, at sim/logs/<module>, when a RerunRecordingSink is active,
    # through the teed handler.
    "logger": "nexus_uav._src.core",
}

# Literal mirror of _LAZY_EXPORTS keys, kept sorted: ruff PLE0605 wants a list/tuple literal.
__all__ = [
    "BaroSample",
    "BuildContext",
    "Catalog",
    "Component",
    "ContainerPeer",
    "GpsSample",
    "Image",
    "ImuSample",
    "LaunchConfig",
    "LayerSpec",
    "LidarScan",
    "MagSample",
    "NexusPlugin",
    "OptixCameraSensor",
    "OptixLidarSensor",
    "Peer",
    "PointCloud",
    "PoseTwist",
    "PositionGoal",
    "PresetSpec",
    "RecordingSink",
    "ReferenceTrajectory",
    "Registry",
    "RerunRecordingSink",
    "RolloutResult",
    "RolloutState",
    "RotorPropulsion",
    "RunError",
    "Signal",
    "Sim",
    "SimTime",
    "Stage",
    "TestCameraSensor",
    "Tick",
    "WarpCameraSensor",
    "WarpLidarSensor",
    "Waypoints",
    "ensure_image",
    "logger",
    "register",
    "rollout_open_loop",
    "save_run_artifacts",
    "sim_argparser",
]

# Static mirror of _LAZY_EXPORTS for type checkers and griffe/mkdocstrings: the API-reference
# build resolves `::: nexus_uav.<Name>` through these aliases. Parsed but never executed at
# runtime, because TYPE_CHECKING is False, so the preceding import-light PEP 562 behavior stays.
if TYPE_CHECKING:
    from nexus_uav._src.api import (
        RolloutResult,
        RolloutState,
        Sim,
        rollout_open_loop,
        save_run_artifacts,
        sim_argparser,
    )
    from nexus_uav._src.config import Catalog, LaunchConfig, LayerSpec, PresetSpec
    from nexus_uav._src.core import logger
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.interfaces import Component, Stage, Tick
    from nexus_uav._src.core.plugins import NexusPlugin
    from nexus_uav._src.core.registry import Registry, register
    from nexus_uav._src.core.schema import (
        BaroSample,
        GpsSample,
        Image,
        ImuSample,
        LidarScan,
        MagSample,
        PointCloud,
        PoseTwist,
        PositionGoal,
        ReferenceTrajectory,
        SimTime,
        Waypoints,
    )
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.core.sink import RecordingSink
    from nexus_uav._src.logging import RerunRecordingSink
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers.containers import ContainerPeer, ensure_image
    from nexus_uav._src.vehicle.propulsion import RotorPropulsion
    from nexus_uav._src.vehicle.sensors.test_camera import TestCameraSensor
    from nexus_uav._src.vehicle.sensors.warp_camera import OptixCameraSensor, WarpCameraSensor
    from nexus_uav._src.vehicle.sensors.warp_lidar import OptixLidarSensor, WarpLidarSensor


def __getattr__(name: str):
    try:
        module = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    return getattr(importlib.import_module(module), name)


def __dir__():
    return __all__
