---
description: "API reference for the component contract, the stage and signal types it speaks, the registry that maps a declaration to its class, and the peer contract."
---

# Components, registry, and peers

```python
from nexus_uav import BuildContext, Component, Stage, Tick, Signal, Registry, register, Peer
```

One contract serves every [role](../../design/concepts.md#role): a component subclasses `Component`,
states its per-tick work as a list of `Stage`, each declaring the `Signal`s it reads and writes, and
overrides the lifecycle members it has. The loop runs each stage over the shared `Tick`. A
[registry](../../design/concepts.md#registry) maps each schema a vehicle applies to the class that
builds it, and a [peer](../../design/concepts.md#peer) is a process the run starts and stops on the
`Peer` contract. [Bringing your own component](../../guide/your-own-component.md) walks through all four.

::: nexus_uav.BuildContext
::: nexus_uav.Component
::: nexus_uav.Stage
::: nexus_uav.Tick
::: nexus_uav.Signal
::: nexus_uav.Registry
::: nexus_uav.register
::: nexus_uav.Peer
::: nexus_uav.ContainerPeer
::: nexus_uav.ensure_image

## Test camera sensor

Map `NexusCameraAPI` to `TestCameraSensor` in a `Registry` to generate deterministic synthetic
frames on CPU without an `ovrtx` render stage, a GPU, or Rerun.

::: nexus_uav.TestCameraSensor

## Warp camera sensor

Map `NexusCameraAPI` to `WarpCameraSensor` or `OptixCameraSensor` in a `Registry` to ray-trace live
Newton scene geometry on CPU or CUDA without `ovrtx` or Rerun. Multi-environment runs emit batched
CUDA-graph-safe device buffers.

::: nexus_uav.WarpCameraSensor
::: nexus_uav.OptixCameraSensor

## Warp lidar sensor

Map `NexusLidarAPI` to `WarpLidarSensor` or `OptixLidarSensor` in a `Registry` to ray-trace
spinning multi-beam lidar point clouds on CPU or CUDA via Newton's `SensorCamera` without an
`ovrtx` render stage.

::: nexus_uav.WarpLidarSensor
::: nexus_uav.OptixLidarSensor

## Batched rotor propulsion

`RotorPropulsion` composes the ESC, motor, and propeller Warp kernels over `(num_envs, num_rotors)` tensors for both direct batched stepping and ring execution.

::: nexus_uav.RotorPropulsion
