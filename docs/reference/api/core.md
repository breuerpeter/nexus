---
description: "API reference for the signal value types a component reads or writes: the tick's time, the estimate, the setpoints and each shipped sensor's sample."
---

# Signal types

```python
from nexus_uav import SimTime, PoseTwist, PositionGoal, Waypoints, ReferenceTrajectory
from nexus_uav import ImuSample, MagSample, BaroSample, GpsSample, Image, LidarScan, PointCloud
```

A [signal](../../design/concepts.md#signal) carries one of these types between components, and a
component's stage declares its signals with them: `Signal("estimate", PoseTwist, shape=(1,))` for a
single vehicle or `shape=(num_envs,)` for a batched run. A Warp struct lives on the device, and a host
stage reads it as one instance of its type, `read().accel`, when `num_envs == 1` or `read(env=k)` selects
one environment, or as a list of instances when `num_envs > 1`. The controls a controller writes are a
plain device row of `wp.float32`, one per actuator, so they have no type here.

::: nexus_uav.SimTime
::: nexus_uav.PoseTwist
::: nexus_uav.PositionGoal
::: nexus_uav.Waypoints
::: nexus_uav.ReferenceTrajectory
::: nexus_uav.ImuSample
::: nexus_uav.MagSample
::: nexus_uav.BaroSample
::: nexus_uav.GpsSample
::: nexus_uav.Image
::: nexus_uav.LidarScan
::: nexus_uav.PointCloud
