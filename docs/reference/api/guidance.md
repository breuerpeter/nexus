---
description: "API reference for guidance, the role that turns a mission into a controller's setpoint: MissionGuidance and TrackingGuidance, which a flight constructs and holds."
---

# Guidance

**Guidance** is the outer loop of the control cascade: each tick it turns a mission into the setpoint
the controller tracks. It's a component of the loop, for a controller that takes setpoints, and its
stage runs after the [estimator's](estimator.md) and before the controller's, so a setpoint applies on
the tick that computes it. It reads the vehicle's position from the estimate. A guidance holds no
controller and no stop. Its stage writes a changed setpoint to the `setpoint`
[signal](../../design/execution.md#signals), which the controller reads, and the loop checks before any
stage runs that the controller reads the type the guidance writes. When the mission is over, the stage
marks the tick done, and the loop ends the run. PX4 takes none, because its own navigator sequences
its missions.

A flight constructs its guidance from the parameters of the guidance, hands it to the loop, and keeps
the object. It sets the mission on it before the run and reads its telemetry after. `Sim` gives no
role an accessor of its own. The classes are **internal**: an example imports them from
`nexus_uav._src.guidance`, not from the top-level package.

```python
guidance = MissionGuidance(reached_m=0.3, final_hold_s=2.0)
guidance.set_mission([(3.0, 0.0, 2.0), (3.0, 3.0, 2.5)])
with nx.Sim("quad", scene="empty", components=[estimator, guidance, controller]) as sim:
    sim.run()
```

The guidance logs its waypoint markers at `sim/guidance/<name>/waypoints/wp_<i>` and a tracked
reference at `sim/guidance/<name>/reference`. `<name>` is the guidance's instance name: the name of
the prim that declares it, or the name of its class for one a flight builds itself, such as
`MissionGuidance`.

::: nexus_uav._src.guidance.mission.MissionGuidance
::: nexus_uav._src.guidance.tracking.TrackingGuidance
