---
description: "API reference for nexus_uav.px4: OffboardClient, the client a script opens on PX4's offboard link, the mission plan types it uploads, and replay, which flies PX4 on a real flight's ULog."
---

# PX4

`nexus_uav.px4` holds PX4's own names: what a script that commands PX4 imports. `OffboardClient` is the
host end of the offboard link of PX4 Software In The Loop (SITL). The run owns that link's address
and names it in its port map, [`sim.ports`](simulation.md), so the script connects the client
itself once the sim has started. PX4 pushes offboard traffic to User Datagram Protocol (UDP) port
`14540 + instance`, which the run's fault proxy binds, and `sim.ports["offboard"]` publishes the
proxied client port after `sim.start()`. `OffboardClient.connect(sim, timeout=None)` listens on that
proxied port and waits for PX4's heartbeat. PX4 runs on the sim's clock, so the wait steps the sim,
and `timeout` counts sim seconds, defaulting to `sim.wait_timeout`. When no heartbeat comes, it raises
[`RunError`](simulation.md), which names the port, and so does any wait once the run has lost PX4.

```python
import nexus_uav as nx
from nexus_uav.px4 import OffboardClient

with nx.Sim("astro_max_base", scene="empty", preset="sitl") as sim:
    sim.start()
    with OffboardClient.connect(sim, 10.0) as op:  # binds sim.ports["offboard"]["port"] (proxied from 14540 + instance)
        op.takeoff(2.0)
        sim.wait_until(op.at_target, sim_timeout=60.0)
```

A run against the fake PX4 lists no offboard link, so `sim.ports["offboard"]` raises and names the
fake. The mission plan types describe what `upload_mission` hands PX4:

```python
from nexus_uav.px4 import MissionItem, Plan, read_plan
```

::: nexus_uav.px4.OffboardClient
::: nexus_uav.px4.StatusText
::: nexus_uav.px4.CommandAck
::: nexus_uav.px4.CommandError
::: nexus_uav.px4.Plan
::: nexus_uav.px4.MissionItem
::: nexus_uav.px4.read_plan
::: nexus_uav.px4.geofence_polygon
::: nexus_uav.px4.geofence_circle
::: nexus_uav.px4.rally_point

`Px4MavlinkController`, `Px4Sitl`, `XrceAgent`, and `Px4Fake` compose PX4 runs explicitly on Pure Plant
vehicles via `Sim(..., preset="sitl")` or `Sim(..., components=[...], peers=[...])`.

::: nexus_uav.px4.Px4MavlinkController
::: nexus_uav.px4.Px4Sitl
::: nexus_uav.px4.XrceAgent
::: nexus_uav.px4.Px4Fake

`px4_command` runs PX4 shell applets such as `listener`, `param`, `commander`, `perf`, `uorb`, and
`ver` against a running `Px4Sitl` daemon on either backend.

::: nexus_uav.px4.px4_command

`replay` flies PX4 on the inputs a real flight's ULog holds, see [Replaying a flight](../../guide/replaying-a-flight.md).

::: nexus_uav.px4.replay
