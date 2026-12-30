---
description: "API reference for nexus_uav.serial_bridge: SerialBridge, the pure-Python TCP-to-serial bridge peer, and SerialBridgeFake, its in-process test stand-in."
---

# Serial bridge

`nexus_uav.serial_bridge` holds the pure-Python serial bridge peer and its in-process test fake.
`SerialBridge` forwards bytes bidirectionally between one wired serial line and connected Transmission
Control Protocol (TCP) clients using only the Python standard library. It requires no external binary
and no wall-clock pacing, using `clock = "on_request"`. `SerialBridgeFake` implements the same peer
contract in-process without opening sockets or pseudo-terminals.

Attach `SerialBridge` explicitly through `Sim(..., peers=[...])` or a catalog preset and bind its
serial line to the active autopilot peer:

```python
import nexus_uav as nx
from nexus_uav.px4 import Px4Fake
from nexus_uav.serial_bridge import SerialBridge, SerialBridgeFake

with nx.Sim(
    "quad",
    scene="empty",
    preset="sitl",
    peers=[SerialBridge(port=5890, port_name="controller", autopilot="px4_sitl")],
) as sim:
    sim.start()

# In tests, pass SerialBridgeFake directly:
with nx.Sim(
    "quad",
    scene="empty",
    preset="sitl",
    peers=[Px4Fake(), SerialBridgeFake(port=5890, port_name="controller", autopilot="px4_sitl")],
) as sim:
    sim.start()
```

::: nexus_uav.serial_bridge.SerialBridge
::: nexus_uav.serial_bridge.SerialBridgeFake
