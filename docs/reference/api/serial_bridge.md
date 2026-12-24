---
description: "API reference for nexus_uav.serial_bridge: SerialBridge, the pure-Python TCP-to-serial bridge peer, and SerialBridgeFake, its in-process test stand-in."
---

# Serial bridge

`nexus_uav.serial_bridge` holds the pure-Python serial bridge peer and its in-process test fake.
`SerialBridge` forwards bytes bidirectionally between one wired serial line and connected Transmission
Control Protocol (TCP) clients using only the Python standard library. It requires no external binary
and no wall-clock pacing, using `clock = "on_request"`. `SerialBridgeFake` implements the same peer
contract in-process without opening sockets or pseudo-terminals.

Author `NexusSerialBridgeAPI` on a `Scope` prim in a vehicle's Universal Scene Description (USD) file:

```usda
def Scope "Radio" (
    prepend apiSchemas = ["NexusSerialBridgeAPI"]
)
{
    int nexus:port = 5890
    string nexus:portName = "controller"
    rel nexus:serial:radio = </vehicle/Px4Sitl>
}
```

Swap in `SerialBridgeFake` through a registry in tests:

```python
import nexus_uav as nx
from nexus_uav.serial_bridge import SerialBridgeFake

registry = nx.Registry({"NexusSerialBridgeAPI": SerialBridgeFake})
```

::: nexus_uav.serial_bridge.SerialBridge
::: nexus_uav.serial_bridge.SerialBridgeFake
