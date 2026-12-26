---
description: "API reference for nexus_uav.ouster_udp: OusterUdpPeer, the pure-Python Ouster OS1 User Datagram Protocol (UDP) streaming peer, and OusterUdpFake, its in-process test stand-in."
---

# Ouster lidar peer

`nexus_uav.ouster_udp` holds the pure-Python Ouster OS1 User Datagram Protocol (UDP) streaming peer
and its in-process test fake. `OusterUdpPeer` consumes wired `lidar` and optional Inertial
Measurement Unit (IMU) `imu` signals. It packs Firmware 3.x `RNG19_RFL8_SIG16_NIR16` lidar packets
and 48-byte `LEGACY` IMU packets using only the Python standard library and `NumPy`. It also serves
sensor metadata and staged or active transport reconfiguration over Hypertext Transfer Protocol
(HTTP) and optional legacy Transmission Control Protocol (TCP). The peer runs with
`clock = "on_request"`, so it needs no wall-clock pacing. It publishes `ouster_http`,
`ouster_lidar`, `ouster_imu`, and optional `ouster_tcp` in `sim.ports`, and supports link fault
injection on `ouster_lidar` and `ouster_imu`. `OusterUdpFake` implements the same peer contract
in-process without binding sockets.

The default registry maps `NexusLidarAPI` to `RtxLidarSensor`, which leaves `PointCloud.scan` as
`None`. Map `NexusLidarAPI` to `WarpLidarSensor` or `OptixLidarSensor` through a `Registry` when
wiring a lidar into `OusterUdpPeer`:

```python
import nexus_uav as nx

registry = nx.Registry({"NexusLidarAPI": nx.WarpLidarSensor})
```

Author `NexusOusterUdpAPI` on a `Scope` prim in a vehicle's Universal Scene Description (USD) file:

```usda
def Scope "OusterUdp" (
    prepend apiSchemas = ["NexusOusterUdpAPI"]
)
{
    string nexus:udpDest = "127.0.0.1"
    int nexus:lidarPort = 7502
    int nexus:imuPort = 7503
    int nexus:httpPort = 7580
    int nexus:tcpPort = 7501
    rel nexus:inputs:lidar = </vehicle/body/Lidar>
    rel nexus:inputs:imu = </vehicle/body/Imu>
}
```

Swap in `OusterUdpFake` through a registry in tests:

```python
import nexus_uav as nx
from nexus_uav.ouster_udp import OusterUdpFake

registry = nx.Registry({"NexusLidarAPI": nx.WarpLidarSensor, "NexusOusterUdpAPI": OusterUdpFake})
```

::: nexus_uav.ouster_udp.OusterUdpPeer
::: nexus_uav.ouster_udp.OusterUdpFake
