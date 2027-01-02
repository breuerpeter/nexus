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

Attach `OusterUdpPeer` explicitly through `Sim(..., peers=[...])` or a catalog preset, naming the
physical `NexusLidarAPI` and optional `NexusImuAPI` prims on the vehicle. `OusterUdpPeer` reads physical
lidar identity, `nexus:prodLine` and `nexus:prodSn`, from the bound `NexusLidarAPI` prim unless
overridden on `OusterUdpPeer`:

```python
import nexus_uav as nx
from nexus_uav.ouster_udp import OusterUdpFake, OusterUdpPeer
from nexus_uav.px4 import Px4Fake

registry = nx.Registry({"NexusLidarAPI": nx.WarpLidarSensor})
with nx.Sim(
    "my_lidar_quad",
    scene="empty",
    preset="sitl",
    registry=registry,
    peers=[OusterUdpPeer(lidar="Lidar", imu="Imu", lidar_port=7502, imu_port=7503, http_port=7580)],
) as sim:
    sim.start()

# In tests, pass OusterUdpFake directly:
with nx.Sim(
    "my_lidar_quad",
    scene="empty",
    preset="sitl",
    registry=registry,
    peers=[Px4Fake(), OusterUdpFake(lidar="Lidar", imu="Imu")],
) as sim:
    sim.start()
```

::: nexus_uav.ouster_udp.OusterUdpPeer
::: nexus_uav.ouster_udp.OusterUdpFake
