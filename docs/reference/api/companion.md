---
description: "API reference for nexus_uav.companion: Companion, the host MAVLink router and camera peer, and CompanionFake, its in-process test stand-in."
---

# Companion

`nexus_uav.companion` holds the host companion peer and its in-process test fake. `Companion` bridges the
autopilot serial link to Ground Control Station (GCS) clients and streams wired cameras over Real Time Streaming
Protocol (RTSP). It also answers MAVLink camera protocol and `PARAM_EXT` requests and exposes Extensible Markup
Language (XML) definitions and captures over Hypertext Transfer Protocol (HTTP). `CompanionFake` implements the
same peer contract in-process without external binaries.

`CompanionFake` works on a base install without `pymavlink`, while `Companion` requires the
`nexus-uav[companion]` extra.

```python
import nexus_uav as nx
from nexus_uav.companion import Companion, CompanionFake
from nexus_uav.px4 import Px4Fake

# Live run with an explicit companion peer wired to PX4 and FpvCam (requires nexus-uav[rtx] for RTX rendering):
with nx.Sim(
    "astro_max_fpv",
    scene="empty",
    preset="sitl",
    rtf=1.0,
    peers=[Companion(autopilot="px4_sitl", cameras=("FpvCam",))],
) as sim:
    sim.start()

# Fast CPU-only test run using in-process fakes and TestCameraSensor (no external binaries or GPU renderer):
with nx.Sim(
    "astro_max_fpv",
    scene="empty",
    device="cpu",
    preset="sitl",
    registry=nx.Registry({"NexusCameraAPI": nx.TestCameraSensor}),
    peers=[Px4Fake(), CompanionFake(autopilot="px4_sitl", cameras=("FpvCam",))],
) as sim:
    sim.start()
```

::: nexus_uav.companion.Companion
::: nexus_uav.companion.CompanionFake
