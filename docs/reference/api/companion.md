---
description: "API reference for nexus_uav.companion: Companion, QemuArm64Peer, and their in-process test stand-ins CompanionFake and QemuArm64Fake."
---

# Companion

`nexus_uav.companion` holds the host companion peer, the generic ARM64 Quick Emulator (QEMU) peer, and their
in-process test fakes. `Companion` bridges the autopilot serial link to Ground Control Station (GCS) clients and
streams wired cameras over Real Time Streaming Protocol (RTSP). It also answers MAVLink camera protocol and
`PARAM_EXT` requests and exposes Extensible Markup Language (XML) definitions and captures over Hypertext Transfer
Protocol (HTTP). `QemuArm64Peer` boots a local Yocto deploy directory or remote `<URL>@<sha256>` `.tar` image under
`qemu-system-aarch64`. It wires Peripheral Component Interconnect (PCI) serial to the flight controller, forwards
configured host Transmission Control Protocol (TCP) ports, and probes Secure Shell (SSH) readiness.
`CompanionFake` and `QemuArm64Fake` fill the same peer contracts in-process without external binaries.

`CompanionFake`, `QemuArm64Peer`, and `QemuArm64Fake` work on a base install without `pymavlink`, while `Companion`
and `QemuArm64Fake(heartbeat=True)` require the `nexus-uav[companion]` extra.

```python
import nexus_uav as nx
from nexus_uav.companion import Companion, CompanionFake, QemuArm64Fake, QemuArm64Peer
from nexus_uav.px4 import Px4Fake

# Live run with an explicit host companion peer wired to PX4 and FpvCam (requires nexus-uav[rtx] for RTX rendering):
with nx.Sim(
    "astro_max_fpv",
    scene="empty",
    preset="sitl",
    rtf=1.0,
    peers=[Companion(autopilot="px4_sitl", cameras=("FpvCam",))],
) as sim:
    sim.start()

# Emulated ARM64 Yocto companion guest wired over PCI serial to PX4:
with nx.Sim(
    "astro_max_base",
    scene="empty",
    preset="sitl",
    rtf=1.0,
    peers=[
        QemuArm64Peer(
            image="/path/to/yocto/deploy",
            autopilot="px4_sitl",
            forwards={"gcs": (5790, 5790, "0.0.0.0")},
        )
    ],
) as sim:
    sim.start()

# Fast CPU-only test runs using in-process fakes and TestCameraSensor (no external binaries or GPU renderer):
with nx.Sim(
    "astro_max_fpv",
    scene="empty",
    device="cpu",
    preset="sitl",
    registry=nx.Registry({"NexusCameraAPI": nx.TestCameraSensor}),
    peers=[Px4Fake(), CompanionFake(autopilot="px4_sitl", cameras=("FpvCam",))],
) as sim:
    sim.start()

with nx.Sim(
    "astro_max_base",
    scene="empty",
    preset="sitl",
    rtf=1.0,
    peers=[Px4Fake(), QemuArm64Fake(autopilot="px4_sitl")],
) as sim:
    sim.start()
```

::: nexus_uav.companion.Companion
::: nexus_uav.companion.CompanionFake
::: nexus_uav.companion.QemuArm64Peer
::: nexus_uav.companion.QemuArm64Fake
