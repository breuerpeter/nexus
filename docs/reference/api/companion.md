---
description: "API reference for nexus_uav.companion: Companion, the host MAVLink router and camera peer, and CompanionFake, its in-process test stand-in."
---

# Companion

`nexus_uav.companion` holds the host companion peer and its in-process test fake. `Companion` bridges the
autopilot serial link to Ground Control Station (GCS) clients and streams wired cameras over Real Time Streaming
Protocol (RTSP). It also answers MAVLink camera protocol and `PARAM_EXT` requests and exposes Extensible Markup
Language (XML) definitions and captures over Hypertext Transfer Protocol (HTTP). `CompanionFake` implements the
same peer contract in-process without external binaries.

```python
import nexus_uav as nx
from nexus_uav.companion import Companion, CompanionFake

registry = nx.Registry({"NexusCompanionAPI": CompanionFake})
```

::: nexus_uav.companion.Companion
::: nexus_uav.companion.CompanionFake
