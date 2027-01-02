---
description: "API reference for nexus_uav.app_container: AppContainerPeer, the generic app container peer, and AppContainerFake, its in-process test stand-in."
---

# App container

`nexus_uav.app_container` holds the generic app container peer and its in-process test fake.
`AppContainerPeer` runs an app container on host networking after components connect and fault
proxies bind, so live sibling endpoints reach the container as `NEXUS_PORTS_JSON`,
`NEXUS_PORT_<name>`, and `NEXUS_HOST_<name>` environment variables. It keeps wall-clock time with
`clock = "free"` and requires `--rtf 1`. `AppContainerFake` fills the same peer contract in-process
without Docker or wall-clock pacing.

Attach `AppContainerPeer` explicitly through `Sim(..., peers=[...])` or a catalog preset:

```python
import nexus_uav as nx
from nexus_uav.app_container import AppContainerFake, AppContainerPeer
from nexus_uav.px4 import Px4Fake

with nx.Sim(
    "quad",
    scene="empty",
    preset="sitl",
    rtf=1.0,
    peers=[AppContainerPeer(image="ghcr.io/example/app:latest", command=("python", "-m", "app"))],
) as sim:
    sim.start()

# In tests, pass AppContainerFake directly:
with nx.Sim(
    "quad",
    scene="empty",
    preset="sitl",
    peers=[Px4Fake(), AppContainerFake(image="ghcr.io/example/app:latest", command=("python", "-m", "app"))],
) as sim:
    sim.start()
```

::: nexus_uav.app_container.AppContainerPeer
::: nexus_uav.app_container.AppContainerFake
