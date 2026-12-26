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

Author `NexusAppContainerAPI` on a `Scope` prim in a vehicle's Universal Scene Description (USD) file:

```usda
def Scope "AppContainer" (
    prepend apiSchemas = ["NexusAppContainerAPI"]
)
{
    string nexus:image = "ghcr.io/example/app:latest"
    string[] nexus:command = ["python", "-m", "app"]
}
```

Swap in `AppContainerFake` through a registry in tests:

```python
import nexus_uav as nx
from nexus_uav.app_container import AppContainerFake

registry = nx.Registry({"NexusAppContainerAPI": AppContainerFake})
```

::: nexus_uav.app_container.AppContainerPeer
::: nexus_uav.app_container.AppContainerFake
