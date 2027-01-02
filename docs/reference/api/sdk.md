---
description: "API reference for nexus_uav.sdk: peer base classes, content-addressed artifact fetching, pin resolution, instance claiming, serial and fault relays, recording sinks, run receipts, and typed Universal Scene Description (USD) schema generation."
---

# Peer, schema, and artifact SDK

`nexus_uav.sdk` is the public peer, schema, and artifact Software Development Kit (SDK) for external
packages. Projects build custom peers, generate OpenUSD no-code hardware schemas from typed Python
classes, fetch content-addressed artifacts, and resolve multi-artifact peer pins without importing
`nexus_uav._src`. They also claim machine-wide instances, inject link faults, discover recording sinks,
and inspect run receipts through `nexus_uav` and `nexus_uav.sdk`.

Importing `nexus_uav.sdk` is lazy and loads none of Docker, Amazon Web Services (AWS) clients, Newton,
Warp, Rerun, or PyTorch.

```python
from nexus_uav.sdk import (
    NO_DEFAULT,
    Attr,
    ContainerPeer,
    InstanceClaim,
    LinkFaultRelay,
    NexusPlugin,
    Peer,
    PeerPin,
    ProcessPeer,
    RecordingSink,
    Rel,
    RunError,
    Schema,
    SerialLink,
    TestedConfig,
    cache_root,
    claim_instance,
    ensure_image,
    fetch_artifact,
    generate_schema_files,
    list_sinks,
    port_free,
    register_sink,
    resolve_pin,
    resolve_sink,
    validate_schema_dir,
)
```

::: nexus_uav.sdk.cache_root
::: nexus_uav.sdk.fetch_artifact
::: nexus_uav.sdk.NexusPlugin
::: nexus_uav.sdk.Attr
::: nexus_uav.sdk.NO_DEFAULT
::: nexus_uav.sdk.Rel
::: nexus_uav.sdk.Schema
::: nexus_uav.sdk.generate_schema_files
::: nexus_uav.sdk.validate_schema_dir
::: nexus_uav.sdk.Peer
::: nexus_uav.sdk.PeerPin
::: nexus_uav.sdk.resolve_pin
::: nexus_uav.sdk.ProcessPeer
::: nexus_uav.sdk.ContainerPeer
::: nexus_uav.sdk.ensure_image
::: nexus_uav.sdk.SerialLink
::: nexus_uav.sdk.LinkFaultRelay
::: nexus_uav.sdk.InstanceClaim
::: nexus_uav.sdk.claim_instance
::: nexus_uav.sdk.port_free
::: nexus_uav.sdk.RecordingSink
::: nexus_uav.sdk.list_sinks
::: nexus_uav.sdk.register_sink
::: nexus_uav.sdk.resolve_sink
::: nexus_uav.sdk.TestedConfig
::: nexus_uav.sdk.RunError
