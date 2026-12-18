# Pluggable render backends and Kit retirement

Status: accepted.
Rollout: planned across Waves 0 through 2. Not on `main` yet.

## Context

Maintaining the Omniverse Kit container peer carries bespoke bridge code, a heavy runtime image, and recurring breaks across Isaac Sim releases. Headless protocol tests need synthetic video without a GPU. RL needs fast low-memory batched rendering, while photorealistic testing needs physically based lighting, 3D Gaussian splats, and multi-return LiDAR.

## Decision

Retire the Omniverse Kit render peer and isolate all rendering behind one `RenderBackend` protocol with zero-copy DLPack device tensors:

- `StubRenderBackend` inside `nexus-core`: pure-CPU synthetic test-pattern and wall-clock frames for protocol and streaming tests on standard CPU runners.
- `nexus-render-optix`: wraps Newton's ray-traced camera sensor and `warp-optix` ray casting for high-throughput multi-environment RL color, depth, and geometric LiDAR.
- `nexus-render-ovrtx`: wraps `ovnewton` stage binding and `ovrtx` for photorealistic electro-optical cameras, thermal imaging, 3D Gaussian splats, and physical multi-return LiDAR.

All three backends read the same Universal Scene Description (USD) camera and LiDAR schemas and emit the same structured sensor outputs.

## Consequences

- Deleting Kit removes its container peer, custom render link, and their ongoing maintenance burden.
- Protocol, camera-control, and video-pipeline tests no longer need a GPU or shader cache.
- Upstream NVIDIA rendering changes stay confined to single-module adapters rather than leaking into sensors or core loops.
