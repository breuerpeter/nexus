# Render adapters and Kit retirement

Status: accepted.
Rollout: Kit retirement, in-process `ovrtx` rendering, the CPU `TestCameraSensor` stand-in, the optional `optix` extra, `OptixCameraSensor`, `OptixLidarSensor`, `WarpLidarSensor`, and `N`-environment batched CUDA-graph-safe `WarpCameraSensor` landed.

## Context

Maintaining the Omniverse Kit container carried bespoke bridge code, a heavy runtime image, and recurring breaks across Isaac Sim releases. Headless protocol tests need synthetic video without a GPU. RL needs fast low-memory batched rendering, while photorealistic testing needs physically based lighting, 3D Gaussian splats, and multi-return LiDAR. Only one real renderer, `ovrtx`, exists today, so inventing a shared renderer protocol up front would only copy its shape.

## Decision

Retire the Omniverse Kit renderer and keep rendering modular through the existing `Component` contract and focused adapters, extracting a shared protocol only once two real adapters exist and show what they share:

- **CPU test camera:** `TestCameraSensor`, a stand-in `Component` in the sensor role that generates synthetic frames for protocol and streaming tests on standard CPU runners.
- **Photorealistic RTX adapter:** in-process `ovnewton`, `ovstage`, and `ovrtx` for color, depth, thermal imaging, 3D Gaussian splats, and physical multi-return LiDAR. Restoring manual pose sync stays a future contingency if `ovnewton` blocks an upgrade.
- **Fast batched ray-casting adapter:** one adapter around Newton's `SensorCamera`, where `OptiX` via `warp-optix~=0.3.2` is its `backend` argument, `"warp"` or `"optix"`, for high-throughput multi-environment RL and geometric LiDAR.

All camera and LiDAR implementations read the same Universal Scene Description (USD) schemas and emit structured sensor signals.

## Consequences

- Deleting Kit removes its container process, custom bridge, and maintenance burden.
- Protocol, camera-control, and video-pipeline tests run on CPU without a GPU or shader cache.
- Deferring a shared renderer protocol until two real adapters exist avoids speculative abstraction while keeping NVIDIA rendering changes confined to focused adapters.
