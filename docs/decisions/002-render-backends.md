# Render adapters and Kit retirement

Status: accepted.
Rollout: Kit retirement, in-process `ovrtx` rendering for color, depth, thermal, and single-return LiDAR, CPU `TestCameraSensor`, the optional `optix` extra `newton[optix]`, `WarpCameraSensor`, `WarpLidarSensor`, `OptixCameraSensor`, and `OptixLidarSensor` are live on `main`. 3D Gaussian splats and physical multi-return RTX LiDAR remain planned.

## Context

Originally, maintaining the Omniverse Kit container carried bespoke bridge code, a heavy runtime image, and recurring breaks across Isaac Sim releases. Headless protocol tests need synthetic video without a GPU. RL needs fast low-memory batched rendering, while photorealistic testing needs physically based lighting, 3D Gaussian splats, and multi-return LiDAR. At that point only one real renderer, `ovrtx`, existed, so inventing a shared renderer protocol up front would only have copied its shape.

## Decision

Retire the Omniverse Kit renderer and keep rendering modular through the existing `Component` contract and focused adapters, extracting a shared protocol only if two or more real adapters share needs beyond `Component`:

- **CPU test camera:** `TestCameraSensor`, a stand-in `Component` in the sensor role that generates synthetic frames for protocol and streaming tests on standard CPU runners.
- **Photorealistic RTX adapter:** in-process `ovnewton`, `ovstage`, and `ovrtx` under `nexus-uav[rtx]` for color, depth, thermal imaging, and LiDAR today, with 3D Gaussian splats and physical multi-return LiDAR planned. Restoring manual pose sync stays a contingency if `ovnewton` blocks an upgrade.
- **Fast batched ray-casting adapters:** `WarpCameraSensor` and `WarpLidarSensor` over Newton's `SensorCamera` with `backend` set to `"warp"` or `"optix"`, paired with `optix = ["newton[optix]"]` subclasses `OptixCameraSensor` and `OptixLidarSensor` for high-throughput multi-environment RL and geometric LiDAR.

All camera and LiDAR implementations read the same Universal Scene Description (USD) schemas and emit structured sensor signals.

## Consequences

- Deleting Kit removes its container process, custom bridge, and maintenance burden.
- Protocol, camera-control, and video-pipeline tests run on CPU without a GPU or shader cache.
- Keeping adapters on `Component` avoids premature abstraction while isolating NVIDIA rendering changes to focused modules.
