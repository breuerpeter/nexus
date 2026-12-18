# Workspace package split

Status: accepted.
Rollout: planned for Wave 2. Not on `main` yet.

## Context

Shipping the framework as a single `nexus-uav` package couples core physics and scheduling to `pymavlink`, `docker`, `rerun-sdk`, `ulog-rrd`, and example code. Downstream projects that only need headless flight dynamics or Software In The Loop (SITL) pull unrelated dependencies, and coding agents must reason across one monolithic package.

## Decision

Split the core repository into seven workspace packages in one core `uv` workspace plus the root `nexus-uav` metapackage, while keeping `nexus-rl/` outside that workspace as a separate `uv` project with its own lock:

- `nexus-core`: batched `(N,)` component engine, `BuildContext`, generic `NewtonPhysics`, `StubRenderBackend`, `FaultTable`, `Recorder`, and peer SDK with zero heavy optional dependencies.
- `nexus-flight`: aerodynamics, rotors, batteries, avionics, geodetic world, controllers, and open assets depending only on `nexus-core`.
- `nexus-render-optix` and `nexus-render-ovrtx`: optional GPU implementations of `RenderBackend`.
- `nexus-px4`: PX4 SITL runner, Hardware In The Loop (HIL) bridge, Micro XRCE-DDS agent, offboard client, and ULog replay.
- `nexus-companion`: MAVLink router, video streaming, User Datagram Protocol (UDP) sensor peers, and generic app container peer.
- `nexus-rerun`: `RecordingSink` implementation over Rerun SDK and `ulog-rrd`.
- Root `nexus-uav` metapackage: convenience package re-exporting core packages and extras.
- Separate project `nexus-rl/`: standalone `uv` project with its own lock for Isaac Lab training, mounting `nexus-flight` directly so Isaac Lab's `override-dependencies` and `unsafe-best-match` rules never leak into the core workspace lock.

## Consequences

- Separate `pyproject.toml` files declare each package's dependency graph. Both `.importlinter` contracts and isolated per-package CI installation tests enforce dependency isolation beyond the shared workspace virtual environment.
- Keeping `nexus-rl/` on its own lock isolates prerelease Isaac Lab pins from the seven-package core workspace while keeping cross-package refactors in one repository.
- Pinned `ty` checks and focused package docs roll out package by package without blocking the whole tree.
- Downstream consumers install only the packages their workload needs, including headless CPU workflows.
