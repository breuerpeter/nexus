# Architecture

This document records what holds on `main` today alongside the planned target architecture for nexus.
Day-to-day commands and guardrails live in [AGENTS.md](AGENTS.md), and settled decisions live under `docs/decisions/`.

## Holding today

Read [docs/design/architecture.md](docs/design/architecture.md), [docs/design/concepts.md](docs/design/concepts.md), and [docs/design/execution.md](docs/design/execution.md) for current contracts before editing code on `main`. Note that `docs/design/architecture.md` and `docs/design/execution.md` still describe Kit rendering until Wave 0 retires Kit.

- **Single core package plus separate-lock RL trainer:** the repository ships one `nexus_uav` package from `pyproject.toml`, plus `nexus-rl/` as a separate `uv` project with its own lock so Isaac Lab pins never reach core.
- **Exact `.importlinter` layer stack:** top to bottom, `nexus_uav/_src/cli/`, `nexus_uav/_src/api/`, `nexus_uav/_src/build/`, `nexus_uav/_src/rendering/`, same-level pair `nexus_uav/_src/physics/` and `nexus_uav/_src/guidance/`, `nexus_uav/_src/scene/`, `nexus_uav/_src/vehicle/`, `nexus_uav/_src/recording/`, `nexus_uav/_src/logging/`, `nexus_uav/_src/config/`, `nexus_uav/_src/peers/`, `nexus_uav/_src/assets/`, `nexus_uav/_src/transform.py`, `nexus_uav/_src/core/`, and `nexus_uav/_src/usd/`.
- **Device signal `(1,)` axis and entry points:** every `Component` declares stages, while signal declarations describe any inputs and outputs a component uses. For example, `Propeller` in `nexus_uav/_src/vehicle/forces/propellers.py` runs a device stage with no signal reads or writes. Device signals carry a leading `(1,)` axis today where `shape[0] == 1`, while host signals carry no batch axis. OpenUSD applied API schemas resolve component and peer classes through `nexus.registry` in `nexus_uav/_src/core/registry.py` and `nexus_uav/_src/core/components.py`, while `nexus.catalog` loads `nexus.catalog.yaml` entries in `nexus_uav/_src/config/catalog.py`. `nexus:inputs:<signal>` and `nexus:serial:<line>` wire components and peers.
- **In-process RTX rendering and Rerun logging:** RTX cameras and LiDAR render in-process through `nexus_uav/_src/vehicle/sensors/rtx/stage.py` using `ovrtx` and `ovstage`, while `nexus_uav/_src/peers/kit/` and `nexus_uav/_src/rendering/` retire in Wave 0. `Recorder` buffers device histories and `Logger` writes Rerun blocks.
- **External flight-stack peers:** MAVLink, User Datagram Protocol (UDP), and Micro XRCE-DDS run on `main` today through `Px4Sitl` in `nexus_uav/_src/peers/px4_sitl/runner.py` and `XrceAgent` in `nexus_uav/_src/peers/xrce_agent/runner.py`. The `uORB` sensor-injection fallback and upstream PX4 lockstep patches in [docs/decisions/004-px4-bridge-strategy.md](docs/decisions/004-px4-bridge-strategy.md) stay planned for Wave 3.

## Planned target architecture

This section describes the target architecture across Waves 0 through 3. Items not marked **Today** don't exist on `main` yet. Don't write `BuildContext`, `Component.from_usd`, `RenderBackend`, `RecordingSink`, `FaultTable`, `LinkFaultRelay`, or split workspace imports until their wave lands.

```text
Layer 3: External apps, hardware, Continuous Integration (CI), and session runners
         Today:   MAVLink, UDP, Micro XRCE-DDS (XrceAgent)
         Planned: Real Time Streaming Protocol (RTSP), WebRTC, uORB sensor-injection fallback
    |
Layer 2: External plugin packages (Today: nexus.registry, nexus.catalog; Planned Wave 1: nexus.sinks)
    |
Layer 1 (Planned Wave 2): Seven workspace packages + root nexus-uav metapackage + separate-lock nexus-rl (Today)
         +------------------------------------------------------------------+
         | nexus-flight | nexus-px4 | nexus-companion | nexus-rerun         |
         | nexus-render-optix       | nexus-render-ovrtx                    |
         +------------------------------------------------------------------+
         | nexus-core (Apache-2.0, batched (N,) engine, BuildContext,       |
         |   generic NewtonPhysics, StubRenderBackend, FaultTable, PeerSDK) |
         +------------------------------------------------------------------+
         Separate project (Today, own lock): nexus-rl (Isaac Lab trainer)
    |
Layer 0: Upstream foundations (zero duplication)
         Today:   OpenUSD | Newton + Warp + MuJoCo-Warp | ovstage + ovrtx | Isaac Lab | Rerun SDK + ulog-rrd
         Planned: warp-optix | ovnewton
```

### Planned core invariants

1. **Leading `(N,)` batch axis:** generalize today's `(1,)` device-signal axis so every device `Signal`, `Component`, `Recorder`, and propulsion kernel carries leading axis `N`. One batched implementation serves Software In The Loop (SITL), multi-vehicle worlds, rollouts, and batched RL.
2. **Unified `BuildContext`:** feed `Component.from_usd(ctx, attrs)` from one Universal Scene Description (USD) stage open across every role. Keep `NewtonPhysics` free of vehicle modules and split `TickEngine` from `SessionRunner`.
3. **`RenderBackend` protocol:** isolate cameras, thermal sensors, and LiDAR behind `RenderBackend` with zero-copy DLPack device tensors across pure-CPU `StubRenderBackend`, `nexus-render-optix`, and `nexus-render-ovrtx`.
4. **`RecordingSink` protocol:** decouple the loop and sensors from Rerun so `nexus-rerun` attaches through `nexus.sinks` and headless runs accept `sink=None`.
5. **Six-plane fault rule:** originate physical and link faults in the simulator through `FaultTable` and `LinkFaultRelay` in Wave 1, and originate firmware faults in PX4 through `MAV_CMD_INJECT_FAILURE`. Neither side translates the other side's faults.

### Adopt, wrap, own posture

| Capability | Upstream foundation | Posture | Status | Rationale |
|---|---|---|---|---|
| Plugin discovery | `nexus.registry` and `nexus.catalog` | **Own** | Today and Wave 1 | Today: `nexus.registry` resolves component and peer classes in `nexus_uav/_src/core/registry.py` and `nexus_uav/_src/core/components.py`, while `nexus.catalog` loads `nexus.catalog.yaml` in `nexus_uav/_src/config/catalog.py`. Planned: `nexus.sinks` in Wave 1 |
| Rigid-body, contact, and flex physics | Newton, `MuJoCo`-Warp, and Warp | **Adopt** | Today and Wave 0 | Today: Newton `SolverMuJoCo`, `SolverSemiImplicit`, and `SolverFeatherstone`. Planned: `use_mujoco_cpu=True` on CPU in Wave 0 |
| Physics-to-renderer stage sync | `ovnewton` and `ovstage` | **Adopt** | Wave 1 | Replace custom pose-sync kernels behind `nexus-render-ovrtx` |
| Photorealistic color, depth, thermal, and LiDAR | `ovrtx` and `ovstage` | **Wrap** | Today and Waves 1 through 2 | Today: in-process `ovstage` and `ovrtx` color, depth, thermal, and LiDAR via `nexus_uav/_src/vehicle/sensors/rtx/stage.py`. Planned: `RenderBackend` in Wave 1 and 3D Gaussian splats in `nexus-render-ovrtx` in Wave 2 |
| Fast batched color, depth, and ray casting | Newton camera sensors and `warp-optix` | **Wrap** | Wave 2 | Second `RenderBackend` for high-throughput RL and geometric LiDAR |
| Multi-env RL training harness | Isaac Lab | **Adopt** | Today and Wave 2 | Today: separate-lock `nexus-rl/` where `GoToEnv` in `nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py` already registers a batched rotor callback with Newton. Planned: unified `nexus-flight` component-engine callback integration in Wave 2 |
| Aerial dynamics, avionics, flight stacks, companion parity, faults, and replay | None upstream | **Own** | Today and Waves 1 through 3 | Today: core vehicle stack, `Px4Sitl` in `nexus_uav/_src/peers/px4_sitl/runner.py`, and `XrceAgent` in `nexus_uav/_src/peers/xrce_agent/runner.py`. Planned: `FaultTable` and `LinkFaultRelay` in Wave 1, `nexus-companion` and split packages in Wave 2, and PX4 bridge and companion feature tracks in Wave 3 |

## Target non-goals and boundaries

- Never rebuild physics solvers, USD stage synchronization, or ray tracers that Layer 0 already offers.
- Never add Omniverse Kit, streamed globe clients, or private downstream vendor references in this repository.
- Keep core protocols free of transport, container, renderer, and ML libraries. Today `pymavlink`, `docker`, and `rerun-sdk` remain dependencies in `pyproject.toml` and become optional or plugin-scoped in the Wave 2 workspace split, while `ovrtx` and `torch` stay optional extras and GPLv3 `evo` stays out of runtime packages.

## Migration waves

Migration proceeds in four incremental waves while keeping `main` green:

- **Wave 0, unblock:** retire Omniverse Kit, enable `use_mujoco_cpu=True` on CPU, adopt newer Newton, `ovrtx`, and Isaac Lab releases, and land lean agent docs with mechanical drift checks.
- **Wave 1, core contracts:** introduce `RenderBackend` with `StubRenderBackend`, `RecordingSink` with `nexus.sinks`, `FaultTable`, and `LinkFaultRelay`, unify `BuildContext` and generic `NewtonPhysics`, lift the `shape[0] == 1` batch limit, and publish `nexus_core.sdk`.
- **Wave 2, workspace and CI:** split into the seven-package core `uv` workspace including `nexus-companion`, plus root `nexus-uav` metapackage and separate-lock `nexus-rl/` project with independent dependency graphs. Add pinned `ty` type checks and a label-free path-scoped three-tier `ci-gate`.
- **Wave 3, post-split feature tracks:** land upstream PX4 `SimulatorMavlink` patches, the `uORB` sensor-injection fallback over existing `XrceAgent`, native host `Px4Sitl` debugging, and full `nexus-companion` wire-parity and video streaming peers.
