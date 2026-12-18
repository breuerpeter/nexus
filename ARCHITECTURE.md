# Architecture

This document records what holds on `main` today alongside the planned target architecture for nexus.
Day-to-day commands and guardrails live in [AGENTS.md](AGENTS.md), and settled decisions live under [`docs/decisions/`](docs/decisions/).

## Holding today

Read [docs/design/architecture.md](docs/design/architecture.md), [docs/design/concepts.md](docs/design/concepts.md), and [docs/design/execution.md](docs/design/execution.md) for current contracts before editing `main`. One caveat applies today: [docs/design/architecture.md](docs/design/architecture.md) diagrams controller before physics, whereas [`stages.py`](nexus_uav/_src/core/stages.py) and [`loop.py`](nexus_uav/_src/core/loop.py) run physics before controllers on steady ticks. At sim time zero, startup computes tick-one controls for attached controllers while unattached booting peers wait until lockstep attaches.

- **Single core package plus separate-lock RL trainer:** this repository ships one `nexus_uav` package from [`pyproject.toml`](pyproject.toml), plus separate-lock [`nexus-rl/`](nexus-rl/) on Isaac Lab 3.0.0 GA so Isaac Lab pins never reach core.
- **Exact [`.importlinter`](.importlinter) layer stack:** top to bottom under [`nexus_uav/_src/`](nexus_uav/_src/), [`cli/`](nexus_uav/_src/cli/), [`api/`](nexus_uav/_src/api/), [`build/`](nexus_uav/_src/build/), same-level [`physics/`](nexus_uav/_src/physics/) and [`guidance/`](nexus_uav/_src/guidance/), [`scene/`](nexus_uav/_src/scene/), [`vehicle/`](nexus_uav/_src/vehicle/), [`recording/`](nexus_uav/_src/recording/), [`logging/`](nexus_uav/_src/logging/), [`config/`](nexus_uav/_src/config/), [`peers/`](nexus_uav/_src/peers/), [`assets/`](nexus_uav/_src/assets/), [`transform.py`](nexus_uav/_src/transform.py), [`core/`](nexus_uav/_src/core/), and [`usd/`](nexus_uav/_src/usd/).
- **Components, `NewtonPhysics`, and entry points:** every `Component` declares stages, while signal declarations describe any inputs and outputs it uses. For example, [`propellers.py`](nexus_uav/_src/vehicle/forces/propellers.py) runs a device stage with no signals. [`NewtonPhysics`](nexus_uav/_src/physics/physics.py) runs today on `SolverMuJoCo`, `SolverSemiImplicit`, and `SolverFeatherstone`, using native float64 `MuJoCo`-C via `use_mujoco_cpu=True` on CPU and float32 `mujoco-warp` with optional Warp 1.20 deterministic execution on CUDA, while still importing [`rotors.py`](nexus_uav/_src/vehicle/rotors.py) until Wave 1 decouples it. Device signals carry leading `(1,)` where `shape[0] == 1`, while host signals carry no batch axis. `nexus.registry` resolves schemas in [`registry.py`](nexus_uav/_src/core/registry.py) and [`components.py`](nexus_uav/_src/core/components.py), and `nexus.catalog` loads `nexus.catalog.yaml` in [`catalog.py`](nexus_uav/_src/config/catalog.py). `nexus:inputs:<signal>` and `nexus:serial:<line>` wire components and peers.
- **In-process RTX rendering and Rerun logging:** RTX cameras and LiDAR render in-process through [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) via `ovnewton`, `ovstage`, and `ovrtx`, syncing poses on the device with `ovnewton.StageBinding.update_to_ovstage`, with Kit and `rendering/` retired. `Recorder` buffers device histories and `Logger` writes Rerun blocks.
- **External flight-stack peers:** MAVLink, User Datagram Protocol (UDP), and Micro XRCE-DDS run on `main` today via `Px4Sitl` in [`px4_sitl/runner.py`](nexus_uav/_src/peers/px4_sitl/runner.py) and `XrceAgent` in [`xrce_agent/runner.py`](nexus_uav/_src/peers/xrce_agent/runner.py). Wired serial peers drop PX4's UDP 14550 link via a filtered `px4-rc.mavlink` and bind up to two lines through `nexus:serialSlots`, documented in [running.md](docs/guide/running.md). The `uORB` sensor-injection fallback and upstream PX4 lockstep patches in [004-px4-bridge-strategy.md](docs/decisions/004-px4-bridge-strategy.md) stay planned for Wave 3.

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
         Today:   OpenUSD | Newton + Warp + MuJoCo-Warp | ovnewton + ovstage + ovrtx | Isaac Lab | Rerun SDK + ulog-rrd
         Planned: warp-optix
```

### Planned core invariants

1. **Leading `(N,)` batch axis:** generalize today's `(1,)` device-signal axis so every device `Signal`, `Component`, `Recorder`, and propulsion kernel carries leading axis `N` for Software In The Loop (SITL), multi-vehicle worlds, rollouts, and batched RL.
2. **Unified `BuildContext`:** feed `Component.from_usd(ctx, attrs)` from one Universal Scene Description (USD) stage open across every role. Keep `NewtonPhysics` free of vehicle modules and split `TickEngine` from `SessionRunner`.
3. **`RenderBackend` protocol:** isolate cameras, thermal sensors, and LiDAR behind `RenderBackend` with zero-copy DLPack device tensors across CPU `StubRenderBackend`, `nexus-render-optix`, and `nexus-render-ovrtx`.
4. **`RecordingSink` protocol:** decouple the loop and sensors from Rerun so `nexus-rerun` attaches through `nexus.sinks` and headless runs accept `sink=None`.
5. **Six-plane fault rule:** originate physical and link faults in the simulator via `FaultTable` and `LinkFaultRelay` in Wave 1, and firmware faults in PX4 via `MAV_CMD_INJECT_FAILURE`. Neither side translates the other's faults.

### Adopt, wrap, own posture

| Capability | Upstream foundation | Posture | Status | Rationale |
|---|---|---|---|---|
| Plugin discovery | `nexus.registry`, `nexus.catalog` | **Own** | Today, Wave 1 | Today: preceding schema and catalog discovery. Planned: `nexus.sinks` in Wave 1 |
| Rigid-body and flex physics | Newton, `MuJoCo`-Warp, Warp | **Adopt** | Today, Wave 1 | Today: `NewtonPhysics` on all three solvers with `use_mujoco_cpu=True` on CPU. Planned: generic decoupling in Wave 1 |
| Stage sync | `ovnewton`, `ovstage` | **Adopt** | Today | `ovnewton.StageBinding.update_to_ovstage` syncs poses on the device |
| Photorealistic RTX sensors | `ovrtx`, `ovstage` | **Wrap** | Today, Waves 1 to 2 | Today: in-process color, depth, thermal, and LiDAR. Planned: `RenderBackend` in Wave 1 and 3D Gaussian splats in Wave 2 |
| Fast batched ray casting | Newton cameras, `warp-optix` | **Wrap** | Wave 2 | Second `RenderBackend` for high-throughput RL and geometric LiDAR |
| Multi-env RL harness | Isaac Lab | **Adopt** | Today, Wave 2 | Today: separate-lock [`nexus-rl/`](nexus-rl/) on Isaac Lab 3.0.0 GA where `GoToEnv` in [`goto_env.py`](nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py) registers a batched rotor callback with Newton. Planned: unified `nexus-flight` callback in Wave 2 |
| Aerial dynamics, PX4, faults | None upstream | **Own** | Today, Waves 1 to 3 | Today: vehicle stack, `Px4Sitl`, `XrceAgent`. Planned: `FaultTable` and `LinkFaultRelay` in Wave 1, `nexus-companion` split in Wave 2, and PX4 and companion tracks in Wave 3 |

## Target non-goals and boundaries

- Never rebuild physics solvers, USD stage synchronization, or ray tracers that Layer 0 already offers.
- Never add Omniverse Kit, streamed globe clients, or private downstream vendor references in this repository.
- Keep core protocols free of transport, container, renderer, and ML libraries. Today `pymavlink`, `docker`, and `rerun-sdk` remain dependencies in [`pyproject.toml`](pyproject.toml) until the Wave 2 split, while `ovnewton`, `ovrtx`, `ovstage`, and `torch` stay optional extras and GPLv3 `evo` stays out of runtime packages.

## Migration waves

Migration proceeds in four incremental waves while keeping `main` green:

- **Wave 0, unblock:** Omniverse Kit retirement, lean agent docs, `use_mujoco_cpu=True` on CPU, and the Newton 1.9, Warp 1.20, `ovnewton` 0.3, `ovrtx` 0.7, and Isaac Lab 3.0 GA upgrades landed.
- **Wave 1, core contracts:** add `RenderBackend` with `StubRenderBackend`, `RecordingSink` with `nexus.sinks`, `FaultTable`, and `LinkFaultRelay`, unify `BuildContext`, decouple `NewtonPhysics` from vehicle modules, lift `shape[0] == 1`, and publish `nexus_core.sdk`.
- **Wave 2, workspace and CI:** split into the seven-package core `uv` workspace including `nexus-companion`, plus root `nexus-uav` metapackage and separate-lock [`nexus-rl/`](nexus-rl/) with independent dependency graphs, pinned `ty` checks, and three-tier `ci-gate`.
- **Wave 3, post-split feature tracks:** land upstream PX4 `SimulatorMavlink` patches, the `uORB` sensor-injection fallback over existing `XrceAgent`, native host `Px4Sitl` debugging, and full `nexus-companion` wire-parity peers.
