# Architecture

This document records what holds on `main` today and the planned target architecture.
Day-to-day rules live in [AGENTS.md](AGENTS.md), and settled decisions live under [`docs/decisions/`](docs/decisions/).

## Holding today

Read [architecture](docs/design/architecture.md), [concepts](docs/design/concepts.md), and [execution](docs/design/execution.md) first. Caveat: the diagram puts controller before physics, while [`stages.py`](nexus_uav/_src/core/stages.py) and [`loop.py`](nexus_uav/_src/core/loop.py) step physics first on steady ticks. Sim time zero computes tick-one controls for attached controllers while booting peers wait for lockstep.

- **Distribution:** one `nexus_uav` package from [`pyproject.toml`](pyproject.toml), plus separate-lock [`nexus-rl/`](nexus-rl/) on Isaac Lab 3.1.0 with no dependency overrides.
- **[`.importlinter`](.importlinter) layers:** top to bottom under [`nexus_uav/_src/`](nexus_uav/_src/): `cli`, `api`, `build`, same-level `physics` and `guidance`, `scene`, `vehicle`, `recording`, `logging`, `config`, `peers`, `assets`, `transform.py`, `core`, `usd`.
- **Components and `NewtonPhysics`:** each `Component` builds via `from_usd(ctx, attrs)` from [`BuildContext`](nexus_uav/_src/core/context.py) and one stage open, declaring stages and signals such as `propellers.py` with one device stage and no signals. [`NewtonPhysics`](nexus_uav/_src/physics/physics.py) runs `SolverMuJoCo` with `use_mujoco_cpu=True` on CPU and `mujoco-warp` on CUDA, plus `SolverSemiImplicit` and `SolverFeatherstone`, kept vehicle-free with rotors in [`rotors.py`](nexus_uav/_src/vehicle/rotors.py). [`TickEngine`](nexus_uav/_src/core/engine.py) owns deterministic stepping while [`SessionRunner`](nexus_uav/_src/core/loop.py) owns peers, pacing, sinks, and single-`ExitStack` teardown. Device signals lead with `(1,)`, while host signals have no batch axis. `nexus.registry`, `nexus.catalog`, `nexus:inputs:<signal>`, and `nexus:serial:<line>` resolve and wire parts.
- **RTX and recording:** cameras and LiDAR render in-process in [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) via `ovnewton`, `ovstage`, and `ovrtx`, syncing poses on the device with Kit retired. `TestCameraSensor` stands in for `NexusCameraAPI` on CPU. `Recorder` buffers histories and [`RecordingSink`](nexus_uav/_src/core/sink.py) decouples `SessionRunner` from `RerunRecordingSink`.
- **External peers:** MAVLink, User Datagram Protocol (UDP), and Micro XRCE-DDS run via `Px4Sitl` and `XrceAgent` under [`peers/`](nexus_uav/_src/peers/). Wired serial peers drop UDP 14550 and bind up to two lines. A single peer defaults to slot 1, and two require `nexus:serialSlots`, see [running.md](docs/guide/running.md). Across PX4 tags `v1.14.4` to `v1.18.0`, `dds_topics.yaml` accepts no ESC, battery, or Global Positioning System (GPS) topic. Wave 3 plans `SimulatorMavlink` patches and receipt gap recording, see [004-px4-bridge-strategy.md](docs/decisions/004-px4-bridge-strategy.md).

## Planned target architecture

Items not marked **Today** aren't on `main` yet. Don't write `FaultTable` or `LinkFaultRelay` before their wave lands.

```text
Layer 3: External apps, hardware, CI, session runners
         Today:   MAVLink, UDP, Micro XRCE-DDS (XrceAgent)
         Planned: RTSP, WebRTC, ROS 2 /clock
    |
Layer 2: Plugins (Today: nexus.registry, nexus.catalog; Wave 1: nexus.sinks)
    |
Layer 1 (Wave 2): One distribution (nexus-uav) + extras + separate-lock nexus-rl
         +--------------------------------------------------------------+
         | Extras: px4 | companion | rerun | rtx | s3 | policy | replay |
         +--------------------------------------------------------------+
         | Base nexus-uav (Apache-2.0, .importlinter folders, (N,) loop,|
         |   BuildContext, NewtonPhysics, FaultTable, Recorder, PeerSDK,|
         |   CPU test-camera stand-in Component)                        |
         +--------------------------------------------------------------+
         Separate project (own lock, no overrides): nexus-rl (Isaac Lab)
    |
Layer 0: OpenUSD | Newton + Warp + MuJoCo-Warp | ovnewton + ovstage + ovrtx | Isaac Lab | Rerun + ulog-rrd
         Planned: warp-optix
```

### Planned core invariants

1. **Leading `(N,)` batch axis:** lift `(1,)` so every device `Signal`, `Component`, `Recorder`, and propulsion kernel leads with `N` for Software In The Loop (SITL), multi-vehicle worlds, batched rollouts, and RL.
2. **Unified `BuildContext`:** live today, feeding `Component.from_usd(ctx, attrs)` from one Universal Scene Description (USD) stage open, with vehicle-free `NewtonPhysics` and split `TickEngine`/`SessionRunner`.
3. **Camera and LiDAR rendering:** `TestCameraSensor` is a CPU stand-in component in the sensor role, live today. The second renderer is one adapter around Newton's `SensorCamera`, and `OptiX` is its `backend` argument. Extract a protocol once two adapters exist and show what they share.
4. **`RecordingSink` protocol:** live today, decoupling `SessionRunner` and sensors from Rerun while headless runs accept `sink=None`. Wave 1 adds `nexus.sinks`, and recordings keep bounded size per second per `#267` with no dropped rows.
5. **Six-plane fault rule:** originate physical and link faults via `FaultTable` and `LinkFaultRelay` in Wave 1, and firmware faults in PX4 via `MAV_CMD_INJECT_FAILURE`. Neither side translates the other.
6. **USD versus run arguments:** ask whether the line stays true if the same vehicle flies in another run. Vehicle USD declares the autopilot and wiring, naming the part rather than SITL. Run arguments choose pinned SITL, local checkout, external PX4, or replay with parameters, writing no temporary USD layers.

### Adopt, wrap, own posture

| Capability | Upstream | Posture | Status | Rationale |
|---|---|---|---|---|
| Plugin discovery | `nexus.registry`, `nexus.catalog` | **Own** | Today, Wave 1 | Schema and catalog discovery today, `nexus.sinks` in Wave 1 |
| Rigid-body and power physics | Newton, `MuJoCo`-Warp, Warp | **Adopt** | Today, Wave 1 | Vehicle-free `NewtonPhysics` across all three solvers with `use_mujoco_cpu=True` on CPU. Adopt experimental Newton `1.9.0` `MotorDC`, `PowerSupplyBattery`, and `PowerSupplyDCSource` via nexus schemas once validated |
| Stage sync | `ovnewton`, `ovstage` | **Adopt** | Today | `ovnewton 0.3.0` syncs poses on the device and caps `newton-usd-schemas<0.7`, keeping `[rtx]` out of `nexus-rl` at `>=0.9.0`. Manual pose sync stays a contingency if `ovnewton` blocks an upgrade |
| Photorealistic RTX sensors | `ovrtx`, `ovstage` | **Wrap** | Today, Waves 1 to 2 | In-process color, depth, thermal, and LiDAR today, 3D Gaussian splats in Wave 2 |
| Fast batched ray casting | Newton `SensorCamera`, `warp-optix` | **Wrap** | Wave 2 | One adapter around Newton `SensorCamera` with `backend="warp"` or `"optix"` via `warp-optix~=0.3.2` for RL and geometric LiDAR |
| Multi-env RL | Isaac Lab | **Adopt** | Today, Wave 2 | Separate-lock [`nexus-rl/`](nexus-rl/) on `3.1.0` where [`goto_env.py`](nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py) registers a rotor callback. `3.0.0`/`3.1.0` drone parts lacked PX4/avionics and left `main` in `isaac-sim/IsaacLab#9617`. Wave 2 hooks `NewtonManager` by role: `pre_actuator`, `state_force`, and `post_step`, CUDA graph safe |
| Aerial dynamics, PX4, faults | None for PX4/avionics | **Own** | Today, Waves 1 to 3 | Own for PX4, measured fidelity, pack topology, hotel load, per-cell split, and `BATTERY_STATUS`, reviewing upstream drone work as a downstream consumer |

## Target non-goals and boundaries

- Never rebuild Layer 0 solvers, stage sync, or ray tracers, and never add Omniverse Kit, streamed globe clients, or private vendor references.
- Keep core protocols free of transport, container, renderer, and ML libraries. Today `pymavlink`, `docker`, `rerun-sdk`, and `ulog-rrd` sit in [`pyproject.toml`](pyproject.toml) until Wave 2 moves them to extras beside `rtx`/`s3`, while `ovnewton`, `ovrtx`, `ovstage`, and `torch` stay extras and GPLv3 `evo` stays out of runtime. `.importlinter` and a base-only CI import job guard folders, and a package splits out only when an external consumer needs its own release clock.
- **Dependency rule:** core runs the `newton`, `warp-lang`, and `mujoco-warp` versions pinned by the newest released `isaaclab`, today `isaaclab==3.1.0`, `newton[sim]==1.9.0`, and `warp-lang==1.20.1`, so `nexus-rl` carries no `override-dependencies`. A nightly CI leg per `#130` installs the newest released set to signal the next bump. GPU hosts on `warp-lang>=1.18` need R580 or newer drivers and a Turing GPU or newer.
- **Upstream watch:** track [`newton-physics/newton#5936`](https://github.com/newton-physics/newton/pull/5936), moving `body_f` from `State` to `Control` with persistent wrenches affecting every force stage.

## Migration waves

- **Wave 0, unblock:** Kit retirement, lean agent docs, CPU `use_mujoco_cpu=True`, and the Newton `1.9.0`, `warp-lang 1.20.1`, `ovnewton 0.3.0`, `ovrtx 0.7`, and `isaaclab 3.1.0` upgrades landed with no `nexus-rl` overrides.
- **Wave 1, core contracts:** `TestCameraSensor`, `RecordingSink`, `BuildContext`, vehicle-free `NewtonPhysics`, and `TickEngine`/`SessionRunner` landed. Next: `nexus.sinks`, `FaultTable`, `LinkFaultRelay`, `(N,)` batching, open-loop rollout on `quad` per `#473`, and peer SDK.
- **Wave 2, extras and CI:** move non-core dependencies into `nexus-uav` extras guarded by `.importlinter` and a base-only CI import job. Add the Newton `SensorCamera` adapter, companion modules, separate-lock [`nexus-rl/`](nexus-rl/), pinned `ty`, and three-tier `ci-gate`.
- **Wave 3, flight-stack and companion:** land upstream PX4 `SimulatorMavlink` patches with no `uORB` sensor-injection fallback. Add run-argument peer selection without temporary USD layers, Robot Operating System (ROS) 2 `/clock` over `XrceAgent`, native host `Px4Sitl` debugging, and full companion wire-parity peers.
