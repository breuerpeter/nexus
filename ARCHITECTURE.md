# Architecture

What holds on `main` today and what remains planned.
Rules live in [AGENTS.md](AGENTS.md), vocabulary lives in [GLOSSARY.md](GLOSSARY.md), and decisions live in [`docs/adr/`](docs/adr/).

## Holding today

Read [architecture](docs/design/architecture.md), [concepts](docs/design/concepts.md), and [execution](docs/design/execution.md) first. Caveat: [`stages.py`](nexus_uav/_src/core/stages.py) and [`loop.py`](nexus_uav/_src/core/loop.py) step physics before controller on steady ticks. Sim time zero computes tick-one controls for attached controllers while booting peers wait for lockstep.

- **Distribution and boundaries:** [`pyproject.toml`](pyproject.toml) ships `nexus-uav` with extras `px4`, `companion`, `rerun`, `rtx`, `optix`, `s3`, `policy`, `examples`, `acados`, `replay`, `sim2real`, and `all`, with GPLv3 `evo` in `ci`. [`.importlinter`](.importlinter) guards `cli` down to `usd` layers and base-core hygiene plus a base-only CI import job. Core pins `isaaclab==3.1.0`'s stack, `newton[sim]==1.9.0` and `warp-lang==1.20.1`, so separate-lock [`nexus-rl/`](nexus-rl/) needs zero `override-dependencies`. GPU hosts need R580+ drivers and Turing+ GPUs.
- **Pure Plant Universal Scene Description (USD) and two-tier extension:** vehicle USD carries only 15 physical schemas generated deterministically from typed Python classes via `nexus gen-schema`. Every `Component` declares `role: ClassVar[Role]` in Python and optionally hooks `bind(ctx)` for tier-1 direct composition on `Sim(components=..., peers=...)` and `rollout_open_loop(..., components=...)` with zero USD schemas. Open rotor electronic speed controllers bind automatically to the attached flight controller. Plugins discover through one typed `NexusPlugin` contract under `nexus.plugins`, and `nexus.catalog.yaml` supports local `path:` layers, top-level `layers:`, OpenUSD Payload References, `presets:`, non-USD vehicle metadata such as `px4_airframe`, and `github://` Release fetching.
- **Core engine and vehicle physics:** physical USD components build via `from_usd(ctx, attrs)` from [`BuildContext`](nexus_uav/_src/core/context.py) and one open USD stage, with `(N,)` batch axes on device signals and no batch axis on host signals. [`NewtonPhysics`](nexus_uav/_src/physics/physics.py) is vehicle-free across `SolverMuJoCo` with `use_mujoco_cpu=True` on single-world CPU, `SolverSemiImplicit`, and `SolverFeatherstone`. Vehicle models cover [`rotors.py`](nexus_uav/_src/vehicle/rotors.py), [`AirframeDrag`](nexus_uav/_src/vehicle/forces/drag.py), and [`Battery`](nexus_uav/_src/vehicle/commands/battery.py) on Newton `1.9.0` `PowerSupplyBattery`. [`TickEngine`](nexus_uav/_src/core/engine.py) steps deterministically while [`SessionRunner`](nexus_uav/_src/core/loop.py) owns peers, pacing, sinks, and teardown. [`rollout_open_loop`](nexus_uav/_src/api/rollout.py) reuses the batched plant, powering vehicle-agnostic PX4 ULog gap scoring and bounded aerodynamic calibration in [`nexus_uav.sim2real`](nexus_uav/sim2real.py) and `nexus sim2real`.
- **Faults and loopback control:** six-plane faults are live: `Sim.inject` drives `LinkFaultRelay` and `FaultTable`, while PX4 owns `MAV_CMD_INJECT_FAILURE` with no cross-translation. `nexus run --control-port` serves a loopback Hypertext Transfer Protocol (HTTP) server in [`control.py`](nexus_uav/_src/cli/control.py) for status, ports, injection, and stop.
- **Sensors and recording:** [`stage.py`](nexus_uav/_src/vehicle/sensors/rtx/stage.py) renders RTX color, depth, thermal, and single-return LiDAR via `ovnewton 0.3.0`, `ovstage`, and `ovrtx` with Kit retired. `ovnewton 0.3.0` caps `newton-usd-schemas<0.7`, keeping `[rtx]` apart from `nexus-rl`, while restoring manual pose sync stays a future contingency. Without `ovrtx`, CPU `TestCameraSensor` emits synthetic frames. Over Newton `SensorCamera`, `WarpCameraSensor` supports batched CUDA-graph-safe device output on Warp, while `OptixCameraSensor`, `WarpLidarSensor`, and `OptixLidarSensor` run host stages. `Recorder` and [`RecordingSink`](nexus_uav/_src/core/sink.py) decouple stepping from `RerunRecordingSink`, with headless `sink=None`.
- **Explicit peers and PX4 flight stack:** `Px4Sitl`, `XrceAgent`, `Companion`, `SerialBridge`, `AppContainerPeer`, and `OusterUdpPeer` run under [`peers/`](nexus_uav/_src/peers/) and start strictly via `--preset`, `--peer`, or `Sim(peers=[...])` with zero quiet USD starts. [`nexus_uav.px4.replay`](nexus_uav/px4.py) attaches `Px4MavlinkController`, `Px4Sitl`, and `XrceAgent` directly with no temporary USD layer. `Px4Sitl` runs in Docker or natively via `ProcessPeer` with persistent `ccache`, opt-in `NEXUS_PX4_PTRACE`, and `px4_command`, paired with `Sim(exchange_timeout=None)` for lockstep pause. `OffboardClient` covers modes, arming, missions, fences, rally points, commands, parameters, status text, shell commands, and reboot. Wired serial peers drop User Datagram Protocol (UDP) `14550` and bind slots `0` to `2`, see [running.md](docs/guide/running.md). `Companion` routes MAVLink and Real Time Streaming Protocol (RTSP) streams, writes `.tlog` artifacts, and burns wall-clock overlays. It also handles `PARAM_EXT` settings and serves HTTP definitions, metadata, and captures. `OusterUdpPeer` reads optional `nexus:prodLine` and `nexus:prodSn` from its bound `NexusLidarAPI` prim.
- **Multi-env RL and policy deployment:** [`nexus-rl/`](nexus-rl/) trains without Kit on Isaac Lab `3.1.0` and standalone Newton. [`goto_env.py`](nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py) hooks `register_state_force_callback` for the Collective Thrust and Body Rates (CTBR) mixer and `RotorPropulsion`. It adds propulsion domain randomization and an optional privileged critic. [`forest_env.py`](nexus-rl/src/nexus_rl/tasks/direct/forest/forest_env.py) uses `PhysicsEvent.MODEL_INIT`, `ContactOracle`, and batched `WarpCameraSensor` depth. [`dagger.py`](nexus-rl/scripts/rsl_rl/dagger.py) exports `TorchScript` and Open Neural Network Exchange (ONNX) students, using `--student_obs_dim 16` to distill 16-D students from forest teachers. `px4_policy` flies 12-D or 16-D exports over PX4 with `PolicySafetyGuard`.

### Adopt, wrap, own posture

| Capability | Upstream | Posture | Notes |
|---|---|---|---|
| Plugin discovery and schemas | `nexus.plugins`, `NexusPlugin`, `nexus gen-schema` | **Own** | Live |
| Rigid-body and power physics | Newton, `MuJoCo`-Warp, Warp | **Adopt** | `NewtonPhysics` and `PowerSupplyBattery` live. `MotorDC` and `PowerSupplyDCSource` deferred |
| Stage sync and RTX sensors | `ovnewton`, `ovstage`, `ovrtx` | **Adopt / Wrap** | Color, depth, thermal, LiDAR live. 3D Gaussian splats and multi-return LiDAR planned |
| Fast ray casting | Newton `SensorCamera`, `warp-optix` | **Wrap** | `Warp*` and `Optix*` cameras and LiDAR live |
| Multi-env RL | Isaac Lab `3.1.0` | **Adopt** | `nexus-rl/` via `register_state_force_callback` and `MODEL_INIT` |
| Aerial dynamics, PX4, faults | None | **Own** | Propulsion, drag, pack topology, PX4 Software In The Loop (SITL), faults |

## Planned target architecture

```text
Layer 3: Live    MAVLink, UDP, HTTP control, Micro XRCE-DDS, RTSP, Ouster UDP, serial bridge, app containers
         Planned ROS 2 /clock, RTSP RTP over UDP, WebRTC/WHEP, ovstream trial, C++ ONNX arm64 runtime
Layer 2: Live    Pure Plant USD, explicit Sim(components=..., peers=...), nexus gen-schema, NexusPlugin, layers:, Run Presets, github:// fetch
Layer 1: nexus-uav (base + extras) and separate-lock nexus-rl (Isaac Lab)
Layer 0: OpenUSD | Newton + Warp + MuJoCo-Warp | ovnewton + ovstage + ovrtx | warp-optix | Isaac Lab | Rerun + ulog-rrd
```

Open work:

- **PX4 lockstep gaps:** upstream three `SimulatorMavlink` patches for Global Positioning System (GPS) heading yaw, dual-battery instances, and real ESC telemetry, logging gaps in receipts on older tags, and add an interactive `pxh>` shell. PX4 `v1.14.4` to `v1.18.0` `dds_topics.yaml` lacks ESC, battery, and GPS topics, so no `uORB` fallback exists, see [0004-px4-bridge-strategy.md](docs/adr/0004-px4-bridge-strategy.md).
- **Streaming and middleware:** add Robot Operating System (ROS) 2 `/clock` over `XrceAgent`, RTSP Real-time Transport Protocol (RTP) over UDP, `WebRTC` with `WebRTC`-HTTP Egress Protocol (WHEP), and an `ovstream` trial.
- **Photorealistic rendering and RL vision:** add 3D Gaussian splats with relighting, physical multi-return RTX LiDAR, and tiled multi-env RTX rendering with an `OVRTXRenderer` comparison gate per `#363` and `#364`.
- **Physics, recording, CI, and edge runtime:** test Newton `MotorDC` and `PowerSupplyDCSource`, bound `.rrd` recording size per `#267`, add a nightly newest-dependency CI leg per `#130`, and add a C++ ONNX `arm64` runtime.
- **Upstream watch:** track [`newton-physics/newton#5936`](https://github.com/newton-physics/newton/pull/5936), moving `body_f` to `Control` with persistent wrenches across force stages.
