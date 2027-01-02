---
description: "The public API of nexus, from Sim and the component contract to the rest, generated from the source with typed signatures."
---

# API reference

The complete public API of `nexus_uav`. Everything documented here is importable directly from the
top-level package, for example `from nexus_uav import Sim`, except PX4's own names in `nexus_uav.px4`,
the companion peer in `nexus_uav.companion`, the serial bridge peer in `nexus_uav.serial_bridge`,
the app container peer in `nexus_uav.app_container`, the Ouster User Datagram Protocol (UDP) peer in
`nexus_uav.ouster_udp`, the open-loop sim2real scorer and calibrator in `nexus_uav.sim2real`, and
the peer and artifact Software Development Kit (SDK) in `nexus_uav.sdk`. The `_src` layout is an
implementation detail and **isn't** part of the public surface. Import from `nexus_uav`,
`nexus_uav.sdk`, `nexus_uav.px4`, `nexus_uav.companion`, `nexus_uav.serial_bridge`,
`nexus_uav.app_container`, `nexus_uav.ouster_udp`, or `nexus_uav.sim2real`, never from
`nexus_uav._src`.

<div class="grid cards" markdown>

-   **[Simulation](simulation.md)**: `Sim` for closed-loop runs, indexed by path for any recorded history, and `rollout_open_loop` for batched open-loop rollouts over `N` initial states.
-   **[Components, registry, and peers](components.md)**: `Component`, the one contract every role fills, with `Stage`, `Tick` and `Signal`. `Registry` and `register` map a declaration to its class, and `Peer` is the contract a process the run starts fills.
-   **[Signal types](core.md)**: `SimTime`, `PoseTwist`, the setpoint types and each shipped sensor's sample type, what a component's signals carry.
-   **[Configuration](configuration.md)**: `LaunchConfig` for the launch configuration and `Catalog` for the vehicle and scene catalog.
-   **[Estimator](estimator.md)**: the role that writes the estimate, the vehicle's pose and twist the guidance and the controllers read. Its shipped class is internal, as the guidance's are.
-   **[Guidance](guidance.md)**: the role that turns a mission into a controller's setpoint, which a flight constructs and holds. Its classes are internal, so the page is the one exception to importing from `nexus_uav`.
-   **[Peer and artifact SDK](sdk.md)**: `ProcessPeer`, `ContainerPeer`, `fetch_artifact`, `resolve_pin`, `claim_instance`, `LinkFaultRelay`, `RecordingSink`, `resolve_sink`, and `TestedConfig`, imported from `nexus_uav.sdk`.
-   **[PX4](px4.md)**: `OffboardClient`, `Px4Fake`, the mission plan types, and `replay`, imported from `nexus_uav.px4`.
-   **[Companion](companion.md)**: `Companion`, `CompanionFake`, `QemuArm64Peer`, and `QemuArm64Fake`, imported from `nexus_uav.companion`.
-   **[Serial bridge](serial_bridge.md)**: `SerialBridge` and `SerialBridgeFake`, imported from `nexus_uav.serial_bridge`.
-   **[App container](app_container.md)**: `AppContainerPeer` and `AppContainerFake`, imported from `nexus_uav.app_container`.
-   **[Ouster UDP](ouster_udp.md)**: `OusterUdpPeer` and `OusterUdpFake`, imported from `nexus_uav.ouster_udp`.
-   **[Sim2real](sim2real.md)**: vehicle-agnostic PX4 ULog gap scoring, hover nuisance estimation, bounded aerodynamic calibration, and comparison reporting, imported from `nexus_uav.sim2real`.
-   **[Logging](logging.md)**: `logger`, the framework logger, which writes to the console and tees into the Rerun recording.

</div>
