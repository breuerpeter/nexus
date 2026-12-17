# PX4 bridge strategy and developer loop

Status: accepted.
Rollout: `XrceAgent` runs on `main` today. Upstream PX4 patches, the `uORB` sensor-injection fallback, and native host debugging target Wave 3.

## Context

Lockstep `SimulatorMavlink` over TCP lets nexus fly unmodified PX4 Software In The Loop (SITL) releases. Three lockstep protocol gaps still limit fidelity: heading yaw forwarding from Global Positioning System (GPS) messages, dual-battery instance reporting, and real ESC telemetry instead of command-derived estimates. Running PX4 only in cold containers also slows interactive C++ debugging.

## Decision

Keep `SimulatorMavlink` as the baseline lockstep transport while resolving its limits cleanly and upgrading the local developer loop:

- Upstream small, self-contained PX4 patches to forward GPS heading yaw, report dual battery instances, and accept real ESC status telemetry over lockstep MAVLink.
- Extend the existing `XrceAgent` container peer in `nexus_uav/_src/peers/xrce_agent/runner.py` over Micro XRCE-DDS and User Datagram Protocol (UDP). Add a planned `uORB` sensor-injection fallback for older unmodified PX4 tags and Robot Operating System (ROS) 2 `/clock`.
- Support an optional native host `Px4Sitl` runner alongside a container runner with persistent `ccache`, debugger attach, an interactive `pxh>` shell, and lockstep timeout pause when debugging.

## Consequences

- Unmodified upstream PX4 commits continue to work out of the box, including future Hardware In The Loop (HIL) paths.
- Dual-battery, dual-antenna yaw, and real ESC telemetry require no bespoke fork architecture.
- Flight-stack engineers iterate incrementally and attach debuggers without tripping lockstep timeouts.
