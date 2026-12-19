# PX4 bridge strategy and developer loop

Status: accepted.
Rollout: `XrceAgent` runs on `main` today. Upstream PX4 patches, run-argument peer selection, and native host debugging target Wave 3.

## Context

Lockstep `SimulatorMavlink` over TCP lets nexus fly PX4 Software In The Loop (SITL) builds. Today [`pin.ref`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/px4_sitl/pin.ref) tracks `breuerpeter/newton` for PX4 pull request `#27706`, and [`checkout.py`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/px4_sitl/checkout.py) patches missing `EKF2_MAG_TYPE 6` on older Astro Max airframes. Beyond that workaround, three lockstep `SimulatorMavlink` gaps remain. Those gaps cover Global Positioning System (GPS) heading yaw forwarding, dual-battery instance reporting, and real ESC telemetry instead of command-derived estimates. Across PX4 release tags `v1.14.4`, `v1.15.4`, `v1.16.0`, `v1.17.0`, and `v1.18.0`, `dds_topics.yaml` accepts no ESC, battery, or GPS topic, so no zero-patch `uORB` sensor-injection path exists. `NEXUS_PX4_SITL_REF` selects a local checkout with no layer, whereas `--layer external_px4.usda` reads an existing caller file and `replay` generates a temporary Universal Scene Description (USD) override layer. Cold containers also slow interactive C++ debugging.

## Decision

Keep `SimulatorMavlink` as the baseline lockstep transport while resolving its gaps and upgrading peer selection and the local developer loop:

- Upstream small, self-contained PX4 `SimulatorMavlink` patches for GPS heading yaw, dual battery instances, and real ESC status telemetry. Older unmodified tags take backported patches or fly with the gap recorded in their run receipt, with no `uORB` sensor-injection fallback.
- Keep the existing `XrceAgent` container peer in [`xrce_agent/runner.py`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/xrce_agent/runner.py) over Micro XRCE-DDS and User Datagram Protocol (UDP) for Robot Operating System (ROS) 2 `/clock` and Micro XRCE-DDS workflows.
- Separate vehicle declaration from run arguments: vehicle USD declares the autopilot and wiring, with schemas naming the vehicle part rather than SITL. Run arguments pick the pinned SITL build, local checkout, external PX4, or replay with parameters, writing no temporary USD layers at runtime.
- Support an optional native host `Px4Sitl` runner alongside the container runner with persistent `ccache`, debugger attach, an interactive `pxh>` shell, and lockstep timeout pause when debugging.

## Consequences

- Unmodified upstream PX4 commits keep working out of the box, including future Hardware In The Loop (HIL) paths, with any older-tag sensor gap recorded in the receipt.
- Dual-battery, dual-antenna yaw, and real ESC telemetry require no bespoke fork architecture.
- Selecting pinned SITL, a local checkout, external PX4, or replay requires no temporary USD layers, and flight-stack engineers attach debuggers without tripping lockstep timeouts.
