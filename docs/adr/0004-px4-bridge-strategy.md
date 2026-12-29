# PX4 bridge strategy and developer loop

Status: accepted.
Rollout: `XrceAgent`, per-run peer overrides via `Sim(peers=...)`, `--peer`, and `--no-peer`, native host `Px4Sitl`, persistent `ccache`, lockstep `exchange_timeout=None` pause, opt-in `NEXUS_PX4_PTRACE`, and `px4_command` are live on `main`. Three upstream `SimulatorMavlink` patches with gap receipts, an interactive `pxh>` shell, and removing `replay.py`'s temporary `replay.usda` remain planned.

## Context

Lockstep `SimulatorMavlink` over Transmission Control Protocol (TCP) lets nexus fly PX4 Software In The Loop (SITL) builds. Today [`pin.ref`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/px4_sitl/pin.ref) tracks `breuerpeter/newton` for PX4 pull request `#27706`, and [`checkout.py`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/px4_sitl/checkout.py) patches missing `EKF2_MAG_TYPE 6` on older Astro Max airframes. Beyond that workaround, three lockstep `SimulatorMavlink` gaps remain covering Global Positioning System (GPS) heading yaw forwarding, dual-battery instance reporting, and real ESC telemetry instead of command-derived estimates. Across PX4 release tags `v1.14.4` to `v1.18.0`, `dds_topics.yaml` accepts no ESC, battery, or GPS topic, so no zero-patch `uORB` sensor-injection path exists. Runtime peer overrides via `Sim(peers=...)`, `--peer`, and `--no-peer` select local checkouts and external PX4 without override layers, while `replay.py` still writes a temporary `replay.usda`.

## Decision

Keep `SimulatorMavlink` as the baseline lockstep transport while resolving its gaps and upgrading peer selection and the local developer loop:

- Upstream small, self-contained PX4 `SimulatorMavlink` patches for GPS heading yaw, dual battery instances, and real ESC status telemetry. Older unmodified tags take backported patches or fly with the gap recorded in their run receipt, with no `uORB` sensor-injection fallback.
- Keep the existing `XrceAgent` container peer in [`xrce_agent/runner.py`](https://github.com/breuerpeter/nexus/blob/main/nexus_uav/_src/peers/xrce_agent/runner.py) over Micro XRCE-DDS and User Datagram Protocol (UDP) for Robot Operating System (ROS) 2 `/clock` and Micro XRCE-DDS workflows.
- Separate vehicle declaration from run arguments. Vehicle Universal Scene Description (USD) declares the autopilot and wiring, naming the vehicle part rather than SITL. Run arguments pick pinned SITL, a local checkout, external PX4, or replay without generating temporary USD layers.
- Pair the container runner with the native host `Px4Sitl` runner, persistent `ccache`, lockstep pause via `exchange_timeout=None`, opt-in `NEXUS_PX4_PTRACE`, `px4_command`, and a planned interactive `pxh>` shell.

## Consequences

- Unmodified upstream PX4 commits keep working out of the box, including future Hardware In The Loop (HIL) paths, with any older-tag sensor gap recorded in the receipt.
- Dual-battery, dual-antenna yaw, and real ESC telemetry require no bespoke fork architecture.
- Per-run peer selection avoids temporary USD layers for ordinary runs, and engineers attach debuggers or run daemon applets without tripping lockstep timeouts.
