Each peer lives in one folder, `<name>/`, with its runner. Peers start strictly through `--preset`, `--peer`, or `Sim(peers=[...])`, never from Universal Scene Description (USD) schemas. Peers with fixed external binaries, checkouts, or images keep a `pin.ref` and `prepare()`. User-image peers such as [`app_container/`](app_container/) ship no default `pin.ref` and offer `prepare(ref)` for an explicit image or `Dockerfile` directory, while pure-Python in-process peers such as [`serial_bridge/`](serial_bridge/) need neither.

- The docstring of [`__init__.py`](__init__.py) states the layout. Read it before adding a peer or a file to one.
- The replay, `nexus_uav.px4.replay`, keeps its parts in [`px4_sitl/replay.py`](px4_sitl/replay.py) and needs the extra
  `nexus-uav[replay]`. It attaches `Px4MavlinkController`, `Px4Sitl`, and `XrceAgent` directly on Pure Plant vehicles
  with no temporary USD layer. [`docs/guide/replaying-a-flight.md`](../../../docs/guide/replaying-a-flight.md) states
  what it sends and leaves out.
- The Micro XRCE-DDS agent peer, [`xrce_agent/`](xrce_agent/), runs in a container whose first start builds its image.
- The host companion peer, [`companion/`](companion/), runs `mavp2p`, `mediamtx`, and camera advertising with the
  `nexus-uav[companion]` extra, binding camera prims via `cameras=` and its autopilot serial link via `autopilot=`.
- The generic ARM64 Quick Emulator (QEMU) peer, [`qemu_arm64/`](qemu_arm64/) (bundled alias `qemu` unless claimed by
  a plugin or registry), boots a local Yocto deploy
  directory or remote `<URL>@<sha256>` `.tar` archive via `ProcessPeer` and `fetch_artifact`. It enforces
  `clock = "free"`, parses `qemuboot.conf`, wires Peripheral Component Interconnect (PCI) serial to the autopilot,
  forwards host TCP ports, checks Secure Shell (SSH) readiness, and ships `QemuArm64Fake` with serial loopback.
- The serial bridge peer, [`serial_bridge/`](serial_bridge/), is a pure-Python standard-library TCP-to-serial byte
  bridge with no external binary, no `pin.ref`, and no `prepare()`.
- The generic app container peer, [`app_container/`](app_container/), runs a user image or local `Dockerfile`
  directory in pass two after sibling peers so discovered endpoints reach it as `NEXUS_*` environment variables.
- The Ouster User Datagram Protocol (UDP) peer, [`ouster_udp/`](ouster_udp/), is a pure-Python OS1 Firmware 3.x
  streamer with no external binary or `pin.ref`. It binds named `NexusLidarAPI` and optional `NexusImuAPI` prims,
  reads optional `nexus:prodLine` and `nexus:prodSn` from the lidar prim, and serves Hypertext Transfer Protocol
  (HTTP) and legacy TCP config.
- [`px4_sitl/runner.py`](px4_sitl/runner.py) selects between the container backend and the native host `ProcessPeer`
  backend through `NEXUS_PX4_BACKEND=auto|docker|native`, defaulting to `native` on macOS and `docker` on Linux.
  It also supports persistent `ccache`, opt-in container debugging via `NEXUS_PX4_PTRACE`, and daemon applets via
  `Px4Sitl.exec_command`, wrapped by `nexus_uav.px4.px4_command`. Pair with `Sim(exchange_timeout=None)` to pause
  lockstep timeouts while debugging.
