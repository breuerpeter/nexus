---
description: "Fly the simulated vehicle from QGroundControl over PX4 Software In The Loop (SITL): the end-to-end nexus flight workflow, with the port map and gotchas."
---

# Running a SITL flight

The first end-to-end nexus workflow: fly the simulated vehicle from a ground
station, QGroundControl with virtual joysticks, over PX4 Software In The Loop (SITL).

Everything runs on `127.0.0.1`. The **nexus** sim runs the physics, hosts the Rerun
recording, and starts **PX4 SITL** in a container on Linux, or natively on the host on macOS,
connecting back over **TCP 4560** for lockstep Hardware In The Loop (HIL). PX4 talks MAVLink over the User Datagram
Protocol (UDP) to **QGroundControl** on **UDP 14550**. An optional **Rerun viewer** watches
the live recording over **gRPC 9876**. PX4 is a peer of the run: the run starts it, stops it,
and hands it its ports, see [PX4 as a peer](#px4-as-a-peer).

## Prerequisites

- `uv sync` has run. It installs the framework, including the Rerun viewer bundled
  with `rerun-sdk`, so you need no separate Rerun install.
- QGroundControl installed, with **Virtual Joystick** enabled under
  `Application Settings` → `General` → `Virtual Joystick`.
- Docker, the Linux default, or a native host PX4 build toolchain, the macOS default. On Linux, the
  first container run builds the small `px4-sitl` image from the Dockerfile the package ships and
  fetches and builds the PX4 tree. On macOS, or on Linux with `NEXUS_PX4_BACKEND=native`, the peer
  builds and runs PX4 directly on the host with no container runtime, see [PX4 as a peer](#px4-as-a-peer).
- For a vehicle with a camera or lidar: an NVIDIA GPU with RTX and the extra `nexus-uav[rtx]`. See
  [RTX cameras and lidar](#rtx-cameras-and-lidar).

## Terminals, in order

**1. QGroundControl.** Launch it. It listens on UDP 14550 and auto-connects once
PX4 sends a heartbeat.

**2. The nexus sim:**

```bash
uv run nexus run --vehicle astro_max_base --scene empty --preset sitl
```

Builds PX4 SITL, starts PX4 in a container on Linux or natively on macOS, then starts the physics sim, and stops PX4 again
on exit. Add `--view` to serve the Rerun recording on gRPC :9876, see [Observability in Rerun](#observability-in-rerun). The `sitl` preset attaches `Px4MavlinkController` and launches managed `px4_sitl` using the `px4_airframe` metadata on `astro_max_base` in the catalog, keeping the vehicle Universal Scene Description (USD) file Pure Plant. Every file a run writes lands in one folder for the run,
`logs/<stamp>-<pid>/` in the [cache root](#the-cache-root), or the folder a script names with `Sim(run_dir=)`. It holds the recording, `nexus.rrd`, and each peer's files under a folder named for it. PX4's console is `px4_sitl/console.log`, and its `.ulg` flight log lands beside it, `px4_sitl/<date>/<time>.ulg`.

A run that never starts, or that loses PX4 before it ends, stops with an error
and exits non-zero. The message names each peer's console log and quotes the peer's own error lines,
so the output alone says why. A PX4 tree without the vehicle's airframe, for example, gives
`ERROR [init] Unknown model none_astro_max`. A PX4 that exits while it boots fails the run at once.
PX4 counts as lost when it sends no answer for 2 s. Pass `--exchange-timeout 0` or
`Sim(..., exchange_timeout=None)` to turn off that per-tick timeout while PX4 pauses at a debugger
breakpoint. Even with the timeout off, `sim.stop()`, Ctrl-C, and peer exit detection still wake
within 0.25 s. A script catches the same error as `nexus_uav.RunError`, which separates a broken
run from its own check failing.

**3. Rerun viewer, optional:**

```bash
uv run rerun --connect
```

Attaches as a *client* to nexus's recording. `--connect` defaults to
`rerun+http://127.0.0.1:9876/proxy`. Start it after a sim run with `--view`, which must own
:9876 first. `uv run` launches the viewer bundled with the framework, so its
version matches the logger.

## RTX cameras and lidar

The vehicle Universal Scene Description (USD) file decides, with no flags. A camera or thermal camera schema
on a `Camera` prim, or a lidar schema on an `OmniLidar` prim, declares an RTX sensor, and a run with one
makes the **render stage**. It renders the sensors in the run's own process with ovrtx, from the run's
scene and vehicle files. At a due tick it poses the vehicle's bodies, renders, and hands each due sensor its
frame, so a frame shows the tick that asked for it. A vehicle with no such prim loads no renderer.

- The renderer ships as the extra `nexus-uav[rtx]`: run `uv sync --extra rtx` in this repo, or install
  `nexus-uav[rtx]` with pip. It needs an NVIDIA GPU with RTX. A vehicle with an RTX sensor in an
  environment without the extra fails at its build, and the message names the extra.
- The first run on a machine compiles the shaders, about five minutes, and later runs reuse them from
  `ovrtx/` in the [cache root](#the-cache-root), which outlasts the environment. The console of ovrtx goes to
  `ovrtx/console.log` in the run's folder, next to the run's recording.
- A lidar's prim applies `OmniSensorGenericLidarCoreAPI` beside its sensor schema, or the build fails
  and names the prim. The render stage sets the scan rate from the sensor's rate. Each scan reaches the
  lidar a period after it completes: a 10 Hz scan that completes at 104 ms arrives at 204 ms.

- `--vehicle` accepts a catalog vehicle name, such as `astro_max_fpv`, **or a local `.usd`/`.usdz`
  path**. `--scene` accepts a catalog scene name, such as `empty`, or a local scene USD path.
  A run names both. Pass `--preset <name>` to apply a named run preset such as `px4_sitl` or
  `px4_interactive`, and pass repeatable `--layer <name_or_path>` flags to compose overlays or mount
  physical payloads over the vehicle. Run `uv run nexus list` to print the vehicles, layers, scenes, and
  presets in the merged catalog.
  Every Astro Max vehicle carries the analytic PX4 suite, an Inertial Measurement Unit (IMU),
  mag, barometer, and Global Positioning System (GPS). Each is a prim under the body it rides that
  applies its sensor schema, such as `NexusImuAPI`. The vehicle USD is the single authority for all
  sensors, and the [schema reference](../reference/schemas.md) lists the attributes of each schema.
  Each sensor declares the rate PX4's gz `x500` model flies, 250 Hz on the IMU, 100 on the mag, 50 on
  the barometer and 30 on the GPS, and PX4 receives each at its rate.
- A camera logs JPEG frames and a `Pinhole` frustum to `sim/vehicle/sensors/<name>`. A lidar logs
  world-frame `Points3D` to `sim/vehicle/sensors/<name>` too. `--debug` records the axes-only scene, which gives small `.rrd`s,
  and is the default for verification flights.

## Profiling

Every run carries an always-on loop profiler: integer-nanosecond phase marks, at negligible cost.
The end-of-run `profile [...]` line reports the sliding-window Real Time Factor (RTF), the tick p50
and p95, and the per-phase partition, plus the CUDA-event-timed GPU batch. In the partition,
`exchange` is the PX4 lockstep wait, `gpu+read` is the device batch plus the D2H sync,
`sensors.host` is the RTX sensors' render, and `other` is an explicit residual. The same numbers land
in `Loop.run_stats["profile"]`.

Every entry point shares the deep-diagnostics flags below. `nexus run` and the
examples launcher, `uv run -m nexus_uav.examples <name> --profile`, spell them identically:

- `--profile`: periodic reports every 5 s.
- `--trace <path>`: buffers spans and writes a Chrome or Perfetto trace on exit. Drag it onto
  [ui.perfetto.dev](https://ui.perfetto.dev).

## Control endpoint

Pass `--control-port <port>` to `nexus run` to expose an opt-in Hypertext Transfer Protocol (HTTP)
control server on `127.0.0.1`. Pass `0` to pick a free loopback port. The server binds loopback
only and logs its bound address on startup. Omit the flag to keep the default run loop with no
listener.

| Endpoint | Behavior |
|---|---|
| `GET /status` | Returns the current state, `starting`, `running`, or `stopping`, along with `running`, `sim_time`, `steps`, and `control_port` |
| `GET /ports` | Returns `503` while starting or stopping, and otherwise returns the `sim.ports` snapshot taken after the first tick as JavaScript Object Notation (JSON) |
| `POST /inject` | Requires `Content-Type: application/json` and applies `Sim.inject` between ticks for JSON `path`, `mode`, and optional fault arguments: `bias`, `rate`, `value`, `delay_ms`, `loss`, or `rate_kbps` |
| `POST /stop` | Requests a clean stop on the next tick boundary, flushing recordings and exiting with status `0` |

## Fly

Once PX4 logs `Ready for takeoff!` in `px4_sitl/console.log` in the run's folder,
QGroundControl auto-connects. Arm and fly with the on-screen virtual joysticks.
Sim physics and PX4 state both appear in the Rerun viewer, because they share the
`nexus` recording.

## Worlds for the FPV camera

A vehicle whose USD declares RTX sensors, such as the `astro_max_fpv` variant's `FpvCam` with its
`NexusCameraAPI` schema, renders them in the render stage. The FPV camera's world comes from the
catalog scene or from a local `.usdz` path:

```bash
uv run --extra rtx nexus run --vehicle astro_max_fpv --scene powerline --preset sitl --view
```

Every scene states where it sits on Earth. Its `PhysicsScene` prim, `/World/PhysicsScene` in each
shipped scene, applies `NexusSceneAPI` and authors `nexus:geodeticOrigin`: the latitude, the
longitude, and the altitude of the world origin over mean sea level. A run fails on a scene whose
`PhysicsScene` authors no origin.

An override layer moves the origin, as it changes any other declared value. Write a layer that
authors the new origin on the scene's `PhysicsScene`:

```usda
#usda 1.0

over "World"
{
    over "PhysicsScene"
    {
        double3 nexus:geodeticOrigin = (37.7942, -122.3954, 10.0)
    }
}
```

```bash
uv run --extra rtx nexus run --vehicle astro_max_fpv --scene powerline --preset sitl --layer origin.usda --view
```

[Benchmarking](../reference/benchmarking.md) tracks the measured real-time factor of each vehicle
on the shipped scenes. The in-process `ovrtx` RTX rows populate on the next `gpu-benchmark-matrix`
run.

## PX4 as a peer

The PX4 autopilot is an explicit **peer** of the run: a process the run starts, speaks to over MAVLink,
and stops. Vehicle USD files stay Pure Plant and never start PX4 implicitly. Select the bundled `sitl`
preset via `--preset sitl` or `Sim(..., preset="sitl")` to attach `Px4MavlinkController` and launch
managed PX4 Software In The Loop (SITL) for the vehicle's catalog `px4_airframe`. It runs in a container
on Linux or natively on macOS and stops on exit:

```bash
uv run nexus run --vehicle astro_max_base --scene empty --preset sitl
```

**An autopilot started elsewhere.** To fly a PX4 SITL of your own, or a real autopilot on a bench,
turn off the managed `px4_sitl` peer with `--no-peer px4_sitl` or
`Sim("astro_max_base", scene="empty", preset="sitl", peers={"px4_sitl": None})`. You can also attach
`Px4MavlinkController()` with no `px4_sitl` peer:

```bash
uv run nexus run --vehicle astro_max_base --scene empty --preset sitl --no-peer px4_sitl
```

The run starts no PX4 process, logs an info hint pointing to `--preset sitl`, and waits on instance 0's
HIL port, 4560, which a stock `px4 -i 0` dials. The run's receipt records `"px4_sitl"` under
`disabled_peers`. Use `--layer` for physical USD overrides on the vehicle or scene.

**Parameters and missions across runs.** PX4 keeps what it stores, the parameters set from a ground
station and the last mission it accepted, across runs, as a real vehicle keeps them across a reboot.
Set a parameter in QGroundControl, stop the sim, start it again, and PX4 boots with it. PX4 keeps one
store per airframe and instance, in `px4_sitl/store/<airframe>/<instance>/` in the [cache root](#the-cache-root). A
vehicle on another airframe keeps its own. A run takes the lowest free instance, so a restart finds
the store only on the instance it flew on, which another run on the machine can hold. When a store
from an older root-layout PX4 commit runs on a commit using `fs/`, nexus moves persisted state
files, `parameters.bson`, `parameters_backup.bson`, `dataman`, and `dataman.backup`, into `fs/`
once without overwriting existing targets. Running a root-layout commit against a store with files
under `fs/` logs a warning and leaves them untouched.

To start from the values of the airframe alone, ask the run to start clean: `--clean`, or
`Sim(clean=True)`. Every peer that keeps a store empties it first. `NEXUS_CLEAN=1` makes clean the
default for every run in the shell, and project presets setting `runtime.clean: true` also require
`--clean`, `NEXUS_CLEAN=1`, or `NEXUS_TRUST_PROJECT_PINS=1`. The test suite sets `NEXUS_CLEAN=1`,
and the examples start clean, so no test or example flies on what an earlier run stored.

**The PX4 tree.** The PX4 SITL peer pins the PX4-Autopilot commit it flies, in
`nexus_uav/_src/peers/px4_sitl/pin.ref`, which ships in the package. The first managed run on
a machine fetches that commit into `px4_sitl/<commit>/` in the [cache root](#the-cache-root) and builds it there, minutes
once. Later runs rebuild only what changed. Every peer resolves its pin the same way, so PX4 has
the three overrides every peer has:

- An installed plugin sets its pin in `NexusPlugin.pins` or its catalog's `pins:` map, and a project
  overrides both in `nexus.catalog.yaml` under `pins:` with `px4_sitl: owner/repo@<commit>`, see
  [A plugin that adds a catalog](your-own-assets.md#a-plugin-that-adds-a-catalog). Project catalog and
  project preset pins that run code on the host stay blocked until you opt in with
  `NEXUS_TRUST_PROJECT_PINS=1`, select `NEXUS_PX4_BACKEND=docker` or `NEXUS_PX4_BACKEND=native`, or
  override the pin with `NEXUS_<PEER>_REF` or `--peer`.
- `NEXUS_PX4_SITL_REF` overrides every catalog pin and touches no tracked file. It takes a pin of the same form,
  or the absolute path of a checkout of your own, for work on PX4 itself. The run builds and flies
  that checkout and fetches nothing.
- `--peer px4_sitl=<ref>`, or `Sim(peers={"px4_sitl": "<ref>"})`, overrides the pin for one run and wins
  over environment variables and catalog pins alike.

The key, the variable, and the flag take the peer's folder name. A catalog pin entry that names no
known peer fails the run, and so does a pin not in its peer's form. The run receipt records each peer
pin under `peers`, with its catalog path, plugin name, variable, or `"launch"` source, and for a
checkout its checked-out commit.

**The image and native host backend.** `NEXUS_PX4_BACKEND` selects how the peer runs PX4: `auto`,
the default, `docker`, or `native`. Under `auto`, macOS runs natively on the host through
`ProcessPeer` and Linux runs in a Docker container.

- On the `docker` backend, the first run builds the `px4-sitl` toolchain image from the Dockerfile the
  package ships, tagged with a hash of that folder, and rebuilds it only when the Dockerfile changes.
  Container builds mount `px4_sitl/ccache/` from the [cache root](#the-cache-root) at `/ccache` to
  reuse compiled objects across builds unless `NEXUS_PX4_CCACHE=0` turns it off, the commit comes
  from a flight log, or an untrusted project catalog or preset pins it. Set `NEXUS_PX4_PTRACE=1` to add `SYS_PTRACE` and `seccomp=unconfined` to the
  runtime container when attaching a debugger such as `gdb` or `lldb`. Leave it unset for
  least-privilege defaults.
- On the `native` backend, the peer configures and builds an out-of-tree `cmake` build under
  `px4_sitl/native_build/` in the [cache root](#the-cache-root), stages a per-run startup overlay
  under `px4_sitl/etc`, and launches `bin/px4` with no container runtime. Out-of-tree native builds
  leave Docker's `build/px4_sitl_default` untouched. Native builds need `cmake`, `ninja`, a C++
  compiler toolchain, `ccache` when the board enables `CONFIG_MODULES_ZENOH`, and PX4's Python build
  packages, `empy>=3.3,<4`, `jinja2`, `future`, `jsonschema`, `kconfiglib`, `lark`, `pyros-genmsg`,
  and `pyyaml`, available to the active `python3` on `PATH`.

**Inspecting the running PX4 daemon.** Use [`nexus_uav.px4.px4_command`](../reference/api/px4.md)
from Python to run PX4 client applets such as `listener vehicle_local_position -n 1`,
`param show MPC_XY_VEL_MAX`, `commander status`, `perf`, or `uorb top -1` against the running
`px4 -d` daemon on either the Docker or native backend.

**A script in a container.** The daemon that starts PX4 reads each folder the PX4 container mounts
on its own host. Take a script that runs in a container of its own and starts PX4 on the host's
daemon through the docker socket. It binds two folders at the same path inside as on the host: the
PX4 tree, which `NEXUS_PX4_SITL_REF` can name, and the run's folder, which the script names with
`Sim(run_dir=)`. The script's `HOME` stays the container's own, so its caches stay out of the run's
folder.

```yaml
services:
  test:
    network_mode: host
    environment:
      - NEXUS_PX4_SITL_REF=${PX4_TREE}
    volumes:
      - /var/run/docker.sock:/var/run/docker.sock
      - ${PX4_TREE}:${PX4_TREE}
      - ${RESULTS_DIR}:${RESULTS_DIR}
```

```python
with Sim("astro_max_base", scene="empty", preset="sitl", log=True, run_dir=f"{os.environ['RESULTS_DIR']}/run") as sim:
    ...
```

The run creates the folder, and refuses one that holds files already. It writes its recording,
PX4's console and PX4's `.ulg` flight log there and nothing else. A folder the host doesn't have fails
the run before it flies: docker reports `bind source path does not exist` and the path. When a
containerized launcher shares the host with native PX4 runs, mount the host's `/tmp` directory, such
as `/tmp:/host-tmp`, and set `NEXUS_PX4_LOCK_DIR=/host-tmp` so lock probing reads the host's
`px4_lock-<instance>` files.

**Ports.** PX4 SITL numbers every link from its **instance** N. It dials the sim's HIL server on
4560 + N, streams its offboard link to 14540 + N, sends its gimbal link to 13280 + N, and takes N + 1
as its MAVLink system id. The run
picks the lowest instance free on this machine and derives its own addresses from the same number,
so two runs on one machine take two instances and never collide. During `sim.start()`, the run binds
`14540 + N` behind its fault proxy and publishes the proxied UDP client port in
`sim.ports["offboard"]`, along with PX4's system id. Open
[`nexus_uav.px4.OffboardClient`](../reference/api/px4.md) with `OffboardClient.connect(sim, ...)` or
read `sim.ports["offboard"]["port"]` instead of binding `14540 + N` directly.

| Port      | Protocol | Link |
|-----------|----------|------|
| 4560 + N  | TCP      | PX4 → nexus, lockstep HIL: sensors in, actuators back |
| 14540 + N | UDP      | PX4 → the run's offboard fault proxy, forwarding to the proxied client port in `sim.ports["offboard"]` |
| 13280 + N | UDP      | PX4's gimbal manager → the gimbal controller, a MAVLink gimbal device, on a vehicle that carries one |
| 14550     | UDP      | MAVLink telemetry and commands from PX4 to QGroundControl, every instance, omitted when a vehicle wires a serial line to PX4 |
| 9876      | gRPC     | Rerun recording, which nexus **serves** and the viewer **connects** to |

When a vehicle wires a serial line to PX4, as a companion computer's, the run mounts a filtered
`px4-rc.mavlink` over PX4's startup copy. That copy omits the stock UDP ground-station link to
port 14550. PX4 never opens that link, so zero packets leave it during boot or flight. PX4's offboard
link stays active through the run's fault proxy on `14540 + N`, and `OffboardClient` on the proxied
port published in `sim.ports["offboard"]` still sends `MAV_TYPE_GCS` heartbeats at 1 Hz. Link-loss
tests that expect no ground-station heartbeat must not hold an `OffboardClient` open.

PX4 starts up to three serial lines at 3000000 baud. Each line takes its mode and data rate from
its parameter slot: `MAV_0_MODE` and `MAV_0_RATE` for slot 0, `MAV_1_MODE` and `MAV_1_RATE` for
slot 1, and `MAV_2_MODE` and `MAV_2_RATE` for slot 2. Because the filtered `px4-rc.mavlink` omits
PX4's stock UDP ground-station link whenever a run wires serial peers, slot 0 is free
alongside slots 1 and 2. A single wired peer binds to slot 1 by default. Two or three wired peers
require explicit `serial_slots` on `Px4Sitl` or in `peers.px4_sitl.kwargs`, such as
`("Radio=0:noforward", "Companion=1")`, so enabling or skipping peers keeps each peer's slot.
Each slot turns on MAVLink forwarding with `-f` by default. Append `:noforward` to omit `-f` on
that slot so its traffic stays isolated from other links. The peer skips any `serial_slots`
entry whose peer is inactive or not wired. On a clean store, stock PX4 defaults give slot 0 normal
mode at a low telemetry-radio rate, 2000 bytes per second on the pinned PX4 commit unless the
airframe overrides it. Slot 1 defaults to onboard mode and slot 2 to normal mode, both at 150000
bytes per second. A persisted store keeps earlier writes unless you pass `--clean` or
`clean=True`. Set `MAV_0_MODE`, `MAV_0_RATE`, `MAV_1_MODE`, `MAV_1_RATE`, `MAV_2_MODE`, or
`MAV_2_RATE` in `Px4Sitl(params=...)` or preset keyword arguments to match the flight controller, such as
`MAV_0_MODE=0` for a normal radio link or `MAV_1_MODE=11` for low-bandwidth onboard mode.

## Observability in Rerun

Everything lands in **one** recording, app ID `nexus` and recording ID
`nexus`, and every producer writes it **from the sim's own process**:

- **the sim scene**: logged by nexus itself. The blueprint **hides** the ground plane,
  `/sim/model/shapes/shape_0`, **by default** because it occludes the vehicle.
- **framework events**: the `nexus` logger, at `sim/logs/<module>`.
- **PX4's own view of the flight**: its flight log, the `ULog`, which the peer converts with
  [ulog-rrd](https://github.com/breuerpeter/ulog-rrd) and appends to the `.rrd` once PX4 has
  stopped. The vehicle PX4 estimated flies beside the sim's in the Scene, its messages join the Logs
  pane, every topic sits under `px4_sitl/logs/timeseries`, and the default `PX4` tab plots world-frame
  comparison series under `px4_sitl/comparison/*` beside the `ULog` views in file recordings. PX4's
  console, `px4_sitl/console.log`, and the `ULog`, `px4_sitl/<date>/<time>.ulg`, stay in the run's
  folder, both artifacts of the run.
- **test and driver stages**: a driver in the sim's process logs each stage with `nx.logger.info("…")`,
  which writes to the console and, when recording, the Logs pane.

**Serve or file, never both: two flags, `--view` and `--log`, both off.** A run can't produce both
a live gRPC server and a *complete* `.rrd` from one process, because rerun's serve and file sinks are
mutually exclusive, so:

- **`--view`** on the command line, or [`Sim(view=True)`][nexus_uav.Sim]: serve the recording live on
  `:9876` and connect a viewer with `uv run rerun --connect rerun+http://127.0.0.1:9876/proxy`.
  It writes no file, so **save it from the viewer** to keep an `.rrd`.
- **`--log`** on the command line, or [`Sim(log=True)`][nexus_uav.Sim]: write the full `.rrd` to disk.
  `uv run nexus run` logs its path, and a driver reads it from `sim.artifacts()`. Use it for CI,
  or when something else holds `:9876`.

The tool refuses `--view` and `--log` together, and `Sim` raises `ValueError`. A run with neither
records nothing: it serves nothing and writes no `.rrd`, so it runs at full headless speed.

Both modes carry the same content, PX4 included: there is no second recording and no merge step.

## The cache root

Every file nexus keeps across runs lives in one folder, the cache root. It's `$NEXUS_CACHE_DIR` when set, else `$XDG_CACHE_HOME/nexus`, else `~/.cache/nexus`. Each kind of file has a folder under it:

| Folder | What it holds |
|---|---|
| `logs/<stamp>-<pid>/` | each run's folder, when a script names none |
| `px4_sitl/<commit>/` | the PX4 tree the peer fetched and built |
| `px4_sitl/ccache/` | persistent `ccache` objects for Docker PX4 builds, off when `NEXUS_PX4_CCACHE=0` |
| `px4_sitl/native_build/` | out-of-tree native host `cmake` builds |
| `px4_sitl/store/<airframe>/<instance>/` | what PX4 stores across runs |
| `ovrtx/` | the ovrtx driver's shader cache |
| `assets/` | the asset cache of an installed package, which `$NEXUS_ASSET_CACHE` moves on its own |
| `recordings/` | the named recordings of the examples |

The PX4 runtime container mounts the PX4 tree, the store, and the run's folder at the same path they have on the host. The Docker build container also mounts `px4_sitl/ccache/` at `/ccache` when writable. A script can run inside a container and start peer containers through the host's Docker daemon. It then sets `NEXUS_CACHE_DIR` to a folder it binds at that folder's host path, so each mount's source exists on the host. Instance locks live in `<tempdir>/nexus/instances/`, `/tmp/nexus/instances/` on Linux, and `NEXUS_INSTANCE_LOCK_DIR` moves them, so runs under different home directories and users share one namespace.

## Gotchas

!!! note "One PX4 per instance"
    On the Docker backend, each run's container carries the run's own name,
    `nexus-px4_sitl-<pid>-<instance>`, and the run removes it on exit, so a second run stops nothing
    of the first. A second run takes the next free instance. A run killed without its teardown, a
    closed terminal or a harness's timeout, leaves its PX4 container running, and the next run on
    that instance removes it. An orphaned native `px4` process holds its host lock file
    `/tmp/px4_lock-<instance>` until it exits, or leaves an unreadable lock behind. Later runs on
    either backend skip that instance when they share that lock directory. Set `NEXUS_PX4_LOCK_DIR`
    in containerized launchers. Stop the orphaned `px4` process or remove the
    stale lock to free the instance. Two runs that fly autopilots started elsewhere both
    need port 4560, so the second fails and names the process that holds it.

!!! note "Use `uv run rerun --connect …`, never a bare `rerun`"
    Two reasons. **First,** nexus hosts the Rerun gRPC server on 9876, and the viewer is
    a client. A bare `rerun` opens *its own* server on 9876 and wins the
    port, so nexus's sim data goes nowhere. **Second,** Rerun
    couples the viewer and SDK versions: `uv run rerun` launches the bundled,
    version-matched viewer, whereas a global `rerun` might be a different version.

!!! note "Agent-driven viewer over the Model Context Protocol (MCP)"
    The checked-in `.mcp.json` registers Rerun's MCP server, `uv run --extra rerun rerun viewer-mcp`,
    with Claude Code. An agent can then open recordings, seek the timeline, and take
    screenshots itself. The MCP server controls a separately running viewer over gRPC.
    On a machine without a display, start one with `uv run rerun --headless`.

!!! note "Preflight: strong magnetic interference"
    The `none_astro_max` SITL airframe ships generic parameters, with no real
    mag calibration, so QGroundControl shows a *Strong magnetic interference* preflight
    warning. Expected in SITL. It doesn't block flying.
