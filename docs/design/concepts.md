---
description: "Live system contracts and code-level terms in nexus, defined once in the words the code uses, paired with Glossary for pure domain vocabulary: runs, loops, ticks, stages, signals, components, roles, peers, links, declaration, and recording."
---

# Concepts

This page defines the live system contracts and code-level terms the design pages use, once. For
pure domain vocabulary independent of implementation details, see [Glossary](glossary.md). The other
design pages link here instead of defining a contract term again. A change that adds, renames, or
removes a live concept updates this page in the same pull request, and a rule in the `Project` Vale
style flags each word a change retires.

## A run

### Run

One flight of one vehicle in one scene, from build to teardown. A run names its vehicle and its
scene, by catalog name or by local Universal Scene Description (USD) path, and can compose an
override layer over the vehicle and the scene.
It records what it flew in its receipt, a `TestedConfig`.

### Sim

`Sim` is the public entry to a closed-loop run. It builds a run from its arguments, the vehicle, the
scene, the catalog, the override layer and the registry, and drives the loop on the caller's thread, one
tick per `step`. A script reads the run through it: any recorded [history](#history) by indexing the
run with the history's path, `sim["vehicle/sensors/imu/imu"]`, a [signal](#signal)'s live value by the
same path, `sim.read(path)`, the sim time through `sim.time`, and the port map through `sim.ports`.

### Open-loop rollout

A batched, controller-free trajectory evaluation over `N` parallel copies of one vehicle, entered through
`rollout_open_loop`. Unlike a `Sim` run, an open-loop rollout starts no [peers](#peer) and opens no
recording sink. It replays a caller-supplied actuator command trace from explicit `RolloutState` initial
conditions over `NewtonPhysics`, `RotorPropulsion`, and `TickEngine`, and returns batch-first `NumPy`
trajectories in `RolloutResult`.

### Catalog

The list of named vehicles, reusable layers, scenes, run presets, and peer pins a run resolves by name,
the class `Catalog`. Each entry pins a content-addressed Universal Scene Description (USD) file by
`url` and `sha256`, references a local file via relative `path:`, or names a base entry and the
[layers](#layer) over it. A run loads its catalogs with uniform precedence: the bundled
`nexus_uav/_src/config/catalog.yaml`, then installed plugins via `nexus.plugins`, then a project's
`nexus.catalog.yaml` or `--catalog`. Each tier extends the ones below it, and collisions between
installed plugins fail loudly. [Your own assets](../guide/your-own-assets.md) says how a run finds them.

### Layer

A USD file a run composes over a vehicle or a scene. Layers without `mount` stack as OpenUSD sublayer
overlays for airframe-specific overrides. Reusable physical payloads set `mount` to a named vehicle mount
prim and compose via OpenUSD `AddReference` links, mounting cleanly across vehicles with distinct root
prims. Reusable layers live in the catalog's `layers:` map, and repeatable `--layer` flags or
`Sim(layers=...)` compose over vehicle and preset layers, strongest first. The receipt records the
base file, vehicle layers, and launch layers with each sha256.

### Plugin

A downstream package discovered through the single `nexus.plugins` entry-point group, returning a typed
`NexusPlugin` manifest. One manifest registers any combination of a catalog file, peer pins, components,
peers, recording sinks, run presets, and scheme-keyed asset auth callbacks. String `"module:Symbol"`
targets stay lazy until a run needs them. Installed plugins override bundled defaults while staying below
project catalogs, and collisions between installed plugins fail loudly.

### Run preset

A named bundle of controllers, peers, layers, runtime settings, and output flags declared under `presets:`
in a catalog or on `NexusPlugin.presets`, represented by `PresetSpec`. A run selects one with
`--preset <name>` or `Sim(preset=...)`, composing software stacks orthogonally onto any physical vehicle.
Explicit command-line flags and `Sim(...)` keyword arguments always override preset fields, while peer
pins from a preset keep the precedence tier of the catalog source that declared the preset.

### Builder

The code that turns a launch into a run, `build_from_launch`. It resolves the launch against the
catalog and fetches its assets. It opens the composed vehicle USD stage once and creates a
[build context](#build-context). It then builds the physics and each declared component through the
[registry](#registry) via `from_usd`, starts pass-one peers, leaves pass-two peers for the loop's
[start](#start), and hands the loop its parts.

### Build context

The immutable build-time record `BuildContext` handed to every component and peer `from_usd(ctx, attrs)`
factory. It holds the opened vehicle USD stage, finalized Newton model, prim path, instance name,
run instance index, and per-prim deterministic seed. It also holds read-only `inputs`, `serial`,
and `pins` mappings, the run and cache directories, and the clean flag. Every role constructs
through this one factory instead of role-specific constructor flags.

### Loop

The fixed-order loop that runs a run's ticks, the class `Loop`. It lays the components'
stages out in its ring, captures the segments on CUDA, runs ticks until the run ends, and tears the
run down.

## The tick

### Tick

One control step of the loop: each stage in the ring runs once, and the physics steps its
substeps. `Tick` is the loop's own context, which it hands every stage: the time and the physics
state. A value one component passes to another, such as a sensor's sample, is a [signal](#signal),
not a field of the tick. The sim time is a whole number of nanoseconds, the tick count times the tick,
and the first tick is step one. Every row a tick records describes the state at the tick's time.

### Start

The ring without the clock's stage and the physics substeps. The loop runs it once over the settled
state at sim time zero, ahead of any capture. It records the first row, and the first tick's step applies
the controls it computes. A sensor's host stage stays out, along with each host stage of a component
that waits on a [peer](#peer) and the wired-input stages of deferred pass-two peers. After graph capture,
the loop runs any optional `warm_up(state)` hook on its links and pass-one peers against that settled
state, connects waiting components, and binds port fault proxies. If the run has no pending stop request,
the loop then starts deferred pass-two peers defining `set_peer_ports(ports)` in USD declaration order.
Each pass-two peer receives a frozen snapshot of live post-proxy and non-suppressed reserved sibling
ports, and the loop binds fault proxies for any new ports it publishes. While a waiting peer boots, the
loop holds the clock until the peer dials in, then runs ordinary ticks until its first answer.

### Stage

One unit of a component's per-tick work, a `Stage`. A device stage is a launch over persistent
device buffers, which a CUDA graph replays. A host stage runs on the host between graph replays: a
peer's exchange, a solve, or an inference. The [start](#start) runs most stages once before the first
tick.

### Ring

The stages one tick runs, in the loop's fixed order. The clock's stage comes first. Once per physics
substep, `clear`, the command elements, the force elements, and `step` follow. Then `state` writes the
plant's outputs: one signal per body and one per joint. The sensors, the estimator, the guidance, and the
controller follow, over the state the step left, and the record stage comes last. `build_ring` lays the
ring out.

### Segment

A maximal run of device stages between two host stages of the ring. On CUDA the loop captures each
segment as one CUDA graph and replays it every tick. With no host stage the whole ring is one
segment. [Execution](execution.md#stages-and-segments) says how the loop cuts and replays them.

### Signal

A named, typed value that one component writes and others read on the tick, a `Signal`. Each
stage declares the signals it reads and writes. Before any stage runs, the loop wires each input
to an output of its name and hands the writer and each reader one buffer. Where more than one
component writes a signal, a reader takes the one a [connection](#connection) names, and a list input
takes every writer's. A device stage reads a list input too, one device buffer per writer.
Device signals record automatically unless declared with `record=False`, such as high-bandwidth
batched image buffers. A device signal can pair with a companion float timestamp via `time_signal`
on the same stage so an `off` fault freezes both while `stuck` lets the timestamp keep advancing.
[Execution](execution.md#signals) says where a signal's buffer lives and what the loop checks.

### Connection

A relationship `nexus:inputs:<signal>` on a reader's prim, which the reader's schema declares. Its
target is the prim of the component the reader takes that signal from, such as the one of two IMUs the
estimator reads, or a body's or joint's prim, whose pose or coordinates the plant writes, such as the
body an estimator's `pose` reads. A reader of the vehicle's pose with no connection takes the base body.
Newton's `NewtonMimicAPI` names the joint it follows the same way, with `newton:mimicJoint`.

## The parts of a run

### Component

A class in the loop's process that fills one role in the tick, a subclass of `Component`, the one
contract every role fills. A component declares its tick-ring `role` on the class and states its
per-tick work as stages, each declaring the signals it reads and writes. It can also override `bind(ctx)`
to inspect the finalized Newton model, stage, rotors, or active peers before signal wiring. Other hooks
include `connect` and `close` for run resources, `set_logger` for a `ScopedLogger` view, `attached` for
peer lockstep readiness, `requires` for required services, `artifacts` for output files, and `name` for
its instance label. Physical hardware components build from USD schemas through `from_usd(ctx, attrs)`,
while software components enter directly through `Sim(components=[...])`, presets, or the command-line
tool.

### Role

What a component does in the tick. The role fixes where the component's stages run in the ring. The
contract is the same for every role. Every `Component` subclass declares its `role` in Python as a class
attribute: `"sensor"`, `"estimator"`, `"guidance"`, `"controller"`, `"command"`, `"actuator"`, or
`"force"`. A run can hold one or more components of each role: a drone that carries a flight controller
and an onboard gimbal controller holds two controllers. Where two components write one signal, each
explicit reader names its writer with `nexus:inputs:<signal>` in USD or `inputs=` in Python. Open rotor
ESCs bind automatically to the run's attached flight controller. The builder places every component by its
Python `role`, never by USD marker schemas or duck-typed methods.

| Role | What it does |
|---|---|
| Sensor | samples the plant and writes its sample, a signal of its own type stamped with its sim time: an Inertial Measurement Unit (IMU), a Global Positioning System (GPS) receiver, a camera |
| Estimator | turns the sensors' values into the estimate, the vehicle's pose and twist that the guidance and the controller read in place of the physics state. The one that ships, `GroundTruthEstimator`, hands on the true pose and twist the plant writes for the base body, or for the body a connection on its prim names |
| Guidance | turns a mission into the setpoint a controller tracks |
| Controller | turns the estimate, or the sensors' samples, into its controls, one command per actuator it drives |
| Command element | turns the controls into Newton's control inputs, such as the rotors' speed targets |
| Force element | adds body wrenches to the shared `body_f` buffer from the current state, such as the propellers' thrust. It adds and never assigns, so two on one body both act |

The fixed parts, the clock and the physics, keep contracts of their own, which no project implements.

### Plant side and flight stack

The plant side stands in for the real drone and its world: the physics, the command elements,
the force elements and the sensors, which read and write Newton's state in place. The flight stack
is what a real drone carries: the estimator, the guidance, and the controller, which see the plant
only through the sensors. Two parts of it read the physics state instead: the ground-truth estimator,
to stand in for a real estimator, and PX4's controller, to send PX4 its ground truth. The line between them is where real drone code stops and the simulation takes over,
[Real system ↔ simulation](real-vs-sim.md).

### Physics

The part that steps Newton's model, `NewtonPhysics`. Its `step` steps every
[actuator](#actuator) the vehicle declares, then the solver. It's a fixed part alongside the clock and the
Recorder: the framework's own, configured by settings, never declared.

### Actuator

A [role](#role): the component that turns a signal into torque on a joint. Its stage
runs each substep after the command elements and before the force elements, the direction the hardware
runs. It adds its torque into the joint efforts, which [physics](#physics) zeroes when the substep
starts. Two ship. A rotor's motor turns its ESC's voltage into torque, and builds Newton's actuator in
code from the constants of its own schema. A torque motor sits on the prim of a joint that a controller
of its own moves, as the gimbal controller moves the three joints of a camera gimbal. It turns one command
of the controls, a current command, into torque in a kernel of its own. A nexus actuator is the one way to drive a joint: the build fails a `NewtonActuator` prim. The
controls carry one command per actuator.

### Peer

A service or process a run starts and stops on the `Peer` contract. It speaks to the sim or external
clients over a real protocol. Most peers run outside the loop's process as a container, a virtual
machine, or a bare process, such as PX4 Software In The Loop (SITL). Pure-Python in-process peers,
such as `SerialBridge`, fill the same contract with no external binary or `pin.ref`. Each peer lives
in one folder under `nexus_uav/_src/peers/` and ships a fake that speaks its links.
[Conventions](conventions.md#how-a-peer-enters-a-run) says how a peer enters a run: explicitly via
`--preset`, `--peer`, or `Sim(peers=[...])`, or as a required service via `Component.requires`, never
implicitly from USD. Each peer states
how it keeps time in its `clock`, one of three ways. `stepped`: a component steps it each tick, as PX4
SITL runs on the sim time the lockstep link carries. `on_request`: it answers a request or forwards
traffic on demand with no wall-clock timer of its own. `free`: it runs on its own wall clock,
as a companion computer under an emulator does. Sim time and a free-running peer's clock agree only
while the run paces at a real-time factor of 1. So a run that launches a free-running peer fails at any
other factor before any peer starts, and warns once when its live factor falls below 0.95.

### Link

The defined protocol between a component and a peer, or between two peers. The PX4 controller and
PX4 SITL share the Hardware In The Loop (HIL) link. The offboard link leaves the run for a script. A
serial link joins two peers as a serial line joins a companion computer or radio bridge to the flight
controller. The caller peer states its serial target in Python or preset configuration, such as
`SerialBridge(autopilot="px4_sitl")` or `Companion(autopilot="px4_sitl")`. The run creates each link,
two pseudo-terminals joined, before any peer starts, and hands each peer the path of its end. PX4 SITL
starts a MAVLink instance on each of its ends, matching explicit `serial_slots` when two or more serial
peers connect. A peer also binds to physical sensor outputs by sensor name, such as
`OusterUdpPeer(lidar="Lidar", imu="Imu")` or `Companion(cameras=("Cam0",))`. The builder resolves those
named physical sensors and adds one host stage per wired peer in the `link` role after every writer of
the tick. That stage hands each writer's value to the peer through `take(signal, writer, value)`.

### Render stage

The stage and the renderer a run draws its RTX sensors with, in the loop's process. An ovstage stage
holds the run's scene and vehicle files, and an ovrtx renderer draws it. It runs in no process of its
own, so it's no peer. The RTX sensors' class requires it by the name `ovrtx`. The build makes it once
per run, as it makes a required peer, and the loop hands it to each sensor at `connect`. After graph
capture and before waiting components connect, the loop calls its `warm_up(state)` hook against the
settled initial state so shaders, textures, and `ovnewton` kernels compile before lockstep starts. At a
tick where a sensor is due, it poses the model's bodies, steps the renderer once, and hands each due
sensor its output.

### Port map

`sim.ports`: each link that leaves the run, by name, with the address a script opens its client on,
such as `sim.ports["offboard"]`. The run owns every address,
[Conventions](conventions.md#who-owns-an-address). The optional `--control-port` loopback Hypertext
Transfer Protocol (HTTP) control endpoint of `nexus run` sits outside `sim.ports`. External tools
use it to inspect run state, read the port map snapshot, inject faults, or stop the run rather than
connecting to a vehicle link.

## Declaration

### Schema

An applied USD API schema from the plugin in `nexus_uav/_src/usd/` that declares a component on a
prim, such as `NexusImuAPI`. Its `nexus:` attributes are the class's keyword arguments, and the
[schema reference](../reference/schemas.md) lists them.

### Site

Newton's placement point on a body. It's a massless shape of the model with the `SITE` flag, which
collides with nothing, at an offset and a rotation in the body's axes. Its label is its prim's path.
A sensor's prim is a site. Its schema includes `NewtonSiteAPI` as a built-in, so the importer loads
the geometry prim the schema sits on as one. The sensor's class reads its body and its mount from
the model's arrays, as `newton.sensors.SensorIMU` does.

### Origin

Where the scene's world origin sits on Earth: the latitude, longitude and altitude its `PhysicsScene`
authors as `nexus:geodeticOrigin`. The importer reads it into the model as a world value. The same
prim can author the magnetic field, the air pressure at sea level and the temperature beside it.
The build derives the field from the origin where the scene authors none. A sensor reads them from
the model, and an override layer composed over the scene moves the origin.

### Registry

The map from each name a run resolves to its class, `Registry`, a component's schema and a peer's
alike. The own rows of a registry answer first, and the install answers the rest. Bundled framework
entries sit below every installed `NexusPlugin` in the `nexus.plugins` entry-point group, and `register`
adds a class a script defines. A test hands the run a registry of its own, with its stand-ins and its
fakes as rows, through `Sim(registry=...)`.

## Recording

### Recording sink

The pluggable output contract a run streams recordings to, `RecordingSink`. The loop drives a sink
through `on_start`, `write_block` each time the Recorder's staging buffers drain, `log_frame` when
a sensor writes an `Image` or `PointCloud`, and `on_stop` at teardown after the final block
flushes. The built-in `RerunRecordingSink` writes the Recorder's histories and sensor frames to a
Rerun `.rrd` file or a live viewer, and hands each component a `ScopedLogger` view for live
overlays, [Logging](../reference/api/logging.md#entity-paths). Pass a custom sink through
`Sim(..., sink=...)`, or omit `log`, `view`, and `sink` for a headless run that never imports Rerun.
External packages advertise recording sinks on `NexusPlugin.sinks` under the `nexus.plugins`
entry-point group, which ships with `rerun`, and scripts register sinks in process via
`register_sink`, discovered lazily through `list_sinks` and `resolve_sink` in `nexus_uav.sdk`.

### Recorder

The fixed part that keeps a history of what a run records each tick: each device [signal](#signal) a
component writes unless declared with `record=False`, the plant's bodies and joints among them. The
loop hands it the recorded signals once it wires the ring.
No component records itself. A script reads it during and after a run, and the active
[recording sink](#recording-sink) writes its blocks out.

### History

The rows the Recorder keeps for one signal over a run, each stamped with its sim time: `history()`
reads them oldest first as one structured array, and `history()[-1]` is the newest row. A
history sits under its writer's path then the signal's name, `vehicle/sensors/imu/imu`, and the
plant's under `vehicle/body/<label>` and `vehicle/joints/<label>`. Every history's rows read as
records of `t` then the quantities the signal's type declares. A device kernel writes each
tick's row into the history's staging buffer, a few thousand rows. Each time the buffer fills, the
rows drain onto host blocks that grow with the run. So device memory stays fixed and the Recorder
drops no row.
