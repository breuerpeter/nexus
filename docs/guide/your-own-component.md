---
description: "Ship a component of your own: its schema plugin, its class on the one contract, its registration, its peer and its peer's fake, with PX4 as the worked example."
---

# Bringing your own component

A project beside nexus adds a component the way the framework adds its own. It ships three things. A
schema declares the component in a vehicle's Universal Scene Description (USD) file. A class fills
the one component contract. An entry maps the schema to the class. Nothing in nexus changes,
and the project patches nothing. PX4 is the worked example throughout. It's the flight controller nexus
ships, and it lives in its own folders as a project's component would.

## The schema

A component is one applied API schema on the prim it belongs to. The schema comes from a USD schema
plugin with no compiled code: a `plugInfo.json` and a `generatedSchema.usda` at the root of your
package, as [Newton's schema package](https://github.com/newton-physics/newton) ships its own. The
attributes of the schema, in the `nexus:` namespace, are the keyword arguments of your class. The
schema includes its [role](../design/concepts.md#role) schema as a built-in, `NexusControllerRoleAPI`
for a controller, so the builder places the component by its role and never by the methods of its
class. The [schema reference](../reference/schemas.md) lists the shipped schemas and their
attributes, and `nexus_uav/_src/usd/generatedSchema.usda` is the file to copy from.

`NexusPx4API_1` is PX4's. It applies to a `Scope` under the vehicle's root prim, states the controller
role, and authors no attribute. The airframe PX4 boots belongs to its peer's schema,
`NexusPx4SitlAPI`, on a `Scope` of its own.

## The class

Every role fills the same contract, [`Component`](../reference/api/components.md). Subclass it, state
your per-tick work in `stages()` as a list of `Stage`, and override the lifecycle members you have.
Each stage declares the `Signal`s it reads and writes. A device stage joins the captured CUDA graph,
and a host stage runs between replays. The loop wires the signals before any stage runs, so a reader
takes what a writer of the same name writes. A pair that disagrees on the type or the shape stops the
run before it starts.

```python
import numpy as np
import warp as wp

from nexus_uav import Component, ImuSample, Signal, Stage


class HoverController(Component):
    """Reads the IMU and writes one command per rotor on the host."""

    def __init__(self, *, throttle: float = 0.5):
        self.throttle = throttle
        self.imu = Signal("imu", ImuSample, shape=(1,))
        self.controls = Signal("controls", wp.float32, shape=(1, 4))

    def stages(self) -> list[Stage]:
        return [Stage("act", "host", self._act, reads=(self.imu,), writes=(self.controls,))]

    def _act(self, tick) -> None:
        self.controls.write(np.full((1, 4), self.throttle, dtype=np.float32))
```

The keyword arguments are the attributes of the schema, `nexus:throttle` here. A component reads
only the attributes of its own schema. What it needs from another component arrives at run time as a
signal, the way the controller's `controls` reach the ESCs and each ESC's `voltage` reaches the motor on
its body. No component takes a value from a schema applied beside it, and the build fails a class that
tries. A signal one component writes reaches every reader by its name. A signal more than one
component writes, as four ESCs write `voltage`, reaches a reader through the relationship its schema
declares, `nexus:inputs:<signal>`. When the file leaves that relationship empty, the input takes the
writer on the reader's own prim. So a rotor's motor finds its ESC with nothing in the file, and the
vehicle authors the relationship only where the pairing isn't the prim. A vehicle declares one or more
components of each role, each controller, estimator and guidance on a `Scope` of its own. A vehicle with
two controllers, a flight controller and a gimbal controller, has two writers of `controls`. It authors
`nexus:inputs:controls` on every ESC and actuator that reads them, and the relationship targets the
controller's `Scope`. The `controls` signal of a controller is as wide as its actuators,
and the command elements read the leading part of it.

The contract has nine more members. `from_usd(ctx, attrs)` constructs the component from a
[`BuildContext`](../reference/api/components.md) carrying the single opened USD stage, finalized
model, prim path, seed, run instance, and `nexus:inputs:*` targets, plus the snake-case schema
attributes. The default forwards `**attrs`. A prim's path is its label in the model, so a
controller finds a joint by the path its connection names, as the gimbal controller does. `connect`
opens what the component needs for the run, a port or
a model, and takes the link of each peer the class requires, keyed by the peer's name. `close`
releases what `connect` opened. `attached` reads false until the peer the component waits on has
dialed in, so the loop connects it after the capture and holds the sim clock until then. `requires`
names the peers the class needs, which the builder starts. `ports` names
the links the component knows of that leave the run, which `sim.ports` lists. `artifacts` names the
files the component leaves for a reader. `set_logger` takes the `ScopedLogger` view a recording sink
hands over, or `None`, for live overlays such as guidance markers or a controller horizon.
`recording_metadata` returns a static descriptor mapping after `connect`, such as camera mount and
pinhole optics, so a recording sink can configure its views before frames arrive. The
Recorder keeps every fixed-width
signal itself, and a script reads it by path, `sim["vehicle/controllers/<name>/controls"]`, where
`<name>` is the name of the controller's prim in lower case.

`Px4MavlinkController`, PX4's controller, is the shape to copy for a component with a peer. It binds
the Hardware In The Loop (HIL) port in `connect` and reads `attached` from the link. One host stage
per tick exchanges the samples of the sensors for the controls of PX4. It names its `ULog` in
`artifacts` and closes the socket in `close`.

A sensor's class overrides `from_usd(ctx, attrs)` to take `ctx.model`, its
[site](../design/concepts.md#site) at `ctx.prim_path`, and its deterministic noise seed at `ctx.seed`
alongside the snake-case attributes of its schema in `attrs`. It reads the body it rides, its mount
and the world's values from the model, as Newton's own sensors do. A sensor whose class requires a
peer or in-process service, as the RTX cameras require the render stage, takes it in `connect`.

```python
class RangeSensor(Component):
    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(ctx.model, ctx.prim_path, seed=ctx.seed, **attrs)

    def __init__(self, model, site: str, *, seed: int = 0, noise: float = 0.01, rate: float = 0.0): ...
```

## The registration

Installing your package registers it through one `nexus.plugins` entry point returning a
`NexusPlugin` manifest. `import nexus_uav` registers your schema plugin with OpenUSD without importing
heavy runtime code, and the [registry](../design/concepts.md#registry) resolves each schema lazily:

```toml
[project.entry-points."nexus.plugins"]
my_project = "my_project.plugin:PLUGIN"
```

```python
from nexus_uav import NexusPlugin

PLUGIN = NexusPlugin(
    name="my_project",
    components={"HoverAPI": "my_project.hover:HoverController"},
)
```

A class a script defines rather than installs goes in through `register("HoverAPI", HoverController)`.
A test maps a schema to a stand-in without touching the install table. It hands the run a registry of
its own, `Sim("my_quad", scene="empty", registry=Registry({"HoverAPI": StandIn}))`. The rows of that
registry answer first, and the install answers the rest.

## The peer and its fake

A [peer](../design/concepts.md#peer) is a service or process the run starts and stops: a container,
a virtual machine, a bare process, or a pure-Python in-process bridge such as `SerialBridge`. It
fills the [`Peer`](../reference/api/components.md) contract. `start` blocks until the peer runs, or
raises naming why. `stop` is idempotent. `alive` says whether the peer still runs, and `artifacts`
names the files it leaves. The loop calls `alive` during setup and on every steady tick, so `alive` must be
non-blocking. Optional `confirm_alive` runs one bounded fresh check during setup before warm-up, on
terminal ticks, or when a host stage reports loss. Optional `lost_reason` separates lost monitoring
from a clean exit, and optional `warm_up(state)` runs once against the settled initial state after
graph capture and before waiting components connect. The run
owns every address a peer uses and hands the peer its ports, so two runs
on one machine never collide. A link that leaves the run shows in `sim.ports`, and the death of a
peer reaches the loop through `alive` or its link.

A vehicle declares a peer with a schema of its own, on a `Scope` of its own under the root prim.
The registry maps the schema to the peer's class, as it maps a component's. The schema states no
role: its class is a peer, and so the build sorts it from a component. Every peer defines
`from_usd(ctx, attrs)` on the [`Peer`](../reference/api/components.md) contract, taking the
per-prim [`BuildContext`](../reference/api/components.md) and the snake-case attributes of its
schema in `attrs`. That context carries `ctx.pin`, `ctx.run_instance`, `ctx.run_dir`, `ctx.files`,
`ctx.vehicle_file`, `ctx.scene_file`, `ctx.scene_start`, `ctx.cache_dir`, `ctx.clean`,
`ctx.serial`, `ctx.inputs`, and `ctx.input_names`. `ContainerPeer` defines `from_usd` for container
peers by forwarding those fields as `pin`, `instance`, `log_dir`, `files`, `cache_dir`, and `clean`,
plus `serial` and `inputs` when wired. A peer that keeps a store across runs, as a
companion computer keeps its disk, keeps it under `<name>/` in the [cache root](running.md#the-cache-root) and empties it first when
`clean` is true. A peer or service a class requires, as an RTX camera requires `ovrtx`, the registry maps by that
name. The class states its `name`, the key its pin takes under `pins:`, and `check_pin`, which fails
a pin not in its form and returns the pin it checked. It states `clock`, how it keeps time: `stepped`,
`on_request` or `free`, per [Peer](../design/concepts.md#peer). A run that declares a free-running
peer needs `--rtf 1`, and fails before any peer starts without it. It can state `instance_free`, which says whether an instance is free for it, or the optional
class method `instance_free_for(attrs)`, which returns an instance check honoring authored schema
attributes such as a custom port. It can also state `ports`, the links it knows of that leave the
run. Setting `static_ports = True` marks `ports()` safe to call before `start()`, so the builder
rejects duplicate live port names or overlapping listener ports on the same protocol before any peer
starts. Optional `reserved_ports()` on a peer or component declares internal or fake-mirrored listener
ports checked alongside `static_ports` before any peer starts. Dynamic peers that bind ephemeral ports
in `start()` omit `static_ports`, and the loop checks their ports after `start()`. Two peers can't publish the same live port name or overlapping
listener addresses. Optional `set_peer_ports(ports)` opts a peer into second-pass startup after components connect and
fault proxies bind. Pass-two peers start in USD declaration order. Each receives a frozen snapshot
of live post-proxy and non-suppressed reserved ports from components, pass-one peers, and earlier
pass-two peers before `start()`. The run then binds fault proxies for any new ports it publishes.
Pass-two peers can't define `warm_up(state)` and can't override or suppress any port key owned by
a component or another peer. Setting `unique_per_run = True` rejects duplicate declarations of
the same peer kind on one vehicle before
any peer starts. A peer that talks to another peer over a serial line, as a companion computer
talks to PX4, declares the line in its schema as a relationship `nexus:serial:<line>`. Setting
`"nexusOpenSerial": true` on the schema type in `plugInfo.json` lets a peer accept any
`nexus:serial:<name>` relationship instead of one fixed line name. The vehicle targets the prim of
the peer at the other end. The run then hands it the path of its end in `ctx.serial`, or `serial` on `ContainerPeer`,
by the line's name, per [Link](../design/concepts.md#link). A peer that takes a component's output,
as a companion computer takes a camera's frames over a USB cable, declares each input in its schema as
a relationship `nexus:inputs:<signal>`. The vehicle targets one or more prims whose components write
that signal. The loop hands the peer each writer's value once per tick, after the writers, through
`take(signal, writer, value)`, with the writer's instance name. The run passes the peer
`ctx.input_names`, forwarded as `inputs` on `ContainerPeer`: each input's signal to its writers'
instance names, in the order the relationship targets them. So the peer knows its writers before any
of them writes. The peer's `take` is its end of the
link, and the peer decides what it makes of a value and how it carries it. The loop hands a host value
once, on the write that produced it, so the peer takes each frame once at the camera's rate. It hands a
device value every tick, since a kernel writes it every tick. A `take` that raises fails the run naming
the peer. A run's override layer drops a declared peer by deactivating its scope, `active = false`.

Every peer ships a fake: a class on the same contract that speaks the links of the peer in-process
and starts no process. A test flies the component against it in seconds. PX4's is `Px4Fake`,
which answers the HIL link with a fixed command. A fake of a peer with an input offers the same `take`
and drops what it takes. A test hands the row of the fake to the run through the registry, as it hands
a stand-in component.

Peers with external binaries, checkouts, or images pin what they run in `pin.ref` in their own
folder, with the pin on line one, while pure-Python in-process peers need none. A plugin overrides a
pin in `NexusPlugin.pins` or its catalog `pins:` map, a project overrides both in `nexus.catalog.yaml`
under `pins:`, `NEXUS_<PEER>_REF` overrides catalogs, and `--peer` overrides everything. Project catalog and project preset pins that run code on the host require `NEXUS_TRUST_PROJECT_PINS=1`,
`NEXUS_PX4_BACKEND=docker` or `NEXUS_PX4_BACKEND=native`, or an override via `NEXUS_<PEER>_REF` or
`--peer`. Project presets that enable `runtime.clean: true` also require `--clean`, `NEXUS_CLEAN=1`,
or `NEXUS_TRUST_PROJECT_PINS=1`. The run
receipt records each pin and its source. A peer that no source pins runs with none. Every run fails on
a pin entry that names no peer the install knows, so a typo fails before launch. The install knows a
peer by its schema type `"nexusPeer"` in `plugInfo.json` paired with a `NexusPlugin.peers` mapping, or
by a direct peer key in `NexusPlugin.peers`. A run that never starts your peer still accepts its pin
entry and imports nothing of its class.

A peer whose process is one container subclasses
[`ContainerPeer`](../reference/api/components.md), as the shipped peers do. The subclass states
its `name`, the peer's kind, and `run_options`, what its container runs: the image, the command and
the other keywords of the docker SDK's `containers.run`. The class does the rest. It removes a
leftover container of the peer's name, then runs the container under that name with the label
`nexus.peer=<name>`. It streams the console into `<name>/console.log` in the run's folder. It
removes the container at `stop`, and watches container liveness on a background thread so per-tick
`alive` never blocks the loop. A peer that ships its own build
context builds its image with `ensure_image`. That tags the image by a hash of the folder, so it
builds once per machine and again when the folder changes.

```python
from pathlib import Path

from nexus_uav import ContainerPeer, ensure_image

IMAGE_DIR = Path(__file__).with_name("image")


class Radio(ContainerPeer):
    name = "radio"

    def __init__(self, *, instance, log_dir, **run):
        super().__init__(instance=instance, log_dir=log_dir)

    def run_options(self):
        return {"image": ensure_image(IMAGE_DIR, "radio"), "command": ["radio", "--serve"]}
```

Every peer's files live under a folder named for it in the run's folder, its console as
`console.log` there. PX4's are under `px4_sitl/`, its `ULog` beside the console, and the render
stage's console is under `ovrtx/`.

## What an integration exports

A project that ships a component also ships the names a script needs to command it, in a namespace
of its own. PX4's is `nexus_uav.px4`. It holds `OffboardClient`, the client a script opens on the
offboard link, and `Plan`, `MissionItem` and `read_plan`, the mission a script uploads, with the
`NAV_*` and `FRAME_*` constants a mission item names. Each lives in PX4's own folder, and the
namespace only re-exports them, so the generic surface, `nexus_uav`, names nothing of PX4. That list
is the whole of what an integration exposes. Its classes stay where they live, and a script imports
the few names it spells.
