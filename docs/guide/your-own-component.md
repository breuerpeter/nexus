---
description: "Extend nexus in two tiers: pass Python components and peers straight to Sim with zero Universal Scene Description (USD) schemas, or generate physical hardware schemas with nexus gen-schema."
---

# Bringing your own component

Projects extend nexus in two tiers, depending on whether the extension provides **run-time software** or
**physical hardware on the vehicle**:

- **Tier 1, Python-first with zero Universal Scene Description (USD) schemas:** controllers, estimators,
  guidance components, force models, sensors without asset-authored attributes, and external peers.
  Subclass [`Component`](../reference/api/components.md) with `role = ...`, or subclass
  [`Peer`](../reference/api/components.md), and pass instances directly to
  `Sim(components=[...], peers=[...])` or `rollout_open_loop(..., components=[...])`.
- **Tier 2, authored physical hardware in USD:** new physical sensors, actuators, or forces whose
  per-vehicle parameters belong in the `.usdz` file, such as a custom wind sensor, rangefinder, or
  aerodynamic force model. Define a typed `Schema` subclass in Python, run `nexus gen-schema` to generate
  standard OpenUSD `plugInfo.json` and `generatedSchema.usda`, and register it through `NexusPlugin`.

Nothing in nexus changes in either tier, and no project patches the core package.

## Tier 1: Python-first components

Every role fills one contract: [`Component`](../reference/api/components.md). Declare the component's
tick-ring [role](../design/concepts.md#role) on the class: `"controller"`, `"estimator"`, `"guidance"`,
`"sensor"`, `"command"`, `"actuator"`, or `"force"`. State per-tick work in `stages()` as a list of
`Stage`. Override `bind(ctx)` when you need the finalized Newton model, stage, rotor specs, or active
peers before signal wiring runs.

Each stage declares the `Signal`s it reads and writes. A device stage joins the captured CUDA graph,
and a host stage runs between replays. The loop wires signals before any stage runs, so a reader takes
what a writer of the same name writes. A pair that disagrees on type or shape stops the run before it
starts.

```python
import numpy as np
import warp as wp

import nexus_uav as nx
from nexus_uav import Component, ImuSample, Signal, Stage


class HoverController(Component):
    """Reads the IMU and writes one command per rotor on the host."""

    role = "controller"

    def __init__(self, *, throttle: float = 0.5):
        self.throttle = throttle
        self.imu = Signal("imu", ImuSample, shape=(1,))
        self.controls = Signal("controls", wp.float32, shape=(1, 4))

    def bind(self, ctx) -> None:
        # Optional: inspect ctx.model, ctx.rotors, ctx.stage, ctx.run_instance, or ctx.peers.
        pass

    def stages(self) -> list[Stage]:
        return [Stage("act", "host", self._act, reads=(self.imu,), writes=(self.controls,))]

    def _act(self, tick) -> None:
        self.controls.write(np.full((1, 4), self.throttle, dtype=np.float32))


with nx.Sim("quad", scene="empty", components=[HoverController(throttle=0.55)]) as sim:
    sim.run()
```

Passing a component directly to `Sim(..., components=[...])` requires zero USD schemas and zero entry
points. Open rotor electronic speed controllers on Pure Plant vehicles bind automatically to the
run's attached flight controller. You can also pass extra non-controller components, such as custom force
elements with `role = "force"`, directly into `rollout_open_loop(..., components=[...])` for open-loop
calibration and parameter sweeps.

`components=[...]` adds Python components alongside the vehicle's USD plant. A duplicate `(role, name)`
raises `ValueError`. To swap a USD hardware schema globally, pass `registry=nx.Registry(...)`. To
override or deactivate a single USD prim, apply an OpenUSD layer with `--layer` or `Sim(layers=[...])`.

### Component lifecycle members

Beyond `role`, `bind(ctx)`, and `stages()`, [`Component`](../reference/api/components.md) provides nine
optional lifecycle members:

- `from_usd(ctx, attrs)` builds a Tier 2 component from a [`BuildContext`](../reference/api/components.md)
  carrying the opened USD stage, finalized model, prim path, seed, run instance, and `nexus:inputs:*`
  targets, plus the snake-case schema attributes. The default constructs the class with `**attrs` and
  calls `bind(ctx)`.
- `connect` opens what the component needs for the run, such as a socket or renderer handle, and
  receives each required peer or service keyed by name.
- `close` releases what `connect` opened.
- `attached` reads `False` until an external peer has dialed in, so the loop holds the sim clock until
  lockstep establishes.
- `requires` names the services or peers the class needs, such as `("ovrtx",)` on RTX cameras.
- `ports` names outbound endpoints the component opens, which `sim.ports` publishes.
- `artifacts` names files the component writes into the run directory.
- `set_logger` takes a `ScopedLogger` view from the recording sink, or `None`, for live overlays.
- `recording_metadata` returns a static descriptor mapping after `connect`, such as camera mount and
  pinhole optics.

The Recorder keeps every fixed-width device signal automatically, indexed by
`sim["vehicle/<role-folder>/<name>/<signal>"]`.

`Px4MavlinkController` in `nexus_uav.px4` is the reference controller with a peer. It declares
`role = "controller"`, binds its Hardware In The Loop (HIL) port in `connect`, and exchanges sensor
samples for actuator controls in one host stage. When the run starts no managed `px4_sitl` peer, it logs
a hint pointing to `--preset sitl`, and it closes its socket in `close`.

## Tier 2: physical hardware schemas with `nexus gen-schema`

When a new physical sensor, actuator, or force element belongs in a vehicle's USD file, define a typed
Python [`Schema`](../reference/api/sdk.md) subclass with [`Attr`](../reference/api/sdk.md) and
[`Rel`](../reference/api/sdk.md) fields:

```python
from nexus_uav.sdk import Attr, Rel, Schema


class RangeSensorAPI(Schema):
    """Single-beam rangefinder mounted under a rigid body."""

    applies_to = ("Xformable",)
    noise = Attr(0.01, doc="Range noise standard deviation.", value_range="[0, inf)", units="meters")
    rate = Attr(50.0, doc="Sampling rate.", value_range="[0, inf)", units="hertz")
    target_body = Rel(doc="Optional target body relationship.")
```

Generate OpenUSD's no-code `plugInfo.json` and `generatedSchema.usda` deterministically with the
command-line tool:

```bash
uv run nexus gen-schema my_project.schemas --output src/my_project
```

The generated schema defines only attributes and relationships, with no role markers in USD. Your
`Component` subclass declares `role = "sensor"` in Python and implements `from_usd(ctx, attrs)`:

```python
from nexus_uav import Component, Stage


class RangeSensor(Component):
    role = "sensor"

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(ctx.model, ctx.prim_path, seed=ctx.seed, **attrs)

    def __init__(self, model, site: str, *, seed: int = 0, noise: float = 0.01, rate: float = 50.0): ...
```

### Registering a plugin

A package installed beside the framework registers its schema plugin, components, peers, pins, presets,
and catalog through one `nexus.plugins` entry point returning a `NexusPlugin` manifest:

```toml
[project.entry-points."nexus.plugins"]
my_project = "my_project.plugin:PLUGIN"
```

```python
from nexus_uav import NexusPlugin

PLUGIN = NexusPlugin(
    name="my_project",
    components={"RangeSensorAPI": "my_project.range_sensor:RangeSensor"},
)
```

`import nexus_uav` registers your package's `plugInfo.json` with OpenUSD without importing heavy runtime
code, and the [registry](../design/concepts.md#registry) resolves each schema lazily. Calling
`register("RangeSensorAPI", RangeSensor)` or passing a scoped `Registry({"RangeSensorAPI": StandIn})`
into `Sim(..., registry=...)` binds the Python `Component` class for an already-registered schema, for
example to swap a built-in schema in tests. For a new custom schema outside an installed `NexusPlugin`
package, register its `plugInfo.json` directory with `pxr.Plug.Registry().RegisterPlugins(...)` before
opening the stage.

## Explicit peers and peer fakes

A [peer](../design/concepts.md#peer) is a service or process the run starts and stops: a container, a
virtual machine, a bare process, or a pure-Python in-process bridge such as `SerialBridge`. Peers fill
the [`Peer`](../reference/api/components.md) contract: `start`, `stop`, `alive`, and `artifacts`, plus
optional `confirm_alive`, `lost_reason`, `warm_up`, `ports`, `reserved_ports`, `set_peer_ports`, and
`take`.

**No peer starts implicitly from USD.** Every peer enters a run explicitly through one of three paths:

1. A named catalog preset via `--preset sitl` or `Sim(..., preset="sitl")`.
2. Command-line flags via `--peer px4_sitl` or `--peer px4_sitl=<ref>`, turned off with `--no-peer`.
3. Python peer instances passed directly to `Sim(..., peers=[...])`.

Passing peer instances directly to `Sim(peers=[...])` configures serial links, sensor bindings, ports,
and test fakes with zero USD schemas and zero `Registry` overrides:

```python
import nexus_uav as nx
from nexus_uav.ouster_udp import OusterUdpPeer
from nexus_uav.px4 import Px4Fake, Px4MavlinkController

with nx.Sim(
    "quad",
    scene="empty",
    components=[Px4MavlinkController()],
    peers=[Px4Fake()],
) as sim:
    sim.start()
    sim.step()
```

A peer binds to physical sensors on the vehicle by name, such as `OusterUdpPeer(lidar="Lidar", imu="Imu")`
or `Companion(cameras=("FpvCam",))`. The builder matches those names to the vehicle's physical sensor
prims, checks that each target writes the expected signal, and adds a loop-side `link` stage calling
`peer.take(signal, writer, value)`. When a peer links to another peer over a serial line, such as
`SerialBridge(target="px4_sitl")` or `Companion(autopilot="px4_sitl")`, the builder creates a
connected pseudo-terminal pair before startup and hands each peer its end.

Each peer states:

- `name`: the peer key used by `pins:`, `--peer`, `--no-peer`, and `run_dir/<name>/`.
- `clock`: `"stepped"`, `"on_request"`, or `"free"`. A run with a `"free"` peer requires `--rtf 1` and
  fails before any peer starts otherwise.
- Optional `check_pin(pin)`: checks pin overrides from `pin.ref`, `NexusPlugin.pins`,
  `nexus.catalog.yaml` `pins:`, `NEXUS_<PEER>_REF`, or `--peer <name>=<ref>`. Project catalog and
  project preset pins that run code on the host require `NEXUS_TRUST_PROJECT_PINS=1`,
  `NEXUS_PX4_BACKEND=docker` or `NEXUS_PX4_BACKEND=native`, or an override via `NEXUS_<PEER>_REF` or
  `--peer`. Project presets that enable `runtime.clean: true` also require `--clean`, `NEXUS_CLEAN=1`,
  or `NEXUS_TRUST_PROJECT_PINS=1`.
- Optional `instance_free` / `instance_free_for(attrs)`: checks host port availability for instance
  claiming.
- Optional `static_ports = True` and `reserved_ports()`: enables pre-start port-collision validation.
- Optional `set_peer_ports(ports)`: opts into pass-two startup after components connect and fault
  proxies bind. `AppContainerPeer` uses this hook to inject live `NEXUS_PORTS_JSON` and
  `NEXUS_PORT_<name>` environment variables.
- Optional `unique_per_run = True`: rejects duplicate peers of the same kind in one run.

Every peer ships an in-process fake, such as `Px4Fake`, `CompanionFake`, `SerialBridgeFake`,
`OusterUdpFake`, and `AppContainerFake`, implementing the same `Peer` contract without external processes.
Pass a fake directly in `Sim(..., preset="sitl", peers=[Px4Fake()])` to replace the real preset peer in
tests. Use `registry=Registry({"ovrtx": RenderStageFake})` only when substituting an in-process required
service such as the RTX renderer.

### Container peers

A peer whose process runs in one container subclasses [`ContainerPeer`](../reference/api/components.md),
declaring `name` and `run_options()`. `ContainerPeer` manages container lifecycle, `nexus.peer=<name>`
labels, console streaming into `<name>/console.log`, background liveness monitoring, and cached image
builds via `ensure_image`:

```python
from pathlib import Path

from nexus_uav import ContainerPeer, ensure_image

IMAGE_DIR = Path(__file__).with_name("image")


class Radio(ContainerPeer):
    name = "radio"
    clock = "free"

    def __init__(self, *, instance: int | None = None, log_dir=None, **run):
        super().__init__(instance=instance, log_dir=log_dir)

    def run_options(self):
        return {"image": ensure_image(IMAGE_DIR, "radio"), "command": ["radio", "--serve"]}
```

Pass `Radio()` directly in `Sim(..., peers=[Radio()])`: `ContainerPeer.bind_run(ctx)` binds the run's claimed
instance and `<run_dir>/radio/console.log` before `start()`. Every peer's files live under a folder named for it
in the run directory, with its console log at `<name>/console.log`.

## What an integration exports

A project that ships an autopilot or external integration puts the names scripts need to command it in a
namespace of its own. PX4's namespace is `nexus_uav.px4`, exporting `Px4MavlinkController`, `Px4Sitl`,
`Px4Fake`, `XrceAgent`, `OffboardClient`, `Plan`, `MissionItem`, `read_plan`, `px4_command`, and
`replay`. Generic modules in `nexus_uav` stay free of PX4 imports, enforced by `.importlinter`.
