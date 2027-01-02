---
description: "The conventions of nexus: where a contract lives, who declares each part, how a peer enters a run, who owns an address, which form of the name a thing takes, and the vehicle model's frames, rotor indexing and structure."
---

# Conventions

The rules for the [components](concepts.md#component)' contracts and for the project's names, then the structure of every
shipped vehicle. [Glossary](glossary.md) defines domain vocabulary, and [Concepts](concepts.md) defines live system contracts.

## Where a contract lives

A contract lives at or below its consumer: in the caller's own package, or lower in the import layers
`.importlinter` fixes. The [loop](concepts.md#loop) drives `Clock`, `Physics` and the
[stages](concepts.md#stage) every `Component` states, and sits at
the bottom layer, so those contracts live in `core/`. A contract that sits higher
than its consumer ends up written twice: once where the consumer can import it, once beside the
implementations. That's how one role's contract came to exist in two files before this rule.

## Who declares a part

A vehicle's Universal Scene Description (USD) follows **Pure Plant USD**. It authors only physical
hardware on the vehicle: rigid bodies, joints, sensors, batteries, electronic speed controllers,
motors, torque motors, propellers, aerodynamic drag, and onboard hardware gimbal controllers. No flight
controller, estimator, guidance, or external peer lives in USD.

Flight-stack software, including controllers, estimators, and guidance components, belongs to the
**run**, not the physical airframe. Runs attach them through named catalog presets such as `--preset sitl`
or `Sim(preset="sitl")`, or directly in Python via `Sim(components=[...])`. PX4 takes no loop-side
guidance or estimator because its own navigator and estimator run inside PX4 Software In The Loop (SITL).
What a scene contributes is the scene's. The [render stage](concepts.md#render-stage) follows from the
vehicle: the build creates it when an active sensor class requires `ovrtx`. The clock, the
[physics](concepts.md#physics), and the [Recorder](concepts.md#recorder) stay **fixed**: one
implementation each, configured by settings rather than swapped, so none gets a resolver or a published
Protocol. Recording output uses the published [`RecordingSink`](concepts.md#recording-sink) protocol, with
`RerunRecordingSink` as the built-in backend. Fixed is about publishing no resolver, not about which
directory the implementation sits in: `_src/physics/` imports `newton`, which `.importlinter` keeps out of
`core/`, and only the render stage imports `ovnewton`, `ovrtx` and `ovstage`.

Physical hardware schemas attach to the prim they belong to. A sensor sits on its mount geometry prim
under the rigid body it rides, which Newton loads as a site. Propulsion elements sit on rotor rigid
bodies, torque motors sit on joint prims, and an onboard hardware gimbal controller,
`NexusGimbalControllerAPI`, sits on a `Scope` under the vehicle's root prim.

## How a peer enters a run

A [peer](concepts.md#peer) never starts implicitly from USD. Every peer enters a run in one of two ways:

- An **explicit peer** enters through a caller's run configuration: a catalog preset such as
  `--preset sitl` or `Sim(preset="sitl")`, a command-line flag such as `--peer px4_sitl`, or a Python peer
  instance such as `Sim(peers=[Px4Fake()])` or `Sim(peers=[OusterUdpPeer(lidar="Lidar")])`. Presets and
  peer arguments compose orthogonally over any Pure Plant vehicle. Passing `--no-peer <name>` or
  `peers={"px4_sitl": None}` skips a preset peer cleanly so a run attaches to an external autopilot or
  omits an optional service.
- A **required peer or service** is part of the simulation model behind a physical component, so the
  component's class declares it in `requires` and no asset or caller names it. The build creates it once
  for all components that require it. A camera's USD schema states only its physical optics and rate. The
  default camera class requires `ovrtx`, the in-process [render stage](concepts.md#render-stage). Swapping
  the renderer takes one registry entry, `Registry({"ovrtx": RenderStageFake})`, without editing the
  vehicle.

The split keeps physical assets clean and prevents surprise child processes or containers from starting
quietly when loading a `.usdz` file.

## Who owns an address

The run owns every address. A [link](concepts.md#link) runs over a socket between two processes, and
one side has to pick the port. The run picks, because only the run knows what else flies on the machine. It claims the
lowest PX4 instance free there and numbers every link from it, so two runs on one machine never
collide.

Where an address goes depends on which side of the run the link's end sits:

- **An end inside the run**: the [builder](concepts.md#builder) builds it from the run's addresses. The PX4 controller's
  Hardware In The Loop (HIL) server is one, and the builder hands the controller its port.
- **An end outside the run**: it reads its address from the run's [port map](concepts.md#port-map),
  `sim.ports`. PX4's
  offboard link is one. A script opens its own client, `nexus_uav.px4.OffboardClient`, on
  `sim.ports["offboard"]`, which holds the port and PX4's MAVLink system id.

The split is a design choice, and it follows from a second rule: no generic part names PX4. The
loop, the roles' contracts and `Sim` carry no PX4 class, port or verb, and an import contract in
`.importlinter` holds that. A client that `Sim` built for the script would put a PX4 class into
`Sim`. A method on the peer object would ask the peer for a port the run owns. It would also miss a
run attached to a PX4 started elsewhere, which holds no peer object while the link is live. So the
script that commands PX4 names it, and the port map serves every link that leaves the run alike.

A link with nothing behind it stays out of the map. A run against the fake PX4 lists no offboard
link, so the lookup fails at once and names the fake, and no client waits on a link nothing answers.

## Names

The project's name takes three forms, each for one kind of thing:

| Form | What takes it | Example |
|---|---|---|
| `nexus-uav` | The distribution on PyPI | `uv pip install nexus-uav` |
| `nexus_uav` | The Python import package and its folder: every name Python resolves | `import nexus_uav as nx`, `nexus_uav/_src/` |
| `nexus` | The project, and every name outside Python's import system | the `nexus` command, the `nexus:` USD attributes, the `nexus.plugins` entry-point group, the `nexus` logger, the `nexus.peer` Docker label, `nexus.catalog.yaml`, `~/.cache/nexus` |

The reinforcement learning project follows the same split: `nexus-rl` is its folder and project, and
`nexus_rl` is its import package.

Prose writes the name `nexus`, in lowercase, as the logo does, and no sentence starts with it:
reword the sentence instead, so that it starts with "The framework" or "With nexus," for example. A
heading that's only the name, such as `# nexus`, is exempt. Only an identifier whose own case rule
needs a capital carries one, such as the `NexusImuAPI` schema or the `Nexus-AstroMax-GoTo-Direct-v0`
task.
The `Project` Vale style in `.vale/styles/Project/` checks both rules.

## The vehicle model

The loop names no vehicle type: the `controls` signal carries one command per actuator, and the base body is
whatever body the rotor joints share. Only the shipped rotor chain, the example controllers, and the
vehicle USDs are **quad-X**. Every shipped vehicle is a USD authored to the structure and frames
below, because the framework **only ever builds models from
USDs** and never synthesizes one in code. Supporting a different quad is a new USD authored this way
plus a retune of the cost weights and the motor map, with no code changes. In particular you
**must** author the base body as Forward Right Down (FRD), as `body_frd` with body +z down, with
four rotor **revolute** joints, because:

- the shipped rotor chain, the example controllers and the PX4 path all assume thrust along
  **−body-z**, the FRD convention. It's a hardcoded invariant, not a per-call parameter.
- the sampling Model Predictive Control (MPC) planner builds its single-body model by **fixing the
  rotor revolute joints and collapsing them** with `ModelBuilder.collapse_fixed_joints`. So the rotors
  must be revolute joints off the base, or the collapse can't find and merge them.

## Rotor indexing

![Astro rotor indices and directions](../assets/images/rotor_indexing.svg)

## Model structure

- **World**
    - **Body**, `body_frd`: a link on a free joint, a floating base, with FRD axes
        - **Rotor 1**, `rotor_1`: a link on a revolute joint, positive rotation along the $z$ axis
        - **Rotor 2** and **Rotor 3**: the same
        - **Rotor 4**, `rotor_4`: a link on a revolute joint, positive rotation along the $z$ axis

Each rotor link applies three schemas. `NexusPropellerAPI` declares its propeller. `NexusEscAPI`
declares its ESC, its duty map, its bus and the entry of the controls it reads. `NexusMotorAPI`
declares its motor's constants. No `NewtonActuator` prim drives a rotor joint. Each rotor flies
its own values. A revolute joint whose link declares none of the three is no rotor. The
[schema reference](../reference/schemas.md) lists the attributes.

## Frames

| Frame     | Symbol          | Origin                    | Axes                                   |
| --------- | --------------- | ------------------------- | -------------------------------------- |
| Body      | $\mathcal{B}$   | Vehicle center of gravity |  $x$ forward, $y$ right, $z$ down      |
| Rotor $i$ | $\mathcal{R}_i$ | Rotor center of gravity   | $x$ forward, $z$ according to rotation |

![Frames](../assets/images/astro_frames.png)
![Rotation axes](../assets/images/astro_rot_axes.png)
