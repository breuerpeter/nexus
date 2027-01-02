---
description: "How nexus works: a fixed-order, deterministic loop of components in roles around Newton's physics. The data model, interfaces, the estimator, guidance and controllers, the rotor chain, observability, configuration, and packaging."
---

# Architecture

At the heart of nexus is an **imperative, fixed-order, deterministic loop** around Newton's physics.
Each part of the flight stack is a [component](concepts.md#component) in a fixed
[role](concepts.md#role), on one contract, and so is each part of the plant except the physics. The
[loop](concepts.md#loop), the class [`Loop`](../reference/api/core.md), steps the
components in a fixed order each [tick](concepts.md#tick), and [`Sim`](concepts.md#sim) builds
and drives it.

## The simulation loop

Each tick runs the same fixed sequence, and the order is what makes [runs](concepts.md#run) reproducible:

```
t = clock.advance()
[sensor stages]                           # each sensor's sample, a signal of its own type; a camera's host stage
[estimator stages]                        # the estimate: the base body's pose and twist; none on PX4
[guidance stage]                          # the setpoint, from the mission and the estimate; none on PX4
[controller stages]                       # PX4: truth + exchange host stages; PID: one device stage
[clear → command elements → actuators → force elements → step] × substeps
                                          # controls → the ESCs' voltage → the motors' joint torque; state →
                                          # per-body forces; step: the solver
[state]                                   # the plant's outputs: a PoseTwist per body, a struct per joint
[record]                                  # the recorder's device taps
```

Every component states its [stages](concepts.md#stage), and the loop cuts the
[ring](concepts.md#ring) at the host stages, so each [segment](concepts.md#segment) replays as
one CUDA graph. See [Execution](execution.md#stages-and-segments).

The model holds **the world's values**, and nothing samples them per tick. The geodetic
[origin](concepts.md#origin) the scene's `PhysicsScene` authors, the magnetic field, the air pressure
and temperature are custom attributes of Newton's model at world frequency. The importer reads them
from the scene, and the build derives the field from the origin where the scene authors none. A
sensor reads them from the model, as it reads its [site](concepts.md#site). One gravity value
reaches both the physics and the Inertial Measurement Unit (IMU). A **camera is a sensor**: each frame
the render stage renders reaches its reader as a signal, an `Image`, so a vision estimator or controller
reads frames as it reads any sensor.

The framework uses a fixed-order loop. It doesn't use a message bus in the style of ProjectAirSim or
Robot Operating System (ROS), nor a data-flow or Entity Component System (ECS) scheduler in the
style of Isaac. The loop gives replaceable typed interfaces and *easy* determinism at the lowest
complexity, and the typed boundaries don't prevent publishing onto a bus later for distributed
multi-vehicle work.

## Shared data model

A typed vocabulary flows between components as [signals](concepts.md#signal). A value on the device
takes a Warp struct that core declares, or a Warp value type such as `wp.float32`, and a value on the
host takes a plain class. Body frame is **Forward Right Down (FRD)**, see [Conventions](conventions.md).
All hot-loop state lives in persistent, in-place device buffers with static shapes, so the device region
can be [CUDA-graph-captured](execution.md).

| Type | Carries |
|---|---|
| `newton.State` | pose, velocity, body rates, per-body forces: the live Newton state in `body_q`, `body_qd`, and `body_f` |
| `controls` | the signal a controller writes: one normalized command per actuator, as wide as its actuators, which the command elements read |
| `PoseTwist` | the estimate: the base body's pose and twist in world axes, what the estimator writes and the guidance and the controller read |
| `Wrench` | a **per-body** spatial force over the whole articulation, the base body plus each rotor's body, realized as the shared `body_f` buffer, not a single body-level force and torque pair |
| `ImuSample`, `MagSample`, `BaroSample`, `GpsSample` | each analytic sensor's sample, a Warp struct whose first field is the sim time of the tick that took it, which the sensor writes as its signal, `imu`, `mag`, `baro` or `gps` |
| `Image`, `PointCloud` | a camera's frame and a lidar's scan, each with the sim time it shows, which the sensor writes as its host signal, `camera`, `thermal_camera` or `lidar` |
| `SimTime` | sim-time and step index |

## Component interfaces

Each component fills one [role](concepts.md#role), and one contract, `Component`, serves every role.
The contract is narrow and light on side effects, so each component is independently testable and
fault-wrappable. Every component states its work as [stages](concepts.md#stage) over the
[tick](concepts.md#tick), and each stage declares the [signals](concepts.md#signal) it reads and
writes. Of the fixed parts, the clock and the [physics](concepts.md#physics) keep contracts of their
own, `Clock` and `Physics`, and the [Recorder](concepts.md#recorder) is one class. Recording output
uses the pluggable [`RecordingSink`](concepts.md#recording-sink) protocol, with `RerunRecordingSink`
as the built-in Rerun backend.

**A sensor's output is a signal of its own type.** No sensor fills a shared bundle, and no reader holds
a sensor: an estimator or a controller declares the signals it reads, and the loop wires them. Of two
sensors of one kind, such as two IMUs, a reader picks one through a [connection](concepts.md#connection)
on its prim, or reads both as a list. [Execution](execution.md#signals) shows how a vehicle file
authors one.

The **scene and the vehicle aren't code interfaces**: they come from
Universal Scene Description (USD). A single `VehicleUsd` reads the vehicle model through
`ModelBuilder.add_usd`. There is no hand-written vehicle model to swap.

**Reading state.** Components never call an engine API directly. They read the live
`newton.State`, `body_q` as a transform and `body_qd` as a spatial vector, through Warp kernels.
Those kernels pin one canonical convention: **`XYZW` quaternions, world-frame velocity taken at the
center of mass, Z-up in sim**. Because every run is tensors-over-Newton-over-USD, the same sensor,
rotor chain, or controller runs verbatim in a CI test and in a rendered flight. The only place that
reorders a quaternion is the PX4 IMU wire, which expects scalar-first `WXYZ`.

**Dependency injection.** The **core injects** the cross-cutting handles a component needs: its
`Recorder`, a seeded Random Number Generator (RNG) sub-stream, the `SeedTree`, and the logger. So a
component holds no global state, and a test can construct it standalone. Module boundaries form a
Directed Acyclic Graph (DAG) with the core at the root, and `import-linter` enforces them in CI. No
module imports Kit: the contract forbids `omni`, `usdrt`, `isaacsim` and `carb` in every tier, and
only the render stage imports `ovnewton`, `ovrtx` and `ovstage`.

## Estimator, guidance, and controllers

Every controller states its stages, and a peer's autopilot and a device-native law fly through the
same loop:

- **`Px4MavlinkController`**: runs the MAVLink lockstep handshake against a real PX4 Software In
  The Loop (SITL) instance, its peer. It reads each sensor's sample as a signal and encodes the samples
  in `HIL_SENSOR` and `HIL_GPS`, and the base body's true state in `HIL_STATE_QUATERNION`, then
  **blocks** for the returned actuator commands. `HIL_SENSOR` goes out every tick and marks a sensor's
  fields updated, in `fields_updated`, only on a tick that brings a new sample of it, as PX4's Gazebo
  Classic bridge does. `HIL_GPS` goes out with each new sample of the Global Positioning System (GPS)
  receiver. So PX4 receives each sensor at the rate its schema declares. Each accelerometer axis goes out
  inside the ±16 g that PX4's SITL holds. A reading at the full-scale range of the accelerometer reaches PX4
  with its sign, and PX4 flags it as clipped. Of two sensors of one kind, a
  connection on its prim, such as `nexus:inputs:imu`, picks the one PX4 receives. Its work is two
  **host stages**, `truth` and `exchange`, outside graph capture and not differentiable, and a lost
  connection fails the run with `RunError`.
- **`PidController`**: the device-native, differentiable example, a
  PID controller whose gains are Warp arrays with gradients, so
  it doubles as the [design-optimization](../examples/design-optimization.md) parameter set and the
  [determinism authority](execution.md#determinism).
- **`TrainedPolicyController`**: loads a policy exported from `nexus-rl` and drives the
  vehicle from an observation it builds from the estimate.

The [estimator](concepts.md#role) is the first block of the control cascade. Its stages run each tick
after the sensors' and before the guidance's. They write the estimate, a
[signal](concepts.md#signal) of the type `PoseTwist`: the base body's position, its quaternion, and its
linear and angular velocity, in world axes. The guidance and each controller that reads the vehicle's
state read the estimate, never the physics state, so a controller written against it flies behind any
estimator. The estimator belongs to the flight stack beside its controller, so the vehicle USD doesn't name
it: callers pass `GroundTruthEstimator()` or a custom estimator to `Sim(..., components=[...])`. One estimator ships, `GroundTruthEstimator`,
a passthrough that hands on the base body's true pose and twist with no noise and no delay. Its stage
also runs in the [start](concepts.md#start), so the guidance's first stage reads an estimate. A run whose guidance or controller reads the estimate, and that has no estimator, fails
before any stage runs, with an error that names the readers and the estimator.

**What to fly is separate from how it flies.** A controller that takes setpoints flies the mission
of its [**guidance**](../reference/api/guidance.md), the outer loop of the control cascade. The
guidance is a component of the loop, and it holds no other component. Its stage runs each tick after the estimator's and before the controller's,
and it reads the vehicle's position from the estimate.
It writes the setpoint, a [signal](execution.md#signals) of one setpoint type, a position goal as one
`wp.vec3` or a `ReferenceTrajectory`, and the controller reads it on that same tick. The loop checks before any
stage runs that the controller reads the type the guidance writes. When the mission is over, the
stage marks the tick done, and the loop ends the run. `MissionGuidance` sequences
position goals and advances on arrival. `TrackingGuidance` plans one reference for a tracking
controller, with a `ruckig` or min-snap planner. A flight constructs its estimator, guidance, and
controller in Python and passes them straight to `Sim(..., components=[...])`.

PX4 takes no guidance, because its own navigator sequences its missions, and no setpoint from the
loop. It takes no estimator either, because its own estimator runs in its peer and takes the
sensors' values over the lockstep link. A script commands it over its offboard [link](concepts.md#link), a MAVLink link of its own beside the lockstep
link. The run owns that link's address and names it in its [port map](concepts.md#port-map), and the script opens its own
client there: [`nexus_uav.px4.OffboardClient`](../reference/api/px4.md) on `sim.ports["offboard"]`.
[Conventions](conventions.md#who-owns-an-address) states the rule.

## The rotor chain

Each rotor's chain has three parts, the three real parts. Each part's own schema declares it on the
rotor's rigid body, and the registry builds it from that declaration. So the builder names no rotor
class, and no part reads the attributes of another.

- The rotor's Electronic Speed Controller (ESC) is a **[command element](concepts.md#role)** the
  `NexusEscAPI` [schema](concepts.md#schema) declares. It reads one entry of the `controls`, its
  `nexus:channel`, and maps it through its duty curve from `nexus:idleDuty` at command 0 to
  `nexus:maxDuty` at command 1. Under the default `open_loop` value of `nexus:throttleMode`, it
  switches `duty * bus_voltage` onto the motor. Under `voltage_compensated`, it regulates terminal
  voltage to `min(duty * nominalVoltage, bus_voltage)` against `nexus:nominalVoltage`. Motor speed
  then stays steady across battery sag until bus-voltage saturation, and reflected bus current
  scales by effective duty to preserve electrical power. Until a battery writes `bus_voltage`, the
  ESC's own `nexus:busVoltage` stands in. A `NaN` command is no output, as PX4's controller writes
  until PX4 arms, and the ESC switches 0 V.
- The motor is an **actuator**, a [role](concepts.md#role) of its own between the command elements and the
  force elements, the `NexusMotorAPI` schema declares, from the sheet's constants,
  `nexus:kv`, `nexus:resistance` and `nexus:currentLimit`. It reads the `voltage` of the ESC on its own
  body, with nothing authored, and builds Newton's actuator in code. That actuator is a first-order DC
  motor: its torque on the real rotor joint is `(Kt/R)·(V − Ke·Ω)`, capped at the current limit, added
  into the joint efforts physics zeroes each substep. So the rotor speed is a solver-integrated state with
  physical lag, and it droops under load as a real drive's does. The motor emits the `current` it draws,
  for a battery to sum. A nexus actuator is the one way to drive a joint: the build fails a
  `NewtonActuator` prim.
- The rotor's propeller is a **[force element](concepts.md#role)** the `NexusPropellerAPI` schema
  declares. Its airflow-aware model computes axial thrust, reaction drag torque, and in-plane
  H-force from rotor speed and hub airflow, covering `nexus:aeroH`, `nexus:translationalLift`,
  `nexus:axialInflow`, and `nexus:aeroHforce`.

The propeller's parameters, `ct`, `cd` and the aero terms, come from each rotor's own `NexusPropellerAPI`,
so a vehicle's rotors can differ, as two propeller sizes do. The speed at full command is where the
motor's torque at the voltage the ESC switches at command 1 meets the propeller's drag. Each rotor's
command line, the command that holds a steady speed, follows from the three parts. A model-based
controller inverts the plant through it. The **mixer** lives in the *controllers*, not the rotor
chain: the Collective Thrust and Body Rates (CTBR) rate loop and the `B⁻¹` control allocation. It
allocates each rotor's command from that rotor's values. So the
`controls` signal is always one entry per actuator, and an ESC only ever applies the forward map. Every
run flies this chain: PX4, each example controller, the gradient examples' recorded rollout and RL
training. The sampling Model Predictive Control (MPC) planner plans on a single-body model of it, with
the motors' lag and spin-up reaction.

## The torque motor

A joint that a controller of its own moves, a camera gimbal joint first, carries a **torque motor**: a
direct-drive motor with its drive, which holds a commanded current. It's an
[actuator](concepts.md#actuator) the `NexusTorqueMotorAPI` schema declares on the joint's prim, from
`nexus:torqueConstant`, `nexus:currentLimit` and `nexus:channel`. It reads one entry of the `controls`,
a command `u` from −1 to 1, and adds the torque `Kt·clamp(u, −1, 1)·currentLimit` into the joint
efforts, in one kernel of its own. A negative command brakes, and a `NaN` command is no output and makes
no torque. The drive cancels the back electromotive force, so the torque doesn't fall with speed as a
rotor's motor's does. No command element sits before it, and it builds no Newton actuator. It emits
the `current` it draws, as a rotor's motor does. Its `controls` are the vehicle's one controller's
unless its connection, `nexus:inputs:controls`, names another.

## The gimbal controller

A camera gimbal is three revolute joints with a torque motor on each, and a
[controller](concepts.md#role) of its own, which the `NexusGimbalControllerAPI` schema declares on a
`Scope` under the vehicle's root prim. It's a second controller beside the one that flies the vehicle.
Its connection `nexus:inputs:camera` names the camera's rigid body, and `nexus:inputs:joints` names the
three joints in order from the vehicle to the camera. It reads what a real gimbal controller measures,
the camera's rate, its attitude and the three joint angles, which the plant writes today. Entry `i` of
its `controls` is the current command of joint `i`, so each joint's motor reads that entry.

The law is a cascade. The attitude error goes through `nexus:attitudeGain` to a rate command in the
camera's frame, which the law cuts to `nexus:rateLimit` as a vector. The rate error goes onto each
joint's axis, one dot product per joint, which is the Jacobian transpose of the chain. A gain and an
integral per motor, `nexus:rateGain` and `nexus:integralGain`, then give each command, from −1 to 1.
The law reads each joint's axis from the model, so it serves any chain of three revolute joints. It
runs as one kernel inside the captured graph, one thread per vehicle, and adds no segment to the tick.

The setpoint is a target attitude, a rate, and a yaw lock bit. Roll and pitch always hold against the
horizon. Yaw holds against North with the lock, and follows the vehicle's heading without it. A written
attitude replaces the target, and the rate moves it each tick. Until something writes a setpoint, the camera
stays level and follows the vehicle's heading.

The controller is a **MAVLink gimbal device** too, component 154, so an autopilot's gimbal manager, and a
ground station behind it, command the camera as they command a real gimbal. It listens on port 13280 of
the User Datagram Protocol (UDP) plus the run's instance, the port the gimbal link of PX4 SITL sends to.
It answers the address its last message came from. From each `GIMBAL_DEVICE_SET_ATTITUDE` it writes the law's setpoint: the attitude, the rate and
the yaw lock. A yaw frame flag names the frame of the attitude's heading, and with neither flag the lock
names it. It answers a request for its `GIMBAL_DEVICE_INFORMATION` with each axis's limits from its
joint. It sends a `HEARTBEAT` at 1 Hz and its `GIMBAL_DEVICE_ATTITUDE_STATUS` at 20 Hz of sim time, and
nothing before a message arrives.

This end is one [host stage](execution.md#stages-and-segments), `gimbal_device`. It reads the port with
no wait, and it skips a setpoint that repeats the last one when a second write would change nothing.
Declare the gimbal controller's `Scope` after the flight controller's: its host stage then sits beside
that one's, and the tick gains no graph segment. A vehicle carries one gimbal device, since a second
one's port is the first one's.

## Observability and recording

Observability is cross-cutting, split into a **write** side and a **read** side:

- **Pluggable recording sinks.** The loop streams Recorder history blocks, sensor `Image` and
  `PointCloud` frames, and lifecycle events to any [`RecordingSink`](concepts.md#recording-sink).
  A headless run with no sink never imports Rerun. The built-in `RerunRecordingSink` owns one Rerun
  recording, serving a live viewer over gRPC on port `9876` or writing a durable `.rrd`. Each row's
  entity path names its process, its component, and its instance, such as `sim/vehicle/sensors/imu`
  or `sim/guidance/<name>/reference`, on a shared `sim_time` timeline. The
  [logging reference](../reference/api/logging.md#entity-paths) states the rule. A peer writes under
  its own root, the name of its folder, so one recording can hold more than one producer. Recording
  is **output-only**: nothing reads it back into the loop, so it can't perturb determinism. The loop
  hands the sink Recorder histories in blocks and forwards host sensor frames, while
  `RerunRecordingSink` also gives components a `ScopedLogger` for live overlays such as guidance
  markers or a controller horizon.
- **The [Recorder](concepts.md#recorder).** The Recorder keeps a [history](concepts.md#history) of
  every recorded device signal a component writes, the plant's bodies and joints among them, which the
  physics writes as signals, as every component does. High-bandwidth device buffers such as batched
  camera frames opt out with `Signal(..., record=False)` while compact paired timestamps still record.
  Every history's rows read as records of `t` then the quantities its type declares. No component
  records itself: once the loop wires the ring, it hands the Recorder each recorded device signal, and
  the Recorder taps each buffer in the record stage. A device kernel writes each
  tick's row into a small staging buffer. The buffer drains onto host blocks that grow with the run,
  so device memory stays fixed and the Recorder drops no row. A caller reads a history on demand
  by indexing the run with its key, [`sim[path]`](../reference/api/simulation.md). A history's key is
  its writer's path below the process root, then the signal's name for a signal: `vehicle/body/…`,
  `vehicle/joints/…` and `vehicle/sensors/imu/imu`. The key is the same path in the recording, so the
  Recorder, the recording and the script use one name for one thing. This is the capture-safe way to read a run
  without a host round-trip each tick. Each time the staging buffers drain, the active recording
  sink receives the block. `RerunRecordingSink` writes each field as a time-series entity at
  `sim/<key>/<field>`, and the scene's poses with it, so you can inspect the whole history in the
  viewer's debug tabs.

Each PX4 run also produces PX4's native `.ulg` flight log in the run's folder beside the `.rrd`, both
surfaced as run artifacts. At teardown the PX4 peer appends the flight log to the `.rrd`, under
`px4_sitl/logs`.

## Configuration and vehicles

A typed [`LaunchConfig`](../reference/api/configuration.md), resolved against the
[catalog](concepts.md#catalog), describes a run. A launch names the Pure Plant vehicle variant it flies,
its scene, and optionally a named `preset` such as `sitl` or explicit Python `components` and `peers`.
Resolution maps the vehicle to its physical Universal Scene Description (USD) and optional catalog
metadata such as `px4_airframe`, while presets and run arguments supply the flight stack and external
peers. It emits a fully specified, sha-pinned **tested-configuration receipt**, so a test records
exactly what it simulated. Vehicle assets are content-addressed. The
[publish pipeline](conventions.md) converts a USD to a preview `.glb` and uploads both.

## Packaging

The framework ships as a single **`nexus_uav`** package in one `uv` project. All source lives under
`nexus_uav/_src/<area>/` and the public API is re-exported from `nexus_uav`. Never import from
`_src`. Extras isolate the heavy optional dependencies, such as `policy` for Torch, `rtx` for `ovnewton`,
`ovrtx` and `ovstage`, and `acados` for the Nonlinear Model Predictive Control (NMPC) example, rather than
separate packages. The PX4 peer's pin and `px4-sitl` Dockerfile ship in the wheel as package data,
and each machine builds the `px4-sitl` image and the pinned PX4 tree on its first PX4 run. The RL
trainer is a **separate
`uv` project**, `nexus-rl`, depending on the framework via an editable
path, so the heavy Isaac Lab stack stays out of the core environment.
