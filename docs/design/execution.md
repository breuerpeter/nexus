---
description: "The execution model of nexus, a ring of device and host stages that CUDA graphs replay where they can, and its determinism model: where runs are bit-reproducible, where they're only tolerance-bounded, and why."
---

# Execution & determinism

The same [components](concepts.md#component) and the same fixed-order [tick](concepts.md#tick) run on a
CPU or a CUDA device. The one user-facing control is `--device {auto,cpu,cuda}`, as in
`nexus run --vehicle astro_max_base --scene empty --preset sitl --device cpu`, with no separate execution-strategy knob.
The default, `auto`, takes the GPU when one is present. The [loop](concepts.md#loop) builds the tick from
the stages each component states. The chosen device picks both the execution mode and the `mujoco` solver
backend: captured CUDA graphs with float32 `mujoco-warp` on CUDA, or eager stage execution on CPU with
native float64 `MuJoCo-C` for single-world models and float32 `mujoco-warp` for multi-world models.

NVIDIA Warp, the GPU compute framework that Newton builds on, uses Just In Time (JIT) compilation to
turn the Python kernels of the loop and of Newton into C++ and CUDA. Every tick dispatches many such
kernels: on an NVIDIA GPU they run in parallel across its cores, and the default `mujoco` solver steps
float32 `mujoco-warp`. On a CPU device, `--device cpu`, the Warp kernels run serially and the `mujoco`
solver defaults to native float64 `MuJoCo-C`, via `use_mujoco_cpu=True`, on single-world models, which
is bit-exact across CPU runs, and float32 `mujoco-warp` on multi-world models.

## Stages and segments

A [tick](concepts.md#tick) runs the [ring](concepts.md#ring) of [stages](concepts.md#stage) the
components state, in the loop's fixed order. Device stages include the [physics](concepts.md#physics), the command and
force elements, a sensor's sampling kernel, the record taps, and the Proportional Integral
Derivative (PID) law. On CUDA a device stage replays as part of a CUDA graph. On a CPU device it
runs stage by stage, the bit-exact determinism authority. Host stages include PX4's `truth` and
`exchange`, the gimbal controller's `gimbal_device`, a Model Predictive Control (MPC) solve, a torch
policy's inference, and an RTX sensor's render in the render stage. A host stage runs on the host between graph replays. A
differentiable rollout, for design optimization, records the whole loop on a Warp tape, the PID
law included, and a loss back-propagates through it.

The loop cuts the ring at its host stages, in ring order.
**Each [segment](concepts.md#segment) becomes one CUDA graph.** The host stages run between the replays. With no
host stage the whole ring is one graph. With one, the record stage runs in a graph of its own after the host
stages, so the tick's row holds what they wrote. A component that states no stages fails the build with an
error that names it, and so does a stage of a kind the loop doesn't know. Nothing falls back to a
slower path in silence. A [run](concepts.md#run) logs its plan once at start, for example
`stage plan: graph(clock -> clear -> esc -> esc -> esc -> esc -> propeller -> propeller -> propeller -> propeller -> step -> state -> imu -> mag -> baro -> gps) host(truth) host(exchange) graph(record)`.

## Signals

Components pass values to each other as [signals](concepts.md#signal). Each stage declares the
signals it reads and the signals it writes, so a component's inputs and outputs are those of its
stages.

A signal's type fixes where its buffer lives. A signal whose type is a Warp struct or a Warp value type,
such as `wp.float32`, lives on the device: its buffer is a Warp array with leading batch axis `N >= 1`,
which is one for single-vehicle runs or the environment count for batched runs. The shared clock
signals `time` and `time_ns` keep shape `(1,)` in every run regardless of environment count. Device
stages read and write it in their kernels. A host stage writes it in place between graph replays and
reads it with a copy. When `N == 1` or `read(env=k)` selects one environment, a struct reads as one
instance of its type, `read().position`, and a value type reads as an array without the leading axis.
When `N > 1` and `env=None`, `read()` returns a list of `N` struct instances or an `(N, ...)` array.
Any other type is a host type, whose buffer holds one object. Core ships the types of the values between
[roles](concepts.md#role):

- The controls, the per-actuator commands a controller writes and the command elements read, are a row
  of `wp.float32` on the device.
- A setpoint is a position goal as one `wp.vec3`, on the device, or a `ReferenceTrajectory`, on the
  host: a guidance writes one, and its controller reads it.
- `PoseTwist` is the estimate, a struct on the device: the estimator writes the base body's pose and
  twist, and the guidance and the controller read it in place of the physics state.
- Each sensor writes its sample to a signal of its own type. `ImuSample`, `MagSample`, `BaroSample` and
  `GpsSample` are structs on the device, the signals `imu`, `mag`, `baro` and `gps`. The first field of
  each is the sim time of the tick that took the sample. Between two samples a signal holds the last
  one, so the time marks a new sample. A camera's frame is an `Image` and a lidar's scan a
  `PointCloud`, on the host, each with the sim time it shows: the signals `camera`, `thermal_camera`
  and `lidar`. An estimator reads them, and so does PX4's controller, which hands them to PX4's
  estimator.
- Every sensor samples by one rule, whether its stage runs on the device or the host. The k-th sample
  after the first is due at the first's time plus k periods of its declared rate. The rule compares
  whole nanoseconds, so a due time that falls on a tick compares exactly. A rate of 0 samples every
  tick, as does a rate faster than the tick, and a negative rate fails the build.
- The tick's sim time is the signal `time`, a `wp.float64` on the device, in seconds, and `time_ns`, an
  `wp.int64`, in nanoseconds. The loop's clock stage opens each tick and adds one control tick, in step
  with the host clock. So a sensor stamps its sample with the tick's time inside a captured graph too, and
  compares its due time with `time_ns`, which falls on a tick exactly. The record stage stamps each row
  with `time`.

A component can also declare its own type, a Warp struct of its own.

When the loop builds the ring, it allocates one buffer per output and hands it to its writer. It does so
before any stage runs, so a captured graph replays buffers that existed at the capture. An input takes
the buffer of the one output of its name. Where two components write one signal, as two IMUs do, a
reader takes the writer that a connection on its prim names, or every writer as a list. A connection is
a relationship `nexus:inputs:<signal>` that the reader's schema declares, whose target is the writer's
prim, or a body's or joint's prim, whose pose or coordinates the plant writes as the signal
`body/<label>` or `joints/<label>`: the input then takes that output, whatever its own name, as
`nexus:inputs:pose = </vehicle/body/rotor_1>` hands an estimator's `pose` the rotor's. An input of the
vehicle's pose type with no connection takes the base body:

```usda
def Scope "Estimator" (
    prepend apiSchemas = ["MyEstimatorAPI"]
)
{
    rel nexus:inputs:imu = </vehicle/body/ImuQuiet>
}
```

A reader that takes every writer declares the signal's type as a list, such as `list[ImuSample]`, and
reads one sample per writer, in the order the vehicle declares them. A device stage reads such a list
too, when its type lives on the device: it takes one device buffer per writer. A reader's default fills the buffer
it takes until its writer first writes, and an input that no component writes reads its default. The run
stops before any stage runs, with an error that names both ends, when:

- a reader and its writer disagree on the type or leading batch axis
- a reader needs more of a trailing axis than its writer's buffer holds. A reader reads the leading part of a
  wider buffer, as the rotors read the first four of the 16 controls PX4 sends
- an input has no writer, and its component gives no default
- a device stage declares a host signal
- a device signal has no shape, or a non-positive axis
- two components write one signal that a third reads through neither a connection nor a list
- a connection names a prim whose component writes no such signal
- a guidance or a controller reads the estimate, and the run has no estimator to write it

**An estimator writes the estimate, and a guidance writes the setpoint.** The estimator's stage runs
after the sensors', so it reads their values of that tick. It runs before the guidance's and the
controller's, so they read its estimate of that tick. The guidance's stage is a host stage, and it
holds no controller. It reads the vehicle's position from the estimate and writes a changed setpoint,
which the controller reads on that tick. The [start](concepts.md#start) also runs both stages once before
the first tick, over the settled state, the estimator's first. So the guidance's first stage reads an
estimate, and the controller holds its first setpoint before its own first stage. A tracking guidance
plans there too, so its controller tracks the reference from its first exchange. A stage that marks the tick done ends the run once the tick completes, which is how a guidance
ends its mission. A run whose guidance writes a setpoint no stage reads, such as a guidance on a PX4
run, fails.

## Capture

**Captured execution benefits online Software In The Loop (SITL) runs, not just batch.** The PX4
controller states two host stages. Its `truth` stage copies the base body's true state, the ground truth
PX4 logs. Its `exchange` stage reads each sensor's sample and runs the blocking MAVLink lockstep. The
graph captures the clock, the command elements, the actuators, the force elements, physics, record and sensors *around* them.
The only host↔device traffic per tick is then the small controls, sensor samples, and base body vectors
the lockstep already moves. A **host solver** states the `exchange` stage. Examples are the per-tick
optimization of an MPC controller and a torch policy. Its solve runs between replays while
everything else stays captured. The PID law is a device stage, so there is no host stage and the
**whole** tick is one graph.

Illustrative real-time factors on a dev RTX 5080 follow. The tracked, CI-measured numbers live in
[Benchmarking](../reference/benchmarking.md). The Astro Max, on the `newton.actuators` DC-motor
rotor servos, flies its full takeoff and yaw-sweep profile at **~3.7× real-time with PX4 in the
lockstep loop**. The earlier CPU default reached ~1.0×. The PID loop, one graph, reaches **~19×**.
The host solvers ride the same graph: acados reaches ~1.4× and the trained policy ~4.8×, versus
CPU runs of 0.7× and 0.5×. Capture forces one
subtlety: sensor noise must **dither per replay**, through a device step counter incremented inside
the graph. Otherwise a frozen captured sensor stream reads to PX4's estimator as a stuck sensor and
position fusion never starts.

### Capture and automatic differentiation share one prerequisite

The *same* thing gates CUDA-graph capture and reverse-mode automatic differentiation: neither can
cross a host, marshalling, or process boundary. The work that keeps the per-tick loop device-native
unlocks both. The eager and differentiable paths share the per-tick control sequence of observe →
control → actuate. They don't share the *outer* loop. They differ in their memory model, with
persistent double-buffers for capture versus one state per step for backprop-through-time, in host
scaffolding, and in the physics assembly. So components take their buffers as arguments, and one
set of Warp kernels serves both callers.

## Representation & language boundaries

Interfaces are the contract. Representation isn't mandated. **Inside a captured or differentiable
region** all components share one device representation, Warp by default, and any
CUDA-array-interface or DLPack framework can join zero-copy. **At a host stage** a component can
be any language, process, or device, at the cost of a per-tick copy and no capture or automatic
differentiation across that stage. For the current stack there are **three** kinds. The PX4
controller's `truth` and `exchange` run every tick, and talk to PX4 SITL over its lockstep
[link](concepts.md#link). The gimbal controller's `gimbal_device` reads its port with no wait every
tick. The RTX sensors' host stage syncs the [render stage](concepts.md#render-stage) from Newton's state
on the device through `ovnewton`. It steps `ovrtx` once at the sensor's rate and hands back each due
sensor's output on the tick that asked for it.

## Determinism

Determinism is a foundational engine property, separate from the preceding strategy. Given a
scenario, a seed, and pinned code, PX4, and parameter versions, a run reproduces bit-for-bit. This
requires one seeded Random Number Generator (RNG) tree with named sub-streams, fixed-step lockstep,
deterministic PX4 initialization, and no wall-clock or global RNG in the loop.

**The CPU backend is the bit-exact authority. The GPU is tolerance-gated by default, with opt-in run-to-run
determinism.** On `--device cuda`, Newton's contact and constraint solver steps float32 `mujoco-warp`, which
normally accumulates forces with race-dependent floating-point atomic adds. Setting `wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN`, or passing
`deterministic=wp.DeterministicMode.RUN_TO_RUN` to the internal `NewtonPhysics` constructor, enables Warp 1.20
deterministic reductions and `mujoco-warp`'s deterministic mode so repeated CUDA runs match bit for bit at the
cost of extra step latency. On `--device cpu`, Newton's `SolverMuJoCo` enables `use_mujoco_cpu=True` for
single-world models and steps native float64 `MuJoCo-C` alongside serial Warp CPU kernels, which is bit-exact
across CPU runs. Multi-world CPU models default to `mujoco-warp`. The CI
determinism gate runs on CPU twice and asserts a bit-exact match. Comparisons between float64 `MuJoCo-C` and
float32 `mujoco-warp` on CPU against the recorded baseline, and GPU CI runs on CUDA `mujoco-warp`, assert
tolerance-bounded agreement.

**Deterministic initialization.** Before the steady loop, initialization settles the vehicle at the
North East Down (NED) origin and samples the sensors once to seed the finite-difference Inertial
Measurement Unit (IMU). That first sample also starts each sensor's due times: a sensor at a declared
rate takes its next sample one period later. Initialization computes the magnetic field from the
scenario's Global Positioning System (GPS) origin. An inconsistent field gives PX4 an invalid heading
estimate, and it can't arm.

**The PID law is the determinism authority.** The example PID, flown through the
unchanged loop on the CPU backend, reproduces bit-for-bit run-to-run. Real PX4 SITL is
instead *tolerance-gated*. The PX4 multi-threaded work-queue interleaves same-tick estimator and
controller threads in an OS-dependent order. So armed flight isn't bit-reproducible, even though
the sim it runs on is a pure deterministic function of the actuator stream it receives. Replaying a
recorded actuator stream open-loop into the sim reproduces a flight exactly. Bit-exact real-PX4
lockstep is a tracked, reachable goal rather than a closed door.
