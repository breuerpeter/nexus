---
description: "The real drone system organized into six subsystem planes, and the substitution boundary where real drone code stops and nexus's simulated components take over."
---

# Real system ↔ simulation

To test a drone subsystem as part of the full flight stack, nexus reproduces as much of the **real
drone system** as it can in CI, simulating only what it must. The real system and the sim are both organized into the
**same six subsystem planes**, so the two line up box-for-box and their difference *is* the
substitution boundary.

## The substitution boundary

The guiding principle is to **run as much real drone-system code as possible**: real PX4 firmware,
the real Ground Control Station (GCS) app, real onboard apps. The sim stands in only for the
physical layer and the hardware transports. Draw the boundary as a horizontal line: real code on
top, simulated components below, interfaces crossing it. Anything real that lacks a defined sim
counterpart is a tracked gap.

| Plane | Role | Sim treatment |
|---|---|---|
| **Physical** | airframe, sensors, actuators, power, payload hardware, the world | **Simulated**: the *only* plane the sim replaces |
| **Autopilot** | PX4 on the Flight Management Unit (FMU) | **Real, as-is** via PX4 Software In The Loop (SITL): the boundary cuts *through* the FMU |
| **Companion** | the system-on-module and its services | **Real, emulated**: the companion image under an emulator, on its own wall clock, so a run with it paces at a real-time factor of 1 |
| **Links** | radios, Wi-Fi, LTE | **Network-emulated**: bridged or loopback with added latency and loss |
| **Operator** | controller, GCS, mobile-device apps | **Real apps**: scripted, real hardware, or the browser build depending on the app |
| **Cloud** | NTRIP, Suite, fleet | **Real services or local doubles** |

## Where the boundary cuts

Two subtleties don't fit a clean plane split, because they cut *through* a device:

- **Inside the FMU.** PX4's *core* is real-as-is in SITL and is the system under test: the
  estimator, controllers, navigator, commander, MAVLink, and logger. Its NuttX *drivers* and the IO
  board **don't exist in SITL**, so the sim replaces them at the `HIL_*` ingestion layer. Those
  drivers cover the sensors, Global Positioning System (GPS), Electronic Speed Controller (ESC),
  smart battery, and rangefinder. When a test asserts on a driver's output, such as an ESC or
  smart-battery status topic, the simulated component must emit that topic, not just the underlying
  physical quantity.
- **RC has two real paths.** SBUS through the IO board, and `MANUAL_CONTROL` over MAVLink. SITL
  removes the IO-board path, so the sim injects RC either as MAVLink manual control, the real path
  for the Pilot Pro app and GCS, or as simulated RC. The choice is per scenario, since
  operator-training fidelity depends on it.

## Where a fault originates

A fault originates on the side of the boundary where its cause lives. Each side injects its own
faults, and nothing maps one side's faults to the other's.

| Cause | Origin | How a test injects it |
|---|---|---|
| The physical plane: a rotor that loses power, a sensor that drifts or stops, or a link that degrades | nexus | `Sim.inject(path, mode, ...)` on any component signal, serial line, peer relay, or proxied `sim.ports` socket |
| The firmware: a driver that stops publishing, a bus that goes down, an allocator that drops a motor | PX4 | PX4's own failure injection, the MAVLink command `MAV_CMD_INJECT_FAILURE`, which a script sends over the offboard link |

- **A physical fault is the simulation's.** PX4 runs unmodified and can't tell the fault from a real
  one. The fault sits where a part writes its value, so it reaches every reader of that value, a
  controller that isn't PX4 among them.
- **A firmware fault is PX4's.** PX4 applies it in its own code and enables it with its
  `SYS_FAILURE_EN` parameter. On PX4's main branch the sensor faults sit in the driver layer that a
  real vehicle runs too, so the same test runs on hardware. The PX4 a run pins today applies them in
  its simulator module.
- **A test picks the origin by what it asks.** A test of the firmware's reaction, which must also
  pass on hardware, uses PX4's injection. A test that reproduces a physical fault, such as the one a
  flight log shows, uses the simulation's.

The simulation's injection takes its shape from PX4's. A fault has an address and a mode. One stage
applies it where a part writes its value, from a set of active faults held as data.

## What each app needs

The planes each app exercises differ, which is what makes them incremental milestones rather
than one monolith:

| App | Physical | Autopilot | Companion | Operator | Cloud |
|---|---|---|---|---|---|
| **SITL testing in CI** ★ | simulated | PX4 SITL | emulated companion | scripted GCS or harness | test management + log pull |
| **Pilot training** | simulated | PX4 SITL | companion | real Pilot Pro hardware | cloud VM + streaming |
| **Customer preview** | simulated | PX4 SITL | companion | browser GCS + joystick | Suite import + NTRIP |
| **Flight-stack development** | simulated | PX4 SITL | optional | API client | none |
| **Design optimization** | simulated | the differentiable Proportional Integral Derivative (PID) law | none | none | none |

A run that starts the emulated companion paces at a real-time factor of 1, in CI too, since the
companion keeps its own wall clock. The other apps run as fast as they can.

The sim replaces the physical plane in every case. The rest of the stack runs progressively more real
code as an app moves from batch CI toward a human flying the sim from real hardware. The items
still to build to complete each app are the companion emulation, streaming,
and Suite round-trip.
