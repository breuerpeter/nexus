# nexus

Open source aerial robotics and flight-stack simulation built on Newton, Warp, and OpenUSD.

## Language

**Vehicle**:
A pure physical plant asset in Universal Scene Description (USD) describing airframe geometry, physics, sensors, propulsion, power, and electromechanical actuators, free of flight-stack controllers, **Peer**s, or simulator configuration.
_Avoid_: variant, drone config, Software In The Loop (SITL) model

**Layer**:
A physical OpenUSD sublayer stacked onto a **Vehicle** or scene, either a local `.usda` file or a content-addressed `.usdz` blob, to override parameters or add airframe-specific hardware.
_Avoid_: peer layer, runtime overlay

**Payload Reference**:
A reusable physical payload assembly mounted onto a **Vehicle** mount prim through an OpenUSD Reference rather than an airframe-specific sublayer.
_Avoid_: copied payload layer

**Catalog**:
A registry of named **Vehicle**s, reusable **Layer**s, scenes, and **Run Preset**s resolved in strict precedence from bundled, installed **Plugin**, project-local, and launch sources.
_Avoid_: asset manifest, config table

**Run**:
A single closed-loop simulation execution combining a **Vehicle**, a scene, optional **Layer**s, explicit **Component**s and **Peer**s or a **Run Preset**, and runtime parameters into a recorded receipt.
_Avoid_: session, job

**Component**:
A unit of per-tick simulation logic in the run's process that declares its **Role** and read/write signals. It attaches directly in Python or through a physical **Vehicle** USD schema.
_Avoid_: module, controller-only hook

**Role**:
A fixed slot a **Component** occupies in each simulation tick: `sensor`, `estimator`, `guidance`, `controller`, `command`, `actuator`, or `force`. Each **Component** class declares its own **Role**.
_Avoid_: role schema

**Peer**:
A run-configured external process, emulator, container, or protocol bridge started and stopped explicitly by a **Run**. It's never authored in USD and never launched implicitly.
_Avoid_: declared peer, USD peer

**Run Preset**:
A reusable named bundle of controllers, **Peer**s, and launch parameters that composes orthogonally with any physical **Vehicle**.
_Avoid_: companion vehicle, peer variant

**Plugin**:
A packaged downstream extension registered through one typed contract that supplies a **Catalog**, **Peer** pins, **Component**s, **Peer**s, or recording sinks to the framework.
_Avoid_: entry-point bundle, fork
