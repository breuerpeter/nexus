# nexus

Open source aerial robotics and flight-stack simulation.

## Language

This glossary defines canonical domain terms across the project, matching the Pure Plant Universal Scene Description (USD) boundary and two-tier extension model in Architecture Decision Record (ADR) 0005. For detailed runtime contracts, see the Concepts design page.

**Vehicle**:
A pure physical drone model describing airframe geometry, inertial properties, sensors, propulsion, power, and electromechanical actuators, with no flight-stack software or simulator configuration.
_Avoid_: variant, drone config

**Scene**:
A physical environment in which a **Vehicle** flies, including terrain, obstacles, lighting, and world origin.
_Avoid_: map, world file

**Layer**:
A composable physical overlay stacked onto a **Vehicle** or **Scene** to override authored properties or add airframe-specific hardware elements.
_Avoid_: config patch

**Payload Reference**:
A reusable physical payload assembly mounted onto a **Vehicle** attachment point so airframes share one definition without copying.
_Avoid_: copied payload layer

**Catalog**:
A named directory of **Vehicle**s, **Layer**s, **Scene**s, **Run Preset**s, and **Peer** pins that a **Run** resolves by name.
_Avoid_: asset manifest, config table

**Run**:
A single closed-loop simulation execution combining a **Vehicle**, a **Scene**, optional **Layer**s, **Component**s, **Peer**s, and runtime parameters into a recorded receipt.
_Avoid_: session, job

**Component**:
A unit of in-process simulation logic occupying one **Role** in each simulation step, declared in Python via `Component.role` and passed directly to `Sim` or instantiated from a physical USD schema.
_Avoid_: module, controller-only hook

**Role**:
A fixed responsibility slot a **Component** fills in each simulation step, covering sensing, estimation, guidance, control, command processing, actuation, and forces, declared on the Python class via `Component.role`.
_Avoid_: pipeline phase

**Peer**:
A companion service, process, emulator, container, or bridge whose lifecycle a **Run** manages to communicate with the simulation or external clients. Every peer enters explicitly through a **Run Preset**, command-line `--peer`, or `Sim(peers=[...])`.
_Avoid_: sidecar, helper daemon

**Run Preset**:
A reusable named bundle of controllers, **Peer**s, **Layer**s, and launch parameters that pairs orthogonally with any physical **Vehicle**.
_Avoid_: companion vehicle, peer variant

**Plugin**:
A packaged downstream extension that contributes **Catalog** entries, **Component**s, **Peer**s, **Run Preset**s, recording outputs, or asset auth callbacks through one typed contract.
_Avoid_: fork
