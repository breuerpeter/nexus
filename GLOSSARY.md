# nexus

Open source aerial robotics and flight-stack simulation.

## Language

This glossary defines canonical domain terms across the project, including target boundaries planned in Architecture Decision Record (ADR) 0005. For live system contracts on `main`, see the Concepts design page.

**Vehicle**:
A physical drone model describing airframe geometry, inertial properties, sensors, propulsion, power, and actuators. Under ADR 0005, vehicles narrow to pure physical plants with no flight-stack software or simulator configuration.
_Avoid_: variant, drone config

**Scene**:
A physical environment in which a **Vehicle** flies, including terrain, obstacles, lighting, and world origin.
_Avoid_: map, world file

**Layer**:
A composable overlay stacked onto a **Vehicle** or **Scene** to override authored properties or add airframe-specific elements. ADR 0005 narrows vehicle layers to physical changes.
_Avoid_: config patch

**Payload Reference**:
A reusable physical payload assembly mounted onto a **Vehicle** attachment point so airframes share one definition without copying. Planned in ADR 0005.
_Avoid_: copied payload layer

**Catalog**:
A named directory of **Vehicle**s, including layered vehicle entries, and **Scene**s that a **Run** resolves by name. ADR 0005 adds top-level named **Layer**s and **Run Preset**s.
_Avoid_: asset manifest, config table

**Run**:
A single closed-loop simulation execution combining a **Vehicle**, a **Scene**, optional **Layer**s, **Component**s, **Peer**s, and runtime parameters into a recorded receipt.
_Avoid_: session, job

**Component**:
A unit of in-process simulation logic occupying one **Role** in each simulation step.
_Avoid_: module, controller-only hook

**Role**:
A fixed responsibility slot a **Component** fills in each simulation step, covering sensing, estimation, guidance, control, command processing, actuation, and forces. ADR 0005 moves role declaration out of vehicle assets.
_Avoid_: pipeline phase

**Peer**:
A companion service, process, emulator, container, or bridge whose lifecycle a **Run** manages to communicate with the simulation or external clients. ADR 0005 makes every peer run-configured rather than vehicle-declared.
_Avoid_: sidecar, helper daemon

**Run Preset**:
A reusable named bundle of controllers, **Peer**s, and launch parameters that pairs orthogonally with any physical **Vehicle**. Planned in ADR 0005.
_Avoid_: companion vehicle, peer variant

**Plugin**:
A packaged downstream extension that contributes **Catalog** entries, **Component**s, **Peer**s, or recording outputs to the framework. ADR 0005 unifies downstream extensions under one contract.
_Avoid_: fork
