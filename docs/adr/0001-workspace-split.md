# Package boundaries and optional extras

Status: accepted.
Rollout: live on `main` across all optional extras, `.importlinter` contracts, the base-only CI install-and-import job, separate-lock `nexus-rl/` with zero `override-dependencies`, and the nightly dependency-bounds workflow in `.github/workflows/nightly-deps.yml` and `scripts/ci/nightly_deps.py` per `#130`.

## Context

Shipping `nexus-uav` with `pymavlink`, `docker`, `rerun-sdk`, and `ulog-rrd` as base dependencies couples core physics and scheduling to transport, container, and logging stacks. Downstream projects that only need headless flight dynamics pull unrelated libraries. Splitting into eight packages would mean coordinating releases across PyPI names, and `nexus-core` is already taken on PyPI, while optional extras serve every named consumer.

## Decision

Ship one distribution, `nexus-uav`, with `.importlinter` contracts keeping internal folders apart and optional extras isolating non-core dependencies:

- **Base `nexus-uav`:** batched `(N,)` component engine, `BuildContext`, generic `NewtonPhysics`, `FaultTable`, `Recorder`, open flight dynamics, CPU test-camera stand-in, and peer SDK with zero transport, container, renderer, or ML dependencies. One CI job installs the base package alone and imports it.
- **Optional extras:** isolate non-core dependencies across `px4`, `companion`, `rerun`, `rtx`, `optix`, `s3`, `policy`, `examples`, `acados`, `replay`, `sim2real`, and the convenience `all` extra. `pymavlink`, `docker`, `rerun-sdk`, `ulog-rrd`, `ovnewton`, `ovstage`, `ovrtx`, `newton[optix]`, `boto3`, `torch`, `ruckig`, `casadi`, `pyulog`, and `cyclonedds` stay out of base dependencies, while GPLv3 `evo` stays in the `ci` dependency group only.
- **Distribution boundary:** a folder becomes its own distribution only when an external consumer needs its own release clock.
- **Standing dependency rule:** core runs the `newton`, `warp-lang`, and `mujoco-warp` versions pinned by the newest released `isaaclab`, today `isaaclab==3.1.0`, `newton[sim]==1.9.0`, and `warp-lang==1.20.1`. One physics stack flies both core runs and RL training, so `nexus-rl` carries no `override-dependencies`. The nightly `.github/workflows/nightly-deps.yml` workflow for `#130` tests `--resolution highest` with an ephemeral GPU flight and `--resolution lowest-direct` against consumer bounds, and resolves the newest released `isaaclab` stack to signal the next bump.
- **Separate `nexus-rl/` lock:** keep `nexus-rl/` as a standalone `uv` project with its own lock solely to isolate the heavy ML and Isaac Lab stack and keep `isaaclab 3.1.0`'s `newton-usd-schemas>=0.9.0` floor apart from `ovnewton 0.3.0`'s `<0.7` cap in `nexus-uav[rtx]`.

## Consequences

- Downstream consumers install only the extras their workload needs, including headless CPU runs, without managing coordinated packages.
- `.importlinter` contracts and the base-only CI install-and-import job enforce internal folder boundaries and base dependency hygiene.
- Core and `nexus-rl` share one Newton and Warp physics stack with zero `override-dependencies` in `nexus-rl/pyproject.toml`.
- Pinned `ty` checks roll out incrementally by folder without splitting releases.
