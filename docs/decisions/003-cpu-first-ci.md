# Headless CPU testing and label-free CI

Status: accepted.
Rollout: `use_mujoco_cpu=True`, `MuJoCo` contact ownership, `TestCameraSensor`, and the three-tier pipeline in `.github/workflows/ci.yml` are live with required checks `pr-title` and `ci-gate`. In the implemented tiers, docs-only pull requests run Tier 0, including `lint`, Vale, `docs-build`, and doc, API, tool, and license drift tests, and skip `cpu-pytest`, `cpu-sitl`, and all GPU legs.

## Context

Running `SolverMuJoCo` on CPU through `mujoco_warp` defaults to slow CPU kernel compilation and sub-real-time stepping, pushing routine flight-stack tests onto scarce GPU runners. Gating GPU CI behind a manual `gpu` pull-request label also creates human bottlenecks and stale required checks.

## Decision

Make standard CPU runners the default for all non-perceptual testing and replace manual GPU labels with automatic path-scoped tiers behind one required `ci-gate` check:

- Enable `use_mujoco_cpu=True` and skip redundant `model.collide()` work when `device="cpu"`. Measure CPU Real Time Factor (RTF) on `main` and hosted GitHub Actions CPU runners rather than assuming spike figures.
- Pair CPU physics with a CPU test-camera stand-in `Component` so Software In The Loop (SITL), fault injection, camera protocol, and video streaming tests run on hosted `ubuntu-latest` CPU runners.
- Split CI into three automatic tiers driven by a `scope` job. Tier 0 runs lint, types, unit, and fake-peer tests on every pull request. Tier 1 runs CPU full-stack SITL when flight or peer code changes. Tier 2 runs ephemeral GPU jobs only when rendering, RL, or CUDA code changes.
- Require only `ci-gate` in branch protection so skipped GPU jobs never block merges.

## Consequences

- Routine pull requests finish on hosted CPU runners with zero manual label management.
- Ephemeral GPU spend focuses strictly on rendering, CUDA graphs, determinism, and RL changes.
- Developers gain fast local CPU iteration without requiring a local GPU, backed by measured CPU RTF numbers.
