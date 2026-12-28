# Pure-plant OpenUSD boundary and two-tier extension model

Status: accepted.
Rollout: planned. Current `main` still uses legacy discovery hooks and peer Universal Scene Description (USD) schemas until follow-up changes land.

Before this decision, authoring a custom component, peer, or text overlay meant hand-editing `plugInfo.json` and `generatedSchema.usda`, packaging `.usdz` blobs on S3, and wiring five discovery hooks. Meanwhile, flight-stack targets, containers, host ports, and bridges leaked into vehicle USD schemas. This design adopts a strict **Pure Plant USD** boundary, explicit peer launching, and one typed extension contract aligned with Newton and OpenUSD practices.

## Considered options

- **Keep autopilot or peer `Scope` schemas in USD, or quietly launch `Px4Sitl` from USD:** rejected because those entries are runtime software settings, not physical 3D scene description. That covers PX4 Software In The Loop (SITL) airframes such as `none_*`, serial startup slots, Docker containers via `NexusAppContainerAPI`, Robot Operating System (ROS) 2 daemons via `NexusXrceAgentAPI`, host ports via `NexusSerialBridgeAPI` and `NexusOusterUdpAPI`, companion backends, and `overlayClock` overlays. Removing them makes vehicle `.usdz` assets flight-stack-agnostic and avoids re-hashing mechanical assets for firmware changes.
- **Generic `multiApplyAPI` without typed schemas for downstream components:** rejected in favor of standard OpenUSD no-code applied API schemas in `plugInfo.json` and `generatedSchema.usda`. Generating them from typed Python classes lets physical assets keep `Usd.SchemaRegistry` fallbacks, validation, and OpenUSD authoring-tool introspection.
- **Split a standalone `nexus-usd-schemas` repository now:** rejected per [0001-workspace-split.md](0001-workspace-split.md). Keeping schemas isolated inside the package avoids premature multi-repo version pinning until an external authoring tool needs its own release clock.
- **Replace the public S3 and CloudFront bucket with GitHub Releases:** rejected because GitHub Releases can't serve public documentation embeds directly. Those embeds include Cross-Origin Resource Sharing (CORS) Rerun `.rrd` recordings, `<model-viewer>` `.glb` previews, and mutable benchmark JSON feeds.

## Consequences

- **Pure Plant USD:** vehicle USD keeps only physical environment, geometry, physics, sensor, propulsion, power, and electromechanical actuator schemas. Autopilot, peer, and all seven empty `Nexus*RoleAPI` schemas drop from USD, and `Component.role` moves to Python. Optional non-USD metadata such as `px4_airframe` lives in `nexus.catalog.yaml` rather than inside `.usdz` files.
- **Explicit peers and two-tier extension:** in tier 1, callers pass `Component` and `Peer` instances directly to `Sim` with zero USD schemas. In tier 2, Python classes generate standard OpenUSD no-code schemas for physical hardware. No peer launches implicitly: every peer enters via `--preset`, `--peer`, or `Sim(peers=[...])`, and reusable **Run Preset**s bundle controllers, peers, and launch parameters orthogonally to vehicles.
- **Catalog and `NexusPlugin`:** `nexus.catalog.yaml` supports relative local `.usda` files, reusable named `layers:`, OpenUSD References onto mount prims for cross-airframe payloads, **Run Preset**s, and private GitHub Release assets via `github://owner/repo/releases/<tag>/<filename>` using `NEXUS_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN`, `gh auth token`, or `git credential fill`. One typed `NexusPlugin` entry point replaces all five legacy discovery hooks in a clean pre-1.0 break. Precedence stays uniform across `bundled < plugin < project < CLI/Sim`, colliding plugin entries fail fast, and zero-code project-local `nexus.catalog.yaml` discovery stays intact.
