---
description: "The static worlds nexus flies in: flat ground, the slalom pillars, and a power line at sunset. Selected by name with --scene."
---

# Scenes

A scene is the **static world** the vehicle flies in. Pick one by name with
`nexus run --scene <name>`: every run names one, and `empty` is flat ground. The catalog,
`nexus_uav/_src/config/catalog.yaml`, resolves scenes. A local `.usdz` path such as
`--scene /path/to/scene.usdz` flies that file directly, which is the scene-development workflow.
See [Converting scenes](../../guide/convert-scenes.md).

**A scene is data: one self-contained Universal Scene Description (USD) file, ingested the same
way as the vehicle USD.** The physics adds it to the Newton `ModelBuilder`. When the vehicle
renders, the render stage opens it as its stage, alongside the vehicle. The physics engine takes
exactly each prim that authors a `UsdPhysics` schema, such as the slalom pillars, whose authored
`physics:collisionEnabled = false` makes them cost-only. The renderer shows everything. The USD is
the single authority on what it contributes, with no scene kinds, flags, or names in code.

Any scene flies with any vehicle. Whether it shows depends on the vehicle: a vehicle whose USD
authors RTX sensors renders them in the render stage, and there the scene is visible. A vehicle with none
simulates every physics prim of the same scene without a render.

| Scene | Description |
|---|---|
| `empty` | Flat ground, no static geometry, the default. A sky-only USD, because every scene carries its own lighting. |
| `slalom` | Three obstacle pillars for the sampling Model Predictive Control (MPC) demo, cost-only by authored `physics:collisionEnabled = false`. The Signed Distance Field (SDF) avoidance cost includes them, and the solver never contacts them. Avoidance is entirely the controller's job. |
| `powerline` | An overhead power line on wooden poles beside a road at sunset, 50 m square. The road runs up a smooth 3 m drop and turns 90 degrees. The line follows it past firs, ferns, and boulders. Invisible capsules make the poles, arms and wires collide, while the plants and rocks don't. The benchmark matrix flies an inspection over the line here, see [Benchmarking](../benchmarking.md). `scripts/assets/author_powerline_scene.py` builds it from [Poly Haven](https://polyhaven.com) assets, all [CC0](https://polyhaven.com/license), listed with their authors in [Scene sources](#scene-sources). |

## What every scene file carries

The authoring scripts, in `scripts/assets/scene_root.py`, normalize scene assets
onto four conventions:

- **One root prim**: a plain `Xform`, the `defaultPrim` with no transform ops, holding everything.
  The renderer normally opens the scene USD as its **root stage** and mounts the vehicle at its own
  `defaultPrim` at the world origin. It applies the catalog `start` translation to the scene root at
  runtime, so the asset never changes. If a vehicle's `defaultPrim` collides with a top-level scene
  prim, the renderer opens the vehicle as root instead. It mounts the scene under `/NexusScene`, or
  a free numbered sibling such as `/NexusScene_1`, and applies `start` there so vehicle paths stay
  aligned with Newton.
- **Its own sky**: a dome plus sun under the root, the dome plain or, as in `powerline`, carrying a
  sky-only image. There is no in-code sky: a scene USD is the
  single authority on its own lighting.
- **Optional render metadata**: a scene layer can carry `customLayerData.renderSettings`
  metadata on its root layer, which `catalog.yaml` resolution preserves on the resolved USD stage.
- **Where it sits on Earth**: a `PhysicsScene` prim at `/World/PhysicsScene` that applies
  `NexusSceneAPI` and authors `nexus:geodeticOrigin`, the latitude, longitude, and altitude of
  the world origin, which is the start point. It anchors the sensors, the Global Positioning
  System (GPS) among them. A run fails on a scene whose `PhysicsScene`
  authors no origin, and an override layer moves it. The prim sits under `/World`, never at
  `/PhysicsScene`, where a vehicle keeps its own, so a layer that moves the origin composes over
  the scene alone. The altitude is the height over mean sea level.

## Placement: `start`

Scene assets use Z-up meters with the XY origin at the center of the scene's bounding box.
*The asset doesn't bake in where the drone starts.* The catalog field `start` places a scene:

- `start: [x, y, z]`: the scene-frame point the runtime moves to the world origin, so the
  drone, placed at the origin on the z=0 physics ground, starts on that surface.
  `scripts/assets/spawn_site.py` suggests one. Tweaking it takes a catalog edit, without changing the USD.
  The physics ground is an endless plane at the start's height, so no ground a vehicle touches can
  lie below the start: a scene with a slope starts at its foot.

## Scene sources

The `powerline` scene's Poly Haven assets and their authors:

- `modular_electricity_poles`, by James Ray Cock.
- Rob Tuytel and Rico Cilliers made `fir_tree_01` and `fern_02`.
- `pine_roots`, `tree_stump_01`, `dead_tree_trunk` and `aerial_grass_rock`, by Rob Tuytel.
- `boulder_01` and `dry_branches_medium_01`, by Rico Cilliers.
- `rock_moss_set_02`, by Kless Gyzen.
- `asphalt_track`, by Dimitrios Savva.
- `belfast_sunset_puresky`, the sky, by Greg Zaal, Dimitrios Savva, and Jarod Guest.
