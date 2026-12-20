---
description: "The quadrotor vehicles nexus supports, resolved by name from the catalog to a Universal Scene Description (USD) file: the open quad and the Freefly Astro Max."
---

# Vehicles

The catalog resolves vehicles by name, with `nexus run --vehicle <name>`, to a USD. The framework only ever builds a model from a USD and never synthesizes
one in code. See [Conventions](../../design/conventions.md).

!!! warning
    Only quadrotor vehicles fly in nexus.

## Generic quadrotor

`quad` is an Apache-2.0 generic quadrotor authored from USD geometric primitives by
`scripts/assets/author_quad_vehicle.py`. It declares PX4 on the stock `10016_none_iris` airframe with symmetric rotor
positions and carries its own round-number flight model.

<!-- model-preview: quad -->

## Freefly Systems Astro Max

Astro is an industrial quadrotor for professional applications such as mapping and
inspection. Learn more on the [Freefly Systems](https://freeflysystems.com/) website.

The catalog carries two Astro Max vehicles: `astro_max_base`, the base build, and
`astro_max_fpv`, which is `astro_max_base` plus a layer that adds a First Person View (FPV) camera,
so both Astro Max entries share one base airframe.

### Base

<!-- Interactive 3D preview, injected from catalog.yaml by docs/hooks/vehicle_previews.py.
     Serves the .glb sibling of the vehicle's USD on CloudFront (or a local assets/local/
     copy when present, for preview-before-publish). -->

<!-- model-preview: astro_max_base -->

### FPV

<!-- model-preview: astro_max_fpv -->

!!! warning
    The simulation doesn't claim to accurately mimic the flight dynamics of Astro.
    If you are developing on Astro, don't fully rely on Software In The Loop (SITL)
    simulation to make conclusions about real-world behavior.
