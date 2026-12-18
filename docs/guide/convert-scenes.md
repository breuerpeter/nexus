---
description: "Prepare a Universal Scene Description (USD) scan as a flyable visual world: normalize the root prim and sky, pick a start point, author the geodetic origin, preview-fly it, and publish it to the catalog."
---

# Converting scenes

Prepare a self-contained `.usdz` scene package for the catalog
[scenes](../reference/assets/scenes.md): a visual world the First Person View (FPV) vehicles fly
in. Every scene package obeys the conventions in `scripts/assets/scene_root.py`. That means one
root `Xform`, the `defaultPrim` and the target the runtime places `start` at, holding everything,
including the authored **sky** of dome plus sun. There is no in-code sky. The scene file, a
Universal Scene Description (USD), owns its lighting. See
[what every scene file carries](../reference/assets/scenes.md#what-every-scene-file-carries).

Keep local scene packages under **`NEXUS_DATA`**, defaulting to `~/data`:

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
```

## 1. Normalize the scene root and sky

Export your scene to Z-up metres as an editable `.usd`, `.usda`, or `.usdc` layer, with
`upAxis = "Z"` and `metersPerUnit = 1`. Then normalize it onto one transform-free `/World` `Xform`,
set `defaultPrim`, author the default dome and sun sky, and package it as `.usdz`. Pass `--no-sky`
if the scene brings its own lighting:

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
uv run python scripts/assets/scene_root.py "$NEXUS_DATA/scans/my_site_raw.usda" \
    --out "$NEXUS_DATA/scans/my_site_raw.usdz"
```

## 2. Pick the start

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
uv run python scripts/assets/spawn_site.py "$NEXUS_DATA/scans/my_site_raw.usdz" \
    --origin=<lat>,<lon>,<alt>
```

Prints the catalog `start:`, a flat open-terrain spot near the scene center, and, with `--origin`,
the scene's geodetic origin measured **at that start**, as the command that authors it. Both are
advisory: eyeball, tweak numbers, without changing the scene USD.

Then author the origin on `/World/PhysicsScene`, with the values the command printed. A run fails
on a scene that authors none:

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
uv run python scripts/assets/author_scene_origin.py "$NEXUS_DATA/scans/my_site_raw.usdz" \
    "$NEXUS_DATA/scans/my_site.usdz" --origin=<lat>,<lon>,<alt>
```

If the imported scene already holds a `PhysicsScene`, `author_scene_origin.py` refuses to overwrite
it. Edit `nexus:geodeticOrigin` on that existing prim in the source layer, apply `NexusSceneAPI` if
missing, and repackage it with `scene_root.py` to `"$NEXUS_DATA/scans/my_site.usdz"`.

## 3. Preview-fly it unregistered

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
uv run --extra rtx nexus run --vehicle astro_max_fpv \
    --scene "$NEXUS_DATA/scans/my_site.usdz" --log
```

A local `--scene` path flies the file in place, from the scene's own origin: the render stage reads
it directly from disk. Inspect the `.rrd` in Rerun, and check `fpvcam`.

## 4. Publish

```bash
NEXUS_DATA="${NEXUS_DATA:-$HOME/data}"
uv run python scripts/assets/prepare_asset_upload.py --scene "$NEXUS_DATA/scans/my_site.usdz"
```

Prints the content-addressed upload key, `public/assets/usd/scenes/<name>-<sha256>.usdz`, and the
`catalog.yaml` snippet. Upload it by hand, then add the scene row with `start` from step 2.
Done: `--scene my_site` flies it anywhere.
