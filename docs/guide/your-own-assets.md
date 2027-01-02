---
description: "Fly your own Pure Plant vehicles and scenes: what the shipped catalog holds, how a run finds a catalog, contributing an asset, and keeping a catalog and a host of your own."
---

# Bringing your own assets

The framework installs with one catalog: the [bundled vehicles](../reference/assets/vehicles.md), `quad` and
the Astro Max variants, and the [scenes](../reference/assets/scenes.md) the project hosts and serves. That catalog is a starting
point, not the boundary. A project of your own flies your vehicles in your scenes by keeping a
catalog beside it, with no fork of this one and no patch on top of it.

## Pure-plant vehicle files

Every vehicle Universal Scene Description (USD) file describes only the physical machine. It holds rigid
bodies, joints, collision and visual geometry, physical sensors, batteries, electronic speed controllers,
motors, torque motors, propellers, aerodynamic drag, and hardware gimbal controllers. No autopilot, controller `Scope`, peer `Scope`, or networking configuration lives in USD.

Flight controllers, estimators, guidance components, and external peers compose orthogonally at run time.
Runs attach them through catalog `presets:`, command-line flags such as `--preset`, `--peer`, and
`--no-peer`, or Python arguments such as `Sim(..., preset=..., components=[...], peers=[...])`. That
keeps one physical `.usdz` reusable across PX4 Software In The Loop (SITL), reinforcement learning
rollouts, and custom Python controllers without editing or layering the vehicle file.

## How a run finds its catalog

A run loads its catalogs in order, each over the ones before it:

1. the catalog bundled in the package
2. the catalog of each installed plugin, see
   [A plugin that adds a catalog](#a-plugin-that-adds-a-catalog)
3. a project catalog of your own, the first hit of:
    1. the path a run names: `nexus run --vehicle <name> --scene <name> --preset sitl --catalog <path>`, or
       `Sim("<name>", scene="<name>", preset="sitl", catalog=<path>)` in a script
    2. the nearest **`nexus.catalog.yaml`** in the working directory or a directory over it, the same
       walk up that `uv`, `ruff` and `pytest` do for their own files

Each catalog extends the ones before it, so it lists only what it adds, and a run can still fly every
bundled vehicle and scene. A name that two catalogs define takes the later one's entry, and the load logs a
warning with the name and both hashes. That's how you pin a bundled asset to another version on
purpose, and how a stale copy of an entry shows up. Two installed plugins that define one name fail
the load, since no order between them means anything. A catalog
holds no defaults: every run names its vehicle, its scene, and its controller or preset, `nexus run --vehicle my_quad --scene empty --preset sitl` or
`Sim("my_quad", scene="empty", preset="sitl")`, and a catalog that still carries a `defaults` block fails to load.
Every run names the catalogs it loaded in its first log line. Its tested-config receipt lists them, in load order, under
`catalogs`: each one's kind, `bundled`, `plugin` or `project`, its owner, such as the plugin name, and its file. A recording then says whose entries produced it.

Run `uv run nexus list` to print the vehicles, layers, scenes, and presets from the merged catalog
with their sources without starting a simulation or fetching assets. Pass `--catalog <path>` to
inspect a specific project catalog file.

## A plugin that adds a catalog

A package installed beside the framework registers everything through one `nexus.plugins` entry point
returning a `NexusPlugin` manifest in its `pyproject.toml`:

```toml
[project.entry-points."nexus.plugins"]
my_drones = "my_drones.plugin:PLUGIN"
```

```python
from pathlib import Path

from nexus_uav import NexusPlugin

PLUGIN = NexusPlugin(
    name="my_drones",
    catalog=Path(__file__).with_name("nexus.catalog.yaml"),
    pins={"px4_sitl": "owner/PX4-Autopilot@<commit>"},
    components={"MySensorAPI": "my_drones.sensor:MySensor"},
)
```

Once installed, a script names a vehicle, layer, scene, or preset of the plugin from any directory
with no catalog path. A plugin whose `catalog` points at a missing file fails the load. Two installed
plugins defining the same vehicle, layer, scene, preset, pin, component, peer, or sink fail loudly.
Project entries in `nexus.catalog.yaml` override bundled and plugin entries with uniform precedence:
`bundled < installed plugin < project catalog < command-line flags or Sim`.

## What a catalog looks like

```yaml
assets:
  base: https://assets.example.com/catalog   # where this catalog's blobs live

vehicles:
  my_quad:
    usd: { name: my_quad, sha256: 3f1c…d92 }             # completed against the base
    px4_airframe: quad_x                                 # optional PX4 SITL airframe metadata
  borrowed:
    usd: { url: "https://cdn.example/x-3f1c…d92.usdz", sha256: 3f1c…d92 }   # hosted elsewhere
  in_progress:
    usd: { url: "file:///home/me/assets/draft.usdz", sha256: 9ab2…40f }     # still being authored
  my_quad_lidar:
    base: my_quad                                        # another entry, by its key
    layers:
      - { name: lidar_payload, sha256: 7c0e…1a3 }        # strongest first, each completed against the base

layers:
  calibration:
    path: layers/calibration.usda                        # local overlay, hashed at load time
  thermal_pod:
    path: layers/thermal_pod.usda
    mount: PayloadMount                                  # OpenUSD AddReference onto any vehicle mount prim

presets:
  sitl_bench:
    description: PX4 flight stack on CPU
    controllers: [px4]
    peers:
      px4_sitl: {}
    layers: [calibration]
    runtime: { device: cpu, rtf: 0.0 }
```

Vehicle definitions, presets, repeatable `--layer` flags, and `Sim(layers=...)` can all reference named
entries under `layers:`. Entries without `mount` stack as OpenUSD sublayer overlays, while entries with
`mount` attach reusable physical payloads onto named vehicle mount prims via OpenUSD `AddReference` links
across distinct airframes. Named entries under `presets:` bundle controllers, peers, layers, and runtime
flags orthogonally to physical vehicles, selected with `--preset <name>` or `Sim(preset=...)`.

Vehicle entries can also store optional non-USD metadata outside `.usdz` archives using `px4_airframe`
and `metadata:`, inherited down `base:` chains with child entries overriding base entries. Explicit preset
keyword arguments and Python peer arguments always win. Catalog metadata fills unset or empty peer
keywords automatically through each peer class's optional `vehicle_metadata_kwargs` map, such as mapping
`px4_airframe` to `airframe` on PX4 SITL.

A vehicle entry is flat or composed. A flat entry carries `usd`, the vehicle's file. A composed entry
names its `base`, another vehicle entry by its key, and its `layers`, the first listed strongest. Each
layer is a small USD file, hosted as any other asset is, that the run stacks over the base. A layer adds a
physical prim under the vehicle's body, such as a payload camera or lidar with its physical schema, or
overrides a physical parameter. So a change to one layer touches no other file. A base can itself be a
composed entry: an entry that names `astro_max_fpv` as its base gets its camera layer with it, and stacks its
own layers over both. The base can sit in another catalog, so a project's entry stacks its payload over
a bundled vehicle. The run's receipt records the file at the bottom of the chain and each layer, and a
launch's `--layer` composes over them all. The bundled `astro_max_fpv` is `astro_max_base` plus one
camera layer.

## Authoring physical plant schemas

Author only physical hardware schemas in the vehicle's USD:

- **Propulsion:** each rotor declares its propeller with `NexusPropellerAPI`, its ESC with `NexusEscAPI`,
  and its motor with `NexusMotorAPI` on its rigid body. The ESC's `nexus:channel` selects the entry of
  `controls` it reads, its `nexus:idleDuty`, `nexus:maxDuty`, and `nexus:busVoltage` define the duty map
  and bus voltage, and the motor's `nexus:kv`, `nexus:resistance`, and `nexus:currentLimit` define the
  motor constants. No `NewtonActuator` prim drives a rotor's joint. Leave `nexus:inputs:controls` unset on
  rotor ESCs. The builder automatically binds open rotor ESCs to whichever flight controller the run
  attaches.
- **Sensors:** mount each physical sensor, such as `NexusImuAPI`, `NexusMagAPI`, `NexusBaroAPI`,
  `NexusGpsAPI`, `NexusCameraAPI`, `NexusThermalCameraAPI`, or `NexusLidarAPI`, on a geometry prim under
  the body it rides, which Newton loads as a site. Hardware identity attributes such as `nexus:prodLine`
  and `nexus:prodSn` on `NexusLidarAPI` stay on the physical sensor prim so peers such as `OusterUdpPeer`
  read them directly when bound to that lidar.
- **Torque motors and gimbals:** a joint driven by an onboard hardware controller, such as a camera gimbal
  joint, declares `NexusTorqueMotorAPI` on the joint prim with `nexus:torqueConstant`,
  `nexus:currentLimit`, and `nexus:channel`. A camera gimbal declares its onboard hardware controller with
  `NexusGimbalControllerAPI` on a `Scope` under the vehicle root, targeting the camera rigid body in
  `nexus:inputs:camera` and the three joints in order in `nexus:inputs:joints`. Each gimbal joint's torque
  motor targets that gimbal `Scope` in `nexus:inputs:controls`, while rotor ESCs stay open so they bind
  automatically to the run's flight controller. The gimbal controller listens on
  User Datagram Protocol (UDP) port `13280 + instance`, and a vehicle carries one.

The [schema reference](../reference/schemas.md) lists all 15 physical schemas and their attributes.

An entry's `usd`, and each of a composed entry's layers, either carries a full `url` or a compact
`{name, sha256}` that its own catalog's `assets.base` completes into
`<base>/assets/usd/{vehicles,scenes,layers}/<name>-<sha256>.usdz`. The hosted
policy the `goto_policy` example flies sits beside them at `<base>/assets/policies/<name>-<sha256>.pt`.
The sha256 is the version pin: the resolver verifies it on fetch, and because it sits in the key the object
never changes and caches forever.

The scheme of the URL decides how a run reads it. `https://` is an anonymous GET with no credentials.
`file://` reads from disk. Relative `path:` entries resolve against the catalog YAML folder and hash
at load time, so plain-text `.usda` overlays need no `.usdz` packaging or remote upload.
`github://owner/repo/releases/<tag>/<filename>` fetches authenticated private GitHub Release assets
through `NEXUS_GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_TOKEN`, `gh auth token`, or `git credential fill`
with zero Amazon Web Services (AWS) setup. `s3://` goes through boto3 and the AWS credential chain,
installed with `nexus-uav[s3]`.

A plugin whose private bucket or GitHub host issues credentials through custom logic supplies an
`auth` callback or scheme mapping on `NexusPlugin`:

```python
from nexus_uav import NexusPlugin


def aws_credentials() -> dict[str, str]:
    token = exchange_token()  # custom credential exchange
    return {
        "aws_access_key_id": token.key_id,
        "aws_secret_access_key": token.secret,
        "aws_session_token": token.session,
    }


PLUGIN = NexusPlugin(
    name="my_drones",
    catalog="nexus.catalog.yaml",
    auth={"s3": aws_credentials},
)
```

The framework calls the auth callback only on a cache-miss download of an asset from that plugin's
catalog. It never runs at import, on a cache hit, or for another catalog's assets. For `s3://`, return a
dict of AWS credential keyword arguments. For `github://`, return a non-empty token string, a mapping
`{"token": "..."}`, or `None` to fall back to ambient credentials. Any other non-`None` return value fails
loudly. An error it raises fails the fetch and names the asset URL. A plugin with no `auth` callback uses
the standard credential
chain.

## Hosting your own

Any host that serves bytes over HTTPS works. This project uses a bucket behind a
Content Delivery Network (CDN), with objects at
`<prefix>/assets/usd/{vehicles,scenes,layers}/<name>-<sha256>.usdz`. The sha256 sits in the key, so nothing
ever overwrites anything. `scripts/assets/prepare_asset_upload.py` prepares an asset: it hashes the
USD file, prints the key to put it at and the catalog snippet to
paste, and for a vehicle converts a `.glb` preview. `--layer` prepares a layer the same way.
`--composed <entry>` converts a composed entry's `.glb` once the layers are up and the entry is in
the catalog. Its key is the entry's name and the hash of its composed stage, which the docs preview
derives the same way.

An asset is one self-contained `.usdz`, one blob and one sha256, so package a multi-file USD before
publishing it. [Converting scenes](convert-scenes.md) covers turning a scan into one.

## Contributing an asset to this catalog

Vehicles and scenes anyone can fly are welcome in the shipped catalog. Two steps, in this order:

1. **The blob goes up first.** Open an issue with the asset and a maintainer publishes it. A key
   holds the content's own hash, so publishing early is harmless: nothing can overwrite it and
   nothing points at it yet.
2. **Then the entry merges.** A pull request adds the `{name, sha256}` entry to the catalog. The
   other order leaves the catalog naming a blob nobody can fetch, which fails every run that names
   it.
