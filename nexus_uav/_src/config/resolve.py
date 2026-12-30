"""Resolve a ``LaunchConfig`` against the catalog into a ``ResolvedLaunch``.

Flow: merge bundled, plugin, and project catalogs -> resolve optional named preset -> look up the
named vehicle variant (and its base, layers, and non-Universal Scene Description (USD) metadata) ->
resolve the named scene -> resolve launch override layers and mountable payloads -> materialize and
sha-verify every asset -> compose sublayers and OpenUSD Payload References -> emit the tested-config
receipt plus local paths.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any, Literal

from nexus_uav._src.assets.resolver import (
    StageLayer,
    local_usd_dependencies,
    materialize_standalone_asset,
    stack_layers,
)
from nexus_uav._src.core import logger
from nexus_uav._src.core.plugins import canonical_peer_name
from nexus_uav._src.peers import pins

from .catalog import (
    Catalog,
    CatalogError,
    CatalogFileNotFoundError,
    CatalogSource,
    CatalogValueError,
    NoMatchError,
    PinSpec,
    PresetPeer,
    PresetSpec,
    Scene,
    _materialize_asset,
    catalog_sources,
    load_sources,
)
from .models import AssetRef, LaunchConfig, LayerRef, Output, Runtime
from .receipt import ResolvedLaunch, TestedConfig, installed_packages, sanitize_receipt_value


def _local_usd(name: str | None, kind: str) -> pathlib.Path | None:
    """A vehicle or scene name that's really a local USD path: ``--vehicle path/to/model.usdz`` or
    ``--scene path/to/scene.usd``.
    """
    if not name:
        return None
    if not (name.endswith((".usd", ".usda", ".usdc", ".usdz")) or "/" in name):
        return None
    path = pathlib.Path(name).expanduser()
    if not path.exists():
        raise CatalogError(f"local {kind} USD not found: {path}")
    return path.resolve()


def _local_ref(path: pathlib.Path) -> AssetRef:
    """The receipt entry for a local file: its URL, sha256, filename, and local USD dependency hashes."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    ref = AssetRef(
        url=path.as_uri(),
        sha256=sha,
        filename=path.name,
        dependencies=local_usd_dependencies(path),
    )
    ref.local_path = path
    return ref


def _resolve_launch_layer(spec: str, catalog: Catalog) -> LayerRef:
    """Resolve one launch ``--layer`` value as either a local USD path or a named layer in the catalog.

    Path-like values (containing path separators, leading ``.``/``~``, or a USD extension) resolve strictly
    against the local filesystem so catalog entries can never hijack explicit paths.

    Raises:
        FileNotFoundError: *spec* names a path with no file on disk.
        CatalogError: *spec* names no entry in ``catalog.layers`` and no existing local file.
    """
    looks_like_path = (
        spec.lower().endswith((".usd", ".usda", ".usdc", ".usdz"))
        or "/" in spec
        or "\\" in spec
        or spec.startswith((".", "~"))
    )
    if looks_like_path:
        local = pathlib.Path(spec).expanduser()
        if not local.is_file():
            raise CatalogFileNotFoundError(f"override layer not found: {local}")
        resolved = local.resolve()
        sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
        ref = LayerRef(
            url=resolved.as_uri(),
            sha256=sha,
            filename=resolved.name,
            dependencies=local_usd_dependencies(resolved),
        )
        ref.local_path = resolved
        return ref

    if spec in catalog.layers:
        return catalog.layers[spec].to_ref()

    local = pathlib.Path(spec).expanduser()
    if local.is_file():
        resolved = local.resolve()
        sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
        ref = LayerRef(
            url=resolved.as_uri(),
            sha256=sha,
            filename=resolved.name,
            dependencies=local_usd_dependencies(resolved),
        )
        ref.local_path = resolved
        return ref
    raise CatalogError(f"unknown layer {spec!r}; catalog layers: {list(catalog.layers)}")


def _merge_preset(
    launch: LaunchConfig,
    preset: PresetSpec | None,
    catalog: Catalog,
    *,
    preset_origin_kind: Literal["bundled", "plugin", "project"] | None = None,
) -> tuple[Runtime, Output, dict[str, str | bool | None], dict[str, str], list[LayerRef]]:
    """Merge *preset* under explicit *launch* settings with strict ``preset < command-line or Sim`` precedence.

    Preset peer ``ref`` values stay separate from ``launch.peers`` so they keep the preset's own
    precedence tier (``bundled``, ``plugin``, or ``project``) below environment variables and launch flags.
    Untrusted project presets can't enable destructive ``runtime.clean`` unless explicitly opted in.
    """
    if preset is None:
        return launch.runtime, launch.output, dict(launch.peers), {}, []

    explicit_rt = set(launch.runtime.model_fields_set)
    if (
        preset_origin_kind == "project"
        and "clean" in preset.runtime.model_fields_set
        and preset.runtime.clean is True
        and "clean" not in explicit_rt
        and not launch.runtime.clean
        and not pins.project_pins_trusted()
    ):
        raise CatalogValueError(
            f"preset {launch.preset!r}: refusing destructive runtime.clean=true from untrusted project catalog; "
            f"pass --clean or clean=True, set NEXUS_CLEAN=1, or set {pins.TRUST_PROJECT_PINS_ENV}=1 explicitly "
            "for trusted projects"
        )
    rt_data = launch.runtime.model_dump()
    for field in preset.runtime.model_fields_set:
        if field not in explicit_rt:
            rt_data[field] = getattr(preset.runtime, field)
    effective_runtime = Runtime.model_validate(rt_data)

    explicit_out = set(launch.output.model_fields_set)
    out_data = launch.output.model_dump()
    for field in preset.output.model_fields_set:
        if field not in explicit_out:
            val = getattr(preset.output, field)
            if val is not None:
                out_data[field] = val
    # If the caller explicitly chose --log (or --view), clear the opposing preset flag rather than conflicting.
    if "log" in explicit_out and out_data["log"] and "view" not in explicit_out:
        out_data["view"] = False
    if "view" in explicit_out and out_data["view"] and "log" not in explicit_out:
        out_data["log"] = False
    effective_output = Output.model_validate(out_data)

    preset_peer_pins: dict[str, str] = {}
    seen_canonical_peers: dict[str, str] = {}
    for peer_name, peer_val in preset.peers.items():
        canonical = canonical_peer_name(peer_name)
        if canonical in seen_canonical_peers:
            raise CatalogError(
                f"preset {launch.preset!r}: duplicate peer entries for {canonical!r} "
                f"({seen_canonical_peers[canonical]!r} and {peer_name!r})"
            )
        seen_canonical_peers[canonical] = peer_name
        if isinstance(peer_val, str):
            preset_peer_pins[canonical] = peer_val
        elif isinstance(peer_val, PresetPeer):
            if "clean" in peer_val.kwargs:
                raise CatalogValueError(
                    f"preset {launch.preset!r}: peer {peer_name!r} can't set restricted keyword 'clean'; "
                    "use runtime.clean or --clean"
                )
            if peer_val.ref is not None:
                preset_peer_pins[canonical] = peer_val.ref
    launch_peers = dict(launch.peers)

    preset_layers = [catalog.resolve_layer(item, owner=f"preset {launch.preset!r}") for item in preset.layers]
    return effective_runtime, effective_output, launch_peers, preset_peer_pins, preset_layers


def _pin_dump(spec: Any) -> dict[str, Any]:
    """Serialize a live ``catalog.pins`` entry to a plain dict for pin source snapshots."""
    return spec.model_dump() if isinstance(spec, PinSpec) else PinSpec.model_validate(spec).model_dump()


def _reconcile_pin_sources(catalog: Catalog) -> list[CatalogSource]:
    """Reconcile snapshotted ``catalog.sources`` pins with any in-memory ``catalog.pins`` edits without reading disk."""
    live_pins = catalog.pins
    winning_raw: dict[str, tuple[int, dict[str, Any], str]] = {}
    for idx, src in enumerate(catalog.sources):
        if src.kind == "bundled" or src.loaded_pins is None:
            continue
        for peer_name, (raw_val, label) in src.loaded_pins.items():
            prev = winning_raw.get(peer_name)
            if prev is None or src.kind == "project" or catalog.sources[prev[0]].kind != "project":
                winning_raw[peer_name] = (idx, raw_val, label)

    in_memory_overrides: dict[str, tuple[dict[str, Any], str]] = {}
    mutated_keys: set[str] = set()
    for peer_name, spec in live_pins.items():
        live_dump = _pin_dump(spec)
        win = winning_raw.get(peer_name)
        if win is None:
            in_memory_overrides[peer_name] = (live_dump, catalog.pin_sources.get(peer_name, "catalog"))
        elif win[1] != live_dump:
            mutated_keys.add(peer_name)
            in_memory_overrides[peer_name] = (live_dump, catalog.pin_sources.get(peer_name, win[2]))

    reconciled: list[CatalogSource] = []
    for src in catalog.sources:
        if src.loaded_pins is None:
            reconciled.append(src)
            continue
        kept = {
            k: v
            for k, v in src.loaded_pins.items()
            if k in live_pins and not (src.kind == "project" and k in mutated_keys)
        }
        reconciled.append(
            src.model_copy()
            .with_runtime(
                auth=src.auth,
                presets=src.presets,
                pins=src.pins,
                module_dir=src.module_dir,
            )
            .with_loaded_pins(kept)
        )
    if in_memory_overrides:
        reconciled.append(CatalogSource(kind="project", name="catalog").with_loaded_pins(in_memory_overrides))
    return reconciled


def resolve(
    launch: LaunchConfig,
    catalog: Catalog | None = None,
    *,
    fetch: bool = True,
    cache_dir: str | pathlib.Path | None = None,
) -> ResolvedLaunch:
    """Resolve *launch* against *catalog*, defaulting to :func:`.catalog_sources` for ``launch.catalog``.

    With ``fetch=True``, the default, downloads and sha-verifies remote assets into the local cache,
    uses local ``path:`` assets in place, and composes sublayers and OpenUSD Payload References into a
    single resolved stage path per vehicle and scene. ``fetch=False`` builds the receipt with no network.
    """
    sources: list[CatalogSource] = []
    if catalog is None:
        sources = catalog_sources(launch.catalog)
        catalog = load_sources(sources)
        labels = [str(source.path) if source.path is not None else f"plugin:{source.name}" for source in sources]
        logger.info(f"catalogs: {', '.join(labels)}")
        pin_sources = list(catalog.sources) if catalog.sources else list(sources)
    elif catalog.sources:
        pin_sources = _reconcile_pin_sources(catalog)
    elif catalog.pins:
        pin_sources = [
            CatalogSource(kind="project", name="catalog").with_loaded_pins(
                {
                    name: (_pin_dump(spec), catalog.pin_sources.get(name, "catalog"))
                    for name, spec in catalog.pins.items()
                }
            )
        ]
    else:
        pin_sources = []

    preset_spec: PresetSpec | None = None
    preset_origin_kind: Literal["bundled", "plugin", "project"] | None = None
    preset_origin_name: str | None = None
    if launch.preset is not None:
        if launch.preset not in catalog.presets:
            raise CatalogError(f"unknown preset {launch.preset!r}; catalog presets: {list(catalog.presets)}")
        preset_spec = catalog.presets[launch.preset]
        preset_origin_kind = catalog.origin_kinds.get(("preset", launch.preset), "project")
        preset_origin_name = catalog.origins.get(("preset", launch.preset), "catalog")

    effective_runtime, effective_output, launch_peers, preset_peer_pins, preset_layers = _merge_preset(
        launch, preset_spec, catalog, preset_origin_kind=preset_origin_kind
    )

    if launch.vehicle is None:
        raise NoMatchError(f"the launch names no vehicle; name one of {list(catalog.vehicles)}")
    if launch.scene is None:
        raise CatalogError(f"the launch names no scene; name one of {list(catalog.scenes)}")

    local = _local_usd(launch.vehicle, "vehicle")
    if local is None:
        vehicle_usd, vehicle_layers = catalog.stack(launch.vehicle)
        vehicle_metadata = catalog.vehicle_metadata(launch.vehicle)
    else:
        vehicle_usd, vehicle_layers = _local_ref(local), []
        vehicle_metadata = {}

    scene_id = launch.scene
    local_scene = _local_usd(scene_id, "scene")
    if local_scene is not None:
        scene = Scene(usd=_local_ref(local_scene))
    elif scene_id not in catalog.scenes:
        raise CatalogError(f"unknown scene {scene_id!r}; have {list(catalog.scenes)}")
    else:
        scene = catalog.scenes[scene_id]

    launch_layers = [_resolve_launch_layer(spec, catalog) for spec in launch.effective_layers()]
    # Precedence (strongest first): CLI/Sim launch layers > preset layers > vehicle layers > base vehicle.
    # Deduplicate repeated ordinary sublayers keeping their strongest occurrence while preserving distinct mounts.
    override_layers: list[LayerRef] = []
    seen_override_sublayers: set[object] = set()
    for ref in (*launch_layers, *preset_layers):
        if ref.mount is None:
            key: object = ref.local_path.resolve() if ref.local_path is not None else (ref.url, ref.sha256)
            if key in seen_override_sublayers:
                continue
            seen_override_sublayers.add(key)
        override_layers.append(ref)

    veh_path: pathlib.Path | None
    if local is not None:
        veh_path = local
    elif vehicle_usd.local_path is not None:
        veh_path = _materialize_asset(vehicle_usd, cache_dir)
    else:
        veh_path = _materialize_asset(vehicle_usd, cache_dir) if fetch else None

    all_vehicle_layers = [*override_layers, *vehicle_layers]
    # Verify every selected local layer unconditionally so offline resolution never skips stale local files.
    verified_local_layers: dict[int, pathlib.Path] = {
        id(ref): _materialize_asset(ref, cache_dir) for ref in all_vehicle_layers if ref.local_path is not None
    }

    if veh_path is not None:
        if all_vehicle_layers:
            if fetch or all(ref.local_path is not None for ref in all_vehicle_layers):
                stage_layers: list[StageLayer] = []
                seen_sublayer_paths: set[pathlib.Path] = set()
                for ref in all_vehicle_layers:
                    mat_path = verified_local_layers.get(id(ref)) or _materialize_asset(ref, cache_dir)
                    if ref.mount is None:
                        resolved_mat = mat_path.resolve()
                        if resolved_mat in seen_sublayer_paths:
                            continue
                        seen_sublayer_paths.add(resolved_mat)
                    stage_layers.append(
                        StageLayer(
                            path=mat_path,
                            sha256=ref.sha256,
                            mount=ref.mount,
                            prim=ref.prim,
                        )
                    )
                veh_path = stack_layers(stage_layers, pathlib.Path(veh_path), vehicle_usd.sha256, cache_dir)
            else:
                veh_path = None
        elif fetch:
            veh_path = materialize_standalone_asset(pathlib.Path(veh_path), vehicle_usd.sha256, cache_dir)

    scn_path: pathlib.Path | None
    if local_scene is not None:
        scn_path = local_scene
    elif scene.usd.local_path is not None:
        scn_path = _materialize_asset(scene.usd, cache_dir)
    else:
        scn_path = _materialize_asset(scene.usd, cache_dir) if fetch else None

    # Only sublayer overrides compose onto the scene; mounted payloads attach strictly to vehicle mount prims.
    scene_overrides = [ref for ref in override_layers if ref.mount is None]
    if scn_path is not None:
        if scene_overrides:
            if fetch or all(ref.local_path is not None for ref in scene_overrides):
                scene_stage_layers: list[StageLayer] = []
                seen_scene_sublayers: set[pathlib.Path] = set()
                for ref in scene_overrides:
                    mat_path = verified_local_layers.get(id(ref)) or _materialize_asset(ref, cache_dir)
                    resolved_mat = mat_path.resolve()
                    if resolved_mat in seen_scene_sublayers:
                        continue
                    seen_scene_sublayers.add(resolved_mat)
                    scene_stage_layers.append(StageLayer(path=mat_path, sha256=ref.sha256))
                scn_path = stack_layers(scene_stage_layers, pathlib.Path(scn_path), scene.usd.sha256, cache_dir)
            else:
                scn_path = None
        elif fetch:
            scn_path = materialize_standalone_asset(pathlib.Path(scn_path), scene.usd.sha256, cache_dir)

    single_layer: AssetRef | None = None
    if len(override_layers) == 1:
        only = override_layers[0]
        single_layer = AssetRef(
            url=only.url,
            sha256=only.sha256,
            filename=only.filename,
            dependencies=dict(only.dependencies),
        )

    tested = TestedConfig(
        vehicle=str(local) if local is not None else launch.vehicle,
        preset=launch.preset,
        catalogs=sources,
        vehicle_usd=vehicle_usd,
        vehicle_layers=vehicle_layers,
        vehicle_metadata=sanitize_receipt_value(vehicle_metadata),
        layer=single_layer,
        layers=override_layers,
        scene=scene_id,
        scene_usd=scene.usd,
        scene_start=scene.start,
        runtime=effective_runtime,
        packages=installed_packages(),
    )
    return ResolvedLaunch(
        tested_config=tested,
        vehicle_usd_path=str(veh_path) if veh_path is not None else None,
        scene_usd_path=str(scn_path) if scn_path is not None else None,
        effective_peers=launch_peers,
        effective_output=effective_output,
        preset_spec=preset_spec,
        preset_origin_kind=preset_origin_kind,
        preset_origin_name=preset_origin_name,
        preset_peer_pins=preset_peer_pins,
        peer_pin_sources=launch.peer_pin_sources,
        pin_sources=pin_sources,
        raw_vehicle_metadata=dict(vehicle_metadata),
    )
