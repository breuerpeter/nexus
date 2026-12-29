"""Isolated on-disk Universal Scene Description (USD) snapshot layers and search-path context helpers.

Opening USD files through ``Sdf.Layer.OpenAsAnonymous`` keeps fresh disk reads separate from
globally cached ``Sdf.Layer`` objects, so unsaved in-memory edits on open layers survive intact. Cached
wrapper layers written by :func:`~nexus_uav._src.assets.resolver.stack_layers` record their original
source directories in ``customLayerData["nexusSearchPaths"]`` so bare relative search-path assets
continue to resolve from any working directory.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# Custom layer data key written on stacked cache wrappers to preserve original source search roots.
SEARCH_PATHS_KEY = "nexusSearchPaths"
# Custom layer data key attached to cloned anonymous layers so readers can recover the source path.
SOURCE_PATH_KEY = "_nexusSourcePath"
# Local file extensions that Sdf.Layer.OpenAsAnonymous clones cleanly.
USD_LAYER_EXTENSIONS = frozenset({".usd", ".usda", ".usdc"})

_LIST_OP_FIELDS = (
    "explicitItems",
    "prependedItems",
    "appendedItems",
    "addedItems",
    "deletedItems",
    "orderedItems",
)


def layer_real_path(layer: Any) -> str:
    """Return the host path backing *layer*, falling back to the source path stamped on anonymous clones."""
    if layer is None:
        return ""
    real = getattr(layer, "realPath", "")
    if real:
        return str(real)
    custom = getattr(layer, "customLayerData", None)
    if isinstance(custom, dict):
        stamped = custom.get(SOURCE_PATH_KEY)
        if isinstance(stamped, str) and stamped:
            return stamped
    return ""


def _resolve_local_asset_ref(base_dir: Path, raw_ref: str) -> Path | None:
    """Resolve a local asset path relative to *base_dir*, returning ``None`` for remote URLs or missing files."""
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return None
    candidate = Path(raw_ref)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    return resolved if resolved.is_file() else None


def resolve_local_usd_asset_parts(
    layer: Any,
    raw_ref: str,
    *,
    anchor_path: Path | None = None,
) -> tuple[Path, str] | None:
    """Resolve *raw_ref* anchored at *anchor_path* or *layer* into ``(outer_host_path, package_inner_path)``.

    Returns ``None`` for remote URLs, anonymous identifiers, or missing host files. Regular files return an
    empty ``package_inner_path``; package-relative paths such as ``components.usdz[left.usda]`` return the
    resolved archive path and ``"left.usda"``.
    """
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return None
    from pxr import Ar

    resolver = Ar.GetResolver()
    real = layer_real_path(layer)
    anchor = str(anchor_path) if anchor_path is not None else (real or getattr(layer, "identifier", ""))
    anchored = resolver.CreateIdentifier(raw_ref, Ar.ResolvedPath(anchor)) if anchor else raw_ref
    resolved = str(resolver.Resolve(anchored))
    if not resolved:
        if anchor_path is not None:
            raw_outer, raw_inner = (
                Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
            )
            fallback = _resolve_local_asset_ref(anchor_path.resolve().parent, raw_outer)
            return (fallback, raw_inner) if fallback is not None else None
        abs_str = layer.ComputeAbsolutePath(raw_ref) if hasattr(layer, "ComputeAbsolutePath") else ""
        if abs_str:
            resolved = abs_str
        elif real:
            raw_outer, raw_inner = (
                Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
            )
            fallback = _resolve_local_asset_ref(Path(real).resolve().parent, raw_outer)
            return (fallback, raw_inner) if fallback is not None else None
        else:
            return None
    inner = ""
    if Ar.IsPackageRelativePath(resolved):
        resolved, inner = Ar.SplitPackageRelativePathOuter(resolved)
    candidate = Path(resolved)
    return (candidate.resolve(), inner) if candidate.is_file() else None


def layer_search_paths(path: Path) -> list[str]:
    """Read any ``nexusSearchPaths`` entries stamped on *path*'s ``customLayerData`` without touching global layers."""
    resolved = Path(path).resolve()
    if resolved.suffix.lower() not in USD_LAYER_EXTENSIONS or not resolved.is_file():
        return []
    if resolved.suffix.lower() == ".usda" and SEARCH_PATHS_KEY.encode() not in resolved.read_bytes():
        return []
    from pxr import Sdf

    try:
        layer = Sdf.Layer.OpenAsAnonymous(str(resolved))
    except Exception:
        return []
    if layer is None:
        return []
    raw = (layer.customLayerData or {}).get(SEARCH_PATHS_KEY)
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, Iterable):
        return [str(item) for item in raw if isinstance(item, str) and item]
    return []


def resolver_context_for_asset(
    root_path: Path,
    *,
    extra_search_paths: Sequence[str | Path] = (),
) -> Any:
    """Build an ``Ar.ResolverContext`` merging ambient search paths, recorded wrapper search roots, and *root_path*'s default context."""
    from pxr import Ar

    resolved = Path(root_path).resolve()
    resolver = Ar.GetResolver()
    current = resolver.GetCurrentContext()
    asset_default = resolver.CreateDefaultContextForAsset(str(resolved))

    search_paths: list[str] = []
    other_contexts: list[Any] = []

    def _add_search(sp: str) -> None:
        if sp and sp not in search_paths:
            search_paths.append(sp)

    for item in current.Get():
        if isinstance(item, Ar.DefaultResolverContext):
            for sp in item.GetSearchPath():
                _add_search(sp)
        elif item not in other_contexts:
            other_contexts.append(item)

    # Search recorded wrapper roots and explicit extra roots ahead of the wrapper directory itself.
    for sp in layer_search_paths(resolved):
        _add_search(sp)
    for sp in extra_search_paths:
        _add_search(str(sp))

    for item in asset_default.Get():
        if isinstance(item, Ar.DefaultResolverContext):
            for sp in item.GetSearchPath():
                _add_search(sp)
        elif item not in other_contexts:
            other_contexts.append(item)

    merged_items: list[Any] = []
    if search_paths:
        merged_items.append(Ar.DefaultResolverContext(search_paths))
    merged_items.extend(other_contexts)
    if not merged_items:
        return asset_default
    if len(merged_items) == 1:
        return Ar.ResolverContext(merged_items[0])
    return Ar.ResolverContext(merged_items)


def _rewrite_asset_value(
    value: Any,
    *,
    layer: Any,
    anchor_path: Path,
    asset_path_cls: type,
    asset_array_cls: type,
    value_block_cls: type,
) -> tuple[Any, bool]:
    """Rewrite resolvable ``Sdf.AssetPath`` entries to absolute paths; leave missing paths and blocks untouched."""
    if value is None or isinstance(value, value_block_cls):
        return value, False
    if isinstance(value, asset_path_cls):
        if not value.path:
            return value, False
        parts = resolve_local_usd_asset_parts(layer, value.path, anchor_path=anchor_path)
        if parts is None:
            return value, False
        target, inner = parts
        rewritten = f"{target}[{inner}]" if inner else str(target)
        if rewritten == value.path:
            return value, False
        return asset_path_cls(rewritten), True
    if isinstance(value, asset_array_cls):
        out: list[Any] = []
        changed = False
        for item in value:
            new_item, item_changed = _rewrite_asset_value(
                item,
                layer=layer,
                anchor_path=anchor_path,
                asset_path_cls=asset_path_cls,
                asset_array_cls=asset_array_cls,
                value_block_cls=value_block_cls,
            )
            out.append(new_item)
            changed = changed or item_changed
        return (asset_array_cls(out), True) if changed else (value, False)
    return value, False


def clone_anonymous_layer_stack(
    root_path: Path,
    resolver_ctx: Any,
    *,
    clone_references: bool = True,
    cloned_cache: dict[Path, Any] | None = None,
    record_source_path: bool = True,
) -> tuple[Any, dict[str, Path], list[Any]]:
    """Open *root_path* and its local file layers via ``Sdf.Layer.OpenAsAnonymous`` without mutating global layers.

    Rewrites local sublayers to cloned anonymous layers (or absolute ``.usdz`` paths). When
    *clone_references* is true, recursively clones local reference and payload arcs across prims,
    descendants, and ``variantSets``, and rewrites resolvable ``Sdf.AssetPath`` attribute values so
    anonymous layers preserve the authoring layer's base directory.

    Returns ``(anon_root, origin_by_identifier, keep_alive_layers)``.
    """
    from pxr import Ar, Sdf

    cache: dict[Path, Any] = {} if cloned_cache is None else cloned_cache
    origin_by_id: dict[str, Path] = {}
    keep_alive: list[Any] = []
    keep_alive_ids: set[str] = set()

    def _track(layer_path: Path, anon: Any) -> Any:
        origin_by_id[anon.identifier] = layer_path
        if anon.identifier not in keep_alive_ids:
            keep_alive_ids.add(anon.identifier)
            keep_alive.append(anon)
        return anon

    def _clone(layer_path: Path, active_stack: frozenset[Path]) -> Any:
        if layer_path in cache:
            return _track(layer_path, cache[layer_path])
        anon = Sdf.Layer.OpenAsAnonymous(str(layer_path))
        if anon is None:
            return None
        cache[layer_path] = anon
        _track(layer_path, anon)
        if record_source_path:
            custom = dict(anon.customLayerData) if anon.customLayerData else {}
            custom[SOURCE_PATH_KEY] = str(layer_path)
            anon.customLayerData = custom

        next_stack = active_stack | {layer_path}
        for idx in range(len(anon.subLayerPaths)):
            raw_sub = anon.subLayerPaths[idx]
            parts = resolve_local_usd_asset_parts(anon, raw_sub, anchor_path=layer_path)
            if parts is None:
                continue
            sub_path, inner = parts
            if not inner and sub_path.suffix.lower() in USD_LAYER_EXTENSIONS and sub_path not in next_stack:
                child_anon = _clone(sub_path, next_stack)
                if child_anon is not None:
                    anon.subLayerPaths[idx] = child_anon.identifier
            else:
                anon.subLayerPaths[idx] = f"{sub_path}[{inner}]" if inner else str(sub_path)

        if clone_references:

            def _resolve_arc_target(raw_asset: str) -> str | None:
                parts = resolve_local_usd_asset_parts(anon, raw_asset, anchor_path=layer_path)
                if parts is None:
                    return None
                target_path, inner = parts
                if not inner and target_path.suffix.lower() in USD_LAYER_EXTENSIONS:
                    if target_path in cache:
                        return _track(target_path, cache[target_path]).identifier
                    if target_path not in next_stack:
                        child_anon = _clone(target_path, next_stack)
                        if child_anon is not None:
                            return child_anon.identifier
                return f"{target_path}[{inner}]" if inner else str(target_path)

            def _rewrite_prim(prim_spec: Any) -> None:
                for field in _LIST_OP_FIELDS:
                    refs = list(getattr(prim_spec.referenceList, field))
                    if refs:
                        new_refs = []
                        changed = False
                        for ref in refs:
                            new_ref = ref
                            if ref.assetPath:
                                replacement = _resolve_arc_target(ref.assetPath)
                                if replacement is not None and replacement != ref.assetPath:
                                    new_ref = Sdf.Reference(
                                        assetPath=replacement,
                                        primPath=ref.primPath,
                                        layerOffset=ref.layerOffset,
                                        customData=ref.customData,
                                    )
                                    changed = True
                            new_refs.append(new_ref)
                        if changed:
                            setattr(prim_spec.referenceList, field, new_refs)

                    payloads = list(getattr(prim_spec.payloadList, field))
                    if payloads:
                        new_payloads = []
                        changed = False
                        for pl in payloads:
                            new_pl = pl
                            if pl.assetPath:
                                replacement = _resolve_arc_target(pl.assetPath)
                                if replacement is not None and replacement != pl.assetPath:
                                    new_pl = Sdf.Payload(
                                        assetPath=replacement,
                                        primPath=pl.primPath,
                                        layerOffset=pl.layerOffset,
                                    )
                                    changed = True
                            new_payloads.append(new_pl)
                        if changed:
                            setattr(prim_spec.payloadList, field, new_payloads)

                for attr_spec in prim_spec.attributes:
                    if attr_spec.HasDefaultValue():
                        new_val, changed = _rewrite_asset_value(
                            attr_spec.default,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                        )
                        if changed:
                            attr_spec.default = new_val
                    for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                        sample_val = anon.QueryTimeSample(attr_spec.path, sample_time)
                        new_val, changed = _rewrite_asset_value(
                            sample_val,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                        )
                        if changed:
                            anon.SetTimeSample(attr_spec.path, sample_time, new_val)

                for child in prim_spec.nameChildren:
                    _rewrite_prim(child)
                for variant_set in prim_spec.variantSets.values():
                    for variant in variant_set.variants.values():
                        _rewrite_prim(variant.primSpec)

            for root_prim in anon.rootPrims:
                _rewrite_prim(root_prim)

        return anon

    with Ar.ResolverContextBinder(resolver_ctx):
        root_anon = _clone(Path(root_path).resolve(), frozenset())
    return root_anon, origin_by_id, keep_alive


def open_isolated_stage(
    path: str | Path,
    *,
    load_set: Any = None,
    extra_search_paths: Sequence[str | Path] = (),
) -> Any:
    """Open *path* as an isolated ``Usd.Stage`` reading fresh on-disk content without mutating global ``Sdf.Layer`` objects."""
    from pxr import Ar, Usd

    load = Usd.Stage.LoadAll if load_set is None else load_set
    raw_path = Path(path)
    if not raw_path.is_file():
        return Usd.Stage.Open(str(path), load)

    resolved = raw_path.resolve()
    ctx = resolver_context_for_asset(resolved, extra_search_paths=extra_search_paths)
    if resolved.suffix.lower() not in USD_LAYER_EXTENSIONS:
        with Ar.ResolverContextBinder(ctx):
            return Usd.Stage.Open(str(resolved), ctx, load)

    anon_root, _origins, _keep_alive = clone_anonymous_layer_stack(resolved, ctx, clone_references=True)
    if anon_root is None:
        with Ar.ResolverContextBinder(ctx):
            return Usd.Stage.Open(str(resolved), ctx, load)
    with Ar.ResolverContextBinder(ctx):
        return Usd.Stage.Open(anon_root, ctx, load)
