"""The files a run's peers read: the vehicle's and the scene's Universal Scene Description (USD) files, and each
layer or mounted payload reference either composes, at their host paths.
"""

from __future__ import annotations

from pathlib import Path


def _collect_layer_deps(layer, seen: set[str], out: list[str]) -> None:
    """Recursively collect absolute paths for sublayers, references, payloads, and variant specs of *layer*."""
    from pxr import Sdf

    def _add_asset(raw_asset: str) -> None:
        if not raw_asset or "://" in raw_asset:
            return
        abs_path = layer.ComputeAbsolutePath(raw_asset)
        if abs_path and abs_path not in seen:
            seen.add(abs_path)
            out.append(abs_path)
            child = Sdf.Layer.FindOrOpen(abs_path)
            if child is not None:
                _collect_layer_deps(child, seen, out)

    for sub in layer.subLayerPaths:
        _add_asset(sub)

    def _visit_prim(prim_spec) -> None:
        for list_op in (prim_spec.referenceList, prim_spec.payloadList):
            for item in (
                *list_op.explicitItems,
                *list_op.prependedItems,
                *list_op.appendedItems,
                *list_op.addedItems,
            ):
                if item.assetPath:
                    _add_asset(item.assetPath)
        for child_spec in prim_spec.nameChildren:
            _visit_prim(child_spec)
        for variant_set in prim_spec.variantSets.values():
            for variant in variant_set.variants.values():
                _visit_prim(variant.primSpec)

    for root_prim in layer.rootPrims:
        _visit_prim(root_prim)


def run_files(*files: str | Path | None) -> list[str]:
    """``files``, the vehicle's and the scene's root files, then each layer or reference one of them composes.

    A run with override layers or mounted payloads opens its vehicle and its scene through root files that
    compose them on each asset, so a peer that reads the files receives every referenced layer too. Leaves
    out any ``None`` file.
    """
    from pxr import Sdf

    roots = [str(f) for f in files if f]
    seen: set[str] = set(roots)
    deps: list[str] = []
    for root in roots:
        layer = Sdf.Layer.FindOrOpen(root)
        if layer is not None:
            _collect_layer_deps(layer, seen, deps)
    return [*roots, *deps]
