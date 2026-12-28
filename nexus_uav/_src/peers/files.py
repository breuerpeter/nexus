"""The files a run's peers read: the vehicle's and the scene's Universal Scene Description (USD) files, and each
layer or mounted payload reference either composes, at their host paths.
"""

from __future__ import annotations

from pathlib import Path


def _collect_layer_deps(layer, seen: set[str], out: list[str]) -> None:
    """Recursively collect absolute paths for sublayers and external prim references of *layer*."""
    from pxr import Sdf

    for sub in layer.subLayerPaths:
        abs_path = layer.ComputeAbsolutePath(sub)
        if abs_path and abs_path not in seen:
            seen.add(abs_path)
            out.append(abs_path)
            child = Sdf.Layer.FindOrOpen(abs_path)
            if child is not None:
                _collect_layer_deps(child, seen, out)

    def _visit_prim(prim_spec) -> None:
        for ref in prim_spec.referenceList.GetAddedOrExplicitItems():
            if ref.assetPath:
                abs_path = layer.ComputeAbsolutePath(ref.assetPath)
                if abs_path and abs_path not in seen:
                    seen.add(abs_path)
                    out.append(abs_path)
                    child = Sdf.Layer.FindOrOpen(abs_path)
                    if child is not None:
                        _collect_layer_deps(child, seen, out)
        for child_spec in prim_spec.nameChildren:
            _visit_prim(child_spec)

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
