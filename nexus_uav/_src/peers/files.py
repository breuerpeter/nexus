"""The files a run's peers read: the vehicle's and the scene's Universal Scene Description (USD) files, and each
layer, reference, payload, or variant dependency either composes, at their host paths.
"""

from __future__ import annotations

from pathlib import Path

from nexus_uav._src.assets.resolver import collect_local_usd_dependencies


def run_files(*files: str | Path | None) -> list[str]:
    """``files``, the vehicle's and the scene's root files, then each existing local file one of them composes.

    A run with override layers or mounted payloads opens its vehicle and its scene through root files that
    compose them on each asset, so a peer that reads the files receives every referenced host file too.
    Skips ``None`` entries, missing references, and non-file package-internal identifiers.
    """
    roots = [str(f) for f in files if f]
    seen: set[str] = {str(Path(f).resolve()) if Path(f).is_file() else f for f in roots}
    seen.update(roots)
    deps: list[str] = []
    for root in roots:
        for dep in collect_local_usd_dependencies(root):
            dep_str = str(dep)
            if dep_str not in seen:
                seen.add(dep_str)
                deps.append(dep_str)
    return [*roots, *deps]
