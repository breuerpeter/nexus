"""The nexus Universal Scene Description (USD) schema plugin and its reader.

The plugin is codeless: `plugInfo.json` and `generatedSchema.usda` beside this file, and no compiled code.
"""

from __future__ import annotations

import json
import sys
from importlib.machinery import ModuleSpec
from importlib.metadata import entry_points
from pathlib import Path

_PLUGIN = Path(__file__).parent

# The single entry-point group downstream packages publish a NexusPlugin manifest under.
PLUGIN_ENTRY_POINT_GROUP = "nexus.plugins"


def _find_spec_no_import(fullname: str, search_path: list[str] | None) -> tuple[ModuleSpec | None, bool]:
    """Find a module spec across ``sys.meta_path`` without executing package initializers."""
    parent = fullname.rpartition(".")[0]
    namespace_key_error = False
    for finder in sys.meta_path:
        find_spec = getattr(finder, "find_spec", None)
        if find_spec is None:
            continue
        try:
            spec = find_spec(fullname, search_path)
        except KeyError as exc:
            if parent and exc.args == (parent,):
                namespace_key_error = True
            continue
        except Exception:
            continue
        if spec is not None:
            return spec, False
    return None, namespace_key_error


def _package_dirs(module: str) -> list[Path]:
    """Locate package directories along dotted *module* without importing any package initializer."""
    parts = module.split(".")
    if not module or not all(part.isidentifier() for part in parts):
        return []
    found: list[Path] = []
    search_path: list[str] | None = None
    for i, part in enumerate(parts, start=1):
        fullname = ".".join(parts[:i])
        loaded = sys.modules.get(fullname)
        if loaded is not None:
            mod_path = getattr(loaded, "__path__", None)
            if mod_path is None:
                break
            search_path = list(mod_path)
            found.extend(Path(loc) for loc in search_path)
            continue
        spec, namespace_key_error = _find_spec_no_import(fullname, search_path)
        if spec is not None:
            if spec.submodule_search_locations is None:
                break
            search_path = list(spec.submodule_search_locations)
            found.extend(Path(loc) for loc in search_path)
            continue
        if namespace_key_error and search_path is not None:
            dirs = [str(Path(loc) / part) for loc in search_path if (Path(loc) / part).is_dir()]
            if dirs:
                search_path = dirs
                found.extend(Path(loc) for loc in search_path)
                continue
        break
    return found


def register_plugins() -> None:
    """Register the nexus schema plugin with OpenUSD, then the plugin of each installed ``nexus.plugins`` package.

    A package with an entry in the ``nexus.plugins`` group ships its schema plugin's ``plugInfo.json`` at the
    root of its package, as Newton's schema package does. This locates the directory without importing the
    plugin package, so a class with heavy imports costs nothing until a run declares its schema.

    OpenUSD builds its schema registry once, on first use, and a plugin registered after that never shows
    in it, so ``import nexus_uav`` calls this before any caller can open a stage.
    """
    import newton_usd_schemas  # noqa: F401  # registers Newton's plugin: a sensor schema includes NewtonSiteAPI
    from pxr import Plug

    paths: list[str] = [str(_PLUGIN)]
    seen: set[str] = {str(_PLUGIN.resolve())}
    for entry in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        for location in _package_dirs(entry.module):
            if (location / "plugInfo.json").is_file():
                resolved = str(location.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    paths.append(str(location))
    Plug.Registry().RegisterPlugins(paths)


def peer_schemas() -> dict[str, tuple[str, str]]:
    """Each peer schema a registered plugin defines, by its identifier, to ``(nexusPeer, plugin_name)``.

    OpenUSD reads both fields from each plugin's ``plugInfo.json``, so the call imports no peer's class.
    """
    from pxr import Plug

    return {
        info["schemaIdentifier"]: (info["nexusPeer"], plugin.name)
        for plugin in Plug.Registry().GetAllPlugins()
        for info in (plugin.metadata.get("Types") or {}).values()
        if "nexusPeer" in info
    }


def peer_names() -> dict[str, str]:
    """Each peer schema a registered plugin defines, by its identifier, to the name of its peer: the ``nexusPeer``
    its type states in ``plugInfo.json``, as ``px4_sitl`` for ``NexusPx4SitlAPI``. OpenUSD reads it from the
    plugin, so the call imports no peer's class.
    """
    return {schema: peer for schema, (peer, _) in peer_schemas().items()}


def peer_schema_map(extra_dirs: tuple[Path, ...] = ()) -> dict[str, str]:
    """Read ``schemaIdentifier -> nexusPeer`` from bundled and plugin ``plugInfo.json`` files without importing ``pxr``."""
    out: dict[str, str] = {}
    seen: set[Path] = set()
    for directory in (_PLUGIN, *extra_dirs):
        plug_info = directory / "plugInfo.json"
        if not plug_info.is_file():
            continue
        resolved = plug_info.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            data = json.loads(plug_info.read_text())
        except (OSError, ValueError):
            continue
        for plugin in data.get("Plugins") or ():
            types = (plugin.get("Info") or {}).get("Types") or {}
            for info in types.values():
                if isinstance(info, dict) and "nexusPeer" in info and "schemaIdentifier" in info:
                    out[str(info["schemaIdentifier"])] = str(info["nexusPeer"])
    return out


def schema_names() -> tuple[str, ...]:
    """The identifiers of every applied API schema the nexus plugin defines, from its ``plugInfo.json``."""
    (plugin,) = json.loads((_PLUGIN / "plugInfo.json").read_text())["Plugins"]
    return tuple(info["schemaIdentifier"] for info in plugin["Info"]["Types"].values())
