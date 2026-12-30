"""Single typed ``NexusPlugin`` contract and ``nexus.plugins`` entry-point discovery.

Every downstream extension enters through one ``nexus.plugins`` entry point returning a
:class:`NexusPlugin` manifest (or a zero-argument callable returning one). Bundled registrations live
in :data:`BUNDLED_PLUGIN` below all installed plugins so uniform precedence
(``bundled < installed plugin < project catalog < command-line tool or Sim``) holds across every
namespace and collisions between installed plugins fail loudly.
"""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from types import MappingProxyType
from typing import Any

from nexus_uav._src.core.errors import PluginError, PluginImportError, PluginTypeError
from nexus_uav._src.usd import PLUGIN_ENTRY_POINT_GROUP

Target = type | str
AuthCallback = Callable[[], Any] | str
AuthConfig = AuthCallback | Mapping[str, AuthCallback] | None

_PLUGINS_LOCK = threading.Lock()
_CACHE_EPOCH = 0
_CACHED_PATH_KEY: tuple[tuple[str, ...], int] | None = None
_CACHED_PLUGINS: tuple[LoadedPlugin, ...] = ()
_CACHED_REGISTRY: Mapping[str, Target] | None = None
_CACHED_PLUGIN_KEYS: frozenset[str] | None = None
_CACHED_SINKS: Mapping[str, Target] | None = None


def _is_dotted_ident(text: str) -> bool:
    return bool(text) and all(part.isidentifier() for part in text.split("."))


def _check_single_line(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\n" in value or "\r" in value:
        raise ValueError(
            f"{label} must be a non-empty single-line string without surrounding whitespace, got {value!r}"
        )
    return value


def _check_import_path(value: str, label: str) -> str:
    mod, sep, attr = value.partition(":")
    if not (sep and _is_dotted_ident(mod) and _is_dotted_ident(attr)):
        raise ValueError(f"{label} import path must look like 'module:Symbol', got {value!r}")
    return value


def _check_target(value: Any, label: str) -> Target:
    if isinstance(value, type):
        return value
    if isinstance(value, str):
        return _check_import_path(value, label)
    raise TypeError(f"{label} must be a class or 'module:Class' string, got {type(value).__name__}")


def _check_auth_callback(value: Any, label: str) -> AuthCallback:
    if callable(value):
        return value
    if isinstance(value, str):
        return _check_import_path(value, label)
    raise TypeError(f"{label} must be a callable or 'module:function' string, got {type(value).__name__}")


def load_import_target(target: str) -> Any:
    """Resolve a ``module:Symbol`` import string lazily."""
    _check_import_path(target, "target")
    module_name, _, attr_path = target.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
    except PluginImportError:
        raise
    except (ImportError, AttributeError) as exc:
        raise PluginImportError(f"failed to load plugin target {target!r}: {exc}") from exc
    return obj


def normalize_auth(auth: AuthConfig) -> Mapping[str, AuthCallback]:
    """Normalize a plugin's ``auth`` argument into a read-only mapping keyed by URL scheme."""
    if auth is None:
        return MappingProxyType({})
    if isinstance(auth, Mapping):
        cleaned: dict[str, AuthCallback] = {}
        for raw_scheme, provider in auth.items():
            scheme = _check_single_line(raw_scheme, "auth scheme").lower()
            cleaned[scheme] = _check_auth_callback(provider, f"auth[{scheme!r}]")
        return MappingProxyType(cleaned)
    return MappingProxyType({"s3": _check_auth_callback(auth, "auth")})


def resolve_auth_callable(auth: AuthConfig, scheme: str) -> Callable[[], Any] | None:
    """Return a zero-argument callable for *scheme* from *auth*, resolving string targets lazily on invocation."""
    mapping = normalize_auth(auth)
    provider = mapping.get(scheme.lower())
    if provider is None:
        return None
    if isinstance(provider, str):
        target = provider

        def _lazy_call() -> Any:
            fn = load_import_target(target)
            if not callable(fn):
                raise PluginTypeError(f"auth provider {target!r} is not callable")
            return fn()

        return _lazy_call
    return provider


@dataclass(frozen=True)
class NexusPlugin:
    """Typed manifest for a downstream nexus package discovered through the ``nexus.plugins`` entry-point group.

    Register one entry point in ``pyproject.toml`` pointing at a :class:`NexusPlugin` instance or a
    zero-argument callable returning one::

        [project.entry-points."nexus.plugins"]
        acme = "acme_drones.plugin:PLUGIN"

    String import paths (``"module:Class"`` or ``"module:function"``) stay unimported until a run needs them.

    Attributes:
        name: Unique plugin identifier shown in collision diagnostics, ``nexus list``, and receipts.
        catalog: Optional path to the plugin's catalog YAML file. Relative paths resolve against the directory
            of the module publishing the entry point.
        pins: Optional mapping of peer name to pin reference string (or ``{"ref": ..., "artifacts": {...}}``).
        components: Optional mapping of component schema identifier (or name) to class or ``"module:Class"``.
        peers: Optional mapping of peer schema identifier or peer name to class or ``"module:Class"``.
        sinks: Optional mapping of recording sink name to class or ``"module:Class"``.
        presets: Optional mapping of preset name to preset dictionary or :class:`~nexus_uav.PresetSpec`.
        auth: Optional asset credential provider: either a zero-argument callable (or ``"module:func"``) for
            ``s3://`` fetches, or a mapping keyed by URL scheme such as ``{"s3": ..., "github": ...}``.
    """

    name: str
    catalog: str | Path | None = None
    pins: Mapping[str, Any] = field(default_factory=dict)
    components: Mapping[str, Target] = field(default_factory=dict)
    peers: Mapping[str, Target] = field(default_factory=dict)
    sinks: Mapping[str, Target] = field(default_factory=dict)
    presets: Mapping[str, Any] = field(default_factory=dict)
    auth: AuthConfig = None

    def __post_init__(self) -> None:
        _check_single_line(self.name, "plugin name")
        if self.catalog is not None:
            if isinstance(self.catalog, str):
                _check_single_line(self.catalog, f"plugin {self.name!r} catalog")
            elif not isinstance(self.catalog, Path):
                raise TypeError(
                    f"plugin {self.name!r} catalog must be a path string, Path, or None, "
                    f"got {type(self.catalog).__name__}"
                )
        if not isinstance(self.pins, Mapping):
            raise TypeError(f"plugin {self.name!r} pins must be a mapping, got {type(self.pins).__name__}")
        clean_pins: dict[str, Any] = {}
        for k, v in self.pins.items():
            clean_pins[_check_single_line(k, f"plugin {self.name!r} pin name")] = v

        if not isinstance(self.components, Mapping):
            raise TypeError(f"plugin {self.name!r} components must be a mapping, got {type(self.components).__name__}")
        clean_components: dict[str, Target] = {}
        for k, v in self.components.items():
            key = _check_single_line(k, f"plugin {self.name!r} component key")
            clean_components[key] = _check_target(v, f"plugin {self.name!r} component {key!r}")

        if not isinstance(self.peers, Mapping):
            raise TypeError(f"plugin {self.name!r} peers must be a mapping, got {type(self.peers).__name__}")
        clean_peers: dict[str, Target] = {}
        for k, v in self.peers.items():
            key = _check_single_line(k, f"plugin {self.name!r} peer key")
            clean_peers[key] = _check_target(v, f"plugin {self.name!r} peer {key!r}")

        overlap = sorted(set(clean_components) & set(clean_peers))
        if overlap:
            raise ValueError(
                f"plugin {self.name!r} registers {', '.join(repr(k) for k in overlap)} in both components and peers"
            )

        if not isinstance(self.sinks, Mapping):
            raise TypeError(f"plugin {self.name!r} sinks must be a mapping, got {type(self.sinks).__name__}")
        clean_sinks: dict[str, Target] = {}
        for k, v in self.sinks.items():
            key = _check_single_line(k, f"plugin {self.name!r} sink key")
            clean_sinks[key] = _check_target(v, f"plugin {self.name!r} sink {key!r}")

        if not isinstance(self.presets, Mapping):
            raise TypeError(f"plugin {self.name!r} presets must be a mapping, got {type(self.presets).__name__}")
        clean_presets: dict[str, Any] = {}
        for k, v in self.presets.items():
            clean_presets[_check_single_line(k, f"plugin {self.name!r} preset name")] = v

        clean_auth = normalize_auth(self.auth)

        object.__setattr__(self, "pins", MappingProxyType(clean_pins))
        object.__setattr__(self, "components", MappingProxyType(clean_components))
        object.__setattr__(self, "peers", MappingProxyType(clean_peers))
        object.__setattr__(self, "sinks", MappingProxyType(clean_sinks))
        object.__setattr__(self, "presets", MappingProxyType(clean_presets))
        object.__setattr__(self, "auth", clean_auth)


@dataclass(frozen=True)
class LoadedPlugin:
    """A discovered :class:`NexusPlugin` paired with its entry-point metadata and module directory."""

    plugin: NexusPlugin
    entry_name: str
    distribution: str
    module_dir: Path | None

    def resolved_catalog(self) -> Path | None:
        """Return the plugin's catalog path, resolving relative paths against ``module_dir``."""
        if self.plugin.catalog is None:
            return None
        raw = Path(self.plugin.catalog)
        if raw.is_absolute():
            return raw
        if self.module_dir is None:
            raise PluginError(
                f"plugin {self.plugin.name!r} declares relative catalog {self.plugin.catalog!r}, "
                "but its defining module has no filesystem directory"
            )
        return (self.module_dir / raw).resolve()

    def auth_for(self, scheme: str) -> Callable[[], Any] | None:
        """Return a lazy auth callable for *scheme*, or ``None`` if the plugin provides none."""
        return resolve_auth_callable(self.plugin.auth, scheme)


# Bundled framework registrations in the ``bundled`` precedence tier (strictly below installed plugins).
BUNDLED_PLUGIN = NexusPlugin(
    name="nexus",
    components={
        "NexusImuAPI": "nexus_uav._src.vehicle.sensors:ImuSensor",
        "NexusMagAPI": "nexus_uav._src.vehicle.sensors:MagSensor",
        "NexusBaroAPI": "nexus_uav._src.vehicle.sensors:BaroSensor",
        "NexusGpsAPI": "nexus_uav._src.vehicle.sensors:GpsSensor",
        "NexusCameraAPI": "nexus_uav._src.vehicle.sensors.rtx.camera:RtxCameraSensor",
        "NexusThermalCameraAPI": "nexus_uav._src.vehicle.sensors.rtx.thermal:RtxThermalSensor",
        "NexusLidarAPI": "nexus_uav._src.vehicle.sensors.rtx.lidar:RtxLidarSensor",
        "NexusPropellerAPI": "nexus_uav._src.vehicle.forces.propellers:Propeller",
        "NexusDragAPI": "nexus_uav._src.vehicle.forces.drag:AirframeDrag",
        "NexusEscAPI": "nexus_uav._src.vehicle.commands.esc:Esc",
        "NexusBatteryAPI": "nexus_uav._src.vehicle.commands.battery:Battery",
        "NexusMotorAPI": "nexus_uav._src.vehicle.actuators.motor:Motor",
        "NexusTorqueMotorAPI": "nexus_uav._src.vehicle.actuators.torque_motor:TorqueMotor",
        "NexusGimbalControllerAPI": "nexus_uav._src.vehicle.controllers.gimbal:GimbalController",
        "NexusPx4API_1": "nexus_uav._src.vehicle.controllers.px4:Px4MavlinkController",
    },
    peers={
        "NexusPx4SitlAPI": "nexus_uav._src.peers.px4_sitl.runner:Px4Sitl",
        "NexusXrceAgentAPI": "nexus_uav._src.peers.xrce_agent.runner:XrceAgent",
        "NexusCompanionAPI": "nexus_uav._src.peers.companion.runner:Companion",
        "NexusSerialBridgeAPI": "nexus_uav._src.peers.serial_bridge.runner:SerialBridge",
        "NexusAppContainerAPI": "nexus_uav._src.peers.app_container.runner:AppContainerPeer",
        "NexusOusterUdpAPI": "nexus_uav._src.peers.ouster_udp:OusterUdpPeer",
        "ovrtx": "nexus_uav._src.vehicle.sensors.rtx.stage:RenderStage",
    },
    sinks={
        "rerun": "nexus_uav._src.logging.rerun_logging:RerunRecordingSink",
    },
)


def _module_dir(module_name: str) -> Path | None:
    module = sys.modules.get(module_name)
    if module is None:
        return None
    mod_file = getattr(module, "__file__", None)
    if mod_file:
        return Path(mod_file).resolve().parent
    mod_path = getattr(module, "__path__", None)
    if mod_path:
        first = next(iter(mod_path), None)
        if first:
            return Path(first).resolve()
    return None


def clear_plugin_cache() -> None:
    """Clear the memoized ``nexus.plugins`` discovery snapshot and merged lookup tables."""
    global _CACHE_EPOCH, _CACHED_PATH_KEY, _CACHED_PLUGINS, _CACHED_REGISTRY, _CACHED_PLUGIN_KEYS, _CACHED_SINKS
    with _PLUGINS_LOCK:
        _CACHE_EPOCH += 1
        _CACHED_PATH_KEY = None
        _CACHED_PLUGINS = ()
        _CACHED_REGISTRY = None
        _CACHED_PLUGIN_KEYS = None
        _CACHED_SINKS = None


def discover_plugins() -> tuple[LoadedPlugin, ...]:
    """Load and check every installed ``nexus.plugins`` entry point, sorted by entry-point name.

    Caches per ``sys.path`` snapshot and invalidation epoch so steady-state lookups avoid rescanning
    ``importlib.metadata.entry_points()``. Call :func:`clear_plugin_cache` after changing installed
    distribution metadata in place under an unchanged ``sys.path``.

    Raises:
        PluginImportError: An entry point failed to import or resolve its attribute.
        PluginTypeError: An entry point didn't return a :class:`NexusPlugin`.
        PluginError: Two installed entry points declare the same plugin ``name``.
    """
    global _CACHED_PATH_KEY, _CACHED_PLUGINS, _CACHED_REGISTRY, _CACHED_PLUGIN_KEYS, _CACHED_SINKS
    path_key = (tuple(sys.path), _CACHE_EPOCH)
    with _PLUGINS_LOCK:
        if _CACHED_PATH_KEY == path_key:
            return _CACHED_PLUGINS

    entries = sorted(entry_points(group=PLUGIN_ENTRY_POINT_GROUP), key=lambda ep: (ep.name, ep.value))
    loaded: list[LoadedPlugin] = []
    seen_names: dict[str, str] = {}
    for entry in entries:
        dist_name = entry.dist.name if entry.dist is not None else entry.module
        try:
            obj = entry.load()
            if callable(obj) and not isinstance(obj, NexusPlugin):
                obj = obj()
        except PluginError:
            raise
        except (ImportError, AttributeError) as exc:
            raise PluginImportError(
                f"failed to load {PLUGIN_ENTRY_POINT_GROUP!r} entry point {entry.name!r} "
                f"of {dist_name} ({entry.value}): {exc}"
            ) from exc
        except TypeError as exc:
            raise PluginTypeError(
                f"{PLUGIN_ENTRY_POINT_GROUP!r} entry point {entry.name!r} of {dist_name} ({entry.value}): {exc}"
            ) from exc
        except ValueError as exc:
            raise PluginError(
                f"{PLUGIN_ENTRY_POINT_GROUP!r} entry point {entry.name!r} of {dist_name} ({entry.value}): {exc}"
            ) from exc
        if not isinstance(obj, NexusPlugin):
            raise PluginTypeError(
                f"{PLUGIN_ENTRY_POINT_GROUP!r} entry point {entry.name!r} of {dist_name} returned "
                f"{type(obj).__name__}, expected NexusPlugin"
            )
        if obj.name in seen_names:
            raise PluginError(f"duplicate plugin name {obj.name!r}: declared by {seen_names[obj.name]} and {dist_name}")
        seen_names[obj.name] = dist_name
        loaded.append(
            LoadedPlugin(
                plugin=obj,
                entry_name=entry.name,
                distribution=dist_name,
                module_dir=_module_dir(entry.module),
            )
        )

    result = tuple(loaded)
    with _PLUGINS_LOCK:
        if _CACHE_EPOCH == path_key[1]:
            _CACHED_PATH_KEY = path_key
            _CACHED_PLUGINS = result
            _CACHED_REGISTRY = None
            _CACHED_PLUGIN_KEYS = None
            _CACHED_SINKS = None
    return result


def _peer_alias_map(plugins: tuple[LoadedPlugin, ...]) -> dict[str, str]:
    """Return ``schemaIdentifier -> nexusPeer`` from bundled and plugin ``plugInfo.json`` files (plus live OpenUSD if loaded)."""
    from nexus_uav._src.usd import peer_schema_map

    extra_dirs = tuple(loaded.module_dir for loaded in plugins if loaded.module_dir is not None)
    aliases = peer_schema_map(extra_dirs)
    if "pxr" in sys.modules:
        from nexus_uav._src.usd import peer_schemas

        for schema, (peer_name, _) in peer_schemas().items():
            aliases.setdefault(schema, peer_name)
    return aliases


def canonical_peer_name(
    name: str,
    extra_schema_peers: Mapping[str, tuple[str, str]] | None = None,
) -> str:
    """Normalize a peer schema identifier (such as ``NexusPx4SitlAPI``) to its canonical peer name (``px4_sitl``)."""
    if extra_schema_peers is not None and name in extra_schema_peers:
        return extra_schema_peers[name][0]
    aliases = _peer_alias_map(discover_plugins())
    return aliases.get(name, name)


def check_plugin_peer_aliases(schema_peers: Mapping[str, tuple[str, str]]) -> None:
    """Reject two installed plugins registering conflicting aliases for the same canonical peer."""
    plugins = discover_plugins()
    aliases = {schema: peer_name for schema, (peer_name, _) in schema_peers.items()}
    known_peer_keys = (
        set(aliases)
        | set(aliases.values())
        | {key for plugin in (BUNDLED_PLUGIN, *(lp.plugin for lp in plugins)) for key in plugin.peers}
    )
    canonical_owners: dict[str, tuple[str, str, str]] = {}
    for loaded in plugins:
        plugin = loaded.plugin
        for namespace, entries in (("component", plugin.components), ("peer", plugin.peers)):
            for key in entries:
                if namespace != "peer" and key not in known_peer_keys:
                    continue
                canonical = aliases.get(key, key)
                prev = canonical_owners.get(canonical)
                if prev is not None and prev[0] != plugin.name:
                    raise PluginError(
                        f"peer {canonical!r} is defined by two installed plugins, "
                        f"{prev[0]} ({prev[1]} {prev[2]!r}) and {plugin.name} ({namespace} {key!r})"
                    )
                canonical_owners[canonical] = (plugin.name, namespace, key)


def merged_registry_entries() -> Mapping[str, Target]:
    """Return cached merged ``components`` and ``peers`` mappings with ``bundled < installed plugins``.

    Raises:
        ValueError: Two installed plugins claim the same component or peer key (including schema-to-peer aliases).
    """
    global _CACHED_REGISTRY, _CACHED_PLUGIN_KEYS
    plugins = discover_plugins()
    path_key = (tuple(sys.path), _CACHE_EPOCH)
    with _PLUGINS_LOCK:
        if _CACHED_PATH_KEY == path_key and _CACHED_REGISTRY is not None:
            return _CACHED_REGISTRY

    aliases = _peer_alias_map(plugins)
    known_peer_keys = (
        set(aliases)
        | set(aliases.values())
        | {key for plugin in (BUNDLED_PLUGIN, *(lp.plugin for lp in plugins)) for key in plugin.peers}
    )
    table: dict[str, Target] = {**BUNDLED_PLUGIN.components, **BUNDLED_PLUGIN.peers}
    plugin_owners: dict[str, tuple[str, str]] = {}
    canonical_peer_owners: dict[str, tuple[str, str, str]] = {}
    for loaded in plugins:
        plugin = loaded.plugin
        for namespace, entries in (("component", plugin.components), ("peer", plugin.peers)):
            for key, target in entries.items():
                if key in plugin_owners:
                    prev_ns, prev_plugin = plugin_owners[key]
                    raise PluginError(
                        f"{namespace} {key!r} is defined by two installed plugins, "
                        f"{prev_plugin} ({prev_ns}) and {plugin.name} ({namespace})"
                    )
                if namespace == "peer" or key in known_peer_keys:
                    canonical = aliases.get(key, key)
                    prev_alias = canonical_peer_owners.get(canonical)
                    if prev_alias is not None and prev_alias[0] != plugin.name:
                        raise PluginError(
                            f"peer {canonical!r} is defined by two installed plugins, "
                            f"{prev_alias[0]} ({prev_alias[1]} {prev_alias[2]!r}) and {plugin.name} ({namespace} {key!r})"
                        )
                    canonical_peer_owners[canonical] = (plugin.name, namespace, key)
                plugin_owners[key] = (namespace, plugin.name)
                table[key] = target
    frozen = MappingProxyType(table)
    plugin_keys = frozenset(plugin_owners)
    with _PLUGINS_LOCK:
        if _CACHED_PATH_KEY == path_key:
            _CACHED_REGISTRY = frozen
            _CACHED_PLUGIN_KEYS = plugin_keys
    return frozen


def plugin_registry_keys() -> frozenset[str]:
    """Return cached component and peer keys claimed by installed plugins (excluding bundled-only entries)."""
    merged_registry_entries()
    with _PLUGINS_LOCK:
        return _CACHED_PLUGIN_KEYS if _CACHED_PLUGIN_KEYS is not None else frozenset()


def merged_peer_names(schema_peers: Mapping[str, tuple[str, str]]) -> set[str]:
    """Return registered peer names from bundled and installed plugins without importing peer classes.

    Peer keys matching a schema identifier in ``schema_peers`` contribute that schema's ``nexusPeer``
    name; non-schema peer keys (excluding required non-pinnable services such as ``ovrtx``) contribute
    their own key name.
    """
    names: set[str] = set()
    for plugin in (BUNDLED_PLUGIN, *(loaded.plugin for loaded in discover_plugins())):
        for key in plugin.peers:
            if key in schema_peers:
                names.add(schema_peers[key][0])
            elif key != "ovrtx":
                names.add(key)
    return names


def merged_sinks() -> Mapping[str, Target]:
    """Return cached merged recording sink mappings with ``bundled < installed plugins``.

    Raises:
        ValueError: Two installed plugins register the same sink name.
    """
    global _CACHED_SINKS
    plugins = discover_plugins()
    path_key = (tuple(sys.path), _CACHE_EPOCH)
    with _PLUGINS_LOCK:
        if _CACHED_PATH_KEY == path_key and _CACHED_SINKS is not None:
            return _CACHED_SINKS

    table: dict[str, Target] = dict(BUNDLED_PLUGIN.sinks)
    plugin_owners: dict[str, str] = {}
    for loaded in plugins:
        plugin = loaded.plugin
        for key, target in plugin.sinks.items():
            if key in plugin_owners:
                raise PluginError(
                    f"recording sink {key!r} is defined by two installed plugins, "
                    f"{plugin_owners[key]} and {plugin.name}"
                )
            plugin_owners[key] = plugin.name
            table[key] = target
    frozen = MappingProxyType(table)
    with _PLUGINS_LOCK:
        if _CACHED_PATH_KEY == path_key:
            _CACHED_SINKS = frozen
    return frozen


__all__ = [
    "BUNDLED_PLUGIN",
    "PLUGIN_ENTRY_POINT_GROUP",
    "LoadedPlugin",
    "NexusPlugin",
    "canonical_peer_name",
    "check_plugin_peer_aliases",
    "clear_plugin_cache",
    "discover_plugins",
    "load_import_target",
    "merged_peer_names",
    "merged_registry_entries",
    "merged_sinks",
    "normalize_auth",
    "plugin_registry_keys",
    "resolve_auth_callable",
]
