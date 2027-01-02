"""The checked-in catalog, named layers, presets, pins, and uniform precedence merging.

The catalog keys each vehicle variant, reusable layer, scene, run preset, and peer pin by name.
Runs merge catalogs with uniform precedence: ``bundled < installed plugin < project catalog < CLI/Sim``.
Collisions between installed plugins fail loudly across every namespace.
"""

from __future__ import annotations

import copy
import math
import numbers
import pathlib
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import (
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from nexus_uav._src.assets.resolver import (
    StageLayer,
    hosted_url,
    local_usd_dependencies,
    materialize_standalone_asset,
    sha256_file,
    stack_layers,
)
from nexus_uav._src.assets.resolver import resolve as fetch_asset
from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import AssetValueError
from nexus_uav._src.core.plugins import AuthConfig, discover_plugins, resolve_auth_callable
from nexus_uav._src.core.yaml_loader import (
    MAX_YAML_DEPTH,
    MAX_YAML_EXPANDED_BYTES,
    MAX_YAML_EXPANDED_NODES,
    YamlGraphError,
    load_yaml_unique,
)

from .models import AssetRef, LayerRef, _Base, _file_uri_to_path

_ASSET_REF_KEYS = frozenset({"path", "url", "name", "sha256", "filename"})


class CatalogError(Exception):
    """A malformed catalog: a dangling reference, an unknown scene, a plugin collision, and so on."""


class CatalogValueError(CatalogError, ValueError):
    """Catalog or preset validation failed; both a :class:`CatalogError` and a ``ValueError``."""


class CatalogFileNotFoundError(CatalogError, FileNotFoundError):
    """A requested local layer or catalog file is missing; both a :class:`CatalogError` and a ``FileNotFoundError``."""


class NoMatchError(CatalogError):
    """No vehicle variant carries the name the launch asks for."""


def _complete_ref(
    ref: Any,
    kind: str,
    base: str | None,
    what: str,
    base_dir: pathlib.Path | None,
    local_paths: dict[str, pathlib.Path] | None = None,
) -> Any:
    """Normalize a compact ``{name, sha256}``, local ``{path}``, or explicit ``{url, sha256}`` ref dict.

    Relative ``path:`` entries resolve against *base_dir* (the catalog YAML file's folder), verify
    existence, compute a runtime ``sha256`` (or validate an explicit one) plus local Universal Scene
    Description (USD) dependency hashes, and record ``local_paths[uri]`` so sibling references stay
    resolvable in place.
    """
    if not isinstance(ref, dict):
        return ref

    has_path = "path" in ref
    has_url = "url" in ref
    has_name = "name" in ref

    if has_path:
        if has_url or has_name:
            raise CatalogError(f"{what} cannot combine `path` with `url` or `name`")
        raw_path = ref["path"]
        if not isinstance(raw_path, str) or not raw_path.strip() or "\n" in raw_path or "\r" in raw_path:
            raise CatalogError(f"{what} `path` must be a non-empty single-line string, got {raw_path!r}")
        candidate = pathlib.Path(raw_path).expanduser()
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            if base_dir is None:
                raise CatalogError(
                    f"{what} uses relative path {raw_path!r} with no catalog directory to resolve against"
                )
            resolved = (base_dir / candidate).resolve()
        if not resolved.is_file():
            raise CatalogError(f"{what} local file not found: {resolved}")
        actual_sha = sha256_file(resolved)
        expected_sha = ref.get("sha256")
        if expected_sha is not None and expected_sha != actual_sha:
            raise AssetValueError(f"asset hash mismatch for {resolved}: expected {expected_sha}, got {actual_sha}")
        uri = resolved.as_uri()
        if local_paths is not None:
            local_paths[uri] = resolved
        out = {k: v for k, v in ref.items() if k != "path"}
        out["url"] = uri
        out["sha256"] = actual_sha
        out["filename"] = ref.get("filename") or resolved.name
        deps = local_usd_dependencies(resolved)
        if deps:
            out["dependencies"] = deps
        return out

    if has_name and not has_url:
        name, sha = ref["name"], ref.get("sha256", "")
        if not base:
            raise CatalogError(f"{what} {name!r} names no url and the catalog has no assets.base")
        out = {k: v for k, v in ref.items() if k != "name"}
        out["url"] = hosted_url(base, kind, name, sha)
        out["sha256"] = sha
        out["filename"] = ref.get("filename") or f"{name}.usdz"
        return out

    return ref


def _scalar_bytes(obj: Any) -> int:
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    return 0


def _check_container_graph(
    root: Any,
    *,
    max_depth: int = MAX_YAML_DEPTH,
    max_nodes: int = MAX_YAML_EXPANDED_NODES,
    max_bytes: int = MAX_YAML_EXPANDED_BYTES,
) -> None:
    """Check nested Python containers in ``O(V + E)`` time for cycles, excessive depth, nodes, and bytes."""
    visiting: set[int] = set()
    sizes: dict[int, int] = {}
    byte_sizes: dict[int, int] = {}
    sub_depths: dict[int, int] = {}

    def _children(obj: Any) -> list[Any] | None:
        if isinstance(obj, Mapping):
            out: list[Any] = []
            for k, v in obj.items():
                out.append(k)
                out.append(v)
            return out
        if isinstance(obj, (list, tuple, set, frozenset)):
            return list(obj)
        if isinstance(obj, _Base):
            return [
                getattr(obj, field)
                for field in type(obj).model_fields
                if not (isinstance(obj, AssetRef) and field == "dependencies")
            ]
        return None

    def _walk(obj: Any, depth: int) -> tuple[int, int]:
        children = _children(obj)
        if children is None:
            leaf_bytes = _scalar_bytes(obj)
            if leaf_bytes > max_bytes:
                raise CatalogValueError(f"catalog or preset expanded scalar size exceeds limit ({max_bytes} bytes)")
            return 1, leaf_bytes
        obj_id = id(obj)
        if obj_id in visiting:
            raise CatalogValueError("cyclic reference in catalog or preset data")
        if obj_id in sizes:
            if depth + sub_depths[obj_id] > max_depth:
                raise CatalogValueError(f"catalog or preset nesting depth exceeds limit ({max_depth})")
            return sizes[obj_id], byte_sizes[obj_id]
        if depth > max_depth:
            raise CatalogValueError(f"catalog or preset nesting depth exceeds limit ({max_depth})")
        visiting.add(obj_id)
        total = 1
        total_bytes = 0
        max_sub = 0
        for child in children:
            child_size, child_bytes = _walk(child, depth + 1)
            total += child_size
            total_bytes += child_bytes
            child_sub = sub_depths.get(id(child), 0)
            max_sub = max(max_sub, 1 + child_sub)
            if total > max_nodes:
                raise CatalogValueError(f"catalog or preset expanded size exceeds limit ({max_nodes} nodes)")
            if total_bytes > max_bytes:
                raise CatalogValueError(f"catalog or preset expanded scalar size exceeds limit ({max_bytes} bytes)")
        visiting.remove(obj_id)
        sizes[obj_id] = total
        byte_sizes[obj_id] = total_bytes
        sub_depths[obj_id] = max_sub
        return total, total_bytes

    _walk(root, 0)


def _clone_owned(value: Any) -> Any:
    """Return an owned copy of *value*, rejecting cycles or excessive expansion and normalizing read-only mappings
    into mutable ``dict``s with memoized sharing and without ``deepcopy`` failing on proxies or closures.
    """
    _check_container_graph(value)
    memo: dict[int, Any] = {}

    def _copy(obj: Any) -> Any:
        if isinstance(obj, (str, bytes, int, float, bool, type(None), pathlib.Path)) or callable(obj):
            return obj
        obj_id = id(obj)
        if obj_id in memo:
            return memo[obj_id]
        if isinstance(obj, Mapping):
            out_dict: dict[Any, Any] = {}
            memo[obj_id] = out_dict
            for k, v in obj.items():
                out_dict[_copy(k)] = _copy(v)
            return out_dict
        if isinstance(obj, list):
            out_list: list[Any] = []
            memo[obj_id] = out_list
            for item in obj:
                out_list.append(_copy(item))
            return out_list
        if isinstance(obj, tuple):
            out_tuple = tuple(_copy(item) for item in obj)
            memo[obj_id] = out_tuple
            return out_tuple
        if isinstance(obj, set):
            out_set = {_copy(item) for item in obj}
            memo[obj_id] = out_set
            return out_set
        if isinstance(obj, frozenset):
            out_fset = frozenset(_copy(item) for item in obj)
            memo[obj_id] = out_fset
            return out_fset
        if isinstance(obj, _Base):
            updates = {field: _copy(getattr(obj, field)) for field in type(obj).model_fields}
            copied = obj.model_copy(update=updates)
            object.__setattr__(copied, "__pydantic_fields_set__", set(obj.model_fields_set))
            if isinstance(obj, AssetRef):
                copied.credentials = obj.credentials
                copied.auth = obj.auth
                copied.local_path = obj.local_path
            memo[obj_id] = copied
            return copied
        out_other = copy.deepcopy(obj)
        memo[obj_id] = out_other
        return out_other

    return _copy(value)


def _expand_layer_item(
    item: Any,
    base: str | None,
    base_dir: pathlib.Path | None,
    local_paths: dict[str, pathlib.Path] | None = None,
) -> Any:
    """Normalize one layer entry in ``vehicles.<k>.layers`` or ``presets.<k>.layers``."""
    if isinstance(item, str):
        return item
    if isinstance(item, LayerRef):
        return _clone_owned(item)
    if isinstance(item, Mapping):
        item_dict = _clone_owned(item)
        if "usd" in item_dict and isinstance(item_dict["usd"], dict):
            conflicts = sorted(k for k in _ASSET_REF_KEYS if k in item_dict)
            if conflicts:
                raise CatalogError(
                    "layer entry cannot combine nested 'usd' with flat asset field(s): "
                    + ", ".join(repr(k) for k in conflicts)
                )
            expanded_usd = _complete_ref(item_dict["usd"], "usd/layers", base, "layer", base_dir, local_paths)
            merged = {k: v for k, v in item_dict.items() if k != "usd"}
            merged.update(expanded_usd)
            return merged
        return _complete_ref(item_dict, "usd/layers", base, "layer", base_dir, local_paths)
    return item


def _expand_named_layer(
    data: Any,
    base: str | None,
    base_dir: pathlib.Path | None,
    local_paths: dict[str, pathlib.Path] | None = None,
) -> Any:
    """Normalize one entry in ``Catalog.layers`` (accepting either ``{usd: {...}}`` or flat ref keys)."""
    if not isinstance(data, dict):
        return data
    if "usd" in data:
        out = dict(data)
        if isinstance(out["usd"], dict):
            out["usd"] = _complete_ref(out["usd"], "usd/layers", base, "layer", base_dir, local_paths)
        return out
    if any(key in data for key in ("path", "url", "name")):
        usd_part = {k: v for k, v in data.items() if k in _ASSET_REF_KEYS}
        rest = {k: v for k, v in data.items() if k not in _ASSET_REF_KEYS}
        rest["usd"] = _complete_ref(usd_part, "usd/layers", base, "layer", base_dir, local_paths)
        return rest
    return data


def _expand_vehicle_or_scene(
    data: Any,
    kind: str,
    base: str | None,
    base_dir: pathlib.Path | None,
    local_paths: dict[str, pathlib.Path] | None = None,
) -> Any:
    """Complete a vehicle or scene entry's asset refs and layer list against *base* and *base_dir*."""
    if not isinstance(data, dict):
        return data
    out = dict(data)
    if isinstance(out.get("usd"), dict):
        out["usd"] = _complete_ref(out["usd"], f"usd/{kind}", base, kind[:-1], base_dir, local_paths)
    if isinstance(out.get("layers"), list):
        out["layers"] = [_expand_layer_item(layer, base, base_dir, local_paths) for layer in out["layers"]]
    return out


def _expand_preset(
    data: Any,
    base: str | None,
    base_dir: pathlib.Path | None,
    local_paths: dict[str, pathlib.Path] | None = None,
) -> Any:
    """Complete inline layer entries inside a preset dict against *base* and *base_dir*."""
    if not isinstance(data, Mapping):
        return data
    out = _clone_owned(data)
    if isinstance(out.get("layers"), (list, tuple)):
        out["layers"] = [_expand_layer_item(layer, base, base_dir, local_paths) for layer in out["layers"]]
    return out


class LayerSpec(_Base):
    """A reusable named Universal Scene Description (USD) overlay or mountable physical payload.

    Entries without ``mount`` stack as standard OpenUSD sublayers for airframe-specific overrides.
    Entries with ``mount`` reference the payload USD onto the named mount prim on any vehicle via
    OpenUSD ``AddReference``, enabling cross-airframe physical payloads across distinct root prims.
    """

    usd: AssetRef
    mount: str | None = None
    """Target mount prim name or path on the vehicle (for example ``"PayloadMount"`` or ``"body_frd"``)."""
    prim: str | None = None
    """Optional absolute prim path inside ``usd`` to reference instead of its ``defaultPrim``."""

    @model_validator(mode="after")
    def _check_mount_and_prim(self) -> LayerSpec:
        if self.mount is not None:
            if not self.mount.strip() or self.mount != self.mount.strip() or "\n" in self.mount or "\r" in self.mount:
                raise ValueError(f"layer mount must be a non-empty single-line prim name or path, got {self.mount!r}")
        if self.prim is not None:
            if self.mount is None:
                raise ValueError("layer `prim` requires `mount` to be set")
            if not self.prim.startswith("/") or "\n" in self.prim or "\r" in self.prim:
                raise ValueError(f"layer prim must be an absolute USD prim path starting with '/', got {self.prim!r}")
        return self

    @property
    def url(self) -> str:
        return self.usd.url

    @property
    def sha256(self) -> str:
        return self.usd.sha256

    @property
    def filename(self) -> str | None:
        return self.usd.filename

    def to_ref(self) -> LayerRef:
        """Convert this named layer specification into a resolved :class:`LayerRef`."""
        ref = LayerRef(
            url=self.usd.url,
            sha256=self.usd.sha256,
            filename=self.usd.filename,
            dependencies=dict(self.usd.dependencies),
            mount=self.mount,
            prim=self.prim,
        )
        ref.credentials = self.usd.credentials
        ref.auth = self.usd.auth
        ref.local_path = self.usd.local_path
        return ref


class PinSpec(_Base):
    """A peer pin declared in a catalog's ``pins`` map or on :attr:`~nexus_uav.NexusPlugin.pins`."""

    ref: str
    artifacts: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"ref": value.strip()}
        if hasattr(value, "ref") and not isinstance(value, Mapping):
            return {"ref": str(value.ref).strip(), "artifacts": dict(getattr(value, "artifacts", {}) or {})}
        return value

    @field_validator("ref")
    @classmethod
    def _check_ref(cls, value: str) -> str:
        if not isinstance(value, str) or "\n" in value or "\r" in value:
            raise ValueError(f"pin ref must be a single-line string, got {value!r}")
        return value.strip()

    @field_validator("artifacts")
    @classmethod
    def _check_artifacts(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k.strip() or "\n" in k or "\r" in k:
                raise ValueError(f"pin artifact key must be a non-empty single-line string, got {k!r}")
            if not isinstance(v, str) or not v.strip() or "\n" in v or "\r" in v:
                raise ValueError(f"pin artifact {k!r} must be a non-empty single-line string, got {v!r}")
            norm_k = k.strip()
            if norm_k in cleaned:
                raise ValueError(f"duplicate pin artifact key {norm_k!r}")
            cleaned[norm_k] = v.strip()
        return cleaned


class PresetRuntime(_Base):
    """Optional runtime launch parameter overrides bundled in a :class:`PresetSpec`."""

    device: Literal["auto", "cpu", "cuda"] | None = None
    seed: int | None = None
    dt: float | None = None
    max_steps: int | None = None
    rtf: float | None = None
    solver: Literal["mujoco", "semi_implicit", "featherstone"] | None = None
    clean: bool | None = None
    exchange_timeout: float | None = None

    @field_validator("dt", mode="before")
    @classmethod
    def _check_dt(cls, value: object) -> float | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
            or value <= 0
            or round(float(value) * 1_000_000_000) <= 0
        ):
            raise ValueError(f"dt must be a finite positive timestep (>= 1 ns), got {value!r}")
        return float(value)

    @field_validator("exchange_timeout", mode="before")
    @classmethod
    def _check_exchange_timeout(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"exchange_timeout must be a finite positive number or None, got {value!r}")
        return float(value)

    @model_validator(mode="after")
    def _check_non_nullable_fields(self) -> PresetRuntime:
        for field in ("device", "seed", "dt", "rtf", "solver", "clean"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"preset runtime.{field} cannot be null")
        return self

    @model_serializer(mode="wrap")
    def _serialize_set_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialize only explicitly set override fields so round-trips never inject nulls."""
        return {k: v for k, v in handler(self).items() if k in self.model_fields_set}


class PresetOutput(_Base):
    """Optional recording output flags bundled in a :class:`PresetSpec`."""

    log: bool | None = None
    view: bool | None = None
    debug: bool | None = None

    @model_validator(mode="after")
    def _check_log_view(self) -> PresetOutput:
        for field in ("log", "view", "debug"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"preset output.{field} cannot be null")
        if self.log is True and self.view is True:
            raise ValueError("preset output.log and output.view are mutually exclusive")
        return self

    @model_serializer(mode="wrap")
    def _serialize_set_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Serialize only explicitly set override fields so round-trips never inject nulls."""
        return {k: v for k, v in handler(self).items() if k in self.model_fields_set}


class PresetController(_Base):
    """One controller entry declared in a :class:`PresetSpec`."""

    name: str
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value}
        return value

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"preset controller name must be a non-empty single-line string, got {value!r}")
        return value.strip()


class PresetPeer(_Base):
    """One peer configuration entry declared in a :class:`PresetSpec`."""

    ref: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("ref")
    @classmethod
    def _check_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"preset peer ref must be a non-empty single-line string, got {value!r}")
        return value.strip()


class PresetSpec(_Base):
    """A reusable named run preset bundling controllers, peers, layers, and runtime launch parameters.

    Composes orthogonally with any physical vehicle via ``--preset <name>`` or ``Sim(preset=...)``.
    Explicit ``CLI`` or ``Sim`` arguments always take precedence over preset values.
    """

    description: str = ""
    controllers: list[PresetController] = Field(default_factory=list)
    peers: dict[str, str | PresetPeer | None] = Field(default_factory=dict)
    layers: list[str | LayerRef] = Field(default_factory=list)
    runtime: PresetRuntime = Field(default_factory=PresetRuntime)
    output: PresetOutput = Field(default_factory=PresetOutput)

    @field_validator("peers")
    @classmethod
    def _check_peers(cls, value: dict[str, str | PresetPeer | None]) -> dict[str, str | PresetPeer | None]:
        cleaned: dict[str, str | PresetPeer | None] = {}
        for raw_name, raw_val in value.items():
            if not isinstance(raw_name, str) or not raw_name.strip() or "\n" in raw_name or "\r" in raw_name:
                raise ValueError(f"preset peer name must be a non-empty single-line string, got {raw_name!r}")
            name = raw_name.strip()
            if name in cleaned:
                raise ValueError(f"duplicate preset peer {name!r}")
            if isinstance(raw_val, str):
                if not raw_val.strip() or "\n" in raw_val or "\r" in raw_val:
                    raise ValueError(f"preset peer {name!r} ref must be a non-empty single line, got {raw_val!r}")
                cleaned[name] = raw_val.strip()
            else:
                cleaned[name] = raw_val
        return cleaned

    @model_validator(mode="after")
    def _recover_local_layer_paths(self) -> PresetSpec:
        """Restore ``local_path`` on local ``file://`` preset layers across dump/validate round-trips."""
        for layer in self.layers:
            if isinstance(layer, AssetRef) and layer.local_path is None:
                uri_path = _file_uri_to_path(layer.url)
                if uri_path is not None and (layer.dependencies or uri_path.is_file()):
                    layer.local_path = uri_path
        return self


def _validate_px4_airframe(value: Any, *, field_name: str = "px4_airframe") -> str:
    """Validate that a catalog ``px4_airframe`` value is a non-empty trimmed single-line string."""
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\n" in value or "\r" in value:
        raise ValueError(f"{field_name} must be a non-empty single-line string, got {value!r}")
    return value


class VehicleVariant(_Base):
    """One catalog entry: a Universal Scene Description (USD) file or a base vehicle with stacked layers.

    The entry's name is its key in :attr:`Catalog.vehicles`. A flat entry carries ``usd``. A composed
    entry names its ``base``, another entry's key, and its ``layers``, each either a named key in
    :attr:`Catalog.layers` or an inline :class:`LayerRef`, the first listed strongest. Optional non-USD
    metadata such as ``px4_airframe`` and ``metadata`` lives here outside ``.usdz`` files.
    """

    usd: AssetRef | None = None
    """The vehicle's file, for a flat entry."""
    base: str | None = None
    """The entry this one stacks its layers over, by its catalog key, for a composed entry."""
    layers: list[str | LayerRef] = Field(default_factory=list)
    """The layers over the base, the first listed strongest: catalog layer names or inline layer refs."""
    px4_airframe: str | None = None
    """Optional non-USD PX4 airframe identifier (for example ``"astro_max"``), stored outside ``.usdz``."""
    metadata: dict[str, Any] = Field(default_factory=dict)
    """Optional non-USD per-vehicle metadata mapping stored outside ``.usdz`` files."""

    @field_validator("px4_airframe")
    @classmethod
    def _check_px4_airframe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_px4_airframe(value)

    @model_validator(mode="after")
    def _one_form(self) -> VehicleVariant:
        """An entry is flat or composed: ``usd`` alone, or ``base`` with optional ``layers``."""
        if (self.usd is None) == (self.base is None):
            raise ValueError("a vehicle entry carries `usd`, or `base` and `layers`, not both and not neither")
        if self.usd is not None and self.layers:
            raise ValueError("a vehicle entry with `usd` carries no `layers`: layers stack over a `base`")
        if "px4_airframe" in self.metadata:
            meta_airframe = _validate_px4_airframe(self.metadata["px4_airframe"], field_name="metadata.px4_airframe")
            if self.px4_airframe is not None and self.px4_airframe != meta_airframe:
                raise ValueError(
                    f"conflicting px4_airframe values on vehicle entry: {self.px4_airframe!r} vs "
                    f"metadata.px4_airframe {meta_airframe!r}"
                )
        return self


class Scene(_Base):
    """A scene: its Universal Scene Description (USD) file, and where the vehicle starts in it.

    The scene USD is the single authority on its role: a USD that authors ``UsdPhysics``
    collision schemas is simulation geometry for the Newton ``ModelBuilder``, for example the slalom
    pillars; a USD without physics schemas is the visual world, referenced by the renderer,
    never the builder, so non-physical visual geometry stays out of the physics model.
    Its ``PhysicsScene`` prim authors where it sits on Earth either way, see
    ``nexus_uav._src.scene.world``.
    """

    usd: AssetRef
    start: tuple[float, float, float] | None = None
    """The scene-frame point placed at the world origin: where the vehicle starts, on the z=0
    physics ground. ``None`` = the scene's own origin. Placement is per-scene catalog data, not
    baked into the asset; ``scripts/assets/spawn_site.py`` suggests a value for a local scene.
    """


class Assets(_Base):
    """Where a catalog's blobs live: the base a compact ``{name, sha256}`` entry completes against."""

    base: str | None = None
    """The base URL, for example a Content Delivery Network (CDN), ``github://``, or ``s3://`` prefix.

    ``None`` means every hosted entry carries a full URL or local ``path:`` of its own.
    """


class Catalog(_Base):
    """The merged vehicle, layer, scene, preset, and pin catalog.

    Resolution is by name: a launch names a :class:`VehicleVariant`, a :class:`Scene`, and optional
    :class:`LayerSpec`s and :class:`PresetSpec`. Built by :func:`load_catalog` from the bundled
    ``catalog.yaml``, extended by installed :class:`~nexus_uav.NexusPlugin`s and by a project's
    ``nexus.catalog.yaml``.
    """

    assets: Assets = Field(default_factory=Assets)
    """Where this catalog's blobs live; see :class:`Assets`."""
    vehicles: dict[str, VehicleVariant] = Field(default_factory=dict)
    """Vehicle variants keyed by name (the key ``LaunchConfig.vehicle`` refers to)."""
    layers: dict[str, LayerSpec] = Field(default_factory=dict)
    """Reusable USD overlays and mountable physical payloads keyed by name."""
    scenes: dict[str, Scene] = Field(default_factory=dict)
    """Available scenes keyed by name (the key ``LaunchConfig.scene`` refers to)."""
    presets: dict[str, PresetSpec] = Field(default_factory=dict)
    """Named run presets bundling controllers, peers, layers, and runtime parameters."""
    pins: dict[str, PinSpec] = Field(default_factory=dict)
    """Peer version pins keyed by peer name."""
    origins: dict[tuple[str, str], str] = Field(default_factory=dict, exclude=True, repr=False)
    """Source label (``bundled``, plugin name, or ``project``) that supplied each ``(kind, name)`` entry."""
    pin_sources: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    """Source path or plugin label that supplied each entry in :attr:`pins`."""
    _sources: tuple[CatalogSource, ...] = PrivateAttr(default=())
    _origin_kinds: dict[tuple[str, str], Literal["bundled", "plugin", "project"]] = PrivateAttr(default_factory=dict)

    @property
    def sources(self) -> tuple[CatalogSource, ...]:
        """Catalog sources merged to construct this catalog (populated by :func:`load_sources` / :meth:`from_yaml`)."""
        return self._sources

    @property
    def origin_kinds(self) -> dict[tuple[str, str], Literal["bundled", "plugin", "project"]]:
        """Precedence tier (``bundled``, ``plugin``, or ``project``) that supplied each ``(kind, name)`` entry."""
        return dict(self._origin_kinds)

    @field_validator("pins")
    @classmethod
    def _check_pins(cls, value: dict[str, PinSpec]) -> dict[str, PinSpec]:
        cleaned: dict[str, PinSpec] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k.strip() or "\n" in k or "\r" in k:
                raise ValueError(f"pin peer name must be a non-empty single-line string, got {k!r}")
            norm_k = k.strip()
            if norm_k in cleaned:
                raise ValueError(f"duplicate peer pin {norm_k!r}")
            cleaned[norm_k] = v
        return cleaned

    @field_validator("layers")
    @classmethod
    def _check_layer_names(cls, value: dict[str, LayerSpec]) -> dict[str, LayerSpec]:
        """Reject path-like layer keys in ``layers:`` so named entries never shadow explicit local paths."""
        for name in value:
            if (
                not name
                or name != name.strip()
                or "\n" in name
                or "\r" in name
                or "/" in name
                or "\\" in name
                or name.startswith((".", "~"))
                or name.lower().endswith((".usd", ".usda", ".usdc", ".usdz"))
            ):
                raise ValueError(
                    f"layer name {name!r} in `layers:` must be a bare identifier without path separators or USD extensions"
                )
        return value

    @model_validator(mode="wrap")
    @classmethod
    def _expand_refs(
        cls,
        data: Any,
        handler: ModelWrapValidatorHandler[Catalog],
        info: ValidationInfo,
    ) -> Catalog:
        """Complete compact ``{name, sha256}`` and local ``{path}`` refs and attach resolved ``local_path``."""
        if not isinstance(data, dict):
            return handler(data)
        _check_container_graph(data)
        if "defaults" in data:
            raise ValueError(
                "the catalog's `defaults` block was removed: a run names its vehicle and scene, "
                "with `--vehicle` and `--scene` or `Sim(vehicle, scene=...)`"
            )
        base = (data.get("assets") or {}).get("base") if isinstance(data.get("assets"), dict) else None
        if base is not None and not isinstance(base, str):
            raise ValueError(f"assets.base must be a string, got {type(base).__name__}")
        ctx = info.context if isinstance(info.context, dict) else None
        raw_base_dir = ctx.get("base_dir") if ctx else None
        base_dir = pathlib.Path(raw_base_dir).resolve() if raw_base_dir is not None else None
        local_paths: dict[str, pathlib.Path] = (
            ctx["local_paths"] if (ctx is not None and isinstance(ctx.get("local_paths"), dict)) else {}
        )

        out = dict(data)
        for kind in ("vehicles", "scenes"):
            if isinstance(out.get(kind), dict):
                out[kind] = {
                    k: _expand_vehicle_or_scene(e, kind, base, base_dir, local_paths) for k, e in out[kind].items()
                }
        if isinstance(out.get("layers"), dict):
            out["layers"] = {k: _expand_named_layer(e, base, base_dir, local_paths) for k, e in out["layers"].items()}
        if isinstance(out.get("presets"), dict):
            out["presets"] = {k: _expand_preset(e, base, base_dir, local_paths) for k, e in out["presets"].items()}
        catalog = handler(out)
        if local_paths:
            _attach_local_paths(catalog, local_paths)
        return catalog

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, *, base_dir: str | pathlib.Path | None = None) -> Catalog:
        """Build and validate a catalog from a plain dict.

        Args:
            data: The mapping of catalog fields. ``None``, or an empty dict, yields an empty,
                fully defaulted catalog.
            base_dir: Optional base directory used to resolve relative ``path:`` entries.

        Returns:
            The validated ``Catalog``.

        Raises:
            pydantic.ValidationError: If ``data`` has unknown keys or values that fail validation.
            CatalogError: If a compact ``{name, sha256}`` entry has no ``assets.base`` or a ``path:``
                entry is missing or can't resolve.
        """
        if data is not None:
            _check_container_graph(data)
        local_paths: dict[str, pathlib.Path] = {}
        context: dict[str, Any] = {"local_paths": local_paths}
        if base_dir is not None:
            context["base_dir"] = pathlib.Path(base_dir).resolve()
        catalog = cls.model_validate(data or {}, context=context)
        if local_paths:
            _attach_local_paths(catalog, local_paths)
        return catalog

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path | None = None) -> Catalog:
        """Build and validate a catalog from a YAML file.

        Args:
            path: Path to the catalog YAML. ``None`` loads the package's bundled ``catalog.yaml``.

        Returns:
            The validated ``Catalog``.

        Raises:
            pydantic.ValidationError: If the parsed document fails validation.
            CatalogFileNotFoundError: If the catalog file at *path* doesn't exist.
            CatalogError: If a compact ref has no ``assets.base`` or a relative ``path:`` is missing.
        """
        resolved_path = (pathlib.Path(path) if path is not None else _DEFAULT_CATALOG).resolve()
        try:
            raw = load_yaml_unique(resolved_path.read_text())
        except FileNotFoundError as exc:
            raise CatalogFileNotFoundError(f"catalog file not found: {resolved_path}") from exc
        except YamlGraphError as exc:
            raise CatalogValueError(str(exc)) from exc
        catalog = cls.from_dict(raw, base_dir=resolved_path.parent)
        kind: Literal["bundled", "project"] = "bundled" if path is None else "project"
        snap_source = CatalogSource(kind=kind, name=kind, path=resolved_path).with_loaded_pins(
            {peer: (spec.model_dump(), str(resolved_path)) for peer, spec in catalog.pins.items()}
        )
        catalog._sources = (snap_source,)
        return catalog

    def resolve_layer(self, spec: str | LayerRef, *, owner: str | None = None) -> LayerRef:
        """Resolve a named layer string or inline :class:`LayerRef` to a :class:`LayerRef`."""
        if isinstance(spec, LayerRef):
            return spec
        if spec not in self.layers:
            who = f"{owner} names " if owner else ""
            raise CatalogError(f"{who}unknown layer {spec!r}; catalog layers: {list(self.layers)}")
        return self.layers[spec].to_ref()

    def _vehicle_chain(self, name: str) -> list[str]:
        """Return ``[name, base, ..., flat_base]``, checking existence and cycle freedom."""
        if name not in self.vehicles:
            raise NoMatchError(f"no vehicle named {name!r}; catalog names: {list(self.vehicles)}")
        chain = [name]
        while True:
            entry = self.vehicles[chain[-1]]
            if entry.usd is not None:
                return chain
            if entry.base not in self.vehicles:
                raise CatalogError(
                    f"vehicle {chain[-1]!r} names base {entry.base!r}, which no catalog defines; "
                    f"catalog names: {list(self.vehicles)}"
                )
            if entry.base in chain:
                raise CatalogError(f"vehicle {name!r} rests on a loop of bases: {' -> '.join([*chain, entry.base])}")
            chain.append(entry.base)

    def stack(self, name: str) -> tuple[AssetRef, list[LayerRef]]:
        """The file a vehicle entry rests on and the layers over it, strongest first.

        A flat entry is its own file with no layers. A composed entry's layers come first, then its
        base's, down the chain to the flat entry at the bottom. Named layers resolve against
        :attr:`layers`.

        Args:
            name: The vehicle's key in :attr:`vehicles`.

        Returns:
            The flat entry's ``usd`` at the bottom of the chain, and the resolved layers over it,
            strongest first.

        Raises:
            NoMatchError: If the catalog names no vehicle ``name``. The message lists known vehicles.
            CatalogError: If an entry on the chain names a missing base, loops, or names an unknown layer.
        """
        chain = self._vehicle_chain(name)
        layers: list[LayerRef] = []
        for entry_name in chain:
            entry = self.vehicles[entry_name]
            if entry.usd is not None:
                return entry.usd, layers
            for item in entry.layers:
                layers.append(self.resolve_layer(item, owner=f"vehicle {entry_name!r}"))
        raise AssertionError("unreachable")  # pragma: no cover

    def vehicle_px4_airframe(self, name: str) -> str | None:
        """Return the effective ``px4_airframe`` for vehicle *name*, derived from :meth:`vehicle_metadata`."""
        airframe = self.vehicle_metadata(name).get("px4_airframe")
        return airframe if isinstance(airframe, str) else None

    def vehicle_metadata(self, name: str) -> dict[str, Any]:
        """Return merged non-USD metadata for vehicle *name* (child overrides base), including ``px4_airframe``."""
        chain = self._vehicle_chain(name)
        merged: dict[str, Any] = {}
        for entry_name in reversed(chain):
            entry = self.vehicles[entry_name]
            merged.update(entry.metadata)
            if entry.px4_airframe is not None:
                merged["px4_airframe"] = entry.px4_airframe
        return merged

    def fetch_vehicle(self, name: str, *, cache_dir: str | pathlib.Path | None = None) -> pathlib.Path:
        """Fetch the named vehicle's Universal Scene Description (USD) file and return its local path.

        Hosted blobs land in the asset cache, which ``$NEXUS_ASSET_CACHE`` overrides, and later calls read
        from cache with no download. Local ``path:`` entries resolve in place, materializing self-contained
        copies into cache only when search-path or ``.usdz`` references require anchoring. A composed entry's
        layers and mounted payloads compose into a cached wrapper root file.

        Args:
            name: The vehicle's key in :attr:`vehicles`, such as ``astro_max_base``.
            cache_dir: Optional asset cache directory overriding ``$NEXUS_ASSET_CACHE``.

        Returns:
            The path of the verified local or composed USD file.

        Raises:
            NoMatchError: If the catalog names no vehicle ``name``.
            CatalogError: If a base or layer reference is missing or loops.
            ValueError: If a fetched file's sha256 differs from the catalog entry's.
        """
        blob, layers = self.stack(name)
        path = _materialize_asset(blob, cache_dir)
        if not layers:
            return materialize_standalone_asset(path, blob.sha256, cache_dir)
        stage_layers = [
            StageLayer(
                path=_materialize_asset(layer, cache_dir),
                sha256=layer.sha256,
                mount=layer.mount,
                prim=layer.prim,
            )
            for layer in layers
        ]
        return stack_layers(stage_layers, path, blob.sha256, cache_dir)


def _attach_local_paths(catalog: Catalog, local_paths: Mapping[str, pathlib.Path]) -> None:
    """Bind resolved filesystem paths onto local ``path:`` :class:`AssetRef` entries in *catalog*."""

    def _bind(ref: AssetRef | None) -> None:
        if ref is not None and ref.url in local_paths:
            ref.local_path = local_paths[ref.url]

    for vehicle in catalog.vehicles.values():
        _bind(vehicle.usd)
        for layer in vehicle.layers:
            if isinstance(layer, AssetRef):
                _bind(layer)
    for layer_spec in catalog.layers.values():
        _bind(layer_spec.usd)
    for scene in catalog.scenes.values():
        _bind(scene.usd)
    for preset in catalog.presets.values():
        for layer in preset.layers:
            if isinstance(layer, AssetRef):
                _bind(layer)


def _materialize_asset(ref: AssetRef, cache_dir: str | pathlib.Path | None = None) -> pathlib.Path:
    """Resolve *ref* to a local path: use ``local_path`` in place for ``path:`` entries, else fetch."""
    if ref.local_path is not None:
        if not ref.local_path.is_file():
            raise CatalogError(f"local catalog asset not found: {ref.local_path}")
        actual = sha256_file(ref.local_path)
        if actual != ref.sha256:
            raise AssetValueError(f"asset hash mismatch for {ref.local_path}: expected {ref.sha256}, got {actual}")
        current_deps = local_usd_dependencies(ref.local_path)
        if current_deps != ref.dependencies:
            raise AssetValueError(
                f"asset dependency hash mismatch for {ref.local_path}: expected {ref.dependencies}, got {current_deps}"
            )
        return ref.local_path
    kw: dict[str, Any] = {"cache_dir": cache_dir} if (cache_dir is not None and cache_dir != "") else {}
    return fetch_asset(ref.model_dump(exclude_none=True), credentials=ref.credentials, auth=ref.auth, **kw)


_DEFAULT_CATALOG = pathlib.Path(__file__).parent / "catalog.yaml"
CATALOG_FILENAME = "nexus.catalog.yaml"


def discover_catalog(start: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """The nearest ``nexus.catalog.yaml`` in *start* or a directory over it, the working directory
    by default.

    A project beside the framework keeps its catalog in its own tree, so a run started anywhere
    inside it flies that catalog with no flag and no variable, the same walk up that ``uv``, ``ruff``
    and ``pytest`` do for their own files.

    Returns:
        The first file the walk up finds, or ``None`` when no directory holds one.
    """
    here = pathlib.Path(start or pathlib.Path.cwd()).resolve()
    for directory in (here, *here.parents):
        candidate = directory / CATALOG_FILENAME
        if candidate.is_file():
            return candidate
    return None


class CatalogSource(_Base):
    """One catalog source a run loads, and its owner: ``bundled``, an installed ``plugin``, or ``project``."""

    kind: Literal["bundled", "plugin", "project"]
    name: str
    """``"bundled"``, the plugin's declared name (or distribution name), or ``"project"``."""
    path: pathlib.Path | None = None
    """The source's catalog YAML file, or ``None`` for a plugin that supplies only Python pins or presets."""
    _auth: AuthConfig = PrivateAttr(default=None)
    _presets: Mapping[str, Any] = PrivateAttr(default_factory=dict)
    _pins: Mapping[str, Any] = PrivateAttr(default_factory=dict)
    _module_dir: pathlib.Path | None = PrivateAttr(default=None)
    _loaded_pins: dict[str, tuple[dict[str, Any], str]] | None = PrivateAttr(default=None)

    def with_runtime(
        self,
        *,
        auth: AuthConfig = None,
        presets: Mapping[str, Any] | None = None,
        pins: Mapping[str, Any] | None = None,
        module_dir: pathlib.Path | None = None,
    ) -> CatalogSource:
        """Bind trusted runtime plugin metadata onto this source without exposing it to JSON/YAML input."""
        self._auth = auth
        self._presets = presets if presets is not None else {}
        self._pins = pins if pins is not None else {}
        self._module_dir = module_dir
        return self

    def with_loaded_pins(self, loaded_pins: Mapping[str, tuple[dict[str, Any], str]]) -> CatalogSource:
        """Snapshot parsed pin dicts and source labels in memory so pin resolution never re-reads YAML from disk."""
        self._loaded_pins = {peer: (dict(pin_data), label) for peer, (pin_data, label) in loaded_pins.items()}
        return self

    @property
    def loaded_pins(self) -> Mapping[str, tuple[dict[str, Any], str]] | None:
        return self._loaded_pins

    @property
    def auth(self) -> AuthConfig:
        return self._auth

    @property
    def presets(self) -> Mapping[str, Any]:
        return self._presets

    @property
    def pins(self) -> Mapping[str, Any]:
        return self._pins

    @property
    def module_dir(self) -> pathlib.Path | None:
        return self._module_dir

    @property
    def label(self) -> str:
        """How a message names the source: ``the bundled catalog``, ``plugin acme_drones``, ``the project``."""
        return {"bundled": "the bundled catalog", "project": "the project"}.get(self.kind, f"plugin {self.name}")


def _installed_sources() -> list[CatalogSource]:
    """Build :class:`CatalogSource` records from every installed :class:`~nexus_uav.NexusPlugin`.

    Raises:
        CatalogError: A plugin declares a ``catalog`` path whose file doesn't exist.
    """
    sources: list[CatalogSource] = []
    for loaded in discover_plugins():
        plugin = loaded.plugin
        cat_path = loaded.resolved_catalog()
        if cat_path is not None and not cat_path.is_file():
            raise CatalogError(
                f"plugin {plugin.name!r} (entry point {loaded.entry_name!r} of {loaded.distribution}) "
                f"declares catalog {str(cat_path)!r}, which does not exist"
            )
        if cat_path is None and not plugin.presets and not plugin.pins:
            continue
        sources.append(
            CatalogSource(kind="plugin", name=plugin.name, path=cat_path).with_runtime(
                auth=plugin.auth,
                presets=plugin.presets,
                pins=plugin.pins,
                module_dir=loaded.module_dir,
            )
        )
    return sources


def catalog_sources(path: str | pathlib.Path | None = None) -> list[CatalogSource]:
    """The catalogs a run loads, in precedence order: bundled, then each installed plugin, then the
    project catalog (*path* when given, else the nearest discovered ``nexus.catalog.yaml``).

    A project file already loaded as a plugin catalog (such as running inside an editable plugin checkout)
    loads once.

    Raises:
        CatalogError: An installed plugin points at a missing catalog file.
    """
    sources = [
        CatalogSource(kind="bundled", name="bundled", path=_DEFAULT_CATALOG),
        *_installed_sources(),
    ]
    project = pathlib.Path(path) if path is not None else discover_catalog()
    existing_paths = {source.path.resolve() for source in sources if source.path is not None}
    if project is not None and project.resolve() not in existing_paths:
        sources.append(CatalogSource(kind="project", name="project", path=project))
    return sources


def _attach_auth(catalog: Catalog, auth: AuthConfig) -> None:
    """Attach plugin *auth* (and any ``s3`` callable) to every asset ref belonging to *catalog*."""
    if not auth:
        return
    s3_creds = resolve_auth_callable(auth, "s3")

    def _mark(ref: AssetRef | None) -> None:
        if ref is None:
            return
        ref.auth = auth
        if s3_creds is not None:
            ref.credentials = s3_creds

    for vehicle in catalog.vehicles.values():
        _mark(vehicle.usd)
        for layer in vehicle.layers:
            if isinstance(layer, AssetRef):
                _mark(layer)
    for layer_spec in catalog.layers.values():
        _mark(layer_spec.usd)
    for scene in catalog.scenes.values():
        _mark(scene.usd)
    for preset in catalog.presets.values():
        for layer in preset.layers:
            if isinstance(layer, AssetRef):
                _mark(layer)


def _entry_summary(kind: str, entry: Any) -> str:
    """Concise version label for an entry replacement warning."""
    if kind == "vehicle":
        if entry.usd is not None:
            return f"sha256 {entry.usd.sha256}"
        layer_labels = [layer if isinstance(layer, str) else layer.sha256 for layer in entry.layers]
        return f"base {entry.base}, layers {', '.join(layer_labels)}"
    if kind == "layer":
        mount = f", mount {entry.mount}" if entry.mount else ""
        return f"sha256 {entry.usd.sha256}{mount}"
    if kind == "scene":
        return f"sha256 {entry.usd.sha256}"
    if kind == "preset":
        return entry.description or "preset"
    if kind == "pin":
        from nexus_uav._src.peers.pins import sanitize_pin_ref

        return f"ref {sanitize_pin_ref(entry.ref)}"
    return str(entry)


def _load_source_catalog(source: CatalogSource) -> tuple[Catalog, dict[str, str]]:
    """Load one :class:`CatalogSource` into a :class:`Catalog` plus per-pin source labels."""
    own = Catalog.from_yaml(source.path) if source.path is not None else Catalog()
    pin_sources = {peer: str(source.path) for peer in own.pins} if source.path is not None else {}

    if source.presets:
        base_dir = source.path.resolve().parent if source.path is not None else source.module_dir
        merged_presets = dict(own.presets)
        local_paths: dict[str, pathlib.Path] = {}
        for name, raw_preset in source.presets.items():
            if name in merged_presets:
                raise CatalogError(
                    f"plugin {source.name!r} defines preset {name!r} in both its catalog file and NexusPlugin.presets"
                )
            if isinstance(raw_preset, PresetSpec):
                preset_spec = _clone_owned(raw_preset)
            else:
                expanded = _expand_preset(raw_preset, own.assets.base, base_dir, local_paths)
                preset_spec = PresetSpec.model_validate(expanded)
            for layer in preset_spec.layers:
                if not isinstance(layer, AssetRef):
                    continue
                if local_paths and layer.url in local_paths:
                    layer.local_path = local_paths[layer.url]
                elif layer.local_path is None:
                    uri_path = _file_uri_to_path(layer.url)
                    if uri_path is not None and (layer.dependencies or uri_path.is_file()):
                        layer.local_path = uri_path
            merged_presets[name] = preset_spec
        own = own.model_copy(update={"presets": merged_presets})

    if source.pins:
        merged_pins = dict(own.pins)
        seen_plugin_pins: set[str] = set()
        for peer_name, raw_pin in source.pins.items():
            if not isinstance(peer_name, str) or not peer_name.strip() or "\n" in peer_name or "\r" in peer_name:
                raise ValueError(
                    f"plugin {source.name!r}: pin peer name must be a non-empty single-line string, got {peer_name!r}"
                )
            norm_name = peer_name.strip()
            if norm_name in seen_plugin_pins:
                raise ValueError(f"plugin {source.name!r}: duplicate peer pin {norm_name!r}")
            if norm_name in merged_pins:
                raise CatalogError(
                    f"plugin {source.name!r} defines pin {norm_name!r} in both its catalog file and NexusPlugin.pins"
                )
            seen_plugin_pins.add(norm_name)
            merged_pins[norm_name] = PinSpec.model_validate(_clone_owned(raw_pin))
            pin_sources[norm_name] = f"plugin {source.name}"
        own = own.model_copy(update={"pins": merged_pins})

    _attach_auth(own, source.auth)
    return own, pin_sources


def load_sources(sources: list[CatalogSource]) -> Catalog:
    """Merge *sources* in order with uniform precedence ``bundled < plugin < project``.

    Each source completes compact refs against its own ``assets.base`` and relative ``path:`` refs
    against its own catalog directory. Higher-precedence entries replace lower-precedence entries with
    a warning. Two installed plugins defining the same name in any namespace (``vehicles``, ``layers``,
    ``scenes``, ``presets``, or ``pins``) fail loudly with :class:`CatalogError`.

    Raises:
        CatalogError: Two installed plugins collide on one name, or a base or named layer reference is
            dangling or cyclic.
    """
    catalog, pin_sources = _load_source_catalog(sources[0])
    loaded_sources: list[CatalogSource] = [
        sources[0]
        .model_copy()
        .with_runtime(
            auth=sources[0].auth,
            presets=sources[0].presets,
            pins=sources[0].pins,
            module_dir=sources[0].module_dir,
        )
        .with_loaded_pins({peer: (spec.model_dump(), pin_sources[peer]) for peer, spec in catalog.pins.items()})
    ]
    owners: dict[tuple[str, str], CatalogSource] = {}
    for kind, mapping in (
        ("vehicle", catalog.vehicles),
        ("layer", catalog.layers),
        ("scene", catalog.scenes),
        ("preset", catalog.presets),
        ("pin", catalog.pins),
    ):
        for name in mapping:
            owners[(kind, name)] = sources[0]

    for source in sources[1:]:
        own, own_pin_sources = _load_source_catalog(source)
        loaded_sources.append(
            source.model_copy()
            .with_runtime(
                auth=source.auth,
                presets=source.presets,
                pins=source.pins,
                module_dir=source.module_dir,
            )
            .with_loaded_pins({peer: (spec.model_dump(), own_pin_sources[peer]) for peer, spec in own.pins.items()})
        )
        for kind, below, entries in (
            ("vehicle", catalog.vehicles, own.vehicles),
            ("layer", catalog.layers, own.layers),
            ("scene", catalog.scenes, own.scenes),
            ("preset", catalog.presets, own.presets),
            ("pin", catalog.pins, own.pins),
        ):
            for name, entry in entries.items():
                if (kind, name) in owners:
                    before = owners[(kind, name)]
                    if before.kind == source.kind == "plugin":
                        raise CatalogError(
                            f"{kind} {name!r} is defined by two installed plugins, {before.name} and {source.name}"
                        )
                    logger.warning(
                        f"{kind} {name!r}: {source.label}'s entry ({_entry_summary(kind, entry)}) replaces "
                        f"{before.label}'s ({_entry_summary(kind, below[name])})"
                    )
                owners[(kind, name)] = source
        pin_sources = {**pin_sources, **own_pin_sources}
        catalog = Catalog(
            assets=own.assets if (source.kind == "project" and own.assets.base) else catalog.assets,
            vehicles={**catalog.vehicles, **own.vehicles},
            layers={**catalog.layers, **own.layers},
            scenes={**catalog.scenes, **own.scenes},
            presets={**catalog.presets, **own.presets},
            pins={**catalog.pins, **own.pins},
            origins={key: src.name for key, src in owners.items()},
            pin_sources=pin_sources,
        )

    if not catalog.origins:
        catalog = catalog.model_copy(
            update={"origins": {key: src.name for key, src in owners.items()}, "pin_sources": pin_sources}
        )
    catalog._sources = tuple(loaded_sources)
    catalog._origin_kinds = {key: src.kind for key, src in owners.items()}

    # Validate cross-catalog base chains and named layer references after all sources merge.
    for name in catalog.vehicles:
        catalog.stack(name)
    for preset_name, preset in catalog.presets.items():
        for layer in preset.layers:
            catalog.resolve_layer(layer, owner=f"preset {preset_name!r}")
    return catalog


def load_catalog(path: str | pathlib.Path | None = None) -> Catalog:
    """Load and validate the merged catalog from :func:`catalog_sources` for *path*."""
    return load_sources(catalog_sources(path))
