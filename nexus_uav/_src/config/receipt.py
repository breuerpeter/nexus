"""The tested-config receipt.

The fully specified config a run *actually* simulated: the vehicle it flew, asset shas, layers,
preset, vehicle metadata, each declaration and the class it resolved to, each peer's pin, and
runtime settings. Re-running this reproduces the run's inputs byte-for-byte. It sits next to the
run's ``.rrd`` or ``.ulg``. The *where* is the runtime's call; this module owns the *what*.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping
from importlib import metadata as _metadata
from typing import Any, Literal

from pydantic import Field, field_validator

from nexus_uav._src.peers.pins import PeerPin, sanitize_pin_ref

from .catalog import CatalogSource, PresetSpec
from .models import AssetRef, LayerRef, Output, Runtime, _Base

_RECEIPT_PACKAGES = ("mujoco-warp", "newton", "nexus-uav", "warp-lang")
_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset(
    {
        "env",
        "token",
        "secret",
        "auth",
        "authorization",
        "password",
        "passwd",
        "api_key",
        "apikey",
        "credential",
        "credentials",
        "private_key",
        "access_key",
        "cookie",
        "cookies",
        "bearer",
    }
)
_SENSITIVE_KEY_PARTS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "credential",
    "private_key",
    "access_key",
    "cookie",
    "bearer",
    "authorization",
)
_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = ("_key", "_auth")
_CAMEL_BOUNDARY_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")


def _normalize_key(key: str) -> str:
    """Normalize mixed-case and hyphenated configuration keys to snake_case."""
    text = key.strip()
    text = _CAMEL_BOUNDARY_2.sub(r"\1_\2", text)
    text = _CAMEL_BOUNDARY_1.sub(r"\1_\2", text)
    return text.lower().replace("-", "_")


def is_sensitive_key(key: str) -> bool:
    """Return whether a configuration key can carry credentials, tokens, or environment secrets."""
    lower = _normalize_key(key)
    return (
        lower in _SENSITIVE_KEY_EXACT
        or any(part in lower for part in _SENSITIVE_KEY_PARTS)
        or lower.endswith(_SENSITIVE_KEY_SUFFIXES)
        or lower.startswith("auth_")
    )


def sanitize_receipt_value(value: Any, *, _seen: frozenset[int] = frozenset()) -> Any:
    """Convert ``value`` to plain receipt data while recursively omitting sensitive keys at every depth."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    obj_id = id(value)
    if obj_id in _seen:
        raise ValueError("cyclic container in receipt value")
    next_seen = _seen | {obj_id}
    if isinstance(value, Mapping):
        return {
            str(k): sanitize_receipt_value(v, _seen=next_seen) for k, v in value.items() if not is_sensitive_key(str(k))
        }
    try:
        return [sanitize_receipt_value(v, _seen=next_seen) for v in value]
    except TypeError:
        return str(value)


def redact_sensitive_value(value: Any, *, _seen: frozenset[int] = frozenset()) -> Any:
    """Return a copy of ``value`` with sensitive mapping entries replaced recursively by ``'<redacted>'``."""
    if not isinstance(value, Mapping | list | tuple):
        return value
    obj_id = id(value)
    if obj_id in _seen:
        return "<cycle>"
    next_seen = _seen | {obj_id}
    if isinstance(value, Mapping):
        return {
            k: "<redacted>" if is_sensitive_key(str(k)) else redact_sensitive_value(v, _seen=next_seen)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, tuple):
        return tuple(redact_sensitive_value(v, _seen=next_seen) for v in value)
    return [redact_sensitive_value(v, _seen=next_seen) for v in value]


def installed_packages() -> dict[str, str]:
    """Installed distribution versions of the simulation stack, sorted by distribution name."""
    out: dict[str, str] = {}
    for name in sorted(_RECEIPT_PACKAGES):
        try:
            out[name] = _metadata.version(name)
        except _metadata.PackageNotFoundError:
            continue
    return out


class TestedConfig(_Base):
    """The fully specified, sha-pinned config the run simulated.

    Must contain **every input that affects the simulation** so re-running it reproduces the run, and
    nothing a run leaves unapplied. ``resolve`` fills it from the launch and the catalog, and the build
    stamps what only a build knows: each declaration of the vehicle Universal Scene Description (USD) file and
    the class it resolved to, each started peer's pin, and in ``runtime.device``
    the device the run picked, ``cpu`` or ``cuda``, never ``auto``. A receipt a run flew comes from the
    build; a bare ``resolve`` still carries the launch's device selector.
    """

    __test__ = False  # not a pytest test class despite the name

    vehicle: str  # the variant's key in the catalog, or the local ``.usd`` path a run flew
    preset: str | None = None  # named run preset resolved from the catalog, if any
    # Each catalog the run loaded itself, in load order, with its kind, owner, and file: bundled,
    # each installed plugin, and the project. Empty for a run handed its catalog.
    catalogs: list[CatalogSource] = Field(default_factory=list)
    vehicle_usd: AssetRef  # the vehicle's file: a flat entry's, or the one a composed entry's chain rests on
    # A composed entry's layers over that file, strongest first: the entry's own, then its base's down the
    # chain. Empty for a flat entry and for a local path.
    vehicle_layers: list[LayerRef] = Field(default_factory=list)
    # Non-USD per-vehicle catalog metadata merged down the vehicle base chain (such as px4_airframe).
    vehicle_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("vehicle_metadata", mode="before")
    @classmethod
    def _sanitize_vehicle_metadata(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            return sanitize_receipt_value(value)
        return value

    layer: AssetRef | None = None  # single override layer when the run composes one launch override layer
    # All launch and preset override layers composed over the vehicle, strongest first (each with runtime sha256).
    layers: list[LayerRef] = Field(default_factory=list)
    # Each component and peer the run built: its prim, its schema, the class it resolved to, `module:Class`,
    # and its attributes' values, so a recording says it flew a fake or a stand-in.
    declarations: list[dict[str, Any]] = Field(default_factory=list)
    peers: dict[str, PeerPin] = Field(default_factory=dict)  # each started peer's pin, by the peer's name

    @field_validator("peers", mode="before")
    @classmethod
    def _sanitize_peers(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            if isinstance(item, PeerPin):
                safe_ref = sanitize_pin_ref(item.ref)
                safe_artifacts = {k: sanitize_pin_ref(v) for k, v in item.artifacts.items()}
                cleaned[key] = (
                    item.model_copy(update={"ref": safe_ref, "artifacts": safe_artifacts}).with_project_origin(
                        item.from_project
                    )
                    if safe_ref != item.ref or safe_artifacts != item.artifacts
                    else item
                )
            elif isinstance(item, Mapping):
                entry = dict(item)
                if isinstance(entry.get("ref"), str):
                    entry["ref"] = sanitize_pin_ref(entry["ref"])
                if isinstance(entry.get("artifacts"), Mapping):
                    entry["artifacts"] = {
                        k: sanitize_pin_ref(v) if isinstance(v, str) else v for k, v in entry["artifacts"].items()
                    }
                cleaned[key] = entry
            else:
                cleaned[key] = item
        return cleaned

    # Configured peer names turned off by run arguments for this run (sorted), so an external process stands behind them.
    disabled_peers: list[str] = Field(default_factory=list)
    scene: str
    scene_usd: AssetRef
    scene_start: tuple[float, float, float] | None = None  # scene-frame point placed at the world origin
    spawn: dict[str, Any] | None = None  # explicit initial vehicle pose override, if any
    runtime: Runtime
    # Installed distribution versions of the simulation stack recorded when resolve built this receipt;
    # defaults to empty so deserializing an older receipt never fabricates the reader's versions.
    packages: dict[str, str] = Field(default_factory=dict)

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    def write(self, path: str | pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(path)
        p.write_text(self.to_json())
        return p


class ResolvedLaunch(_Base):
    """``resolve()`` output: the receipt plus verified local asset paths and merged preset settings."""

    tested_config: TestedConfig
    vehicle_usd_path: str | None = None
    scene_usd_path: str | None = None
    effective_peers: dict[str, str | bool | None] = Field(default_factory=dict, exclude=True, repr=False)
    effective_output: Output | None = Field(default=None, exclude=True, repr=False)
    preset_spec: PresetSpec | None = Field(default=None, exclude=True, repr=False)
    preset_origin_kind: Literal["bundled", "plugin", "project"] | None = Field(default=None, exclude=True, repr=False)
    preset_origin_name: str | None = Field(default=None, exclude=True, repr=False)
    preset_peer_pins: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    peer_pin_sources: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)
    pin_sources: list[CatalogSource] = Field(default_factory=list, exclude=True, repr=False)
    raw_vehicle_metadata: dict[str, Any] = Field(default_factory=dict, exclude=True, repr=False)
