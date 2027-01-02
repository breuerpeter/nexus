"""How every peer finds its pin: what it runs, a commit or an image.

Precedence is uniform across the stack:
``bundled (peers/<name>/pin.ref) < installed plugin (NexusPlugin.pins / plugin catalog pins:) < project catalog (nexus.catalog.yaml pins:) < $NEXUS_<peer>_REF < command-line tool or Sim (--peer / Sim(peers=...))``.
Collisions between installed plugins fail loudly. This module reads the pin value and its source; each
peer states the form the value takes and checks it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse, urlunparse

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nexus_uav._src.core.yaml_loader import load_yaml_unique

if TYPE_CHECKING:
    from nexus_uav._src.config.catalog import CatalogSource

_PEERS = Path(__file__).parent
_RESERVED_KEYS = frozenset({"track"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TRUST_PROJECT_PINS_ENV = "NEXUS_TRUST_PROJECT_PINS"
"""Environment variable (``1``) opting in to executing project-catalog or project-preset peer pins on the host."""


def _redacted_malformed_url(url: str) -> str:
    """Return a safe placeholder for a malformed URL without echoing credentials or query values."""
    scheme, sep, _ = url.partition("://")
    if sep and scheme and scheme.replace("+", "").replace("-", "").replace(".", "").isalnum():
        return f"{scheme}://<invalid-url>"
    return "<invalid-url>"


def sanitize_url(url: str) -> str:
    """Strip userinfo, redact query strings, and drop fragments from a URL before logging or recording in receipts."""
    try:
        parsed = urlparse(url)
        if not parsed.scheme:
            return url
        has_userinfo = parsed.username is not None or parsed.password is not None or "@" in parsed.netloc
        if not has_userinfo and not parsed.query and not parsed.fragment:
            return url
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        netloc = f"{host}:{port}" if port is not None else host
        query = "<redacted>" if parsed.query else ""
        return urlunparse((parsed.scheme, netloc, parsed.path, "", query, ""))
    except ValueError:
        return _redacted_malformed_url(url)


def sanitize_pin_ref(ref: str) -> str:
    """Redact credential-bearing URL userinfo, query parameters, and fragments inside a peer pin or image reference."""
    stripped = ref.strip()
    if "://" not in stripped:
        return ref
    if any(ch in stripped for ch in ("\x00", "\n", "\r")):
        return _redacted_malformed_url(stripped)
    if stripped.startswith(("/", "./", "../", "~")):
        return ref
    url, sep, sha = stripped.rpartition("@")
    if sep and _SHA256_RE.fullmatch(sha):
        return f"{sanitize_url(url)}@{sha}"
    return sanitize_url(stripped)


def project_pins_trusted() -> bool:
    """Return whether the operator set :data:`TRUST_PROJECT_PINS_ENV` to ``"1"`` for project-selected host pins."""
    return os.environ.get(TRUST_PROJECT_PINS_ENV) == "1"


class PeerPin(BaseModel):
    """What a peer runs, as the receipt records it: its pin as its source states it, and that source.

    The source is the variable that set it (``NEXUS_PX4_SITL_REF`` for PX4), ``"launch"`` for a
    command-line tool or ``Sim`` override, a catalog YAML path, ``"plugin <name>"`` for a
    :class:`~nexus_uav.NexusPlugin` pin, or the shipped ``pin.ref`` file in the peer's folder. ``commit`` is the checked-out commit of
    a pin that names a local checkout, else ``None``. ``artifacts`` holds extra ``key = value`` entries.
    """

    model_config = ConfigDict(extra="forbid")

    ref: str
    source: str
    commit: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    _from_project: bool = PrivateAttr(default=False)

    @property
    def from_project(self) -> bool:
        """Whether this pin came from a project catalog or project preset rather than a trusted install or explicit override."""
        return self._from_project

    def with_project_origin(self, from_project: bool = True) -> PeerPin:
        """Return a copy of this pin with its internal project-origin marker set to *from_project*."""
        copied = self.model_copy()
        copied._from_project = from_project
        return copied

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PeerPin):
            return NotImplemented
        return (self.ref, self.source, self.commit, self.artifacts) == (
            other.ref,
            other.source,
            other.commit,
            other.artifacts,
        )


def variable(name: str) -> str:
    """The variable that overrides peer ``name``'s pin: ``NEXUS_PX4_SITL_REF`` for ``px4_sitl``."""
    return f"NEXUS_{name.upper()}_REF"


def shipped() -> list[str]:
    """The name of each peer the framework ships: each folder here that holds a ``pin.ref``."""
    return sorted(folder.name for folder in _PEERS.iterdir() if (folder / "pin.ref").is_file())


def _parse_pin_file(text: str, source: Path) -> tuple[str, dict[str, str]]:
    """Parse a bundled ``pin.ref`` file into its line-one reference and extra ``key = value`` artifact pins."""
    lines = text.splitlines()
    ref = lines[0].strip() if lines else ""
    artifacts: dict[str, str] = {}
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"{source}: invalid pin entry {stripped!r}; expected key = value")
        if key in _RESERVED_KEYS:
            continue
        if key in artifacts:
            raise ValueError(f"{source}: duplicate pin entry {key!r}")
        artifacts[key] = value
    return ref, artifacts


def _coerce_pin(raw: Any, source_label: str) -> PeerPin:
    """Convert a string, mapping, or :class:`PeerPin` from a catalog or plugin into a :class:`PeerPin`."""
    if isinstance(raw, PeerPin):
        return PeerPin(
            ref=raw.ref.strip(), source=raw.source or source_label, commit=raw.commit, artifacts=dict(raw.artifacts)
        ).with_project_origin(raw.from_project)
    if isinstance(raw, str):
        if "\n" in raw or "\r" in raw:
            raise ValueError(f"{source_label}: pin ref must be a single-line string, got {sanitize_pin_ref(raw)!r}")
        return PeerPin(ref=raw.strip(), source=source_label)
    if isinstance(raw, Mapping):
        unknown = sorted(set(raw) - {"ref", "artifacts"})
        if unknown:
            raise ValueError(f"{source_label}: unexpected pin field(s): {', '.join(unknown)}")
        raw_ref = raw.get("ref")
        if not isinstance(raw_ref, str) or "\n" in raw_ref or "\r" in raw_ref:
            safe_ref = sanitize_pin_ref(raw_ref) if isinstance(raw_ref, str) else raw_ref
            raise ValueError(f"{source_label}: pin `ref` must be a single-line string, got {safe_ref!r}")
        raw_artifacts = raw.get("artifacts", {})
        if not isinstance(raw_artifacts, Mapping):
            raise ValueError(f"{source_label}: pin `artifacts` must be a mapping")
        artifacts: dict[str, str] = {}
        for k, v in raw_artifacts.items():
            if not isinstance(k, str) or not k.strip() or "\n" in k or "\r" in k:
                raise ValueError(f"{source_label}: invalid artifact key {k!r}")
            if not isinstance(v, str) or not v.strip() or "\n" in v or "\r" in v:
                raise ValueError(f"{source_label}: invalid artifact entry for {k!r}: {v!r}")
            norm_k = k.strip()
            if norm_k in artifacts:
                raise ValueError(f"{source_label}: duplicate pin artifact key {norm_k!r}")
            artifacts[norm_k] = v.strip()
        return PeerPin(ref=raw_ref.strip(), source=source_label, artifacts=artifacts)
    raise ValueError(f"{source_label}: invalid pin value {raw!r}; expected a string or {{ref, artifacts}} mapping")


def _source_pins(source: CatalogSource) -> dict[str, PeerPin]:
    """Read every peer pin contributed by one non-bundled :class:`CatalogSource` (in-memory snapshot, else YAML + plugin)."""
    loaded = getattr(source, "loaded_pins", None)
    if loaded is not None:
        out_loaded: dict[str, PeerPin] = {}
        for peer_name, (raw_val, label) in loaded.items():
            key = str(peer_name).strip()
            if not key or "\n" in str(peer_name) or "\r" in str(peer_name):
                raise ValueError(f"{label}: pin peer name must be a non-empty single-line string, got {peer_name!r}")
            if key in out_loaded:
                raise ValueError(f"{label}: duplicate peer pin {key!r}")
            out_loaded[key] = _coerce_pin(raw_val, label)
        return out_loaded

    out: dict[str, PeerPin] = {}
    src_path = getattr(source, "path", None)
    if src_path is not None and Path(src_path).is_file():
        data = load_yaml_unique(Path(src_path).read_text()) or {}
        if isinstance(data, Mapping) and "pins" in data and data["pins"] is not None:
            raw_pins = data["pins"]
            if not isinstance(raw_pins, Mapping):
                raise ValueError(f"{src_path}: `pins` must be a mapping")
            for peer_name, raw_val in raw_pins.items():
                if not isinstance(peer_name, str) or not peer_name.strip() or "\n" in peer_name or "\r" in peer_name:
                    raise ValueError(
                        f"{src_path}: pin peer name must be a non-empty single-line string, got {peer_name!r}"
                    )
                key = peer_name.strip()
                if key in out:
                    raise ValueError(f"{src_path}: duplicate peer pin {key!r}")
                out[key] = _coerce_pin(raw_val, str(src_path))

    plugin_pins = getattr(source, "pins", None) or {}
    if plugin_pins:
        plugin_label = f"plugin {source.name}"
        seen_plugin: set[str] = set()
        for peer_name, raw_val in plugin_pins.items():
            if not isinstance(peer_name, str) or not peer_name.strip() or "\n" in peer_name or "\r" in peer_name:
                raise ValueError(
                    f"{plugin_label}: pin peer name must be a non-empty single-line string, got {peer_name!r}"
                )
            key = peer_name.strip()
            if key in seen_plugin:
                raise ValueError(f"{plugin_label}: duplicate peer pin {key!r}")
            if key in out:
                raise ValueError(
                    f"plugin {source.name!r} pins peer {key!r} in both its catalog file and NexusPlugin.pins"
                )
            seen_plugin.add(key)
            out[key] = _coerce_pin(raw_val, plugin_label)
    return out


def _unpack_preset_pin(
    preset_pin: tuple[str, str, str] | tuple[str, str, str, str | None] | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    if preset_pin is None:
        return None, None, None, None
    if len(preset_pin) == 3:
        ref, source_label, origin_kind = preset_pin
        return ref, source_label, origin_kind, None
    ref, source_label, origin_kind, origin_name = preset_pin
    return ref, source_label, origin_kind, origin_name


def resolve(
    name: str,
    sources: Sequence[CatalogSource] = (),
    *,
    preset_pin: tuple[str, str, str] | tuple[str, str, str, str | None] | None = None,
) -> PeerPin | None:
    """Resolve peer ``name``'s pin and its source with uniform precedence.

    Order: ``NEXUS_<peer>_REF`` environment variable > project tier (project preset ref or project
    catalog ``pins:``) > plugin tier (plugin preset ref or installed plugin ``pins``) > bundled tier
    (bundled preset ref or bundled ``peers/<name>/pin.ref``) > ``None``.

    Args:
        name: The peer's name, such as ``px4_sitl``.
        sources: The catalog sources the run loaded, in load order; empty for a run handed its catalog.
        preset_pin: Optional ``(ref, source_label, origin_kind)`` or
            ``(ref, source_label, origin_kind, origin_name)`` from a selected run preset, where
            ``origin_kind`` is ``"bundled"``, ``"plugin"``, or ``"project"``.

    Returns:
        The resolved :class:`PeerPin`, or ``None`` when no source pins the peer.

    Raises:
        ValueError: Two installed plugins pin ``name``, or a pin entry fails parsing.
    """
    plugin_hits: list[tuple[str, PeerPin]] = []
    project_hit: PeerPin | None = None
    for source in sources:
        if source.kind == "bundled":
            continue
        pins_map = _source_pins(source)
        if name not in pins_map:
            continue
        if source.kind == "plugin":
            plugin_hits.append((source.name, pins_map[name]))
        elif source.kind == "project":
            project_hit = pins_map[name].with_project_origin(True)

    if len(plugin_hits) > 1:
        names = " and ".join(plugin_name for plugin_name, _ in plugin_hits)
        raise ValueError(
            f"peer {name!r}: installed plugins {names} each pin it, and no order between them means anything"
        )

    preset_ref, preset_source, preset_kind, preset_owner = _unpack_preset_pin(preset_pin)
    if preset_kind == "plugin" and preset_ref is not None and plugin_hits:
        other_owner, _other_pin = plugin_hits[0]
        if preset_owner is None or other_owner != preset_owner:
            who = preset_owner or (preset_source or "preset")
            raise ValueError(
                f"peer {name!r}: installed plugins {other_owner} and {who} ({preset_source}) "
                "each pin it, and no order between them means anything"
            )

    if (value := os.environ.get(variable(name))) is not None:
        return PeerPin(ref=value.strip(), source=variable(name))

    if preset_kind == "project" and preset_ref is not None and preset_source is not None:
        return PeerPin(ref=preset_ref.strip(), source=preset_source).with_project_origin(True)
    if project_hit is not None:
        return project_hit
    if preset_kind == "plugin" and preset_ref is not None and preset_source is not None:
        return PeerPin(ref=preset_ref.strip(), source=preset_source)
    if plugin_hits:
        return plugin_hits[0][1]
    if preset_kind == "bundled" and preset_ref is not None and preset_source is not None:
        return PeerPin(ref=preset_ref.strip(), source=preset_source)

    shipped_file = _PEERS / name / "pin.ref"
    if not shipped_file.is_file():
        return None
    ref, artifacts = _parse_pin_file(shipped_file.read_text(), shipped_file)
    return PeerPin(ref=ref, source=str(shipped_file), artifacts=artifacts)


def check(
    sources: Sequence[CatalogSource],
    names: list[str],
    *,
    preset_pins: Mapping[str, str] | None = None,
    preset_origin_kind: str | None = None,
    preset_origin_name: str | None = None,
) -> None:
    """Fail on any plugin or project pin naming an unknown peer, or any collision between installed plugins.

    Raises:
        ValueError: A pin entry names a peer outside ``names``, or two installed plugins pin the same peer.
    """
    known = set(names)
    accepted = ", ".join(sorted(known))
    plugin_owners: dict[str, tuple[str, PeerPin]] = {}
    for source in sources:
        if source.kind == "bundled":
            continue
        pins_map = _source_pins(source)
        for peer_name, pin in sorted(pins_map.items()):
            if peer_name not in known:
                raise ValueError(f"{pin.source} pins unknown peer {peer_name!r}; known peers: {accepted}")
            if source.kind == "plugin":
                if peer_name in plugin_owners:
                    prev_owner, _ = plugin_owners[peer_name]
                    raise ValueError(
                        f"peer {peer_name!r}: installed plugins {prev_owner} and {source.name} "
                        "each pin it, and no order between them means anything"
                    )
                plugin_owners[peer_name] = (source.name, pin)
    if preset_origin_kind == "plugin" and preset_pins:
        for peer_name in sorted(preset_pins):
            if peer_name in plugin_owners:
                prev_owner, _prev_pin = plugin_owners[peer_name]
                if preset_origin_name is None or prev_owner != preset_origin_name:
                    who = preset_origin_name or "preset"
                    raise ValueError(
                        f"peer {peer_name!r}: installed plugins {prev_owner} and {who} (preset) "
                        "each pin it, and no order between them means anything"
                    )
