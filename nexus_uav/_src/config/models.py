"""Typed launch models, on pydantic v2.

The single ``LaunchConfig`` schema is what the YAML file and the programmatic setters both
serialize to and deserialize from: one model, two front doors.
"""

from __future__ import annotations

import math
import numbers
import os
import pathlib
from collections.abc import Callable, Hashable
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from nexus_uav._src.core.plugins import AuthConfig


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate authored mapping keys while preserving ``<<`` merges."""

    def __init__(self, stream) -> None:
        super().__init__(stream)
        self._checked_mappings: dict[int, yaml.MappingNode] = {}

    def _check_mapping_keys(self, node: yaml.MappingNode, deep: bool = False) -> None:
        node_id = id(node)
        if node_id in self._checked_mappings:
            return
        self._checked_mappings[node_id] = node
        seen: set[object] = set()
        seen_merge = False
        for key_node, value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                if seen_merge:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "found duplicate key '<<'",
                        key_node.start_mark,
                    )
                seen_merge = True
                if isinstance(value_node, yaml.MappingNode):
                    self._check_mapping_keys(value_node, deep=deep)
                elif isinstance(value_node, yaml.SequenceNode):
                    for subnode in value_node.value:
                        if isinstance(subnode, yaml.MappingNode):
                            self._check_mapping_keys(subnode, deep=deep)
                continue
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "found unhashable key",
                    key_node.start_mark,
                )
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            seen.add(key)

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self._check_mapping_keys(node, deep=deep)
        return super().construct_mapping(node, deep=deep)


class _Base(BaseModel):
    # extra="forbid" turns a typo in a YAML key, say ``vehicel:``, into a load error instead of a
    # silently ignored field: config bugs should fail loudly. The model checks a value set on it later
    # the same way, so ``launch.runtime.device = "cuda:1"`` fails as the launch file would.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class AssetRef(_Base):
    """A content-addressed asset resolved to a verified local path: ``{url, sha256, filename}``.

    The catalog declares the compact ``{name, sha256}`` form, a full ``{url, sha256}``, or a local
    ``{path}`` entry. Load-time validation normalizes each form here, deriving hosted URLs or computing
    runtime sha256 digests for local files and any local Universal Scene Description (USD) dependencies.
    Auth callbacks and resolved local paths stay strictly private so untrusted YAML can't inject them.
    """

    url: str
    sha256: str
    filename: str | None = None
    dependencies: dict[str, str] = Field(default_factory=dict)
    _credentials: Callable[[], dict[str, str]] | None = PrivateAttr(default=None)
    _auth: AuthConfig = PrivateAttr(default=None)
    _local_path: pathlib.Path | None = PrivateAttr(default=None)

    @property
    def credentials(self) -> Callable[[], dict[str, str]] | None:
        """Optional ``s3://`` credentials provider bound from the asset's trusted installed plugin."""
        return self._credentials

    @credentials.setter
    def credentials(self, value: Callable[[], dict[str, str]] | None) -> None:
        self._credentials = value

    @property
    def auth(self) -> AuthConfig:
        """Optional scheme-keyed auth provider bound from the asset's trusted installed plugin."""
        return self._auth

    @auth.setter
    def auth(self, value: AuthConfig) -> None:
        self._auth = value

    @property
    def local_path(self) -> pathlib.Path | None:
        """Resolved on-disk path for a catalog ``path:`` entry, used in place for relative sibling refs."""
        return self._local_path

    @local_path.setter
    def local_path(self, value: pathlib.Path | None) -> None:
        self._local_path = value


class LayerRef(AssetRef):
    """A resolved Universal Scene Description (USD) layer or mountable physical payload reference.

    With ``mount=None`` (the default), the layer stacks as a standard OpenUSD sublayer. With ``mount``
    set to a mount prim name or path on the vehicle, the layer mounts via OpenUSD ``AddReference`` under
    that mount prim, allowing reusable payloads across vehicles with distinct root prims.
    """

    mount: str | None = None
    prim: str | None = None

    @model_validator(mode="after")
    def _check_mount_and_prim(self) -> LayerRef:
        if self.mount is not None:
            if not self.mount.strip() or self.mount != self.mount.strip() or "\n" in self.mount or "\r" in self.mount:
                raise ValueError(f"layer mount must be a non-empty single-line prim name or path, got {self.mount!r}")
        if self.prim is not None:
            if self.mount is None:
                raise ValueError("layer `prim` requires `mount` to be set")
            if not self.prim.startswith("/") or "\n" in self.prim or "\r" in self.prim:
                raise ValueError(f"layer prim must be an absolute USD prim path starting with '/', got {self.prim!r}")
        return self


class Runtime(_Base):
    # "auto" resolves to CUDA when present, the captured default. An EXPLICIT "cpu" is the bit-exact
    # determinism authority, and every run honors it, one that renders included. A CUDA run is
    # tolerance-gated. The receipt records the device the run picked, "cpu" or "cuda".
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 42
    dt: float = 0.004
    max_steps: int | None = None
    # Real-time factor throttle: 0 = unthrottled, run as fast as the controller keeps up, the
    # headless/CI default. 1.0 paces the loop to wall-clock for human-in-the-loop flying: sticks
    # feel 1:1 and sim-time protocol timeouts line up with wall-clock peers such as the companion's
    # 1 Hz Remote ID heartbeat, since PX4's hrt runs on sim time under lockstep. A peer whose clock is
    # free, a companion under an emulator, needs 1.0, and the build fails any other value.
    rtf: float = 0.0
    # Physics integrator: mujoco, with contact fidelity, is the SITL default; the
    # gradient-capable semi_implicit / featherstone serve the design-optimization path.
    solver: Literal["mujoco", "semi_implicit", "featherstone"] = "mujoco"
    # Whether the run's peers start from nothing an earlier run stored. A peer with a store, such as PX4's
    # parameters and mission, keeps it across runs by default, as a real vehicle keeps its own across a
    # reboot. $NEXUS_CLEAN=1 makes clean the default, as the test suite sets it.
    clean: bool = Field(default_factory=lambda: os.environ.get("NEXUS_CLEAN") == "1")
    # Per-tick timeout in seconds waiting for a lockstep controller's reply; None waits indefinitely
    # while an autopilot pauses at a debugger breakpoint, until stopped or a peer exits.
    exchange_timeout: float | None = 2.0

    @field_validator("exchange_timeout", mode="before")
    @classmethod
    def _check_exchange_timeout(cls, value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"exchange_timeout must be a finite positive number or None, got {value!r}")
        return float(value)


class Output(_Base):
    """The Rerun recording a run produces. Rerun logging is two mutually exclusive flags, serve or
    file but not both: a live server and a complete ``.rrd`` can't both come out of one process. Omitting
    both means the sim builds no ``RerunRecordingSink`` at all: no recording, max benchmark/CI speed.
    """

    log: bool = False  # write the full .rrd to disk, no server
    view: bool = False  # serve the live recording on :9876 for a viewer; a viewer + PX4 merge in
    debug: bool = False  # axes-only scene: log each body's coordinate-frame triad, not its mesh, for a small .rrd

    @model_validator(mode="after")
    def _check_log_view(self) -> Output:
        if self.log and self.view:
            raise ValueError("output.log (write .rrd) and output.view (serve viewer) are mutually exclusive")
        return self


class LaunchConfig(_Base):
    """The sim's *fixed* standup properties: what the sim **is**, not what happens to it.

    Dynamics, such as faults and moving actors, are control-API verbs, not config.
    Small in the common case: the vehicle and the scene, and the catalog fills in the rest.
    """

    vehicle: str | None = None
    """The vehicle to fly: a catalog ``name`` handle (``--vehicle astro_max_fpv``), or a path to a
    local vehicle Universal Scene Description (USD) file.

    ``None`` until set; a launch that still names none fails to resolve.
    """
    catalog: str | None = None
    """Path to the catalog that extends the bundled and installed ones for this run, the ``--catalog`` value.

    ``None`` takes the nearest ``nexus.catalog.yaml`` in the working directory or a directory over
    it, and only the bundled and installed catalogs when no directory holds one.
    """
    scene: str | None = None
    """Name of the static scene to stand up, keyed into the catalog's ``scenes``, or a local
    scene Universal Scene Description (USD) path, flown as the visual world.

    ``None`` until set; a launch that still names none fails to resolve.
    """
    preset: str | None = None
    """Optional named run preset from the merged catalog's ``presets`` map (``--preset <name>``).

    Bundles controllers, peers, layers, and runtime parameters orthogonally to the physical vehicle;
    explicit launch fields always override preset values.
    """
    layer: str | None = None
    """Single override layer: a catalog layer name or local USD file path composed over the vehicle and scene.

    Mutually exclusive with ``layers``; pass ``layers`` when composing more than one override layer.
    """
    layers: list[str] = Field(default_factory=list)
    """Ordered override layers or mountable payloads (catalog layer names or local USD paths), strongest first.

    Mutually exclusive with ``layer``.
    """
    peers: dict[str, str | None] = Field(default_factory=dict)
    """Per-run peer selection keyed by peer name, overriding environment variables and catalog pins.

    A string value overrides that peer's pin for this run, such as a local checkout path or a pinned
    commit. ``None`` disables launching that declared peer so an externally started process stands
    behind it, with no temporary Universal Scene Description (USD) layer required.
    """
    runtime: Runtime = Field(default_factory=Runtime)
    """Solver, device, timestep, and seed settings for the run.

    Defaults to the ``auto`` device with the ``mujoco`` solver.
    """
    output: Output = Field(default_factory=Output)
    """The Rerun recording the run produces.

    Defaults to an ``Output`` with no recording and no viewer.
    """
    _peer_pin_sources: dict[str, str] = PrivateAttr(default_factory=dict)

    @property
    def peer_pin_sources(self) -> dict[str, str]:
        """Optional provenance labels for explicit ``peers`` overrides (such as replay flight-log commits)."""
        return dict(self._peer_pin_sources)

    def set_peer_pin_source(self, peer: str, source: str) -> None:
        """Record an explicit provenance label for ``peers[peer]`` (for example a log-selected replay commit)."""
        self._peer_pin_sources[peer] = source

    @field_validator("preset")
    @classmethod
    def _check_preset(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip() or "\n" in value or "\r" in value:
            raise ValueError(f"preset name must be a non-empty single-line string, got {value!r}")
        return value.strip()

    @field_validator("layers")
    @classmethod
    def _check_layers(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip() or "\n" in item or "\r" in item:
                raise ValueError(f"layer entry must be a non-empty single-line string, got {item!r}")
            cleaned.append(item.strip())
        return cleaned

    @model_validator(mode="after")
    def _check_layer_exclusive(self) -> LaunchConfig:
        if self.layer is not None and self.layers:
            raise ValueError("pass `layer` or `layers`, not both")
        return self

    def effective_layers(self) -> list[str]:
        """Return all launch override layers, strongest first, normalizing ``layer`` and ``layers``."""
        if self.layer is not None:
            return [self.layer]
        return list(self.layers)

    # --- front-doors: dict / YAML / programmatic all build the one model ---
    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LaunchConfig:
        """Build and validate a config from a plain dict.

        Args:
            data: The mapping of config fields. ``None``, or an empty dict, yields a
                fully defaulted config.

        Returns:
            The validated ``LaunchConfig``.

        Raises:
            pydantic.ValidationError: If ``data`` has unknown keys, which ``extra="forbid"`` rejects,
                or values that fail validation.
        """
        return cls.model_validate(data or {})

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path) -> LaunchConfig:
        """Build and validate a config from a YAML file.

        Args:
            path: Path to the YAML launch-config file.

        Returns:
            The validated ``LaunchConfig``.

        Raises:
            yaml.YAMLError: If the YAML document fails to parse or repeats a mapping key.
            pydantic.ValidationError: If the parsed document fails validation.
        """
        return cls.from_dict(yaml.load(pathlib.Path(path).read_text(), Loader=_UniqueKeyLoader))

    def set_vehicle(self, vehicle: str) -> LaunchConfig:
        """Set the vehicle to fly in place: a catalog ``name`` handle or a local ``.usd`` path.

        ``resolve()`` reads a value with a path separator or a ``.usd`` suffix as a file and every other
        value as a catalog name, so this setter takes a ``--vehicle`` command-line value unchanged.
        ``Sim`` and the command-line tool both select through it, so the two behave identically.

        Args:
            vehicle: The catalog name or the local ``.usd`` path.

        Returns:
            ``self``, so calls chain.
        """
        self.vehicle = vehicle
        return self

    def set_scene(self, scene: str) -> LaunchConfig:
        """Set the scene name in place.

        Args:
            scene: The scene name to key into the catalog's ``scenes``.

        Returns:
            ``self``, so calls chain.
        """
        self.scene = scene
        return self

    def set_preset(self, preset: str) -> LaunchConfig:
        """Set the named run preset in place.

        Args:
            preset: The preset name to key into the catalog's ``presets``.

        Returns:
            ``self``, so calls chain.
        """
        self.preset = preset
        return self

    def add_layer(self, layer: str) -> LaunchConfig:
        """Append an override layer or mountable payload name or path in place.

        Args:
            layer: Named layer from the catalog or local USD path.

        Returns:
            ``self``, so calls chain.
        """
        current = self.effective_layers()
        self.layer = None
        self.layers = [*current, layer]
        return self

    @field_validator("peers")
    @classmethod
    def _check_peers(cls, value: dict[str, str | None]) -> dict[str, str | None]:
        cleaned: dict[str, str | None] = {}
        for raw_name, raw_ref in value.items():
            if not isinstance(raw_name, str) or "\n" in raw_name or "\r" in raw_name:
                raise ValueError(f"peer name must be a non-empty single-line string, got {raw_name!r}")
            name = raw_name.strip()
            if not name:
                raise ValueError(f"peer name must be a non-empty string, got {raw_name!r}")
            if name in cleaned:
                raise ValueError(f"duplicate peer entry after stripping whitespace: {name!r}")
            if raw_ref is None:
                cleaned[name] = None
            else:
                if not isinstance(raw_ref, str) or "\n" in raw_ref or "\r" in raw_ref:
                    raise ValueError(f"peer {name!r} ref must be a non-empty single line, got {raw_ref!r}")
                ref = raw_ref.strip()
                if not ref:
                    raise ValueError(f"peer {name!r} ref must be a non-empty single line, got {raw_ref!r}")
                cleaned[name] = ref
        return cleaned

    def set_peer(self, name: str, ref: str | None) -> LaunchConfig:
        """Override or turn off peer ``name`` for this run in place.

        Args:
            name: The peer's folder name, such as ``px4_sitl``.
            ref: A pin reference override, or ``None`` to skip launching the declared peer.

        Returns:
            ``self``, so calls chain.
        """
        if not isinstance(name, str) or "\n" in name or "\r" in name:
            raise ValueError(f"peer name must be a non-empty single-line string, got {name!r}")
        updated = dict(self.peers)
        updated[name.strip()] = ref
        self.peers = updated
        return self
