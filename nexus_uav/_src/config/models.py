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
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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

    The catalog declares the compact ``{name, sha256}`` form; a load-time validator expands it to
    this, deriving the ``.usdz`` URL + cache filename from the shared hosting scheme. The sha *is*
    the version pin: the resolver verifies it on fetch.
    """

    url: str
    sha256: str
    filename: str | None = None
    credentials: Callable[[], dict[str, str]] | None = Field(default=None, exclude=True, repr=False)
    """The ``s3_credentials`` of the package whose catalog lists the asset, or ``None``: an ``s3://`` fetch
    calls it for the keyword arguments of its boto3 session. Never part of a dump or the receipt.
    """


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
    layer: str | None = None
    """Path to an override layer, a local Universal Scene Description (USD) file the run composes over
    the vehicle and the scene, the ``--layer`` value.

    Its opinions win over theirs: it changes a declared value, selects a variant, or drops a
    declaration, or moves the scene's geodetic origin on its ``PhysicsScene`` prim. The receipt records
    its sha256 beside the vehicle's. ``None`` flies the vehicle and the scene as their files declare them.
    """
    peers: dict[str, str | None] = Field(default_factory=dict)
    """Per-run peer selection keyed by peer name, overriding environment variables and pin files.

    A string value overrides that peer's pin reference for this run, such as a local checkout path or
    a pinned commit. ``None`` disables launching that declared peer so an externally started process
    stands behind it, with no temporary Universal Scene Description (USD) layer required.
    """
    runtime: Runtime = Field(default_factory=Runtime)
    """Solver, device, timestep, and seed settings for the run.

    Defaults to the ``auto`` device with the ``mujoco`` solver.
    """
    output: Output = Field(default_factory=Output)
    """The Rerun recording the run produces.

    Defaults to an ``Output`` with no recording and no viewer.
    """

    # --- front-doors: dict / YAML / programmatic all build the one model ---
    @classmethod
    def from_dict(cls, data: dict | None) -> LaunchConfig:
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
        value as a catalog name, so this setter takes
        a ``--vehicle`` command-line value unchanged. ``Sim`` and the command-line tool both select
        through it, so the two behave identically.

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
