"""Immutable build context handed to components and peers during USD construction.

A run opens its composed Universal Scene Description (USD) stage once per build and constructs
each declared component or peer through ``from_usd(ctx, attrs)`` using a per-prim
:class:`BuildContext` derived via :meth:`BuildContext.for_prim`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

_UNSET = object()


def _prim_instance_name(prim: str) -> str:
    """Derive the lower-case instance name from a USD prim path."""
    return prim.rsplit("/", 1)[-1].lower()


def _freeze_metadata(value: Any) -> Any:
    """Recursively freeze nested metadata containers so components can't mutate shared run metadata."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_metadata(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_metadata(v) for v in value)
    return value


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Immutable build-time context for constructing a component or peer from USD.

    The builder creates one run-level :class:`BuildContext` after opening the composed vehicle
    Universal Scene Description (USD) stage and derives a per-prim context via :meth:`for_prim`
    for every physical hardware component, explicit peer, or required peer.

    Attributes:
        stage: The single opened ``pxr.Usd.Stage`` for the vehicle, or ``None`` outside a USD stage.
        model: The finalized ``newton.Model``, or ``None`` for peers constructed before physics
            finalization.
        num_envs: Number of parallel environments in ``model`` (``1`` for single-vehicle runs).
        prim_path: Path of the USD prim declaring this component or peer, or ``None`` for a
            required peer without a declaring prim.
        instance_name: Lower-case instance name derived from ``prim_path`` (or peer folder name).
        run_instance: Machine-local instance index claimed for this run, used to offset ports and
            system identifiers.
        seed: Deterministic per-component noise seed derived from the run's seed tree and
            ``prim_path``.
        inputs: Read-only mapping from input signal name to the tuple of target prim paths authored
            on ``nexus:inputs:<signal>`` relationships.
        serial: Read-only mapping from serial line name (or declaring peer prim name) to the host
            terminal path for peer-to-peer serial links.
        run_dir: Directory where the run writes its recording and peer logs, or ``None``.
        cache_dir: Directory holding cached assets and peer artifacts, or ``None``.
        clean: Whether peers should clear persisted stores before starting.
        pin: Resolved and validated peer pin for this peer, or ``None``.
        pins: Read-only mapping from peer name to validated pin for every peer started by this run.
        files: USD file paths referenced by this run (vehicle, scene, and sublayers).
        vehicle_file: Resolved root USD path for the vehicle, or ``None``.
        scene_file: Resolved root USD path for the scene, or ``None``.
        scene_start: Scene-frame origin offset ``(x, y, z)``, or ``None``.
        device: Runtime compute device chosen for this run (``"cpu"`` or ``"cuda"``), or ``None``.
        preset_kwargs: Keyword argument names supplied by a run preset rather than authored USD or caller overrides.
        physics: The run's :class:`~nexus_uav._src.physics.NewtonPhysics` instance when available, or ``None``.
        dt: Control tick period in seconds.
        vehicle_metadata: Read-only non-USD vehicle metadata from the catalog (such as ``px4_airframe``).
        peers: Names of active peers configured for this run.
        rotors: Physical rotor definitions read from the vehicle USD stage, in ascending channel order.
        has_battery: Effective battery presence across surviving USD and Python components (``None`` when
            unknown outside full assembly).
    """

    stage: Any = None
    model: Any = None
    num_envs: int = 1
    prim_path: str | None = None
    instance_name: str = ""
    run_instance: int = 0
    seed: int = 0
    inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    input_writer_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    serial: Mapping[str, str] = field(default_factory=dict)
    run_dir: Path | None = None
    cache_dir: Path | None = None
    clean: bool = False
    pin: Any = None
    pins: Mapping[str, Any] = field(default_factory=dict)
    files: tuple[str, ...] = ()
    vehicle_file: str | None = None
    scene_file: str | None = None
    scene_start: tuple[float, float, float] | None = None
    device: str | None = None
    preset_kwargs: frozenset[str] = field(default_factory=frozenset)
    physics: Any = None
    dt: float = 0.004
    vehicle_metadata: Mapping[str, Any] = field(default_factory=dict)
    peers: tuple[str, ...] = ()
    rotors: tuple[Any, ...] = ()
    has_battery: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "num_envs", int(self.num_envs))
        object.__setattr__(self, "run_instance", int(self.run_instance))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(
            self,
            "inputs",
            MappingProxyType({str(k): tuple(str(t) for t in v) for k, v in self.inputs.items()}),
        )
        object.__setattr__(
            self,
            "input_writer_names",
            MappingProxyType({str(k): tuple(str(t) for t in v) for k, v in self.input_writer_names.items()}),
        )
        object.__setattr__(self, "serial", MappingProxyType({str(k): str(v) for k, v in self.serial.items()}))
        object.__setattr__(self, "pins", MappingProxyType(dict(self.pins)))
        object.__setattr__(self, "files", tuple(str(p) for p in self.files))
        object.__setattr__(self, "preset_kwargs", frozenset(str(k) for k in self.preset_kwargs))
        object.__setattr__(self, "vehicle_metadata", _freeze_metadata(dict(self.vehicle_metadata)))
        object.__setattr__(self, "peers", tuple(str(p) for p in self.peers))
        object.__setattr__(self, "rotors", tuple(self.rotors))
        if self.scene_start is not None:
            object.__setattr__(self, "scene_start", tuple(float(v) for v in self.scene_start))

    @property
    def input_names(self) -> dict[str, tuple[str, ...]]:
        """Input signal writers keyed by signal name, preserving resolved writer names when supplied."""
        return {
            signal: (
                self.input_writer_names[signal]
                if signal in self.input_writer_names
                else tuple(_prim_instance_name(target) for target in targets)
            )
            for signal, targets in self.inputs.items()
        }

    def with_model(self, model: Any, *, num_envs: int | None = None, physics: Any = _UNSET) -> BuildContext:
        """Return a copy carrying the finalized ``newton.Model`` and optional environment count / physics handle."""
        return replace(
            self,
            model=model,
            num_envs=self.num_envs if num_envs is None else int(num_envs),
            physics=self.physics if physics is _UNSET else physics,
        )

    def for_prim(
        self,
        prim_path: str | None,
        *,
        instance_name: str | None = None,
        model: Any = _UNSET,
        seed: int | None = None,
        inputs: Mapping[str, Sequence[str]] | None = None,
        input_names: Mapping[str, Sequence[str]] | None = None,
        serial: Mapping[str, str] | None = None,
        pin: Any = None,
        preset_kwargs: Sequence[str] | set[str] | frozenset[str] | None = None,
        has_battery: Any = _UNSET,
    ) -> BuildContext:
        """Derive a per-prim :class:`BuildContext` for one declared component or peer.

        Args:
            prim_path: USD prim path declaring the component or peer, or ``None`` for a required peer.
            instance_name: Explicit instance name override. Defaults to the lower-case leaf of
                ``prim_path`` when ``prim_path`` isn't ``None``.
            model: Optional model override. Keeps ``self.model`` when omitted.
            seed: Per-component noise seed. Keeps ``self.seed`` when omitted.
            inputs: Authored ``nexus:inputs:*`` target prim paths for this prim.
            input_names: Optional resolved writer instance names per input signal matching ``signals._owner``.
            serial: Serial link endpoints for this peer.
            pin: Resolved and validated pin for this peer, or ``None``.
            preset_kwargs: Keyword argument names supplied by a run preset rather than authored USD or caller overrides.
            has_battery: Optional override for effective battery presence across surviving components.

        Returns:
            A frozen :class:`BuildContext` scoped to ``prim_path``.
        """
        resolved_name = (
            instance_name
            if instance_name is not None
            else (_prim_instance_name(prim_path) if prim_path else self.instance_name)
        )
        frozen_inputs = {signal: tuple(targets) for signal, targets in (inputs or {}).items()}
        frozen_writer_names = {signal: tuple(str(n) for n in names) for signal, names in (input_names or {}).items()}
        return replace(
            self,
            prim_path=prim_path,
            instance_name=resolved_name,
            model=self.model if model is _UNSET else model,
            seed=self.seed if seed is None else int(seed),
            inputs=frozen_inputs,
            input_writer_names=frozen_writer_names,
            serial=dict(serial or {}),
            pin=pin,
            preset_kwargs=frozenset(preset_kwargs) if preset_kwargs is not None else frozenset(),
            has_battery=self.has_battery if has_battery is _UNSET else has_battery,
        )


__all__ = ["BuildContext"]
