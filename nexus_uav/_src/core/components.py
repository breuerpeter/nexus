"""Resolve physical components a vehicle Universal Scene Description (USD) file declares through nexus schemas.

The registry maps each applied physical schema to its :class:`~nexus_uav.Component` subclass, and
``Component.role`` places the component on the tick ring. Peers are never declared in USD; they enter
strictly through run configuration (``--preset``, ``--peer``, or ``Sim(peers=[...])``).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any

from nexus_uav._src.usd.reader import StageData, read_declarations

from .interfaces import TICK_ROLES
from .registry import Registry


@dataclass(frozen=True)
class ComponentSpec:
    """One resolved component: its prim path, schema or key, class, keyword arguments, and Python tick-ring role."""

    prim: str
    schema: str
    cls: type
    kwargs: dict
    role: str


@dataclass(frozen=True)
class PeerSpec:
    """One explicitly configured or required peer to launch for a run."""

    prim: str
    name: str
    cls: type
    kwargs: dict
    instance: Any = None


def instance_name(prim: str) -> str:
    """The instance name of what the prim at path `prim` declares: the prim's name in lower case.

    It ends a recorded row's path, keys the Recorder's history and names a writer to its readers.
    """
    return prim.rsplit("/", 1)[-1].lower()


# A component reads only its own schema's attributes, and takes what it needs from another component as a signal.
SIBLINGS_EXEMPT: tuple[str, ...] = ()


def check_siblings(spec: ComponentSpec) -> None:
    """Fail a class that names another schema in ``siblings``, unless :data:`SIBLINGS_EXEMPT` names the class.

    Raises:
        ValueError: The class declares ``siblings`` and isn't exempt, since a component reads only its own schema's
            attributes; the message names the prim and both schemas.
    """
    siblings = getattr(spec.cls, "siblings", {})
    exempt = f"{spec.cls.__module__}.{spec.cls.__qualname__}" in SIBLINGS_EXEMPT
    if siblings and not exempt:
        read = ", ".join(siblings.values())
        raise ValueError(
            f"{spec.prim}: {spec.cls.__name__} for {spec.schema} reads {read} on the same prim, and a component reads "
            "only its own schema's attributes; take what it needs from another component as a signal"
        )


def is_peer(cls: type) -> bool:
    """Whether `cls` is a peer's class: it states ``start``, ``stop`` and ``alive``."""
    return all(callable(getattr(cls, name, None)) for name in ("start", "stop", "alive"))


def resolve_components(
    source: str | pathlib.Path | StageData | Any,
    registry: Registry | None = None,
    *,
    only_roles: set[str] | frozenset[str] | None = None,
) -> list[ComponentSpec]:
    """Resolve physical component schemas declared in ``source`` to :class:`ComponentSpec` records.

    Creates nothing. With no ``registry``, the installed plugin and bundled registrations resolve each
    schema. Each resolved class supplies its tick-ring role via ``cls.role``.

    Raises:
        ValueError: A prim applies a schema no class claims, resolves to a peer class (peers never launch
            from USD), or maps to a class missing a valid ``role`` attribute.
    """
    if registry is None:
        registry = Registry()
    components: list[ComponentSpec] = []
    for prim, schema, kwargs in read_declarations(source):
        cls = registry.resolve(schema)
        if cls is None:
            raise ValueError(f"{prim}: no class claims {schema}; map it with register or a NexusPlugin entry point")
        if is_peer(cls):
            raise ValueError(
                f"{prim}: {schema} resolves to peer {cls.__name__}; peers never live in USD, "
                "launch them via --preset, --peer, or Sim(peers=[...])"
            )
        role = getattr(cls, "role", None)
        if not isinstance(role, str) or role not in TICK_ROLES:
            valid = ", ".join(sorted(TICK_ROLES))
            raise ValueError(
                f"{prim}: {cls.__name__} for {schema} declares invalid role {role!r}; "
                f"set `role` on the Component subclass to one of {valid}"
            )
        if only_roles is not None and role not in only_roles:
            continue
        components.append(ComponentSpec(prim, schema, cls, kwargs, role))
    return components
