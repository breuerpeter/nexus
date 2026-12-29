"""Resolve the components and the peers a vehicle Universal Scene Description (USD) file declares through nexus
schemas.

The registry maps each applied schema to its class. A component schema states its role by including a role
schema as a built-in. A peer schema states no role: the class it maps to is a peer, one with ``start``,
``stop`` and ``alive``, and so the build sorts a declared peer from a component.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any

from nexus_uav._src.usd import peer_names
from nexus_uav._src.usd.reader import ROLES, StageData, read_declarations, roles

from .registry import Registry


@dataclass(frozen=True)
class ComponentSpec:
    """One declared component: the prim that declares it, its schema, its class, its keyword arguments and the
    role its schema states.
    """

    prim: str
    schema: str
    cls: type
    kwargs: dict
    role: str


@dataclass(frozen=True)
class PeerSpec:
    """One declared peer: the prim that declares it, its schema, its class and its keyword arguments."""

    prim: str
    schema: str
    cls: type
    kwargs: dict


def instance_name(prim: str) -> str:
    """The instance name of what the prim at path `prim` declares: the prim's name in lower case.

    It ends a recorded row's path, keys the Recorder's history and names a writer to its readers.
    """
    return prim.rsplit("/", 1)[-1].lower()


# A component reads only its own schema's attributes, and takes what it needs from another component as a signal.
# A class that still read another schema's attributes through `siblings` would stand here by its import path,
# with the issue that removes the read; none does. `check_siblings` fails a class that declares `siblings`, and
# the build runs it for the command, actuator and force roles alone.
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


def resolve_declarations(
    source: str | pathlib.Path | StageData | Any,
    registry: Registry | None = None,
    *,
    skip_schemas: set[str] | frozenset[str] | None = None,
    only_roles: set[str] | frozenset[str] | None = None,
) -> tuple[list[ComponentSpec], list[PeerSpec]]:
    """One record per applied nexus schema in the vehicle stage `source`, a component's or a peer's, in the
    order of the prims.

    Creates nothing. With no `registry`, the install resolves each schema. Schemas named in ``skip_schemas``
    bypass resolution so peers turned off for a run don't import their implementation modules. With
    ``only_roles``, schemas whose USD metadata states none of those roles skip resolution so
    role-scoped callers don't import unrelated optional-extra modules.

    Raises:
        ValueError: A prim applies a schema no class claims, a component schema that states no role or more
            than one, or a peer schema that states a role; the message names the prim and the schema, and the
            roles it states.
    """
    if registry is None:
        registry = Registry()
    known_peer_schemas = peer_names()
    components, peers = [], []
    for prim, schema, kwargs in read_declarations(source):
        if skip_schemas and schema in skip_schemas:
            continue
        stated = roles(schema)
        if only_roles is not None:
            if stated:
                if not any(role in only_roles for role in stated):
                    continue
            elif schema in known_peer_schemas:
                continue
        resolve_key = schema
        if schema in known_peer_schemas:
            canonical = known_peer_schemas[schema]
            if canonical:
                candidates = [schema, canonical]
                for alias_schema, alias_peer in known_peer_schemas.items():
                    if alias_peer == canonical and alias_schema not in candidates:
                        candidates.append(alias_schema)
                best_tier = -1
                for key in candidates:
                    tier = registry.source_tier(key)
                    if tier > best_tier:
                        best_tier = tier
                        resolve_key = key
        cls = registry.resolve(resolve_key)
        if cls is None:
            raise ValueError(f"{prim}: no class claims {schema}; map it with register or a NexusPlugin entry point")
        if is_peer(cls):
            if stated:
                raise ValueError(f"{prim}: {schema} declares a peer, {cls.__name__}, and states the {stated[0]} role")
            peers.append(PeerSpec(prim, schema, cls, kwargs))
            continue
        if not stated:
            raise ValueError(
                f"{prim}: {schema} states no role; a component schema includes one role schema as a built-in, "
                f"one of {', '.join(ROLES)}"
            )
        if len(stated) > 1:
            raise ValueError(
                f"{prim}: {schema} states {len(stated)} roles, {' and '.join(stated)}; a component schema states one"
            )
        components.append(ComponentSpec(prim, schema, cls, kwargs, stated[0]))
    return components, peers


def resolve_components(
    source: str | pathlib.Path | StageData | Any,
    registry: Registry | None = None,
    *,
    only_roles: set[str] | frozenset[str] | None = None,
) -> list[ComponentSpec]:
    """One record per component the vehicle stage `source` declares: its prim, class, keyword arguments and
    role. :func:`resolve_declarations` states what fails.
    """
    return resolve_declarations(source, registry, only_roles=only_roles)[0]
