"""The reader: the applied nexus schemas of a stage, as declarations.

A nexus schema is an applied API schema whose attributes sit in the ``nexus:`` namespace, whichever plugin
defines it, so a project's own physical hardware schemas read the same way as the ones nexus ships. A
component schema can also declare a connection, a relationship ``nexus:inputs:<signal>`` whose target
picks which component's output its component reads. Component roles live in Python on ``Component.role``
and peers launch explicitly through run configuration, never from Universal Scene Description (USD) prims.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

_NAMESPACE = "nexus:"
# A connection's namespace: the relationship `nexus:inputs:imu` picks the writer of the signal `imu`.
_INPUTS = "nexus:inputs:"


def _keyword(name: str) -> str:
    """The keyword argument for a schema attribute: `nexus:accNoise` becomes `acc_noise`."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name.removeprefix(_NAMESPACE)).lower()


def authored_keywords(stage: Any, prim_path: str) -> set[str]:
    """Return snake-case keyword names of ``nexus:*`` attributes with an authored value opinion on ``prim_path``."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return set()
    out: set[str] = set()
    for prop in prim.GetAuthoredPropertiesInNamespace(_NAMESPACE.rstrip(":")):
        if hasattr(prop, "HasAuthoredValueOpinion") and prop.HasAuthoredValueOpinion():
            out.add(_keyword(prop.GetName()))
    return out


def _value(prim, name: str):
    """The attribute's value; an asset path becomes the file it resolves to, against the layer that authored it."""
    from pxr import Sdf

    value = prim.GetAttribute(name).Get()
    if isinstance(value, Sdf.AssetPath):
        if value.path and not value.resolvedPath:
            raise ValueError(f"{prim.GetPath()}: {name} names {value.path!r}, which resolves to no file")
        return value.resolvedPath or None
    return value


def _retired() -> set[str]:
    """Every schema version a registered plugin lists as retired, under `NexusRetiredSchemas` in its `plugInfo.json`."""
    from pxr import Plug

    plugins = Plug.Registry().GetAllPlugins()
    return {name for plugin in plugins for name in plugin.metadata.get("NexusRetiredSchemas", ())}


def _fail_unread_version(prim, applied: list[str], retired: set[str]) -> None:
    """Fail on a schema the prim lists that no plugin defines, when its family is one a plugin defines or has retired.

    OpenUSD drops such a schema from the prim's applied schemas, so without this the prim would build
    without it and say nothing. The check skips a schema of a family no plugin has ever defined.
    """
    from pxr import Usd

    registry = Usd.SchemaRegistry
    listed = prim.GetMetadata("apiSchemas")
    for schema in listed.GetAppliedItems() if listed else ():
        name = schema.partition(":")[0]  # an instance of a schema applied more than once, `CollectionAPI:colliders`
        if schema in applied or registry.FindSchemaInfo(name) is not None:
            continue
        family, _ = registry.ParseSchemaFamilyAndVersionFromIdentifier(name)
        if name in retired or registry.FindSchemaInfosInFamily(family):
            raise ValueError(
                f"{prim.GetPath()}: applies {name}, a schema version that nexus {version('nexus-uav')} does not define"
            )


def _check_type(prim, schema: str) -> None:
    """Fail a schema on a prim of a type its plugin doesn't let it apply to.

    A type OpenUSD doesn't know here, such as `OmniLidar`, matches by its name.

    Raises:
        ValueError: The prim's type is none of the schema's; the message names the prim and the types.
    """
    from pxr import Usd

    allowed = list(Usd.SchemaRegistry.GetAPISchemaCanOnlyApplyToTypeNames(schema))
    if not allowed or prim.GetTypeName() in allowed:
        return
    for name in allowed:
        tf_type = Usd.SchemaRegistry.GetTypeFromSchemaTypeName(name)
        if tf_type and prim.IsA(tf_type):
            return
    raise ValueError(
        f"{prim.GetPath()}: {schema} applies to a prim of type {' or '.join(allowed)}, "
        f"and this prim's type is {prim.GetTypeName() or 'none'}"
    )


@dataclass(frozen=True, slots=True)
class StageData:
    """Single-pass extraction of applied nexus declarations and wiring from one Universal Scene Description (USD) stage."""

    stage: Any
    declarations: tuple[tuple[str, str, dict[str, Any]], ...]
    connections: dict[str, dict[str, list[str]]]


def open_stage(source: str | Path | StageData | Any, *, cache_dir: str | Path | None = None):
    """Return an open ``pxr.Usd.Stage`` for ``source``, opening paths from isolated disk snapshots with ``LoadAll``."""
    if isinstance(source, StageData):
        return source.stage
    if isinstance(source, str | Path):
        from .snapshot import open_isolated_stage

        return open_isolated_stage(source, cache_dir=cache_dir)
    return source


def read_stage(source: str | Path | StageData | Any, *, cache_dir: str | Path | None = None) -> StageData:
    """Traverse a stage once to collect physical declarations and ``nexus:inputs:*`` connections."""
    if isinstance(source, StageData):
        return source
    from pxr import Usd

    stage = open_stage(source, cache_dir=cache_dir)
    registry = Usd.SchemaRegistry()
    retired = _retired()
    declarations: list[tuple[str, str, dict[str, Any]]] = []
    connections: dict[str, dict[str, list[str]]] = {}
    # The default predicate skips inactive prims; instance proxies reach into instanced references.
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        prim_path = str(prim.GetPath())
        applied = prim.GetAppliedSchemas()
        _fail_unread_version(prim, applied, retired)
        defined = set()
        for schema in applied:
            definition = registry.FindAppliedAPIPrimDefinition(schema)
            if definition is None:  # one instance of a schema applied more than once, `CollectionAPI:colliders`
                continue
            names = [name for name in definition.GetPropertyNames() if name.startswith(_NAMESPACE)]
            if names:
                _check_type(prim, schema)
                defined.update(names)
                inherited: set[str] = set()
                for builtin in definition.GetAppliedAPISchemas():
                    if builtin == schema:
                        continue
                    builtin_def = registry.FindAppliedAPIPrimDefinition(builtin)
                    if builtin_def is not None:
                        inherited.update(name for name in builtin_def.GetPropertyNames() if name.startswith(_NAMESPACE))
                own_names = [name for name in names if name not in inherited]
                kwargs = {
                    _keyword(name): _value(prim, name) for name in own_names if definition.GetAttributeDefinition(name)
                }
                declarations.append((prim_path, schema, kwargs))
        authored = prim.GetAuthoredPropertiesInNamespace(_NAMESPACE.rstrip(":"))
        undefined = [prop.GetName() for prop in authored if prop.GetName() not in defined]
        if undefined:
            raise ValueError(f"{prim_path}: no applied schema defines {', '.join(undefined)}")
        for rel in prim.GetRelationships():
            rel_name = rel.GetName()
            if rel_name.startswith(_INPUTS):
                targets = [str(target) for target in rel.GetTargets()]
                if targets:
                    connections.setdefault(prim_path, {})[rel_name.removeprefix(_INPUTS)] = targets
    return StageData(
        stage=stage,
        declarations=tuple(declarations),
        connections=connections,
    )


def read_declarations(
    source: str | Path | StageData | Any,
    *,
    cache_dir: str | Path | None = None,
) -> list[tuple[str, str, dict]]:
    """One `(prim path, schema, keyword arguments)` per applied nexus schema on the stage's active prims.

    Each attribute the schema defines becomes the keyword of the same name in snake case. A relationship it
    declares is a connection, which :func:`read_connections` reads.

    Raises:
        ValueError: A prim authors a `nexus:` attribute that none of its applied schemas defines, an
            asset path that resolves to no file, or a schema that doesn't apply to its type; the
            message names the prim. Or a prim applies a version
            of a schema that no plugin defines, of a family a plugin defines or has retired; the message
            names the prim, the version and the nexus version reading it.
    """
    return list(read_stage(source, cache_dir=cache_dir).declarations)


def read_connections(
    source: str | Path | StageData | Any,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Each connection the stage's active prims author, by prim: the signal a relationship `nexus:inputs:<signal>`
    names, and the paths of the prims it targets, whose components write that signal, in the authored order.

    The reader of :func:`read_declarations` fails a relationship no applied schema declares, so each
    connection here is one a schema declares.
    """
    data = read_stage(source, cache_dir=cache_dir)
    return {prim: {sig: list(targets) for sig, targets in rels.items()} for prim, rels in data.connections.items()}


_ENV_SEGMENT = re.compile(r"^env_?\d+$")


def _single_segment_root_anchored(parts: tuple[str, ...], root_pos: int) -> bool:
    """Return whether a single-segment target at ``root_pos`` sits at root, ``/World``, or ``env_N`` level."""
    return root_pos == 0 or _ENV_SEGMENT.match(parts[root_pos - 1]) is not None or parts[:root_pos] == ("World",)


def _match_labels_tier1(labels: Sequence[str], target: str) -> tuple[list[int], list[int]]:
    """Return ``(exact_root_prefixed, clone_root_prefixed)`` Tier 1 match indices for ``target``."""
    target_parts = tuple(p for p in target.split("/") if p)
    if not target_parts:
        exact = [i for i, label in enumerate(labels) if label == target]
        return exact, []
    depth = len(target_parts)
    root, rest = target_parts[0], target_parts[1:]
    clone_root = re.compile(rf"^{re.escape(root)}(?:_\d+|\d+)$")
    exact_root: list[int] = []
    cloned: list[int] = []
    for i, label in enumerate(labels):
        parts = tuple(p for p in label.split("/") if p)
        root_pos = len(parts) - depth
        if root_pos < 0 or parts[root_pos + 1 :] != rest:
            continue
        if parts[root_pos] == root:
            if rest or _single_segment_root_anchored(parts, root_pos):
                exact_root.append(i)
        elif clone_root.match(parts[root_pos]):
            if rest or _single_segment_root_anchored(parts, root_pos):
                cloned.append(i)
    return exact_root, cloned


def _match_labels_tier2(labels: Sequence[str], target: str) -> list[int]:
    """Return Tier 2 unambiguous root-replaced multi-segment mount-group matches for ``target``."""
    target_parts = tuple(p for p in target.split("/") if p)
    if len(target_parts) < 2:
        return []
    root, rest = target_parts[0], target_parts[1:]
    clone_root = re.compile(rf"^{re.escape(root)}(?:_\d+|\d+)$")
    tail_len = len(rest)
    groups: dict[tuple[int, str], list[int]] = {}
    for i, label in enumerate(labels):
        parts = tuple(p for p in label.split("/") if p)
        if len(parts) <= tail_len or parts[-tail_len:] != rest:
            continue
        prefix = parts[:-tail_len]
        if len(prefix) < 2:
            continue
        if any(seg == root or clone_root.match(seg) for seg in prefix[:-1]):
            continue
        groups.setdefault((len(prefix), prefix[-1]), []).append(i)
    return next(iter(groups.values())) if len(groups) == 1 else []


def match_labels(labels: Sequence[str], target: str, world_count: int = 1) -> list[int]:
    """Return indices matching ``target`` or genuine environment clones across the model.

    Tier 1 matches exact paths, prefixed clones, renamed-root clones, and prefixed renamed-root clones.
    When Tier 1 finds no match and ``target`` has segments below its root prim, Tier 2 falls back to a
    single unambiguous root-replaced multi-segment mount group while rejecting top-level siblings,
    subpaths nested under the original root, and ambiguous multi-group fallbacks.
    """
    del world_count
    exact_root, cloned = _match_labels_tier1(labels, target)
    if exact_root or cloned:
        if not cloned:
            return exact_root
        if not exact_root:
            return cloned
        merged = sorted((*exact_root, *cloned))
        return merged
    return _match_labels_tier2(labels, target)


def ancestor_paths(path: str) -> list[str]:
    """Return strict ancestor prim paths of ``path`` from immediate parent up to top-level prim."""
    ancestors: list[str] = []
    cur = str(path).rstrip("/")
    while "/" in cur:
        cur = cur.rsplit("/", 1)[0]
        if not cur:
            break
        ancestors.append(cur)
    return ancestors


def resolve_enclosing_body(
    path: str,
    bodies: Sequence[str],
    *,
    world_count: int = 1,
) -> tuple[str | None, list[int]]:
    """Find the nearest rigid-body ancestor of ``path`` in ``bodies``.

    Walks intervening non-rigid-body ``Xform`` or ``Scope`` prims such as mounted payload containers
    until a rigid body label matches, returning ``(ancestor_path, matched_body_indices)``. Searches
    ancestors in strict specificity tiers across the full hierarchy: exact matches, then exact-root
    prefixed clone matches, then renamed-root clone matches, and only last root-replaced suffix matches.
    """
    del world_count
    ancestors = ancestor_paths(path)
    exact_map: dict[str, list[int]] = {}
    for i, label in enumerate(bodies):
        exact_map.setdefault(label, []).append(i)
    # Pass 1: exact ancestor matches across the full hierarchy.
    for ancestor in ancestors:
        if ancestor in exact_map:
            exact_root, cloned = _match_labels_tier1(bodies, ancestor)
            matched = sorted((*exact_root, *cloned)) if (exact_root or cloned) else exact_map[ancestor]
            exact = [i for i in matched if bodies[i] == ancestor]
            if exact:
                matched = [*exact, *(i for i in matched if bodies[i] != ancestor)]
            return ancestor, matched
    # Pass 2: multi-segment exact-root prefixed clone matches (for example /World/env_0/quad/body for /quad/body).
    for ancestor in ancestors:
        if len([p for p in ancestor.split("/") if p]) < 2:
            continue
        exact_root, cloned = _match_labels_tier1(bodies, ancestor)
        if exact_root:
            matched = [*exact_root, *cloned] if cloned else exact_root
            return ancestor, matched
    # Pass 3: multi-segment numeric renamed-root clone matches (for example /quad_1/body or /World/env_0/quad_1/body).
    for ancestor in ancestors:
        if len([p for p in ancestor.split("/") if p]) < 2:
            continue
        _, cloned = _match_labels_tier1(bodies, ancestor)
        if cloned:
            return ancestor, cloned
    # Pass 4: unambiguous root-replaced multi-segment suffix fallback (for example /World/env_0/Robot/body for /quad/body).
    for ancestor in ancestors:
        matched = _match_labels_tier2(bodies, ancestor)
        if matched:
            return ancestor, matched
    # Pass 5: single-segment anchored prefixed or numeric clone matches (for example /World/env_0/quad or /quad_0).
    for ancestor in ancestors:
        if len([p for p in ancestor.split("/") if p]) != 1:
            continue
        exact_root, cloned = _match_labels_tier1(bodies, ancestor)
        if exact_root or cloned:
            matched = [*exact_root, *cloned] if (exact_root and cloned) else (exact_root or cloned)
            return ancestor, matched
    return None, []


def relative_mount_transform(stage: Any, prim_path: str, body_path: str | None = None) -> Any:
    """Return the composed row-vector ``Gf.Matrix4d`` transform of ``prim_path`` relative to ``body_path``.

    Supports direct children of a rigid body and sensors nested under intervening payload ``Xform``
    prims, rejecting any intervening ``resetXformStack`` that breaks rigid attachment to the body.
    """
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        raise ValueError(f"{prim_path}: the vehicle's stage holds no prim at this path")
    body_prim = stage.GetPrimAtPath(body_path) if body_path else None
    if body_prim is None or not body_prim.IsValid():
        xformable = UsdGeom.Xformable(prim)
        if xformable.GetResetXformStack():
            raise ValueError(f"{prim_path}: resets xform stack and does not inherit its rigid body's transform")
        return xformable.GetLocalTransformation()
    if prim.GetParent() == body_prim:
        xformable = UsdGeom.Xformable(prim)
        if xformable.GetResetXformStack():
            raise ValueError(
                f"{prim_path}: resets xform stack between sensor and rigid body {body_path}; "
                "mounted sensors must inherit the body's transform"
            )
        return xformable.GetLocalTransformation()
    mat, resets = UsdGeom.XformCache().ComputeRelativeTransform(prim, body_prim)
    if resets:
        raise ValueError(
            f"{prim_path}: resets xform stack between sensor and rigid body {body_path}; "
            "mounted sensors must inherit the body's transform"
        )
    return mat
