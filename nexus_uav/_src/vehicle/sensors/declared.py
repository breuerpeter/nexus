"""The sensors a vehicle declares: one applied schema on each sensor's mount prim, built into its class.

The vehicle's Universal Scene Description (USD) file is the one authority for its sensors. A sensor's
schema states the sensor role. Its prim sits under the rigid body it rides, and that parent body is the
mount. The registry maps the prim's schema to a class, and the class takes the model and the prim's path,
the label of the site Newton loaded the prim as, then the sensor's noise seed and the schema's attributes
as keyword arguments. The class reads its body and its mount from the model, so the builder places nothing.

A class states what it requires in a ``requires`` tuple, a peer or the render stage, such as ``("ovrtx",)``
on the RTX sensors. The build makes each once, and the loop hands it to the class at ``connect``. No
vehicle names it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.core.components import ComponentSpec, instance_name, resolve_components
from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.usd.reader import StageData, open_stage
from nexus_uav._src.vehicle.rotors import _match_labels


def sensor_specs(source: str | Path | StageData | Any, registry: Registry | None = None) -> list[ComponentSpec]:
    """One record per sensor the vehicle stage `source` declares, in the order of its prims.

    With no `registry`, the default one resolves each schema.

    Raises:
        ValueError: A prim applies a schema no class claims, a schema that doesn't apply to its type, or
            a schema that states no role or more than one; the message names the prim.
    """
    return resolve_components(source, registry, only_roles={"sensor"})


def requires(spec: ComponentSpec, peer: str) -> bool:
    """Whether the class of `spec` requires the peer named `peer`."""
    return peer in spec.cls.requires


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

    Walks intervening non-rigid-body ``Xform`` or ``Scope`` prims (such as mounted payload reference
    containers) until a rigid body label matches, returning ``(ancestor_path, matched_body_indices)``.
    """
    for ancestor in ancestor_paths(path):
        matched = _match_labels(bodies, ancestor, world_count)
        if matched:
            exact = [i for i in matched if bodies[i] == ancestor]
            if exact:
                matched = [*exact, *(i for i in matched if bodies[i] != ancestor)]
            return ancestor, matched
    return None, []


def relative_mount_transform(stage: Any, prim_path: str, body_path: str | None = None) -> Any:
    """Return the composed row-vector ``Gf.Matrix4d`` transform of ``prim_path`` relative to ``body_path``.

    Supports both direct children of a rigid body and sensors nested under intervening payload ``Xform``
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


def _rigid_mount(prim, schema: str, *, body_path: str | None = None) -> None:
    """Fail a sensor whose composed body-relative transform scales, shears or mirrors it: a mount only moves and turns.

    Raises:
        ValueError: The composed transform isn't rigid or resets the xform stack; the message names the prim.
    """
    rel = relative_mount_transform(prim.GetStage(), str(prim.GetPath()), body_path)
    m = np.array(rel)[:3, :3]
    if not np.allclose(m @ m.T, np.eye(3), atol=1e-6) or np.linalg.det(m) < 0.0:
        raise ValueError(
            f"{prim.GetPath()}: {schema} declares a sensor, whose mount only moves and turns, and this prim's "
            "transform scales, shears or mirrors it; author a translation and a rotation alone"
        )


def build_sensors(
    specs: list[ComponentSpec],
    *,
    usd_path: str | Path | None = None,
    stage: Any = None,
    model: Any = None,
    seedtree: Any = None,
    instance: int = 0,
    build_ctx: BuildContext | None = None,
    connections: Mapping[str, Mapping[str, list[str]]] | None = None,
):
    """Build each sensor of `specs` uniformly via ``cls.from_usd(ctx, attrs)``.

    Args:
        specs: The sensors to build, from :func:`sensor_specs`.
        usd_path: Vehicle USD path, used when neither ``stage`` nor ``build_ctx.stage`` exists.
        stage: Pre-opened ``pxr.Usd.Stage`` for single-pass builds.
        model: Finalized Newton physics model, used when ``build_ctx.model`` is ``None``.
        seedtree: Run seed tree deriving deterministic per-sensor noise seeds.
        instance: Run instance index, used when ``build_ctx`` is ``None``.
        build_ctx: Optional run-level :class:`~nexus_uav.BuildContext` carrying ``stage`` and ``model``.
        connections: Optional ``nexus:inputs:*`` mapping by prim path.

    Returns:
        The sensors, in the order of `specs`, each named after its prim in lower case.

    Raises:
        ValueError: A sensor's prim doesn't sit under a rigid body of the model, its transform scales, shears
            or mirrors the mount, or two sensors' prims share a name; the message names the prims.
    """
    opened = (
        build_ctx.stage
        if (build_ctx is not None and build_ctx.stage is not None)
        else open_stage(stage if stage is not None else usd_path)
    )
    target_model = build_ctx.model if (build_ctx is not None and build_ctx.model is not None) else model
    world_count = max(int(getattr(target_model, "world_count", 1)), 1)
    bodies = [str(label) for label in target_model.body_label]
    shape_labels = [str(label) for label in target_model.shape_label]
    shape_body = target_model.shape_body.numpy() if getattr(target_model, "shape_body", None) is not None else None
    if build_ctx is None:
        inferred_envs = world_count
        if world_count == 1:
            site_counts = {len(m) for spec in specs if (m := _match_labels(shape_labels, spec.prim))}
            if len(site_counts) == 1:
                inferred_envs = next(iter(site_counts))
            elif not site_counts:
                parent_counts = {len(bm) for spec in specs if (bm := resolve_enclosing_body(spec.prim, bodies)[1])}
                if len(parent_counts) == 1:
                    inferred_envs = next(iter(parent_counts))
        base_ctx = BuildContext(stage=opened, model=target_model, run_instance=instance, num_envs=inferred_envs)
    elif build_ctx.stage is None or build_ctx.model is None:
        base_ctx = replace(
            build_ctx,
            stage=build_ctx.stage if build_ctx.stage is not None else opened,
            model=build_ctx.model if build_ctx.model is not None else target_model,
        )
    else:
        base_ctx = build_ctx

    named: dict[str, str] = {}
    for spec in specs:
        name = instance_name(spec.prim)
        if name in named:
            raise ValueError(
                f"sensors {named[name]} and {spec.prim} share the name {name!r}: a recorded row's path ends in "
                "its sensor's name, so rename one prim"
            )
        named[name] = spec.prim
    sensors = []
    for spec in specs:
        prim = opened.GetPrimAtPath(spec.prim)
        parent = str(prim.GetParent().GetPath())
        site_matches = _match_labels(shape_labels, spec.prim)
        body_path, matched_bodies = resolve_enclosing_body(spec.prim, bodies, world_count=world_count)
        if site_matches and shape_body is not None:
            valid_parent = all(
                int(shape_body[idx]) >= 0 and shape_labels[idx].startswith(bodies[int(shape_body[idx])] + "/")
                for idx in site_matches
            )
            if body_path is None and valid_parent:
                body_path = bodies[int(shape_body[site_matches[0]])]
        else:
            valid_parent = bool(matched_bodies)
        if not valid_parent:
            raise ValueError(
                f"{spec.prim}: {spec.schema} declares a sensor, and its parent {parent} isn't a rigid body "
                "of the vehicle; put the sensor's prim under the body it rides"
            )
        _rigid_mount(prim, spec.schema, body_path=body_path)
        seed = seedtree.seed_for(spec.prim) if seedtree is not None else 0
        prim_ctx = base_ctx.for_prim(
            spec.prim,
            seed=seed,
            inputs=(connections or {}).get(spec.prim, {}),
        )
        sensor = spec.cls.from_usd(prim_ctx, spec.kwargs)
        sensor.name = prim_ctx.instance_name
        sensors.append(sensor)
    return sensors
