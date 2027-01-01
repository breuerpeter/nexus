"""Resolve the components a vehicle Universal Scene Description (USD) file declares through nexus schemas.

Each component class declares its ``role``, which places the component: a sensor under the body it
rides, and any USD-declared controller, estimator, or guidance on a ``Scope`` under the vehicle's
root prim. Pure-plant vehicles declare physical hardware only, while controllers, estimators, and
guidances join the run through presets or ``Sim(components=[...])``.
"""

from __future__ import annotations

import pathlib
from typing import Any

from nexus_uav._src.core.components import ComponentSpec, resolve_components
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.usd.reader import StageData, read_stage
from nexus_uav._src.usd.snapshot import layer_real_path

__all__ = ["SCOPE_ROLES", "ComponentSpec", "resolve_components", "scope_specs"]

# The roles whose components have no geometry: each sits on a `Scope` of its own under the vehicle's root prim.
SCOPE_ROLES = ("controller", "estimator", "guidance")


def scope_specs(
    source: str | pathlib.Path | StageData | Any,
    role: str,
    registry: Registry | None = None,
    *,
    specs: list[ComponentSpec] | None = None,
    allow_empty_controller: bool = False,
) -> list[ComponentSpec]:
    """Each component the vehicle stage `source` declares in `role`, one of :data:`SCOPE_ROLES`, in the order
    of their prims, which is the order their stages run in.

    With no `registry`, the default one resolves each schema. Passing `specs` from a prior
    :func:`~nexus_uav._src.core.components.resolve_declarations` call avoids re-resolving.

    Raises:
        ValueError: A component of `role` sits off a `Scope` whose parent is the root prim, the file's default
            prim, or two share one `Scope`, or the vehicle declares no controller; the message names the prim and
            its schemas and says where a component of `role` sits, or names the root prim.
    """
    from pxr import Sdf, UsdGeom

    data = read_stage(source)
    stage = data.stage
    default = stage.GetDefaultPrim().GetPath()  # empty with no default prim
    root = str(default) or layer_real_path(stage.GetRootLayer()) or stage.GetRootLayer().identifier or str(source)
    all_specs = specs if specs is not None else resolve_components(data, registry)
    role_specs = [spec for spec in all_specs if spec.role == role]
    on: dict[str, str] = {}  # the schema of `role` each prim applies
    for spec in role_specs:
        path = Sdf.Path(spec.prim)
        on_root = default.isEmpty or path.GetParentPath() == default
        if not (on_root and stage.GetPrimAtPath(path).IsA(UsdGeom.Scope)):
            raise ValueError(
                f"{spec.prim}: {spec.schema} declares a {role}, and a {role} sits on a Scope of its own whose "
                f"parent is the vehicle's root prim {root}; put its Scope there"
            )
        if spec.prim in on:
            raise ValueError(
                f"{spec.prim}: {on[spec.prim]} and {spec.schema} both declare a {role}, and each {role} sits on "
                f"a Scope of its own under the vehicle's root prim {root}; give one a Scope of its own"
            )
        on[spec.prim] = spec.schema
    if role == "controller" and not role_specs and not allow_empty_controller:
        from nexus_uav._src.config.catalog import CatalogValueError

        raise CatalogValueError(
            f"{root}: no controller is attached to this run; pass --preset sitl, Sim(..., preset='sitl'), "
            "or Sim(..., components=[...])"
        )
    return role_specs
