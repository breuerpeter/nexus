"""Shared Newton shape Bounding Volume Hierarchy (BVH) and parent-body helpers for Warp sensors."""

from __future__ import annotations

import math
import weakref
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.vehicle.rotors import _match_labels, _order_by_world

DEFAULT_OPTIX_EXTENT = 500.0
_SYNC_STAMPS: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, Any, int, int]]] = weakref.WeakKeyDictionary()
_OUT_OF_CELL_WARNED: weakref.WeakKeyDictionary[Any, tuple[int, Any]] = weakref.WeakKeyDictionary()


def checked_optix_extent(optix_extent: float, where: str) -> float:
    """Check and return a finite positive OptiX world-cell half-width in meters."""
    if isinstance(optix_extent, bool) or not (math.isfinite(float(optix_extent)) and float(optix_extent) > 0.0):
        raise ValueError(f"{where}: optix_extent must be finite and positive, got {optix_extent!r}")
    return float(optix_extent)


def match_parent_bodies(model: Any, path: str, *, num_envs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Match all environment copies of the parent rigid body of ``path`` and their world indices."""
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"{path}: num_envs must be an integer >= 1, got {num_envs!r}")
    bodies = [str(label) for label in model.body_label]
    parent = (path.rsplit("/", 1)[0] if "/" in path else "") or ("/" if path.startswith("/") else "")
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    exact = [i for i, label in enumerate(bodies) if label == parent]
    if world_count == 1 and exact and num_envs == len(exact):
        matched = exact
    else:
        matched = _match_labels(bodies, parent, world_count)
        if not matched:
            raise ValueError(
                f"{path}: the prim's parent {parent} isn't a rigid body of the vehicle; "
                "put the sensor prim under the body it rides"
            )
        if world_count > 1:
            matched = _order_by_world(matched, body_worlds, world_count, parent, "body")
        elif exact:
            exact_set = set(exact)
            matched = exact + [i for i in matched if i not in exact_set]
        if num_envs is not None and len(matched) != num_envs:
            raise ValueError(f"{path}: found {len(matched)} matching rigid bodies for num_envs={num_envs}")
    body_arr = np.asarray(matched, dtype=np.int32)
    if world_count == 1:
        return body_arr, np.zeros(len(body_arr), dtype=np.int32)
    worlds = [max(int(body_worlds[b]), 0) for b in matched] if body_worlds is not None else range(len(body_arr))
    return body_arr, np.asarray(list(worlds), dtype=np.int32)


def _obj_ref(obj: Any) -> tuple[int, Any]:
    try:
        return (id(obj), weakref.ref(obj))
    except TypeError:
        return (id(obj), None)


def _same_ref(prev: tuple[int, Any], obj: Any) -> bool:
    return (prev[1]() is obj) if prev[1] is not None else (prev[0] == id(obj))


def invalidate_model_bvh(model: Any, backend: str) -> None:
    """Clear the per-tick BVH deduplication stamp for ``(model, backend)`` after a state reset."""
    try:
        stamps = _SYNC_STAMPS.get(model)
    except TypeError:
        stamps = None
    if stamps is not None:
        stamps.pop(backend, None)


def _capture_id(device: Any) -> int | None:
    """Return the active CUDA graph capture id for ``device``, or ``None`` outside capture."""
    if device is None:
        return None
    d = wp.get_device(device)
    if not (d.is_cuda and d.stream.is_capturing):
        return None
    ctx = getattr(getattr(wp, "_src", None), "context", None)
    fn = getattr(getattr(getattr(ctx, "runtime", None), "core", None), "wp_cuda_stream_get_capture_id", None)
    return 0 if fn is None else int(fn(d.stream.cuda_stream))


def sync_model_bvh(
    model: Any, state: Any, *, backend: str, optix_extent: float = DEFAULT_OPTIX_EXTENT, time_ns: int | None = None
) -> None:
    """Build or refit Newton's shape BVH for ``state``, deduplicating per tick or active CUDA graph capture."""
    if getattr(model, "shape_count", 0) <= 0:
        return
    existing = getattr(model, "optix_shapes" if backend == "optix" else "bvh_shapes", None)
    ext = getattr(existing, "extent", None) if backend == "optix" and existing is not None else None
    needs_rebuild = existing is None or (isinstance(ext, (int, float)) and float(ext) < optix_extent)
    cap_id = _capture_id(getattr(model, "device", None))
    capturing = cap_id is not None
    scope_id = 0 if cap_id is None else cap_id
    try:
        stamps: dict[str, tuple[int, Any, int, int]] | None = _SYNC_STAMPS.setdefault(model, {})
    except TypeError:
        stamps = None
    can_dedup = time_ns is not None and not needs_rebuild and stamps is not None and (not capturing or cap_id != 0)
    if can_dedup and stamps is not None:
        prev = stamps.get(backend)
        if (
            prev is not None
            and _same_ref((prev[0], prev[1]), state)
            and prev[2] == int(time_ns)
            and prev[3] == scope_id
        ):
            return
    if needs_rebuild:
        model.bvh_build_shapes(state, backend=backend, **({"optix_extent": optix_extent} if backend == "optix" else {}))
    else:
        model.bvh_refit_shapes(state, backend=backend)
    if stamps is not None:
        if time_ns is not None and (not capturing or cap_id != 0):
            stamps[backend] = (*_obj_ref(state), int(time_ns), scope_id)
        else:
            stamps.pop(backend, None)
    if backend != "optix" or capturing:
        return
    shapes = getattr(model, "optix_shapes", None)
    flag = getattr(shapes, "out_of_cell", None) if shapes is not None else None
    prev_warn = _OUT_OF_CELL_WARNED.get(model) if stamps is not None else None
    if flag is None or (prev_warn is not None and _same_ref(prev_warn, shapes)):
        return
    if bool(int(flag.numpy()[0])) if hasattr(flag, "numpy") else bool(flag):
        if stamps is not None:
            _OUT_OF_CELL_WARNED[model] = _obj_ref(shapes)
        logger.warning(
            f"OptiX shape left its +/-{getattr(shapes, 'extent', optix_extent):g} m world cell; "
            "increase optix_extent to avoid culling"
        )
