"""Shared Newton shape Bounding Volume Hierarchy (BVH) and parent-body helpers for Warp sensors."""

from __future__ import annotations

import math
import weakref
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core import logger
from nexus_uav._src.vehicle.rotors import _match_labels, _order_by_world

from .declared import ancestor_paths

DEFAULT_OPTIX_EXTENT = 500.0
_SYNC_STAMPS: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, Any, int, int]]] = weakref.WeakKeyDictionary()
_DEV_STAMPS: weakref.WeakKeyDictionary[Any, dict[str, tuple[wp.array, wp.array]]] = weakref.WeakKeyDictionary()
_STATE_TOKENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_NEXT_STATE_TOKEN = 1
_OUT_OF_CELL_WARNED: weakref.WeakKeyDictionary[Any, tuple[int, Any]] = weakref.WeakKeyDictionary()


@wp.kernel
def _check_need_bvh_refit(
    time_ns: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
    state_token: wp.int64,
    stamp: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
    need_refit: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
):
    need_refit[0] = 0 if (stamp[0] == time_ns[0] and stamp[1] == state_token) else 1


@wp.kernel
def _write_bvh_stamp(
    time_ns: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
    state_token: wp.int64,
    stamp: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
):
    stamp[0] = time_ns[0]
    stamp[1] = state_token


@wp.kernel
def _write_bvh_stamp_val(
    time_ns: wp.int64,
    state_token: wp.int64,
    stamp: wp.array(dtype=wp.int64),  # ty: ignore[invalid-type-form]
):
    stamp[0] = time_ns
    stamp[1] = state_token


def _state_token(state: Any) -> int:
    """Return a unique positive 64-bit token for ``state`` that never aliases a freed object."""
    global _NEXT_STATE_TOKEN
    try:
        tok = _STATE_TOKENS.get(state)
        if tok is None:
            tok = _NEXT_STATE_TOKEN
            _NEXT_STATE_TOKEN += 1
            _STATE_TOKENS[state] = tok
        return tok
    except TypeError:
        return id(state)


def checked_optix_extent(optix_extent: float, where: str) -> float:
    """Check and return a finite positive OptiX world-cell half-width in meters."""
    if isinstance(optix_extent, bool) or not (math.isfinite(float(optix_extent)) and float(optix_extent) > 0.0):
        raise ValueError(f"{where}: optix_extent must be finite and positive, got {optix_extent!r}")
    return float(optix_extent)


def match_enclosing_bodies_with_path(
    model: Any, path: str, *, num_envs: int | None = None
) -> tuple[str, np.ndarray, np.ndarray]:
    """Match all environment copies of the nearest enclosing rigid body of ``path`` and their world indices."""
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"{path}: num_envs must be an integer >= 1, got {num_envs!r}")
    bodies = [str(label) for label in model.body_label]
    world_count = max(int(getattr(model, "world_count", 1)), 1)
    body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
    ancestors = ancestor_paths(path)
    matched_ancestor: str | None = None
    matched: list[int] = []
    # Check exact ancestor matches across the full hierarchy before falling back to clone/suffix matches.
    for ancestor in ancestors:
        exact = [i for i, label in enumerate(bodies) if label == ancestor]
        if not exact:
            continue
        if world_count == 1 and num_envs == 1 and len(exact) == 1:
            matched_ancestor, matched = ancestor, exact
        else:
            cand = _match_labels(bodies, ancestor, world_count)
            matched_ancestor, matched = ancestor, (cand or exact)
        break
    if matched_ancestor is None:
        for ancestor in ancestors:
            cand = _match_labels(bodies, ancestor, world_count)
            if cand:
                matched_ancestor, matched = ancestor, cand
                break
    if matched_ancestor is None or not matched:
        parent = (path.rsplit("/", 1)[0] if "/" in path else "") or ("/" if path.startswith("/") else "")
        raise ValueError(
            f"{path}: the prim's parent {parent} isn't a rigid body of the vehicle; "
            "put the sensor prim under the body it rides"
        )
    if world_count > 1:
        matched = _order_by_world(matched, body_worlds, world_count, matched_ancestor, "body")
    if num_envs is not None and len(matched) != num_envs:
        raise ValueError(f"{path}: found {len(matched)} matching rigid bodies for num_envs={num_envs}")
    body_arr = np.asarray(matched, dtype=np.int32)
    if world_count == 1:
        return matched_ancestor, body_arr, np.zeros(len(body_arr), dtype=np.int32)
    worlds = [max(int(body_worlds[b]), 0) for b in matched] if body_worlds is not None else range(len(body_arr))
    return matched_ancestor, body_arr, np.asarray(list(worlds), dtype=np.int32)


def match_parent_bodies(model: Any, path: str, *, num_envs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Match all environment copies of the nearest enclosing rigid body of ``path`` and their world indices."""
    _ancestor, body_arr, world_arr = match_enclosing_bodies_with_path(model, path, num_envs=num_envs)
    return body_arr, world_arr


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
        dev_stamps = _DEV_STAMPS.get(model)
    except TypeError:
        stamps = dev_stamps = None
    if stamps is not None:
        stamps.pop(backend, None)
    if dev_stamps is not None and (entry := dev_stamps.get(backend)) is not None:
        entry[0].fill_(-1)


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
    model: Any,
    state: Any,
    *,
    backend: str,
    optix_extent: float = DEFAULT_OPTIX_EXTENT,
    time_ns: int | None = None,
    time_ns_dev: wp.array | None = None,
) -> None:
    """Build or refit Newton's shape BVH for ``state``, deduplicating across host and captured-device stages."""
    if getattr(model, "shape_count", 0) <= 0:
        return
    existing = getattr(model, "optix_shapes" if backend == "optix" else "bvh_shapes", None)
    ext = getattr(existing, "extent", None) if backend == "optix" and existing is not None else None
    needs_rebuild = existing is None or (isinstance(ext, (int, float)) and float(ext) < optix_extent)
    dev = getattr(model, "device", None)
    cap_id = _capture_id(dev)
    capturing = cap_id is not None
    scope_id = 0 if cap_id is None else cap_id
    is_cuda = dev is not None and wp.get_device(dev).is_cuda
    tok = _state_token(state)
    try:
        stamps: dict[str, tuple[int, Any, int, int]] | None = _SYNC_STAMPS.setdefault(model, {})
        dev_stamps: dict[str, tuple[wp.array, wp.array]] | None = _DEV_STAMPS.setdefault(model, {})
    except TypeError:
        stamps = dev_stamps = None
    entry = dev_stamps.get(backend) if (dev_stamps is not None and is_cuda) else None
    can_dedup = time_ns is not None and not needs_rebuild and stamps is not None and (not capturing or cap_id != 0)
    if can_dedup and stamps is not None:
        if not capturing and entry is not None:
            stamp_host = entry[0].numpy()
            if int(stamp_host[0]) == int(time_ns) and int(stamp_host[1]) == tok:
                return
        else:
            prev = stamps.get(backend)
            if (
                prev is not None
                and _same_ref((prev[0], prev[1]), state)
                and prev[2] == int(time_ns)
                and prev[3] == scope_id
            ):
                return
    if is_cuda and dev_stamps is not None and time_ns_dev is not None and entry is None and not capturing:
        stamp_arr = wp.full(2, wp.int64(-1), dtype=wp.int64, device=dev)
        need_arr = wp.zeros(1, dtype=wp.int32, device=dev)
        wp.launch(
            _check_need_bvh_refit,
            dim=1,
            inputs=[time_ns_dev, wp.int64(tok), stamp_arr],
            outputs=[need_arr],
            device=dev,
        )
        entry = (stamp_arr, need_arr)
        dev_stamps[backend] = entry
    if (
        capturing
        and not needs_rebuild
        and is_cuda
        and time_ns_dev is not None
        and entry is not None
        and wp.is_conditional_graph_supported()
    ):
        stamp_arr, need_arr = entry
        wp.launch(
            _check_need_bvh_refit,
            dim=1,
            inputs=[time_ns_dev, wp.int64(tok), stamp_arr],
            outputs=[need_arr],
            device=dev,
        )

        def _refit_and_stamp() -> None:
            model.bvh_refit_shapes(state, backend=backend)
            wp.launch(_write_bvh_stamp, dim=1, inputs=[time_ns_dev, wp.int64(tok)], outputs=[stamp_arr], device=dev)

        wp.capture_if(need_arr, on_true=_refit_and_stamp)
    else:
        if needs_rebuild:
            model.bvh_build_shapes(
                state, backend=backend, **({"optix_extent": optix_extent} if backend == "optix" else {})
            )
        else:
            model.bvh_refit_shapes(state, backend=backend)
        if entry is not None:
            stamp_arr, _ = entry
            if time_ns_dev is not None:
                wp.launch(_write_bvh_stamp, dim=1, inputs=[time_ns_dev, wp.int64(tok)], outputs=[stamp_arr], device=dev)
                if not capturing and time_ns is None:
                    stamp_arr.fill_(-1)
            elif not capturing:
                if time_ns is not None:
                    wp.launch(
                        _write_bvh_stamp_val,
                        dim=1,
                        inputs=[wp.int64(time_ns), wp.int64(tok)],
                        outputs=[stamp_arr],
                        device=dev,
                    )
                else:
                    stamp_arr.fill_(-1)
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
